"""
engine.py - the heart of the system: what happens to every new meter reading.

The same engine is used whether readings come from the replay of 2017 (replay.py) or from
real meters sending readings to the dashboard's /api/ingest address (app.py). For each reading:
  1. CHECK it (known building, on the hour, not a duplicate, not older than the last one,
     a sensible kWh value).
  2. PREDICT the expected use for that hour with the building's random forest, using clues
     (features.py) built only from readings at least 24 hours old.
  3. STORE the reading, prediction, cost and CO2 in the database.
  4. ALERT: update the building's alert tracker (alerts.py), which opens, grows or ends alerts
     and writes the recommended action.

Keeping one engine for both sources means a live feed can replace the replay without
changing the rest of the system (non-functional requirement NFR7).
"""
import json

import joblib
import numpy as np
import pandas as pd

import config
import database
from alerts import AlertTracker, cost_and_co2
from features import MODEL_FEATURES, add_all_features

MODELS_DIR = config.PROJECT_DIR / "models"
HISTORY_HOURS = 24 * 7 * 5          # 5 weeks of history is enough for every clue (4-week average + 1 day)


class ReadingError(ValueError):
    """A reading that fails a check. The message says why, in plain English."""


class EnergyEngine:
    def __init__(self, conn, history=None, history_until=None):
        """conn: database connection (tables already created).
        history: past readings (timestamp, building_id, electricity_kwh, air_temperature_c) used to
                 build the clues for live readings. Defaults to the cleaned dataset.
        history_until: keep only history before this time (live mode starts from here)."""
        self.conn = conn
        info = json.loads((MODELS_DIR / "model_info.json").read_text())
        self.model_info = info["buildings"]
        self.models = {b: joblib.load(MODELS_DIR / i["model_file"]) for b, i in self.model_info.items()}
        self.trackers = {b: AlertTracker(b, i["short_name"], i["normal_error_open_kwh"], i["normal_error_closed_kwh"])
                         for b, i in self.model_info.items()}
        self.history = {}
        if history is None:
            history = pd.read_csv(config.CLEAN_DATA_FILE, parse_dates=["timestamp"])
        if history_until is not None:
            history = history[history["timestamp"] < pd.Timestamp(history_until)]
        for b, h in history.groupby("building_id"):
            h = h.sort_values("timestamp").tail(HISTORY_HOURS)
            self.history[b] = h[["timestamp", "electricity_kwh", "air_temperature_c"]].reset_index(drop=True)
        self.last_time = {b: (h["timestamp"].iloc[-1] if len(h) else None) for b, h in self.history.items()}

    # ------------------------------------------------------------------
    def register_buildings(self):
        """Write the building list into the database (call once on a fresh database)."""
        buildings = pd.read_csv(config.BUILDINGS_FILE).set_index("building_id")
        for b, i in self.model_info.items():
            self.conn.execute("INSERT OR REPLACE INTO buildings VALUES (?, ?, ?, ?, ?, ?)",
                              (b, i["short_name"], buildings.loc[b, "building_use"],
                               float(buildings.loc[b, "floor_area_m2"]),
                               i["normal_error_open_kwh"], i["normal_error_closed_kwh"]))
        self.conn.commit()

    # ------------------------------------------------------------------
    def check(self, building_id, timestamp, kwh):
        if building_id not in self.model_info:
            raise ReadingError(f"Unknown building '{building_id}'.")
        try:
            ts = pd.Timestamp(timestamp)
        except (ValueError, TypeError):
            raise ReadingError(f"Timestamp '{timestamp}' is not a date and time.")
        if ts != ts.floor("h"):
            raise ReadingError("Readings must be hourly, on the hour (for example 2017-03-06 14:00).")
        try:
            kwh = float(kwh)
        except (ValueError, TypeError):
            raise ReadingError("electricity_kwh must be a number.")
        if not np.isfinite(kwh) or kwh < 0:
            raise ReadingError("electricity_kwh must be zero or more.")
        last = self.last_time.get(building_id)
        if last is not None and ts == last:
            raise ReadingError(f"Duplicate: a reading for {ts:%Y-%m-%d %H:00} has already been received.")
        if last is not None and ts < last:
            raise ReadingError(f"Out of order: the last reading was {last:%Y-%m-%d %H:00}.")
        return ts, kwh

    def predict(self, building_id, ts, kwh, temperature):
        """Add the reading to the building's history and predict its hour from older readings only."""
        h = self.history.get(building_id, pd.DataFrame(columns=["timestamp", "electricity_kwh", "air_temperature_c"]))
        row = pd.DataFrame({"timestamp": [ts], "electricity_kwh": [kwh], "air_temperature_c": [temperature]})
        h = pd.concat([h, row], ignore_index=True)
        # Missing hours (a meter dropout) become empty rows, so "24 rows back" is still "yesterday"
        full = pd.DataFrame({"timestamp": pd.date_range(h["timestamp"].min(), ts, freq="h")})
        h = full.merge(h, on="timestamp", how="left").tail(HISTORY_HOURS).reset_index(drop=True)
        self.history[building_id] = h
        f = add_all_features(h).iloc[[-1]]
        is_open = int(f["is_building_open"].iloc[0])
        if f[MODEL_FEATURES].isna().any(axis=None):
            return None, is_open, f                    # not enough history yet: store without prediction
        return round(float(self.models[building_id].predict(f[MODEL_FEATURES])[0]), 2), is_open, f

    # ------------------------------------------------------------------
    def process(self, building_id, timestamp, kwh, temperature=None, predicted=None, features=None):
        """Check, predict, store and alert for one reading. Returns a dict describing the result.
        The replay passes in predictions worked out in advance (identical values, faster)."""
        ts, kwh = self.check(building_id, timestamp, kwh)
        temperature = None if temperature is None or pd.isna(temperature) else float(temperature)
        if predicted is None:
            predicted, is_open, f = self.predict(building_id, ts, kwh, temperature)
            cal = f.iloc[0]
        else:
            cal = features
            is_open = int(cal["is_building_open"])
        self.last_time[building_id] = ts

        cost, co2 = cost_and_co2(kwh)
        high, event, alert_id = False, None, None
        if predicted is not None:
            reading = {"timestamp": ts, "actual_kwh": kwh, "predicted_kwh": predicted,
                       "air_temperature_c": temperature, "is_weekend": int(cal["is_weekend"]),
                       "is_holiday": int(cal["is_holiday"]), "is_christmas_break": int(cal["is_christmas_break"]),
                       "is_building_open": is_open}
            high, event = self.trackers[building_id].update(self.conn, reading)
            alert_id = self.trackers[building_id].alert_id
        self.conn.execute("INSERT INTO readings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                          (f"{ts:%Y-%m-%d %H:%M:%S}", building_id, kwh, predicted, temperature,
                           cost, co2, is_open, int(high)))
        return {"building_id": building_id, "timestamp": f"{ts:%Y-%m-%d %H:%M:%S}", "actual_kwh": kwh,
                "predicted_kwh": predicted, "is_high": bool(high), "alert_event": event,
                "alert_id": alert_id if event in ("new", "growing") else None}

    def set_time(self, ts, mode):
        database.set_status(self.conn, "current_time", f"{pd.Timestamp(ts):%Y-%m-%d %H:%M:%S}")
        database.set_status(self.conn, "mode", mode)
        self.conn.commit()
