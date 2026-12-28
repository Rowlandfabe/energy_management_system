"""
replay.py - the simulated real-time feed: replays 2017 hour by hour through the engine.

Every few seconds (config.SECONDS_PER_HOUR) the next hour of readings "arrives" for all 10
buildings and goes through exactly the same engine (engine.py) that real meters use, so it is
checked, predicted, stored and checked for alerts. The dashboard reads the same database.

Predictions use only readings at least 24 hours old, so they are worked out at the start for
speed; tests/test_system.py confirms they are identical to predicting each reading on arrival.
Used by run.py (one command for everything) and 04_stream.py (replay on its own).
"""
import time
from datetime import datetime

import joblib
import pandas as pd

import config
import database
from engine import MODELS_DIR, EnergyEngine
from features import MODEL_FEATURES as FEATURES, add_all_features

SUMMARY_FILE = config.DOCS_DIR / "stream_summary.md"


def prepare_stream(data, engine, start, end):
    """One table of every reading to replay, in time order, with its prediction."""
    parts = []
    for building_id, building_data in data.groupby("building_id"):
        d = add_all_features(building_data)
        d = d[(d["timestamp"] >= start) & (d["timestamp"] < end)].dropna(subset=FEATURES + ["electricity_kwh"])
        d["predicted_kwh"] = engine.models[building_id].predict(d[FEATURES]).round(2)
        parts.append(d)
    return pd.concat(parts).sort_values(["timestamp", "building_id"])


def run(start, days=None, fast=False, seconds_per_hour=None, verbose=True, stop_event=None, save_report=None):
    """Replay from start (YYYY-MM-DD) for days (default: to the end of 2017)."""
    start = pd.Timestamp(start)
    end = start + pd.Timedelta(days=days) if days else pd.Timestamp(config.TEST_END) + pd.Timedelta(hours=1)
    wait = 0 if fast else (config.SECONDS_PER_HOUR if seconds_per_hour is None else seconds_per_hour)
    data = pd.read_csv(config.CLEAN_DATA_FILE, parse_dates=["timestamp"])

    conn = database.connect()
    database.reset(conn)
    engine = EnergyEngine(conn, history=data, history_until=start)
    engine.register_buildings()
    database.set_status(conn, "mode", "fast" if fast else "live")
    database.set_status(conn, "replay_start", f"{start:%Y-%m-%d %H:%M:%S}")
    conn.commit()

    if verbose:
        print("Preparing predictions...")
    stream = prepare_stream(data, engine, start, end)
    hours = stream.groupby("timestamp")
    if verbose:
        print(f"Replaying {hours.ngroups:,} hours from {start:%d %b %Y} "
              f"({'fast' if fast else f'one hour every {wait} seconds'}). Press Ctrl + C to stop.\n")
    alert_count = 0
    try:
        for timestamp, readings in hours:
            if stop_event is not None and stop_event.is_set():
                break
            new_alerts = []
            for r in readings.itertuples(index=False):
                result = engine.process(r.building_id, timestamp, r.electricity_kwh, r.air_temperature_c,
                                        predicted=float(r.predicted_kwh), features=r._asdict())
                if result["alert_event"] == "new":
                    alert_count += 1
                    new_alerts.append(result["alert_id"])
            engine.set_time(timestamp, "fast" if fast else "live")
            if not fast:
                if verbose:
                    print(f"{timestamp:%a %d %b %Y %H:00}  {len(readings)} readings received")
                    for alert_id in new_alerts:
                        a = conn.execute("""SELECT b.short_name, a.reason, a.recommendation FROM alerts a
                                            JOIN buildings b ON b.building_id = a.building_id
                                            WHERE a.alert_id = ?""", (alert_id,)).fetchone()
                        print(f"    NEW ALERT  {a['short_name']}: {a['reason']}")
                        print(f"    ACTION     {a['recommendation']}")
                time.sleep(wait)
            elif verbose and timestamp.hour == 23 and (timestamp + pd.Timedelta(hours=1)).day == 1:
                print(f"{timestamp:%B %Y} done, {alert_count} alerts so far")
    except KeyboardInterrupt:
        print("\nStopped by user.")

    database.set_status(conn, "finished", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    conn.commit()
    write_summary(conn, save_report=fast if save_report is None else save_report, verbose=verbose)
    conn.close()


def write_summary(conn, save_report, verbose=True):
    """Print a short summary of the alerts raised. In --fast mode also save it to
    docs/stream_summary.md (evidence for Objective O5)."""
    period = conn.execute("SELECT MIN(timestamp), MAX(timestamp), COUNT(*) FROM readings").fetchone()
    by_building = pd.read_sql_query(
        """SELECT b.short_name AS building, COUNT(a.alert_id) AS alerts,
                  COALESCE(SUM(a.hours), 0) AS alert_hours,
                  ROUND(COALESCE(SUM(a.excess_kwh), 0), 0) AS excess_kwh,
                  ROUND(COALESCE(SUM(a.excess_cost_gbp), 0), 0) AS excess_cost_gbp,
                  ROUND(COALESCE(SUM(a.excess_co2_kg), 0), 0) AS excess_co2_kg
           FROM buildings b LEFT JOIN alerts a ON a.building_id = b.building_id
           GROUP BY b.short_name ORDER BY excess_kwh DESC""", conn)
    by_period = pd.read_sql_query(
        "SELECT period, COUNT(*) AS alerts, ROUND(SUM(excess_kwh), 0) AS excess_kwh FROM alerts GROUP BY period", conn)
    examples = pd.read_sql_query(
        """SELECT b.short_name AS building, a.hours, a.reason, a.recommendation
           FROM alerts a JOIN buildings b ON b.building_id = a.building_id
           ORDER BY a.excess_kwh DESC LIMIT 3""", conn)

    def table(df):
        header = "| " + " | ".join(df.columns) + " |"
        body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
        return "\n".join([header, "|" + "---|" * len(df.columns)] + body)

    total = by_building[["alerts", "excess_kwh", "excess_cost_gbp", "excess_co2_kg"]].sum()
    text = f"""# Simulated real-time stream summary (Objective O5)

Generated by `04_stream.py` on {datetime.now():%d/%m/%Y %H:%M}.

Replayed **{period[2]:,} readings** from {period[0]} to {period[1]}.

## Alert rule
A reading is high when actual use is more than **{config.ALERT_STD_MULTIPLIER} x the model's normal error**
and at least **{config.ALERT_MIN_PERCENT}% above** the prediction. An alert is raised after
**{config.ALERT_MIN_HOURS} high hours in a row**. Cost uses {config.PRICE_GBP_PER_KWH * 100:.2f}p per kWh and
carbon uses {config.CO2_KG_PER_KWH} kg CO2e per kWh (see config.py for sources).

## Totals
- Alerts: **{int(total['alerts'])}**
- Extra electricity during alerts: **{total['excess_kwh']:,.0f} kWh**
  (about **GBP {total['excess_cost_gbp']:,.0f}** and **{total['excess_co2_kg']:,.0f} kg CO2e**)

## By building
{table(by_building)}

## By time of day
{table(by_period)}

## The three largest alerts
{table(examples)}

Note: these alerts come from real 2017 readings, which have no confirmed faults, so they show
where use was unusually high, not proven waste. Detection accuracy is measured separately with
injected anomalies (06_test_alerts.py).
"""
    if save_report:
        SUMMARY_FILE.write_text(text, encoding="utf-8")
    if not verbose:
        return
    print(f"\nReplayed {period[2]:,} readings. Alerts raised: {int(total['alerts'])}.")
    print(by_building.to_string(index=False))
    if save_report:
        print(f"\nSaved: {SUMMARY_FILE}")
    print(f"Database: {config.DATABASE_FILE}")

