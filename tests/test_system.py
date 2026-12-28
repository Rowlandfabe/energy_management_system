"""
tests/test_system.py - automated functional tests (Objective O6 test plan).

Each test checks one requirement from the requirements specification (FR = functional
requirement, see the dissertation, Chapter 3). Run from the energy_management_system folder:

    python -m pytest -v tests/

The tests use the cleaned dataset, the trained models and the database created by
02_prepare_data.py, 03_train_models.py and 04_stream.py --fast, so run those first.
"""
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config                                    # noqa: E402
import database                                  # noqa: E402
from alerts import AlertTracker, cost_and_co2, is_high, is_out_of_hours, recommend  # noqa: E402
from features import MODEL_FEATURES, add_all_features  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(config.CLEAN_DATA_FILE, parse_dates=["timestamp"])


@pytest.fixture(scope="module")
def model_info():
    return json.loads((config.PROJECT_DIR / "models" / "model_info.json").read_text())


# ---------------- FR1: data preparation ----------------
def test_fr1_ten_buildings_full_two_years(data):
    """FR1: 10 education buildings, one row per hour for 2016-2017."""
    assert data["building_id"].nunique() == 10
    assert (data.groupby("building_id").size() == 17544).all()


def test_fr1_no_negative_readings(data):
    assert (data["electricity_kwh"].dropna() >= 0).all()


def test_fr1_date_correction_weekends_quiet(data):
    """After the day/month correction, weekends must be quieter than weekdays on days 1-12 too."""
    early = data[data["timestamp"].dt.day <= 12].copy()
    early["weekend"] = early["timestamp"].dt.day_of_week >= 5
    means = early.groupby("weekend")["electricity_kwh"].mean()
    assert means[True] < 0.8 * means[False]


# ---------------- FR2: prediction ----------------
def test_fr2_features_use_only_past_readings(data):
    """No feature may change when a FUTURE reading changes (no look-ahead)."""
    b = data[data["building_id"] == data["building_id"].iloc[0]].sort_values("timestamp").reset_index(drop=True)
    base = add_all_features(b)
    changed = b.copy()
    changed.loc[changed.index[-100:], "electricity_kwh"] *= 10        # change the last 100 hours
    after = add_all_features(changed)
    rows = slice(0, len(b) - 100)                                     # every hour before the change
    pd.testing.assert_frame_equal(base.loc[rows, MODEL_FEATURES], after.loc[rows, MODEL_FEATURES])


def test_fr2_features_ignore_last_23_hours(data):
    """Features must not use readings from the last 23 hours, or an ongoing fault would be learned."""
    b = data[data["building_id"] == data["building_id"].iloc[0]].sort_values("timestamp").reset_index(drop=True)
    i = 10000
    changed = b.copy()
    changed.loc[i - 23:i, "electricity_kwh"] *= 10                    # the current hour and the 23 before it
    pd.testing.assert_series_equal(add_all_features(b).loc[i, MODEL_FEATURES],
                                   add_all_features(changed).loc[i, MODEL_FEATURES])


def test_fr2_models_meet_ashrae(model_info):
    """FR2 / O4: every building's model meets ASHRAE Guideline 14 hourly limits on 2017."""
    for b in model_info["buildings"].values():
        assert b["test_CVRMSE_pct"] <= 30 and abs(b["test_NMBE_pct"]) <= 10


# ---------------- FR3-FR4: alerts and recommendations ----------------
def test_fr3_is_high_needs_both_conditions():
    assert is_high(150, 100, normal_error_kwh=10)          # +50 kWh > 30 and > 15%
    assert not is_high(112, 100, normal_error_kwh=1)       # 12% above: under the 15% minimum
    assert not is_high(150, 100, normal_error_kwh=20)      # +50 kWh < 3 x 20
    assert not is_high(80, 100, normal_error_kwh=1)        # lower than predicted never alerts


def _reading(ts, actual, predicted, is_open=0):
    return {"timestamp": pd.Timestamp(ts), "actual_kwh": actual, "predicted_kwh": predicted,
            "air_temperature_c": 10.0, "is_weekend": 0, "is_holiday": 0, "is_christmas_break": 0,
            "is_building_open": is_open}


def test_fr3_alert_needs_two_high_hours_in_a_row():
    conn = database.connect(":memory:")
    database.reset(conn)
    conn.execute("INSERT INTO buildings VALUES ('B', 'B', 'x', 1000, 10, 5)")
    t = AlertTracker("B", "B", normal_error_open_kwh=10, normal_error_closed_kwh=5)
    assert t.update(conn, _reading("2017-03-06 22:00", 200, 100)) == (True, None)        # one blip: no alert
    assert t.update(conn, _reading("2017-03-06 23:00", 100, 100)) == (False, None)
    assert t.update(conn, _reading("2017-03-07 00:00", 200, 100)) == (True, None)
    assert t.update(conn, _reading("2017-03-07 01:00", 200, 100)) == (True, "new")        # second high hour
    assert t.update(conn, _reading("2017-03-07 02:00", 200, 100)) == (True, "growing")
    assert t.update(conn, _reading("2017-03-07 03:00", 100, 100)) == (False, "ended")
    row = conn.execute("SELECT hours, excess_kwh, period, status FROM alerts").fetchone()
    assert tuple(row) == (3, 300.0, "out of hours", "ended")


def test_fr3_open_and_closed_hours_use_their_own_error():
    """+20 kWh is abnormal at night (3 x 5 = 15) but normal in the day (3 x 10 = 30)."""
    conn = database.connect(":memory:")
    database.reset(conn)
    t = AlertTracker("B", "B", normal_error_open_kwh=10, normal_error_closed_kwh=5)
    assert t.update(conn, _reading("2017-03-07 02:00", 120, 100, is_open=0))[0] is True
    assert t.update(conn, _reading("2017-03-07 11:00", 120, 100, is_open=1))[0] is False


def test_fr4_recommendations_follow_rules():
    assert "switch off out of hours" in recommend("X", "out of hours", 10, 2)
    assert recommend("X", "working hours", 2, 2).startswith("Cold weather")
    assert recommend("X", "working hours", 22, 2).startswith("Warm weather")
    assert recommend("X", "working hours", 12, config.PERSISTENT_HOURS).startswith("Persistent high use")


def test_fr4_out_of_hours_rule():
    assert is_out_of_hours(pd.Timestamp("2017-03-06 06:00"), 0, 0, 0)
    assert not is_out_of_hours(pd.Timestamp("2017-03-06 07:00"), 0, 0, 0)
    assert is_out_of_hours(pd.Timestamp("2017-03-06 12:00"), 1, 0, 0)        # weekend


def test_fr5_cost_and_carbon():
    cost, co2 = cost_and_co2(1000)
    assert cost == round(1000 * config.PRICE_GBP_PER_KWH, 2) and co2 == round(1000 * config.CO2_KG_PER_KWH, 1)


# ---------------- FR6-FR7: stream and database ----------------
def test_fr6_stream_filled_database():
    conn = sqlite3.connect(config.DATABASE_FILE)
    n = conn.execute("SELECT COUNT(*) FROM readings").fetchone()[0]
    times = conn.execute("SELECT COUNT(DISTINCT timestamp) FROM readings").fetchone()[0]
    assert n > 80000 and times == 8760


def test_fr7_alerts_stored_with_reason_and_action():
    conn = sqlite3.connect(config.DATABASE_FILE)
    rows = conn.execute("SELECT reason, recommendation, excess_kwh FROM alerts").fetchall()
    assert rows and all(r[0] and r[1] and r[2] > 0 for r in rows)


# ---------------- FR8-FR10: dashboard API ----------------
@pytest.fixture(scope="module")
def client():
    from app import app
    return app.test_client()


def test_fr8_overview_has_all_buildings_and_totals(client):
    o = client.get("/api/overview").get_json()
    assert len(o["buildings"]) == 10
    for key in ("now_kwh", "today_kwh", "today_cost_gbp", "today_co2_kg", "ongoing_alerts"):
        assert key in o["totals"]


def test_fr9_readings_last_48_hours(client):
    rows = client.get("/api/readings/Wolf_education_Laurinda?hours=48").get_json()
    assert len(rows) == 48 and {"actual_kwh", "predicted_kwh", "is_high"} <= set(rows[0])


def test_fr10_alerts_list_and_building_filter(client):
    all_alerts = client.get("/api/alerts?limit=15").get_json()
    one = client.get("/api/alerts?limit=15&building=Wolf_education_Laurinda").get_json()
    assert 0 < len(all_alerts) <= 15
    assert one and all(a["building_id"] == "Wolf_education_Laurinda" for a in one)


def test_fr8_page_loads(client):
    page = client.get("/")
    assert page.status_code == 200 and b"University Building Energy Dashboard" in page.data


# ---------------- Final system: live input, insights, accuracy, history ----------------
@pytest.fixture(scope="module")
def live_client(data):
    """A system in live-input mode, on its own in-memory database."""
    from app import app
    from engine import EnergyEngine
    conn = database.connect(":memory:")
    database.reset(conn)
    engine = EnergyEngine(conn, history=data, history_until="2017-03-06")
    engine.register_buildings()
    app.config["ENGINE"] = engine
    yield app.test_client(), engine
    app.config["ENGINE"] = None


def test_fr6_live_input_gives_same_predictions_as_replay(live_client, data):
    """NFR7: readings sent live are predicted exactly as in the replay (one day, 10 buildings)."""
    import replay
    client, engine = live_client
    start = pd.Timestamp("2017-03-06")
    day = data[(data["timestamp"] >= start) & (data["timestamp"] < start + pd.Timedelta(days=1))]
    results = []
    for ts, hour in day.groupby("timestamp"):
        r = client.post("/api/ingest", json=[{"building_id": x.building_id, "timestamp": str(ts),
                                              "electricity_kwh": x.electricity_kwh,
                                              "air_temperature_c": None if pd.isna(x.air_temperature_c) else x.air_temperature_c}
                                             for x in hour.itertuples()])
        assert r.status_code == 200
        results += r.get_json()["results"]
    live = pd.DataFrame(results)
    ref = replay.prepare_stream(data, engine, start, start + pd.Timedelta(days=1))
    ref["timestamp"] = ref["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    both = live.merge(ref[["timestamp", "building_id", "predicted_kwh"]], on=["timestamp", "building_id"])
    assert len(both) == 240
    assert (both["predicted_kwh_x"] - both["predicted_kwh_y"]).abs().max() < 0.01


def test_fr6_live_input_rejects_bad_readings(live_client):
    client, _ = live_client
    bad = [{"building_id": "Nowhere", "timestamp": "2017-03-07 00:00", "electricity_kwh": 1},
           {"building_id": "Wolf_education_Tori", "timestamp": "2017-03-06 10:00", "electricity_kwh": 1},   # old/duplicate
           {"building_id": "Wolf_education_Tori", "timestamp": "2017-03-07 00:30", "electricity_kwh": 1},   # not on the hour
           {"building_id": "Wolf_education_Tori", "timestamp": "2017-03-07 00:00", "electricity_kwh": -3}]  # negative
    r = client.post("/api/ingest", json=bad)
    assert r.status_code == 400 and r.get_json()["rejected"] == 4


def test_fr6_live_input_survives_a_meter_dropout(live_client):
    """A missing hour must not break later predictions."""
    client, _ = live_client
    r = client.post("/api/ingest", json={"building_id": "Wolf_education_Tori", "timestamp": "2017-03-07 03:00",
                                         "electricity_kwh": 300})                                           # 00:00-02:00 missing
    assert r.status_code == 200 and r.get_json()["results"][0]["predicted_kwh"] is not None


def test_fr8_model_accuracy_and_insights(client):
    m = client.get("/api/model").get_json()
    assert len(m["buildings"]) == 10 and m["average_cvrmse_pct"] <= 30
    i = client.get("/api/insights").get_json()
    assert len(i["buildings"]) == 10 and i["messages"]


def test_fr10_alert_history_page_and_csv(client):
    assert client.get("/alerts").status_code == 200
    csv_text = client.get("/api/alerts.csv").get_data(as_text=True)
    assert csv_text.startswith("building,start_time") and len(csv_text.splitlines()) > 100
