"""
database.py - the SQLite database that connects the data feed (replay or live meters) to the dashboard.

SQLite stores the whole database in one file (data/energy.db), needs no server,
and comes built into Python. Three tables:

  buildings  the 10 buildings and their details
  readings   one row per building per hour: actual use, predicted use, cost and CO2
  stream_status  the current (simulated or live) time and the feed mode
  alerts     one row per alert, with the reason and the recommended action
"""
import sqlite3

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS buildings (
    building_id      TEXT PRIMARY KEY,
    short_name       TEXT NOT NULL,
    building_use     TEXT,
    floor_area_m2    REAL,
    normal_error_open_kwh   REAL,   -- the model's usual size of error when the building is open
    normal_error_closed_kwh REAL    -- ... and when it is closed (both used by the alert rule)
);

CREATE TABLE IF NOT EXISTS readings (
    timestamp         TEXT NOT NULL, -- 'YYYY-MM-DD HH:MM:SS'
    building_id       TEXT NOT NULL REFERENCES buildings(building_id),
    actual_kwh        REAL,
    predicted_kwh     REAL,
    air_temperature_c REAL,
    cost_gbp          REAL,
    co2_kg            REAL,
    is_building_open  INTEGER,                     -- 1 = weekday, not a holiday, 07:00-19:00
    is_high           INTEGER NOT NULL DEFAULT 0,  -- 1 = much higher than predicted
    PRIMARY KEY (timestamp, building_id)
);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    building_id       TEXT NOT NULL REFERENCES buildings(building_id),
    start_time        TEXT NOT NULL,
    end_time          TEXT NOT NULL,
    hours             INTEGER NOT NULL,
    actual_kwh        REAL NOT NULL,  -- total over the alert
    predicted_kwh     REAL NOT NULL,
    excess_kwh        REAL NOT NULL,  -- actual minus predicted
    excess_cost_gbp   REAL NOT NULL,
    excess_co2_kg     REAL NOT NULL,
    period            TEXT NOT NULL,  -- 'out of hours' or 'working hours'
    reason            TEXT NOT NULL,  -- why the alert was raised, in plain English
    recommendation    TEXT NOT NULL,  -- the suggested action (prescriptive analytics)
    status            TEXT NOT NULL   -- 'ongoing' while it lasts, then 'ended'
);

CREATE TABLE IF NOT EXISTS stream_status (
    key   TEXT PRIMARY KEY,
    value TEXT
);

CREATE INDEX IF NOT EXISTS idx_readings_time ON readings(timestamp);
CREATE INDEX IF NOT EXISTS idx_alerts_building ON alerts(building_id);
"""


def connect(path=None):
    """Open the database. Rows come back like dictionaries (row['actual_kwh'])."""
    conn = sqlite3.connect(path or config.DATABASE_FILE, check_same_thread=False, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")   # lets the dashboard read while the stream writes
    return conn


def reset(conn):
    """Start a fresh replay: remove old readings and alerts, then create the tables."""
    conn.executescript("""
        DROP TABLE IF EXISTS readings;
        DROP TABLE IF EXISTS alerts;
        DROP TABLE IF EXISTS buildings;
        DROP TABLE IF EXISTS stream_status;
    """)
    conn.executescript(SCHEMA)
    conn.commit()


def set_status(conn, key, value):
    conn.execute("INSERT OR REPLACE INTO stream_status (key, value) VALUES (?, ?)", (key, str(value)))
