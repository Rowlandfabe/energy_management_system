"""
app.py - The web dashboard and data API (Flask).

Flask is a small Python web server. This file:
  1. Sends the dashboard page (templates/index.html) and the alert history page (alerts.html).
  2. Answers the pages' requests for data (the "API" addresses below) from the SQLite database.
  3. In live mode, receives readings from real meters at /api/ingest and passes each one to
     the engine (engine.py), exactly like the replay does.

Normally started by run.py (python run.py), which also starts the data feed.
Open http://127.0.0.1:5000 in a web browser.

Data addresses
    GET  /api/overview                  current time, totals and one row per building
    GET  /api/readings/<building_id>    the last 48 hours of actual vs predicted use
    GET  /api/alerts                    recent alerts with recommendations (?building=, ?limit=)
    GET  /api/alerts.csv                every alert as a CSV file (?building=)
    GET  /api/model                     prediction accuracy per building (2017 test)
    GET  /api/insights                  this week compared with last week, per building
    POST /api/ingest                    live meter readings (live mode only, see run.py --live)
"""
import csv
import io
import json
import os
import sqlite3
import threading
from datetime import datetime, timedelta

from flask import Flask, Response, jsonify, render_template, request

import config
import database
from features import FEATURE_LABELS

app = Flask(__name__)
app.config["ENGINE"] = None                  # set by run.py --live: then /api/ingest accepts readings
INGEST_LOCK = threading.Lock()               # one reading at a time through the engine


def query(sql, params=()):
    """Run a SELECT on the database and return a list of dictionaries.
    Returns an empty list if the stream has not created the tables yet."""
    try:
        conn = database.connect()
        rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
        conn.close()
        return rows
    except sqlite3.OperationalError:
        return []


def current_time():
    """The simulated 'now': the latest hour the stream has replayed."""
    rows = query("SELECT value FROM stream_status WHERE key = 'current_time'")
    if rows:
        return rows[0]["value"]
    rows = query("SELECT MAX(timestamp) AS t FROM readings")
    return rows[0]["t"] if rows and rows[0]["t"] else None


@app.route("/")
def index():
    return render_template("index.html",
                           price_pence=round(config.PRICE_GBP_PER_KWH * 100, 2),
                           co2_factor=config.CO2_KG_PER_KWH)


@app.route("/api/overview")
def overview():
    now = current_time()
    if now is None:
        return jsonify({"current_time": None, "buildings": [], "totals": {}})
    day_start = now[:10] + " 00:00:00"

    buildings = query("""
        SELECT b.building_id, b.short_name, b.floor_area_m2,
               r.actual_kwh AS now_kwh, r.predicted_kwh AS now_predicted_kwh, r.is_high,
               (SELECT ROUND(SUM(actual_kwh), 1) FROM readings
                 WHERE building_id = b.building_id AND timestamp BETWEEN ? AND ?) AS today_kwh,
               (SELECT ROUND(SUM(cost_gbp), 2) FROM readings
                 WHERE building_id = b.building_id AND timestamp BETWEEN ? AND ?) AS today_cost_gbp,
               (SELECT ROUND(SUM(co2_kg), 1) FROM readings
                 WHERE building_id = b.building_id AND timestamp BETWEEN ? AND ?) AS today_co2_kg,
               (SELECT COUNT(*) FROM alerts
                 WHERE building_id = b.building_id AND status = 'ongoing') AS ongoing_alerts
        FROM buildings b
        LEFT JOIN readings r ON r.building_id = b.building_id AND r.timestamp = ?
        ORDER BY b.short_name""",
        (day_start, now, day_start, now, day_start, now, now))

    for b in buildings:
        # Energy use intensity: kWh per square metre today, so big and small buildings compare fairly
        b["today_kwh_per_m2"] = (round(b["today_kwh"] / b["floor_area_m2"], 3)
                                 if b["today_kwh"] and b["floor_area_m2"] else None)

    alert_totals = query("""SELECT COUNT(*) AS alerts, ROUND(SUM(excess_kwh), 0) AS excess_kwh,
                                   ROUND(SUM(excess_cost_gbp), 0) AS excess_cost_gbp,
                                   ROUND(SUM(excess_co2_kg), 0) AS excess_co2_kg
                            FROM alerts""")[0]
    totals = {
        "now_kwh": round(sum(b["now_kwh"] or 0 for b in buildings), 1),
        "now_predicted_kwh": round(sum(b["now_predicted_kwh"] or 0 for b in buildings), 1),
        "today_kwh": round(sum(b["today_kwh"] or 0 for b in buildings), 1),
        "today_cost_gbp": round(sum(b["today_cost_gbp"] or 0 for b in buildings), 2),
        "today_co2_kg": round(sum(b["today_co2_kg"] or 0 for b in buildings), 1),
        "ongoing_alerts": sum(b["ongoing_alerts"] for b in buildings),
        **alert_totals,
    }
    mode = query("SELECT value FROM stream_status WHERE key = 'mode'")
    return jsonify({"current_time": now, "mode": mode[0]["value"] if mode else None,
                    "buildings": buildings, "totals": totals})


@app.route("/alerts")
def alert_history():
    return render_template("alerts.html")


@app.route("/api/model")
def model_accuracy():
    info = json.loads((config.PROJECT_DIR / "models" / "model_info.json").read_text())
    rows = sorted(({"building": b["short_name"], "cvrmse_pct": b["test_CVRMSE_pct"], "nmbe_pct": b["test_NMBE_pct"]}
                   for b in info["buildings"].values()), key=lambda r: r["cvrmse_pct"])
    return jsonify({"features": [FEATURE_LABELS[f] for f in info["features"]], "trained_on": info["trained_on"],
                    "buildings": rows,
                    "average_cvrmse_pct": round(sum(r["cvrmse_pct"] for r in rows) / len(rows), 1),
                    "ashrae_limit_pct": 30})


@app.route("/api/insights")
def insights():
    """This week (the 7 days up to now) against the week before, per building."""
    now = current_time()
    if now is None:
        return jsonify({"buildings": [], "messages": []})
    t = datetime.strptime(now, "%Y-%m-%d %H:%M:%S")
    week = (t - timedelta(days=7)).strftime("%Y-%m-%d %H:%M:%S")
    fortnight = (t - timedelta(days=14)).strftime("%Y-%m-%d %H:%M:%S")
    rows = query("""
        SELECT b.short_name AS building,
               SUM(CASE WHEN r.timestamp > ? THEN r.actual_kwh END) AS this_week_kwh,
               SUM(CASE WHEN r.timestamp <= ? THEN r.actual_kwh END) AS last_week_kwh,
               SUM(CASE WHEN r.timestamp > ? AND r.is_building_open = 0 THEN r.actual_kwh END) AS closed_kwh,
               SUM(CASE WHEN r.timestamp > ? THEN 1 ELSE 0 END) AS this_week_hours,
               SUM(CASE WHEN r.timestamp > ? AND r.is_building_open = 1 THEN 1 ELSE 0 END) AS open_hours,
               SUM(CASE WHEN r.timestamp <= ? THEN 1 ELSE 0 END) AS last_week_hours,
               (SELECT COUNT(*) FROM alerts a WHERE a.building_id = b.building_id AND a.start_time > ?) AS alerts
        FROM buildings b JOIN readings r ON r.building_id = b.building_id
        WHERE r.timestamp > ? AND r.timestamp <= ?
        GROUP BY b.building_id ORDER BY b.short_name""", (week, week, week, week, week, week, week, fortnight, now))
    messages = []
    for r in rows:
        # Compare only two complete weeks (at least 160 of 168 hours each), otherwise a part-week
        # (for example at the start of a replay) would look like a big change
        complete = (r["this_week_hours"] or 0) >= 160 and (r["last_week_hours"] or 0) >= 160
        r["change_pct"] = (round(100 * (r["this_week_kwh"] / r["last_week_kwh"] - 1), 1)
                           if complete and r["this_week_kwh"] and r["last_week_kwh"] else None)
        r["out_of_hours_pct"] = round(100 * (r["closed_kwh"] or 0) / r["this_week_kwh"], 1) if r["this_week_kwh"] else None
    full = [r for r in rows if r["change_pct"] is not None]
    if full:
        up = max(full, key=lambda r: r["change_pct"])
        if up["change_pct"] > 5:
            messages.append(f"{up['building']} used {up['change_pct']:.0f}% more electricity this week than last week.")
    open_weeks = [r for r in rows if (r["open_hours"] or 0) >= 20 and r["out_of_hours_pct"] is not None]
    if open_weeks:            # skip weeks when the university was closed (e.g. Christmas): everything is "closed" then
        night = max(open_weeks, key=lambda r: r["out_of_hours_pct"])
        messages.append(f"{night['building']} used {night['out_of_hours_pct']:.0f}% of its electricity this week "
                        f"while closed (nights, weekends, holidays): check its switch-off schedule.")
    if rows:
        busy = max(rows, key=lambda r: r["alerts"])
        if busy["alerts"]:
            messages.append(f"{busy['building']} had the most alerts this week ({busy['alerts']}).")
    return jsonify({"week_ending": now, "buildings": rows, "messages": messages})


@app.route("/api/alerts.csv")
def alerts_csv():
    building_id = request.args.get("building")
    sql = """SELECT b.short_name AS building, a.start_time, a.end_time, a.hours, a.period, a.actual_kwh,
                    a.predicted_kwh, a.excess_kwh, a.excess_cost_gbp, a.excess_co2_kg, a.status,
                    a.reason, a.recommendation
             FROM alerts a JOIN buildings b ON b.building_id = a.building_id"""
    params = []
    if building_id:
        sql += " WHERE a.building_id = ?"
        params.append(building_id)
    rows = query(sql + " ORDER BY a.start_time", params)
    out = io.StringIO()
    if rows:
        w = csv.DictWriter(out, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    return Response(out.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=alerts.csv"})


@app.route("/api/ingest", methods=["POST"])
def ingest():
    """Receive one reading or a list of readings from meters:
       {"building_id": "...", "timestamp": "2017-03-06 14:00", "electricity_kwh": 123.4, "air_temperature_c": 8.1}
    Each is checked, predicted, stored and checked for alerts by the engine."""
    engine = app.config["ENGINE"]
    if engine is None:
        return jsonify({"error": "Live input is not switched on. Start the system with: python run.py --live"}), 409
    key = os.environ.get("INGEST_API_KEY")
    if key and request.headers.get("X-API-Key") != key:
        return jsonify({"error": "Missing or wrong API key."}), 401
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "Send the reading(s) as JSON."}), 400
    items = payload if isinstance(payload, list) else [payload]
    from engine import ReadingError
    results, errors = [], []
    with INGEST_LOCK:
        for i, item in enumerate(items):
            try:
                results.append(engine.process(item.get("building_id"), item.get("timestamp"),
                                              item.get("electricity_kwh"), item.get("air_temperature_c")))
            except ReadingError as e:
                errors.append({"index": i, "error": str(e)})
            except (AttributeError, TypeError):
                errors.append({"index": i, "error": "Each reading must be a JSON object."})
        latest = max((r["timestamp"] for r in results), default=None)
        if latest and latest > (current_time() or ""):
            engine.set_time(latest, "live input")
        engine.conn.commit()
    status = 200 if results and not errors else (207 if results else 400)
    return jsonify({"accepted": len(results), "rejected": len(errors), "results": results, "errors": errors}), status


@app.route("/api/readings/<building_id>")
def readings(building_id):
    now = current_time()
    if now is None:
        return jsonify([])
    hours = int(request.args.get("hours", 48))
    since = (datetime.strptime(now, "%Y-%m-%d %H:%M:%S") - timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")
    rows = query("""SELECT timestamp, actual_kwh, predicted_kwh, is_high FROM readings
                    WHERE building_id = ? AND timestamp > ? AND timestamp <= ?
                    ORDER BY timestamp""", (building_id, since, now))
    return jsonify(rows)


@app.route("/api/alerts")
def alerts():
    limit = int(request.args.get("limit", 15))
    building_id = request.args.get("building")
    sql = """SELECT a.*, b.short_name FROM alerts a JOIN buildings b ON b.building_id = a.building_id"""
    params = []
    if building_id:
        sql += " WHERE a.building_id = ?"
        params.append(building_id)
    sql += " ORDER BY a.start_time DESC, a.excess_kwh DESC LIMIT ?"
    params.append(limit)
    return jsonify(query(sql, params))


if __name__ == "__main__":
    print("Dashboard only (no data feed). Normally start everything with: python run.py")
    print("Open http://127.0.0.1:5000 in your web browser (Ctrl + C to stop)")
    app.run(debug=False, port=5000)
