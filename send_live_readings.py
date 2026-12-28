"""
send_live_readings.py - a meter simulator: sends readings to the system over the network,
exactly as real smart meters or a building management system would.

It takes the 2017 readings from the dataset and POSTs them to /api/ingest one hour at a time.
Unlike the replay, the system does not see these readings in advance: each one is predicted and
checked when it arrives, which shows that live meters can replace the replay.

  python run.py --live --history-until 2017-03-06       (terminal 1: the system)
  python send_live_readings.py --start 2017-03-06       (terminal 2: the meters)

Options: --days 3 (how long), --speed 2 (seconds between hours), --url, --drop 0.02 (randomly
skip 2% of readings to imitate meter dropouts), --api-key (if INGEST_API_KEY is set on the server).
"""
import argparse
import json
import random
import time
import urllib.error
import urllib.request

import pandas as pd

import config


def post(url, readings, api_key=None):
    req = urllib.request.Request(url, data=json.dumps(readings).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **({"X-API-Key": api_key} if api_key else {})})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def main():
    p = argparse.ArgumentParser(description="Send meter readings to the system's live input.")
    p.add_argument("--start", default="2017-03-06")
    p.add_argument("--days", type=int, default=7)
    p.add_argument("--speed", type=float, default=2.0, help="seconds between hours")
    p.add_argument("--url", default="http://127.0.0.1:5000/api/ingest")
    p.add_argument("--drop", type=float, default=0.0, help="share of readings to skip, e.g. 0.02")
    p.add_argument("--api-key", default=None)
    args = p.parse_args()

    data = pd.read_csv(config.CLEAN_DATA_FILE, parse_dates=["timestamp"]).dropna(subset=["electricity_kwh"])
    start = pd.Timestamp(args.start)
    data = data[(data["timestamp"] >= start) & (data["timestamp"] < start + pd.Timedelta(days=args.days))]
    rng = random.Random(1)
    for ts, hour in data.groupby("timestamp"):
        readings = [{"building_id": r.building_id, "timestamp": f"{ts:%Y-%m-%d %H:%M}",
                     "electricity_kwh": round(float(r.electricity_kwh), 3),
                     "air_temperature_c": None if pd.isna(r.air_temperature_c) else float(r.air_temperature_c)}
                    for r in hour.itertuples() if rng.random() >= args.drop]
        status, reply = post(args.url, readings, args.api_key)
        if status >= 400 and not reply.get("accepted"):
            print(f"{ts:%a %d %b %H:00}  rejected: {reply.get('error') or reply.get('errors')}")
            if status in (401, 409):
                break
        else:
            new = [r for r in reply["results"] if r["alert_event"] == "new"]
            print(f"{ts:%a %d %b %H:00}  sent {len(readings)}, accepted {reply['accepted']}"
                  + (f"  NEW ALERT: {', '.join(r['building_id'].split('_')[-1] for r in new)}" if new else ""))
        time.sleep(args.speed)


if __name__ == "__main__":
    main()
