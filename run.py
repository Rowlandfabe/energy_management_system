"""
run.py - start the whole Energy Management System with one command.

It starts the data feed and the web dashboard together, then opens the dashboard in your
web browser. Stop everything with Ctrl + C.

Two ways to feed it data:

  REPLAY (default): 2017 meter readings are replayed as if they were arriving live.
      python run.py                              from 6 March 2017 (the demonstration week)
      python run.py --start 2017-01-01           from another date
      python run.py --speed 1                    one hour of data every 1 second (default 2)
      python run.py --fast                       the whole year at full speed, then keep the dashboard open

  LIVE INPUT: the system waits for real meters (or any program) to send readings to
      http://127.0.0.1:5000/api/ingest
      python run.py --live --history-until 2017-03-06
  To see live input working, open a second terminal and run the meter simulator:
      python send_live_readings.py --start 2017-03-06
  (--history-until says which past readings to use as history for the first predictions.)
"""
import argparse
import threading
import time
import webbrowser

import pandas as pd

import config
import database
import replay
from app import app
from engine import EnergyEngine


def main():
    p = argparse.ArgumentParser(description="Start the Energy Management System (data feed + dashboard).")
    p.add_argument("--start", default="2017-03-06", help="replay: first day, YYYY-MM-DD (default 2017-03-06)")
    p.add_argument("--days", type=int, default=None, help="replay: number of days (default: to the end of 2017)")
    p.add_argument("--speed", type=float, default=config.SECONDS_PER_HOUR, help="replay: seconds per hour of data")
    p.add_argument("--fast", action="store_true", help="replay at full speed")
    p.add_argument("--live", action="store_true", help="wait for live readings at /api/ingest instead of replaying")
    p.add_argument("--history-until", default="2017-03-06", help="live: use readings before this time as history")
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--no-browser", action="store_true", help="do not open the web browser")
    args = p.parse_args()

    stop = threading.Event()
    if args.live:
        conn = database.connect()
        database.reset(conn)
        engine = EnergyEngine(conn, history_until=args.history_until)
        engine.register_buildings()
        engine.set_time(pd.Timestamp(args.history_until) - pd.Timedelta(hours=1), "live input")
        app.config["ENGINE"] = engine
        print(f"LIVE INPUT: waiting for readings at http://127.0.0.1:{args.port}/api/ingest")
        print(f"In a second terminal run:  python send_live_readings.py --start {args.history_until[:10]}")
    else:
        feed = threading.Thread(target=replay.run, daemon=True,
                                kwargs={"start": args.start, "days": args.days, "fast": args.fast,
                                        "seconds_per_hour": args.speed, "stop_event": stop})
        feed.start()
        print(f"REPLAY from {args.start}: one hour of data every {0 if args.fast else args.speed} seconds.")

    url = f"http://127.0.0.1:{args.port}"
    print(f"Dashboard: {url}   (Ctrl + C to stop)")
    if not args.no_browser:
        threading.Timer(2.0, lambda: webbrowser.open(url)).start()
    try:
        app.run(debug=False, port=args.port, threaded=True)
    finally:
        stop.set()
        time.sleep(0.2)


if __name__ == "__main__":
    main()
