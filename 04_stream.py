"""
04_stream.py - the simulated real-time feed on its own (without starting the dashboard).

Most of the time, use run.py instead: it starts the feed and the dashboard together.

  python 04_stream.py                          replay 2017 from 1 January, one hour every 2 seconds
  python 04_stream.py --start 2017-03-06       replay from a chosen date
  python 04_stream.py --fast                   whole of 2017 at full speed (about 2 minutes)
  python 04_stream.py --start 2017-03-06 --days 3 --fast
Stop a live replay at any time with Ctrl + C.
"""
import argparse

import config
import replay


def main():
    parser = argparse.ArgumentParser(description="Replay 2017 hour by hour as simulated real-time data.")
    parser.add_argument("--start", default=config.TEST_START[:10], help="first day to replay, YYYY-MM-DD")
    parser.add_argument("--days", type=int, default=None, help="number of days (default: to the end of 2017)")
    parser.add_argument("--fast", action="store_true", help="no waiting between hours")
    args = parser.parse_args()
    replay.run(args.start, days=args.days, fast=args.fast)


if __name__ == "__main__":
    main()
