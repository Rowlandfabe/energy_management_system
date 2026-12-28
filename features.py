"""
features.py - turns raw hourly readings into the "clues" a model learns from.

The same function is used when training the models and later when
each new reading arrives (replayed or live), so the model always
sees its clues prepared in exactly the same way.

Clues (features) for each hour:
  Time      hour of day, day of week, weekend (yes/no), month
  Calendar  public holiday (yes/no), Christmas break (yes/no)
  Weather   outdoor air temperature
  Recent    electricity used at the same hour yesterday, and same hour last week
            (two weeks ago if last week was a holiday)
"""
import holidays
import numpy as np
import pandas as pd

from dateutil.easter import easter

import config

# Public holidays for the Wolf site's country (timezone Europe/Dublin = Ireland).
# Good Friday is not a public holiday in Ireland, but universities usually close,
# so it is added as an assumption.
YEARS = list(range(2016, 2031))          # 2016-2017 data, and future years for live use
HOLIDAYS = holidays.Ireland(years=YEARS)
for year in YEARS:
    HOLIDAYS[easter(year) - pd.Timedelta(days=2)] = "Good Friday (university closed, assumed)"

FEATURES = [
    "hour", "day_of_week", "is_weekend", "month",
    "is_holiday", "is_christmas_break",
    "air_temperature_c",
    "kwh_same_hour_yesterday", "kwh_same_hour_last_week",
]

# Plain-English names, used in reports and on the dashboard
FEATURE_LABELS = {
    "hour": "Hour of day",
    "day_of_week": "Day of week",
    "is_weekend": "Weekend",
    "month": "Month",
    "is_holiday": "Public holiday",
    "is_christmas_break": "Christmas break",
    "air_temperature_c": "Outdoor temperature",
    "kwh_same_hour_yesterday": "Same hour yesterday",
    "kwh_same_hour_last_week": "Same hour last week",
}


def add_features(building_data):
    """building_data: one building's rows with columns timestamp,
    electricity_kwh and air_temperature_c, one row per hour in time order.
    Returns a copy with the feature columns added."""
    d = building_data.sort_values("timestamp").copy()
    t = d["timestamp"]

    d["hour"] = t.dt.hour
    d["day_of_week"] = t.dt.day_of_week                 # 0 = Monday ... 6 = Sunday
    d["is_weekend"] = (d["day_of_week"] >= 5).astype(int)
    d["month"] = t.dt.month

    d["is_holiday"] = t.dt.date.map(lambda day: day in HOLIDAYS).astype(int)
    month_day = t.dt.month * 100 + t.dt.day           # e.g. 20 December -> 1220
    d["is_christmas_break"] = ((month_day >= 1220) | (month_day <= 103)).astype(int)

    # Readings are hourly, so 24 rows back = same hour yesterday,
    # 168 rows back = same hour one week ago
    d["kwh_same_hour_yesterday"] = d["electricity_kwh"].shift(24)
    d["kwh_same_hour_last_week"] = d["electricity_kwh"].shift(168)

    # If "last week" was a holiday, it is a poor guide to a normal day, so use
    # the same hour two weeks ago instead (336 rows back). Without this, the Monday
    # after a bank holiday Monday is predicted to be quiet and raises false alerts.
    closed = (d["is_holiday"] == 1) | (d["is_christmas_break"] == 1)
    last_week_closed = closed.shift(168, fill_value=False)
    d.loc[last_week_closed, "kwh_same_hour_last_week"] = d["electricity_kwh"].shift(336)[last_week_closed]
    return d


# ===================================================================
# Iteration 2: FEATURE ENGINEERING
# New features built only from the clues above (no new data sources),
# in the same way that "hourly rate" is built from "money earned" and
# "hours worked". Each one adds knowledge about how buildings behave.
#
# Rule kept from iteration 1: no feature may use the last 23 hours of
# electricity readings. If the model could see the last few hours, it would
# "learn" an ongoing fault and stop flagging it (see the dissertation).
# ===================================================================
HEATING_BASE_C = 15.0   # heating degree hours base (Kajewska-Szkudlarek, 2023)
COOLING_BASE_C = 24.0   # cooling degree hours base (Kajewska-Szkudlarek, 2023)

ENGINEERED_GROUPS = {
    # A. Recent-use summaries: smoother, more reliable versions of the lag clues
    "A. Recent-use summaries": [
        "kwh_same_hour_4wk_avg",        # average of the same hour on the last 4 open weeks
        "kwh_yesterday_daily_avg",      # yesterday's average hourly use
        "busier_than_last_week_ratio",  # yesterday's average / same day last week's average
    ],
    # B. Weather-derived: turn raw temperature into heating/cooling need
    "B. Weather-derived": [
        "heating_degree_hours",         # how far below 15 C it is (0 when warmer)
        "cooling_degree_hours",         # how far above 24 C it is (0 when cooler)
        "temp_avg_last_24h",            # buildings warm up and cool down slowly
    ],
    # C. Time and calendar-derived: combine clues into what they mean for a university
    "C. Time and calendar-derived": [
        "is_building_open",             # weekday, not a holiday, between 07:00 and 19:00
        "hour_sin", "hour_cos",         # hour as a point on a clock face, so 23:00 sits next to 00:00
        "day_sin", "day_cos",           # day of week on a circle, so Sunday sits next to Monday
    ],
}
ENGINEERED_FEATURES = [f for group in ENGINEERED_GROUPS.values() for f in group]

FEATURE_LABELS.update({
    "kwh_same_hour_4wk_avg": "Same hour, 4-week average",
    "kwh_yesterday_daily_avg": "Yesterday's average use",
    "busier_than_last_week_ratio": "Busier than last week (ratio)",
    "heating_degree_hours": "Heating degree hours",
    "cooling_degree_hours": "Cooling degree hours",
    "temp_avg_last_24h": "Temperature, 24-hour average",
    "is_building_open": "Building open",
    "hour_sin": "Hour (clock position, sin)",
    "hour_cos": "Hour (clock position, cos)",
    "day_sin": "Day of week (circle, sin)",
    "day_cos": "Day of week (circle, cos)",
})


def add_engineered_features(d):
    """d: the output of add_features() for one building (hourly, in time order).
    Returns a copy with the ENGINEERED_FEATURES columns added."""
    d = d.copy()
    kwh = d["electricity_kwh"]
    closed = (d["is_holiday"] == 1) | (d["is_christmas_break"] == 1)

    # ---- A. Recent-use summaries ----
    # Average of the same hour over the last 4 weeks, skipping weeks when the
    # university was closed (a closed week is a poor guide to a normal one).
    weeks = []
    for k in (1, 2, 3, 4):
        past = kwh.shift(168 * k)
        past_closed = closed.shift(168 * k, fill_value=False)
        weeks.append(past.where(~past_closed))
    d["kwh_same_hour_4wk_avg"] = pd.concat(weeks, axis=1).mean(axis=1, skipna=True)

    # Yesterday's average hourly use: readings from 24 to 47 hours ago
    daily_avg = kwh.rolling(24, min_periods=20).mean()
    d["kwh_yesterday_daily_avg"] = daily_avg.shift(24)

    # Ratio: is the building busier than a week ago? (like "hourly rate" = money / hours)
    d["busier_than_last_week_ratio"] = (daily_avg.shift(24) / daily_avg.shift(192)).clip(0, 5)

    # ---- B. Weather-derived ----
    temp = d["air_temperature_c"]
    d["heating_degree_hours"] = (HEATING_BASE_C - temp).clip(lower=0)
    d["cooling_degree_hours"] = (temp - COOLING_BASE_C).clip(lower=0)
    d["temp_avg_last_24h"] = temp.rolling(24, min_periods=18).mean()

    # ---- C. Time and calendar-derived ----
    open_hours = d["hour"].between(config.WORKING_HOURS_START, config.WORKING_HOURS_END - 1)
    d["is_building_open"] = (open_hours & (d["is_weekend"] == 0) & ~closed).astype(int)
    d["hour_sin"] = np.sin(2 * np.pi * d["hour"] / 24)
    d["hour_cos"] = np.cos(2 * np.pi * d["hour"] / 24)
    d["day_sin"] = np.sin(2 * np.pi * d["day_of_week"] / 7)
    d["day_cos"] = np.cos(2 * np.pi * d["day_of_week"] / 7)
    return d


# ===================================================================
# FINAL MODEL FEATURES (chosen by 05_feature_engineering.py, iteration 2)
# Chosen on 2016 cross-validation only, then checked on 2017:
# 7 features instead of 9, lower error in 9 of 10 buildings (see
# docs/feature_engineering_report.md). The models, stream and dashboard use these.
# ===================================================================
MODEL_FEATURES = [
    "day_of_week",
    "is_holiday",
    "kwh_same_hour_yesterday",
    "kwh_same_hour_last_week",
    "kwh_same_hour_4wk_avg",
    "busier_than_last_week_ratio",
    "is_building_open",
]


def add_all_features(building_data):
    """Original and engineered features together (what the final models need)."""
    return add_engineered_features(add_features(building_data))
