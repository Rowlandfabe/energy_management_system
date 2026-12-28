"""
02_prepare_data.py - Data preparation, step 2: select buildings and clean the data.

What this script does (this is the data-cleansing protocol for Objective O2):
  1. Selects education buildings from one BDG2 site using the rule in config.py.
  2. Checks data quality BEFORE cleaning (missing hours, zeros, negatives, flat lines).
     It also checks the DATES: at the Wolf site, days 1-12 of each month have day and
     month swapped (for example 2 September is really 9 February). The script tests
     this with the weekday/weekend pattern and corrects it (see check_swapped_dates).
  3. Cleans the data:
       - negative readings are removed (electricity use cannot be below zero)
       - "flat lines" (the same value for 24+ hours) are removed, as they
         usually mean a stuck meter rather than real use
       - short gaps (up to 3 hours) are filled by straight-line interpolation;
         longer gaps are left empty and skipped later by the models
  4. Joins hourly outdoor air temperature for the same site.
  5. Checks data quality AFTER cleaning and saves:
       data/processed/hourly_electricity_weather.csv
       data/processed/buildings.csv
       docs/data_cleansing_report.md   (evidence for the dissertation)

Run it after 01_download_data.py:  python 02_prepare_data.py
"""
from datetime import datetime

import numpy as np
import pandas as pd

import config


# ---------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------
def longest_flatline(series):
    """Length (in hours) of the longest run of identical, non-missing values."""
    values = series.to_numpy()
    longest = current = 1
    for i in range(1, len(values)):
        if not np.isnan(values[i]) and values[i] == values[i - 1]:
            current += 1
            longest = max(longest, current)
        else:
            current = 1
    return longest


def remove_flatlines(series, min_hours):
    """Set runs of the same value lasting min_hours or more to missing."""
    run_id = (series != series.shift()).cumsum()          # new id whenever the value changes
    run_length = series.groupby(run_id).transform("size")
    flat = (run_length >= min_hours) & series.notna()
    return series.mask(flat), int(flat.sum())


def fill_short_gaps(series, max_hours):
    """Fill gaps of up to max_hours by straight-line interpolation.
    Longer gaps stay empty, so we never invent long stretches of data."""
    is_missing = series.isna()
    gap_id = (is_missing != is_missing.shift()).cumsum()
    gap_length = is_missing.groupby(gap_id).transform("sum")
    filled = series.interpolate(method="time", limit_area="inside")
    short_gap = is_missing & (gap_length <= max_hours)
    return series.where(~short_gap, filled), int((short_gap & filled.notna()).sum())


def quality_summary(df):
    """One row per building: missing hours, zeros, negatives, longest flat line."""
    rows = []
    for building in df.columns:
        s = df[building]
        rows.append({
            "building": building,
            "missing_hours": int(s.isna().sum()),
            "zero_readings": int((s == 0).sum()),
            "negative_readings": int((s < 0).sum()),
            "longest_flatline_h": longest_flatline(s),
            "mean_kwh": round(float(s.mean()), 1),
        })
    return pd.DataFrame(rows)


def busyness_by_day(electricity):
    """Daytime (9am-5pm) use divided by night (midnight-5am) use, averaged over
    buildings, for each date. Weekdays score high (busy), weekends low (quiet)."""
    hours = electricity.index.hour
    day = electricity[(hours >= 9) & (hours < 17)].groupby(electricity.index[(hours >= 9) & (hours < 17)].normalize()).mean()
    night = electricity[hours < 5].groupby(electricity.index[hours < 5].normalize()).mean()
    return (day / night).mean(axis=1)


def swap_day_month(ts):
    return ts.replace(month=ts.day, day=ts.month)


def check_swapped_dates(electricity):
    """Test whether days 1-12 of each month have day and month swapped.
    For dates after the 12th (which cannot be swapped) busy days match weekdays.
    For days 1-12 we compare how well busy days match the weekday of the STATED
    date against the weekday of the SWAPPED date. Returns a dict of evidence."""
    busy = busyness_by_day(electricity).dropna()
    dates = busy.index
    could_swap = (dates.day <= 12) & (dates.day != dates.month)
    stated_weekend = (dates[could_swap].day_of_week >= 5).astype(float)
    swapped_weekend = (pd.DatetimeIndex([swap_day_month(d) for d in dates[could_swap]]).day_of_week >= 5).astype(float)
    later = ~(dates.day <= 12)
    return {
        "corr_stated": round(float(np.corrcoef(busy[could_swap], stated_weekend)[0, 1]), 2),
        "corr_swapped": round(float(np.corrcoef(busy[could_swap], swapped_weekend)[0, 1]), 2),
        "corr_after_12th": round(float(np.corrcoef(busy[later], (dates[later].day_of_week >= 5).astype(float))[0, 1]), 2),
    }


def fix_swapped_dates(electricity):
    """Put every reading on its true date: for days 1-12 swap day and month."""
    true_index = pd.DatetimeIndex([swap_day_month(t) if t.day <= 12 else t for t in electricity.index])
    fixed = electricity.copy()
    fixed.index = true_index
    fixed.index.name = "timestamp"
    return fixed.sort_index()


def to_markdown(df):
    """Simple Markdown table (avoids needing an extra library)."""
    header = "| " + " | ".join(df.columns) + " |"
    divider = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, divider] + body)


# ---------------------------------------------------------------
# Main steps
# ---------------------------------------------------------------
def select_buildings(metadata, electricity_columns):
    """Apply the selection rule from config.py and return the chosen buildings."""
    candidates = metadata[
        (metadata["site_id"] == config.SITE_ID)
        & (metadata["primaryspaceusage"] == config.PRIMARY_USE)
        & (metadata["sub_primaryspaceusage"] == config.SUB_USE)
        & (metadata["building_id"].isin(electricity_columns))
    ]
    return candidates


def main():
    raw = config.RAW_DIR
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.DOCS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Read metadata and find candidate buildings
    print("Reading metadata...")
    metadata = pd.read_csv(raw / "metadata.csv")
    header = pd.read_csv(raw / "electricity_cleaned.csv", nrows=0).columns
    candidates = select_buildings(metadata, header)
    print(f"  {len(candidates)} '{config.SUB_USE}' buildings at site {config.SITE_ID}")

    # 2. Read only the electricity columns we need (saves memory)
    print("Reading electricity readings...")
    electricity = pd.read_csv(
        raw / "electricity_cleaned.csv",
        usecols=["timestamp"] + list(candidates["building_id"]),
        parse_dates=["timestamp"],
    ).set_index("timestamp")
    full_index = pd.date_range(config.TRAIN_START, config.TEST_END, freq="h")
    electricity = electricity.reindex(full_index)          # makes any missing hour visible
    electricity.index.name = "timestamp"

    # 3. Apply the numeric parts of the selection rule
    before_all = quality_summary(electricity)
    keep = before_all[
        (before_all["missing_hours"] <= config.MAX_MISSING_HOURS)
        & (before_all["mean_kwh"] >= config.MIN_MEAN_KWH)
    ]["building"].tolist()
    print(f"  {len(keep)} buildings meet the rule (<= {config.MAX_MISSING_HOURS} missing hours, "
          f">= {config.MIN_MEAN_KWH} kWh mean): {', '.join(b.split('_')[-1] for b in keep)}")
    electricity = electricity[keep]
    before = before_all[before_all["building"].isin(keep)]

    # 3b. Check the dates: are days 1-12 stored with day and month swapped?
    date_check = check_swapped_dates(electricity)
    dates_fixed = date_check["corr_swapped"] < -0.5 and date_check["corr_stated"] > -0.2
    if dates_fixed:
        electricity = fix_swapped_dates(electricity)
        print(f"  Dates: days 1-12 had day and month swapped; corrected "
              f"(weekend match {date_check['corr_stated']} as stored, {date_check['corr_swapped']} swapped)")

    # 4. Clean each building's readings
    print("Cleaning...")
    cleaning_log = []
    for building in keep:
        s = electricity[building]
        negatives = int((s < 0).sum())
        s = s.mask(s < 0)
        s, flat_removed = remove_flatlines(s, config.FLATLINE_HOURS)
        s, gaps_filled = fill_short_gaps(s, config.MAX_GAP_TO_FILL_HOURS)
        electricity[building] = s
        cleaning_log.append({
            "building": building,
            "negatives_removed": negatives,
            "flatline_hours_removed": flat_removed,
            "short_gap_hours_filled": gaps_filled,
            "still_missing_hours": int(s.isna().sum()),
        })
    after = quality_summary(electricity)

    # 5. Weather: outdoor air temperature for the same site
    print("Reading weather...")
    weather = pd.read_csv(raw / "weather.csv", parse_dates=["timestamp"])
    weather = weather[weather["site_id"] == config.SITE_ID].set_index("timestamp")
    temperature = weather["airTemperature"].groupby(level=0).mean().reindex(full_index)
    temp_missing_before = int(temperature.isna().sum())
    temperature, temp_filled = fill_short_gaps(temperature, config.MAX_GAP_TO_FILL_HOURS)
    temp_missing_after = int(temperature.isna().sum())

    # 6. Save a "long" table: one row per building per hour
    long = (electricity.reset_index()
            .melt(id_vars="timestamp", var_name="building_id", value_name="electricity_kwh"))
    long = long.merge(temperature.rename("air_temperature_c").rename_axis("timestamp").reset_index(),
                      on="timestamp", how="left")
    long["electricity_kwh"] = long["electricity_kwh"].round(3)
    long.to_csv(config.CLEAN_DATA_FILE, index=False)

    buildings = metadata.set_index("building_id").loc[keep, ["site_id", "sub_primaryspaceusage", "sqm"]]
    buildings = buildings.rename(columns={"sub_primaryspaceusage": "building_use",
                                          "sqm": "floor_area_m2"}).reset_index()
    buildings.insert(1, "short_name", buildings["building_id"].str.split("_").str[-1])
    buildings["mean_kwh"] = electricity.mean().round(1).values
    buildings.to_csv(config.BUILDINGS_FILE, index=False)

    # 7. Write the data-cleansing report
    report = f"""# Data-cleansing report (Objective O2)

Generated by `02_prepare_data.py` on {datetime.now():%d/%m/%Y %H:%M}.

## Source
Building Data Genome Project 2 (Miller et al., 2020): `metadata.csv`, `weather.csv`
and `electricity_cleaned.csv`, hourly readings from {config.TRAIN_START[:10]} to {config.TEST_END[:10]}
({len(full_index):,} hours per building).

## Selection rule
1. Site **{config.SITE_ID}** (timezone Europe/Dublin), the BDG2 site with the most complete
   education-building data in Europe, giving a climate close to the UK.
2. Primary use **{config.PRIMARY_USE}**, sub-use **{config.SUB_USE}** (university teaching buildings).
3. No more than **{config.MAX_MISSING_HOURS} missing hours** across the two years.
4. Average load of at least **{config.MIN_MEAN_KWH} kWh per hour**, so the buildings are large
   enough for waste to matter.

{len(candidates)} buildings met rules 1-2; **{len(keep)} buildings** met all four rules.

## Date check
Busy days (daytime use divided by night-time use) should line up with weekdays, and quiet
days with weekends. The correlation between busy-ness and "is a weekend" was:

| dates tested | correlation with weekend |
|---|---|
| after the 12th of each month (cannot be swapped) | {date_check['corr_after_12th']} |
| days 1-12, as stored | {date_check['corr_stated']} |
| days 1-12, with day and month swapped | {date_check['corr_swapped']} |

{"For days 1-12 the stored dates do not match the weekly pattern, but the swapped dates match it as well as the later days do. The readings were recorded with day and month swapped (for example 2 September is really 9 February), so they were moved to their true dates." if dates_fixed else "The stored dates match the weekly pattern, so no date correction was needed."}

## Data quality before cleaning
{to_markdown(before)}

## Cleaning steps
- Negative readings removed (electricity use cannot be negative).
- The same reading repeated for {config.FLATLINE_HOURS}+ hours removed (likely a stuck meter).
- Gaps of up to {config.MAX_GAP_TO_FILL_HOURS} hours filled by straight-line (linear) interpolation;
  longer gaps left empty and skipped by the models.

{to_markdown(pd.DataFrame(cleaning_log))}

## Data quality after cleaning
{to_markdown(after)}

## Weather (outdoor air temperature, site {config.SITE_ID})
- Missing hours before cleaning: {temp_missing_before}
- Short gaps filled: {temp_filled}
- Missing hours after cleaning: {temp_missing_after}

## Output files
- `{config.CLEAN_DATA_FILE.relative_to(config.PROJECT_DIR).as_posix()}`: {len(long):,} rows
  (timestamp, building_id, electricity_kwh, air_temperature_c)
- `{config.BUILDINGS_FILE.relative_to(config.PROJECT_DIR).as_posix()}`: building details
"""
    config.DATA_REPORT_FILE.write_text(report, encoding="utf-8")

    print("\nSelected buildings:")
    print(buildings.to_string(index=False))
    print(f"\nSaved: {config.CLEAN_DATA_FILE}")
    print(f"Saved: {config.BUILDINGS_FILE}")
    print(f"Saved: {config.DATA_REPORT_FILE}")


if __name__ == "__main__":
    main()
