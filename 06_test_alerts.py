"""
06_test_alerts.py - Evaluation: how well does the system catch abnormal use? (Objectives O5 and O7)

The dataset does not say which high readings were real faults, so we cannot check the alerts
against the truth directly. Instead, we add ARTIFICIAL problems ("injected anomalies") to the
2017 readings, where we know exactly when they happen, replay the year through the same alert
rule the live system uses (alerts.py), and count how many the system catches.

Anomaly types (realistic problems in a university building)
  overnight   extra use for 8 hours, 22:00-06:00 on a weekday night   (lights/ventilation left on)
  weekend     extra use for 10 hours, 08:00-18:00 on a Saturday       (building running when closed)
  daytime     extra use for 4 hours, 10:00-14:00 on a weekday         (equipment fault in the day)
  blip        extra use for 1 hour on a weekday afternoon             (should NOT raise an alert)
Size of the extra use: 10%, 20%, 30% or 50% of the building's normal use at that time.
One anomaly of each type per month (12 per year), on a random day, for each of the 10 buildings.

Each type and size is run separately, so injected anomalies never overlap. The features are
recalculated AFTER the injection, so (as in real life) a fault also shows up in later
"same hour yesterday / last week" clues.

Measures
  detection rate     share of injected anomalies that raised an alert overlapping them
  delay              hours from the start of the anomaly to the alert (minimum 2, by design)
  blips ignored      share of 1-hour blips that correctly raised NO alert
  other alerts       alerts outside the injected windows. The data has no labels, so these are an
                     UPPER BOUND on false alarms: some are likely genuine waste in the real data.

Three versions are tested:
  - iteration 1 model (9 original features), one normal-error size for all hours
  - iteration 2 model (engineered features), one normal-error size for all hours
  - iteration 2 model with SEPARATE normal-error sizes for open and closed hours. Night and
    weekend use is low and steady, so one all-hours error size is too generous at those times
    and hides out-of-hours waste. Measuring the normal error separately fixes that.

Anomalies that happen to overlap an alert already raised on the real (un-injected) data are
left out of the counts, so a detection is always caused by the injected anomaly itself.

Outputs
  docs/alert_test_report.md, docs/alert_test_results.csv, docs/alert_test_log.csv,
  docs/figures/detection_rate.png

Run after 05_feature_engineering.py:  python 06_test_alerts.py   (takes about 5 minutes)
"""
import json
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

import config
from alerts import is_high
from features import FEATURES, add_engineered_features, add_features

FIGURES_DIR = config.DOCS_DIR / "figures"
REPORT_FILE = config.DOCS_DIR / "alert_test_report.md"
RESULTS_FILE = config.DOCS_DIR / "alert_test_results.csv"
LOG_FILE = config.DOCS_DIR / "alert_test_log.csv"
SELECTED_FILE = config.PROJECT_DIR / "models" / "selected_features.json"

SIZES = [10, 20, 30, 50]                                  # % extra use
ANOMALY_TYPES = {                                         # name: (first hour, length in hours, day kind)
    "overnight": (22, 8, "weekday"),
    "weekend": (8, 10, "saturday"),
    "daytime": (10, 4, "weekday"),
    "blip": (15, 1, "weekday"),
}
SEED = 2017
BLUE, ORANGE, GREY, INK, MUTED, SURFACE = "#2a78d6", "#eb6834", "#b9b8b3", "#0b0b0b", "#52514e", "#fcfcfb"


def to_markdown(df):
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    divider = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, divider] + body)


def all_features(building_data):
    return add_engineered_features(add_features(building_data))


# ---------------------------------------------------------------
# Models: train both versions on clean 2016 data (same settings as 03_train_models.py)
# ---------------------------------------------------------------
def train(building_data, cols):
    """Returns the model and its normal error sizes (kWh): for all hours, open hours, closed hours."""
    d = all_features(building_data).dropna(subset=cols + ["electricity_kwh"])
    train_rows = d[d["timestamp"].between(config.TRAIN_START, config.TRAIN_END)]
    rf = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, oob_score=True,
                               n_jobs=-1, random_state=42)
    rf.fit(train_rows[cols], train_rows["electricity_kwh"])
    error = train_rows["electricity_kwh"].to_numpy() - rf.oob_prediction_
    is_open = train_rows["is_building_open"].to_numpy() == 1
    return rf, {"all": float(np.std(error)), "open": float(np.std(error[is_open])),
                "closed": float(np.std(error[~is_open]))}


def error_for_rows(d, errors, split):
    """The normal error to use for each hour: one value, or the open/closed value."""
    if not split:
        return np.full(len(d), errors["all"])
    return np.where(d["is_building_open"].to_numpy() == 1, errors["open"], errors["closed"])


# ---------------------------------------------------------------
# Choosing when to inject
# ---------------------------------------------------------------
def pick_events(timestamps, kind, rng):
    """One start time per month of 2017 that fits the anomaly type. Avoids public holidays and the
    Christmas break so 'normal' is well defined."""
    first_hour, length, day_kind = ANOMALY_TYPES[kind]
    days = pd.Series(pd.to_datetime(timestamps.dt.normalize().unique()))
    days = days[days.dt.year == 2017]
    feats = add_features(pd.DataFrame({"timestamp": days, "electricity_kwh": 0.0, "air_temperature_c": 0.0}))
    ok = (feats["is_holiday"] == 0) & (feats["is_christmas_break"] == 0)
    if day_kind == "weekday":
        ok &= feats["day_of_week"] <= 3 if first_hour + length > 24 else feats["day_of_week"] <= 4
    else:
        ok &= feats["day_of_week"] == 5
    days = feats.loc[ok, "timestamp"]
    events = []
    for month in range(1, 13):
        candidates = days[(days.dt.month == month) & (days.dt.day <= 24)]    # leave room before next month
        if len(candidates):
            day = candidates.iloc[rng.integers(len(candidates))]
            events.append(day + pd.Timedelta(hours=first_hour))
    return events, length


def inject(series, timestamps, events, length, size):
    """Add size% extra use for 'length' hours from each event start."""
    out = series.copy()
    windows = []
    for start in events:
        hours = pd.date_range(start, periods=length, freq="h")
        mask = timestamps.isin(hours)
        out[mask] = out[mask] * (1 + size / 100)
        windows.append((start, hours[-1]))
    return out, windows


# ---------------------------------------------------------------
# Replaying through the alert rule (same rule as alerts.py: ALERT_MIN_HOURS high hours in a row)
# ---------------------------------------------------------------
def find_alerts(timestamps, actual, predicted, normal_errors):
    high = np.array([is_high(a, p, e) for a, p, e in zip(actual, predicted, normal_errors)])
    alerts, run_start, run_len = [], None, 0
    ts = list(timestamps)
    for i, h in enumerate(high):
        if h:
            run_start = i if run_len == 0 else run_start
            run_len += 1
        if (not h or i == len(high) - 1) and run_len:
            last = i if h else i - 1
            if run_len >= config.ALERT_MIN_HOURS:
                alerts.append({"start": ts[run_start], "raised": ts[run_start + config.ALERT_MIN_HOURS - 1],
                               "end": ts[last], "hours": run_len})
            run_len = 0
    return alerts


def overlaps(alerts, start, end):
    return [a for a in alerts if a["start"] <= end and a["end"] >= start]


def evaluate(building_id, building_data, model, cols, errors, split, clean_alerts, kind, size, rng_seed):
    rng = np.random.default_rng(rng_seed)
    test = building_data[building_data["timestamp"].between(config.TEST_START, config.TEST_END)]
    events, length = pick_events(test["timestamp"], kind, rng)
    injected = building_data.copy()
    injected["electricity_kwh"], windows = inject(injected["electricity_kwh"], injected["timestamp"],
                                                   events, length, size)
    d = all_features(injected)
    d = d[d["timestamp"].between(config.TEST_START, config.TEST_END)].dropna(subset=cols + ["electricity_kwh"])
    predicted = model.predict(d[cols]).round(2)          # same rounding as the live stream
    alerts = find_alerts(d["timestamp"], d["electricity_kwh"].to_numpy(), predicted,
                         error_for_rows(d, errors, split))

    log, matched = [], set()
    for start, end in windows:
        if overlaps(clean_alerts, start, end):          # real high use already there: leave out
            continue
        hit = overlaps(alerts, start, end)
        detected = bool(hit) and min(a["raised"] for a in hit) <= end + pd.Timedelta(hours=1)
        delay = ((min(a["raised"] for a in hit) - start) / pd.Timedelta(hours=1) + 1) if detected else None
        matched.update(id(a) for a in hit)
        log.append({"building": building_id.split("_")[-1], "type": kind, "size_pct": size,
                    "start": start, "end": end, "detected": detected, "delay_hours": delay})
    other = [a for a in alerts if id(a) not in matched]
    return log, len(other)


def chart_detection(real):
    """Left: detection rate by size for each version. Right: by anomaly type at +30%."""
    versions = list(dict.fromkeys(real["version"]))
    colours = dict(zip(versions, (GREY, BLUE, ORANGE)))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURFACE,
                                   gridspec_kw={"width_ratios": [1.3, 1]})
    for version in versions:
        rates = real[real.version == version].groupby("size_pct")["detected"].mean().mul(100)
        ax1.plot(SIZES, rates.loc[SIZES].values, marker="o", color=colours[version], linewidth=2.2, label=version)
        if version == versions[-1]:
            for x, y in zip(SIZES, rates.loc[SIZES].values):
                ax1.text(x, y + 4, f"{y:.0f}%", ha="center", fontsize=8.5, color=INK)
    ax1.axvline(config.ALERT_MIN_PERCENT, color=INK, linestyle="--", linewidth=1)
    ax1.text(config.ALERT_MIN_PERCENT + 0.7, 92, f"rule minimum\n{config.ALERT_MIN_PERCENT}% above predicted",
             fontsize=8, color=INK, va="top")
    ax1.set_xticks(SIZES, [f"+{s}%" for s in SIZES])
    ax1.set_ylim(0, 105)
    ax1.set_xlabel("Size of injected extra use", fontsize=10, color=INK)
    ax1.set_ylabel("Anomalies detected (%)", fontsize=10, color=INK)
    ax1.set_title("Detection rate by size", loc="left", fontsize=11.5, color=INK)
    ax1.legend(frameon=False, fontsize=8, loc="lower right")

    types = ["daytime", "overnight", "weekend"]
    x = np.arange(len(types))
    width = 0.26
    for i, version in enumerate(versions):
        rates = (real[(real.version == version) & (real.size_pct == 30)]
                 .groupby("type")["detected"].mean().mul(100).loc[types])
        bars = ax2.bar(x + (i - 1) * (width + 0.02), rates.values, width, color=colours[version])
        if version == versions[-1]:
            for bar, v in zip(bars, rates.values):
                ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", fontsize=8.5, color=INK)
    ax2.set_xticks(x, types)
    ax2.set_ylim(0, 105)
    ax2.set_title("At +30%, by anomaly type", loc="left", fontsize=11.5, color=INK)
    for ax in (ax1, ax2):
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="y", color="#e4e3df")
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "detection_rate.png", dpi=200)
    plt.close(fig)


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(config.CLEAN_DATA_FILE, parse_dates=["timestamp"])
    selected = json.loads(SELECTED_FILE.read_text())
    n = len(selected["features"])
    versions = {   # name: (features, separate open/closed normal error?)
        "Iteration 1 (9 original features)": (FEATURES, False),
        f"Iteration 2 ({n} features)": (selected["features"], False),
        f"Iteration 2 ({n} features) + open/closed error": (selected["features"], True),
    }

    logs, other_alerts, clean_alerts = [], [], []
    for b_index, (building_id, building_data) in enumerate(data.groupby("building_id")):
        building_data = building_data.sort_values("timestamp").reset_index(drop=True)
        trained = {}
        for version, (cols, split) in versions.items():
            key = tuple(cols)
            if key not in trained:
                trained[key] = train(building_data, cols)
            model, errors = trained[key]
            # Alerts on the real, un-injected 2017 data
            d = all_features(building_data)
            d = d[d["timestamp"].between(config.TEST_START, config.TEST_END)].dropna(subset=cols + ["electricity_kwh"])
            clean = find_alerts(d["timestamp"], d["electricity_kwh"].to_numpy(), model.predict(d[cols]).round(2),
                                error_for_rows(d, errors, split))
            out_of_hours = sum(1 for a in clean if d.set_index("timestamp").loc[a["start"], "is_building_open"] == 0)
            clean_alerts.append({"version": version, "building": building_id.split("_")[-1],
                                 "alerts": len(clean), "out_of_hours": out_of_hours})
            for k_index, kind in enumerate(ANOMALY_TYPES):
                for size in SIZES:
                    seed = SEED + 1000 * b_index + 10 * k_index          # same days for every version and size
                    log, n_other = evaluate(building_id, building_data, model, cols, errors, split, clean,
                                            kind, size, seed)
                    for row in log:
                        row["version"] = version
                    logs.extend(log)
                    other_alerts.append({"version": version, "type": kind, "size_pct": size, "other_alerts": n_other})
        print(f"  tested {building_id.split('_')[-1]}")

    log = pd.DataFrame(logs)
    log.to_csv(LOG_FILE, index=False)

    real = log[log["type"] != "blip"]
    results = (real.groupby(["version", "type", "size_pct"])
               .agg(injected=("detected", "size"), detected=("detected", "sum"),
                    median_delay_hours=("delay_hours", "median")).reset_index())
    results["detection_rate_pct"] = (100 * results["detected"] / results["injected"]).round(1)
    results.to_csv(RESULTS_FILE, index=False)

    by_type_30 = (real[real.size_pct == 30].groupby(["version", "type"])["detected"].mean().mul(100).round(1)
                  .unstack("type").reset_index())
    by_size = (real.groupby(["version", "size_pct"], sort=False)["detected"].mean().mul(100).round(1)
               .unstack("size_pct").reset_index())
    by_size.columns = ["version"] + [f"{s}% extra" for s in SIZES]
    blips = (log[log["type"] == "blip"].groupby(["version", "size_pct"])["detected"]
             .apply(lambda s: round(100 * (1 - s.mean()), 1)).unstack("size_pct").reset_index())
    blips.columns = ["version"] + [f"{s}% extra" for s in SIZES]
    clean = (pd.DataFrame(clean_alerts).groupby("version", sort=False)[["alerts", "out_of_hours"]].sum()
             .reset_index())
    clean.columns = ["version", "alerts_on_real_2017_data", "of_which_start_out_of_hours"]
    clean["per_building_per_month"] = (clean["alerts_on_real_2017_data"] / 10 / 12).round(2)

    chart_detection(real)

    n_events = len(real[real.version == by_size["version"].iloc[0]])
    report = f"""# Alert testing report (injected anomalies)

Generated by `06_test_alerts.py` on {datetime.now():%d/%m/%Y %H:%M}.

## Method
Artificial extra use was added to the real 2017 readings at known times, the year was replayed
through the same alert rule as the live system (high = more than {config.ALERT_STD_MULTIPLIER} x the model's
normal error AND at least {config.ALERT_MIN_PERCENT}% above predicted; alert after {config.ALERT_MIN_HOURS} high
hours in a row), and each injected anomaly was marked as detected if an alert overlapped it.

- Types: overnight (22:00-06:00, 8 h), weekend (Saturday 08:00-18:00, 10 h), daytime
  (10:00-14:00, 4 h), and 1-hour blips (which should be ignored).
- Sizes: +{", +".join(str(s) for s in SIZES)}% of the building's normal use.
- 12 anomalies per type, size and building (one per month), 1,440 per version before exclusions.
  Anomalies overlapping an alert already present in the real data were left out, so the counts
  below are slightly lower and differ a little between versions ({n_events:,} for the first version).

## Detection rate by size (overnight, weekend and daytime together, %)
{to_markdown(by_size)}

## Detection rate at +30% by anomaly type (%)
{to_markdown(by_type_30)}

## Detection by type and size
{to_markdown(results[["version", "type", "size_pct", "injected", "detected", "detection_rate_pct", "median_delay_hours"]])}

## One-hour blips correctly ignored (%)
(blips overlapping an existing real alert are left out)
{to_markdown(blips)}

## Alerts on the real 2017 data (no injection)
These are not confirmed faults. They are an UPPER BOUND on false alarms, because some are likely
to be genuine waste (for example the repeated out-of-hours use in one building).

{to_markdown(clean)}

## Chart
- `figures/detection_rate.png`
"""
    REPORT_FILE.write_text(report, encoding="utf-8")
    print(to_markdown(by_size))
    print(to_markdown(blips))
    print(to_markdown(clean))
    print(f"Saved: {REPORT_FILE}")


if __name__ == "__main__":
    main()
