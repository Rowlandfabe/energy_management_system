"""
03_train_models.py - Prediction: teach the computer to predict hourly electricity use.

For each of the 10 buildings this script:
  1. Prepares the clues (features) from features.py: the final 7 features chosen
     in iteration 2 (feature engineering, see 05_feature_engineering.py).
  2. Trains two models on the 2016 readings:
       - Linear regression: a simple straight-line formula (the baseline)
       - Random forest: many small decision trees that vote together
  3. Tests both on the 2017 readings, which the models have never seen,
     and also tests a "naive" guess (same hour last week) for comparison.
  4. Scores the predictions with MAE, RMSE, CV(RMSE) and NMBE and checks them
     against ASHRAE Guideline 14 (hourly CV(RMSE) <= 30% and NMBE within +/-10%).
  5. Saves the random forest models for the real-time feed and dashboard.

Outputs
  models/<building>.joblib            saved random forest model per building
  models/model_info.json              accuracy + "normal error" size per building
  data/processed/test_predictions.csv 2017 actual vs predicted, every hour
  docs/model_evaluation_report.md     results tables (evidence for Objective O4)
  docs/figures/*.png                  charts for the dissertation

Run after 02_prepare_data.py:  python 03_train_models.py   (takes 1-3 minutes)
"""
import json
from datetime import datetime

import joblib
import matplotlib
matplotlib.use("Agg")                       # draw charts to files, no pop-up windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

import config
from features import FEATURE_LABELS, MODEL_FEATURES as FEATURES, add_all_features

MODELS_DIR = config.PROJECT_DIR / "models"
FIGURES_DIR = config.DOCS_DIR / "figures"
PREDICTIONS_FILE = config.PROCESSED_DIR / "test_predictions.csv"
REPORT_FILE = config.DOCS_DIR / "model_evaluation_report.md"

# ASHRAE Guideline 14 hourly limits (ASHRAE, 2014)
CVRMSE_LIMIT = 30.0
NMBE_LIMIT = 10.0

# Chart colours (consistent across all project charts)
BLUE, ORANGE, INK, MUTED, SURFACE = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#fcfcfb"


# ---------------------------------------------------------------
# Accuracy measures
# ---------------------------------------------------------------
def score(actual, predicted):
    """Return MAE, RMSE, CV(RMSE) % and NMBE % for one set of predictions.
      MAE      average size of the error, in kWh
      RMSE     like MAE but punishes big misses more, in kWh
      CV(RMSE) RMSE as a % of average use, so buildings of any size compare fairly
      NMBE     overall bias: + means the model over-predicts, - under-predicts"""
    error = predicted - actual
    mae = np.mean(np.abs(error))
    rmse = np.sqrt(np.mean(error ** 2))
    return {
        "MAE_kWh": round(float(mae), 2),
        "RMSE_kWh": round(float(rmse), 2),
        "CVRMSE_pct": round(float(100 * rmse / actual.mean()), 1),
        "NMBE_pct": round(float(100 * error.sum() / actual.sum()), 1),
    }


def meets_ashrae(result):
    return result["CVRMSE_pct"] <= CVRMSE_LIMIT and abs(result["NMBE_pct"]) <= NMBE_LIMIT


def to_markdown(df):
    header = "| " + " | ".join(df.columns) + " |"
    divider = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, divider] + body)


# ---------------------------------------------------------------
# Charts
# ---------------------------------------------------------------
def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)


def chart_accuracy(results):
    """Grouped bars: CV(RMSE) of both models per building, with the 30% limit."""
    pivot = results.pivot(index="building", columns="model", values="CVRMSE_pct")
    pivot = pivot.sort_values("Random forest")
    x = np.arange(len(pivot))
    fig, ax = plt.subplots(figsize=(9, 4.2), facecolor=SURFACE)
    width = 0.38
    ax.bar(x - width / 2 - 0.01, pivot["Linear regression"], width, color=BLUE, label="Linear regression")
    ax.bar(x + width / 2 + 0.01, pivot["Random forest"], width, color=ORANGE, label="Random forest")
    ax.axhline(CVRMSE_LIMIT, color=INK, linewidth=1, linestyle="--")
    ax.text(-0.45, CVRMSE_LIMIT + 0.8, "ASHRAE limit 30%", ha="left", fontsize=9, color=INK)
    ax.set_xticks(x, pivot.index, rotation=0, fontsize=9)
    ax.set_ylabel("CV(RMSE) on 2017 test data (%)", color=INK, fontsize=10)
    ax.set_title("Prediction error by building (lower is better)", color=INK, fontsize=12, loc="left")
    style_axes(ax)
    ax.set_ylim(0, max(pivot.max().max(), CVRMSE_LIMIT) * 1.25)
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "cvrmse_by_building.png", dpi=200)
    plt.close(fig)


def chart_example_week(predictions, building_short):
    """Line chart: a typical week in 2017 of actual vs random forest prediction.
    'Typical' = the week whose prediction error is closest to that building's
    median week, so the chart is neither a best case nor a worst case."""
    b = predictions[predictions["building"] == building_short].copy()
    b["week"] = b["timestamp"].dt.to_period("W-SUN")
    weekly = b.groupby("week").apply(
        lambda w: np.sqrt(np.mean((w["rf_predicted_kwh"] - w["actual_kwh"]) ** 2)) / w["actual_kwh"].mean(),
        include_groups=False)
    weekly = weekly[b.groupby("week").size() == 168]                 # full weeks only
    typical_week = (weekly - weekly.median()).abs().idxmin()
    week = b[b["week"] == typical_week]

    fig, ax = plt.subplots(figsize=(9, 3.8), facecolor=SURFACE)
    ax.plot(week["timestamp"], week["actual_kwh"], color=BLUE, linewidth=2, label="Actual")
    ax.plot(week["timestamp"], week["rf_predicted_kwh"], color=ORANGE, linewidth=2, label="Predicted (random forest)")
    ax.set_ylabel("Electricity (kWh per hour)", color=INK, fontsize=10)
    start, end = typical_week.start_time, typical_week.end_time
    ax.set_title(f"{building_short}: actual vs predicted, typical week {start:%d %b} to {end:%d %b %Y}",
                 color=INK, fontsize=12, loc="left")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%a %d"))
    ax.set_ylim(0, week[["actual_kwh", "rf_predicted_kwh"]].max().max() * 1.2)
    style_axes(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"example_week_{building_short}.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------
def main():
    MODELS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(config.CLEAN_DATA_FILE, parse_dates=["timestamp"])
    results, all_predictions, model_info, importance_rows = [], [], {}, []

    for building_id, building_data in data.groupby("building_id"):
        short = building_id.split("_")[-1]
        print(f"Training {short}...")
        d = add_all_features(building_data).dropna(subset=FEATURES + ["electricity_kwh"])
        train = d[d["timestamp"].between(config.TRAIN_START, config.TRAIN_END)]
        test = d[d["timestamp"].between(config.TEST_START, config.TEST_END)]
        y_train, y_test = train["electricity_kwh"], test["electricity_kwh"]

        # Model 1: linear regression (baseline)
        lr = LinearRegression().fit(train[FEATURES], y_train)
        lr_pred = lr.predict(test[FEATURES])

        # Model 2: random forest. oob_score=True lets each tree be checked on the
        # 2016 hours it did not learn from, giving an honest "normal error" size
        # that the alert rule uses to decide when a reading is abnormal.
        rf = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, oob_score=True,
                                   n_jobs=-1, random_state=42)
        rf.fit(train[FEATURES], y_train)
        rf_pred = rf.predict(test[FEATURES])

        # Naive guess for comparison: same hour last week
        naive_pred = test["kwh_same_hour_last_week"].to_numpy()

        for model_name, pred in (("Naive (same hour last week)", naive_pred),
                                 ("Linear regression", lr_pred), ("Random forest", rf_pred)):
            r = score(y_test.to_numpy(), pred)
            r.update({"building": short, "model": model_name,
                      "ASHRAE": "Pass" if meets_ashrae(r) else "Fail"})
            results.append(r)

        oob_error = y_train.to_numpy() - rf.oob_prediction_
        is_open = train["is_building_open"].to_numpy() == 1
        rf_result = [r for r in results if r["building"] == short and r["model"] == "Random forest"][0]
        model_info[building_id] = {
            "short_name": short,
            "model_file": f"{building_id}.joblib",
            "normal_error_std_kwh": round(float(np.std(oob_error)), 2),
            # Separate "normal error" sizes for open and closed hours (iteration 2): night and
            # weekend use is low and steady, so a single all-hours size hid out-of-hours waste
            "normal_error_open_kwh": round(float(np.std(oob_error[is_open])), 2),
            "normal_error_closed_kwh": round(float(np.std(oob_error[~is_open])), 2),
            "train_mean_kwh": round(float(y_train.mean()), 2),
            "test_CVRMSE_pct": rf_result["CVRMSE_pct"],
            "test_NMBE_pct": rf_result["NMBE_pct"],
        }
        joblib.dump(rf, MODELS_DIR / f"{building_id}.joblib", compress=3)

        for feature, importance in zip(FEATURES, rf.feature_importances_):
            importance_rows.append({"building": short, "feature": FEATURE_LABELS[feature],
                                    "importance": importance})

        all_predictions.append(pd.DataFrame({
            "timestamp": test["timestamp"].to_numpy(), "building": short,
            "actual_kwh": y_test.round(3).to_numpy(),
            "lr_predicted_kwh": lr_pred.round(3), "rf_predicted_kwh": rf_pred.round(3),
        }))

    # ---- Save everything ----
    results = pd.DataFrame(results)[["building", "model", "MAE_kWh", "RMSE_kWh",
                                     "CVRMSE_pct", "NMBE_pct", "ASHRAE"]]
    predictions = pd.concat(all_predictions)
    predictions.to_csv(PREDICTIONS_FILE, index=False)
    model_info_out = {"features": FEATURES, "trained_on": f"{config.TRAIN_START} to {config.TRAIN_END}",
                      "buildings": model_info}
    (MODELS_DIR / "model_info.json").write_text(json.dumps(model_info_out, indent=2))

    chart_accuracy(results[results["model"] != "Naive (same hour last week)"])
    best = results[results["model"] == "Random forest"].sort_values("CVRMSE_pct").iloc[len(model_info) // 2]
    chart_example_week(predictions, best["building"])

    # ---- Summary tables ----
    summary = (results.groupby("model", sort=False)
               .agg(mean_CVRMSE_pct=("CVRMSE_pct", "mean"), mean_NMBE_pct=("NMBE_pct", "mean"),
                    buildings_passing_ASHRAE=("ASHRAE", lambda s: f"{(s == 'Pass').sum()} of {len(s)}"))
               .round(1).reset_index())
    importance = (pd.DataFrame(importance_rows).groupby("feature")["importance"].mean()
                  .sort_values(ascending=False).mul(100).round(1).reset_index()
                  .rename(columns={"importance": "average_importance_pct"}))

    report = f"""# Model evaluation report (Objective O4)

Generated by `03_train_models.py` on {datetime.now():%d/%m/%Y %H:%M}.

## Method
- Trained on **{config.TRAIN_START[:10]} to {config.TRAIN_END[:10]}**, tested on
  **{config.TEST_START[:10]} to {config.TEST_END[:10]}** (data the models never saw).
- Features: {", ".join(FEATURE_LABELS[f] for f in FEATURES)}.
- Models: linear regression (baseline) and random forest (100 trees), plus a naive
  guess (same hour last week) for comparison.
- Target: ASHRAE Guideline 14 hourly limits, CV(RMSE) <= {CVRMSE_LIMIT:.0f}% and NMBE within
  +/-{NMBE_LIMIT:.0f}% (ASHRAE, 2014).

## Summary
{to_markdown(summary)}

## Results by building
{to_markdown(results)}

## Which clues mattered most (random forest, average over buildings)
{to_markdown(importance)}

## Charts
- `figures/cvrmse_by_building.png`: CV(RMSE) of both models with the 30% limit
- `figures/example_week_{best["building"]}.png`: a typical week of actual vs predicted use (median building, median week)
"""
    REPORT_FILE.write_text(report, encoding="utf-8")

    print("\nSummary (2017 test data):")
    print(summary.to_string(index=False))
    print(f"\nSaved models to {MODELS_DIR}")
    print(f"Saved: {REPORT_FILE}")
    print(f"Saved charts to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
