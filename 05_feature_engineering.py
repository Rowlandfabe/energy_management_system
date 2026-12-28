"""
05_feature_engineering.py - Iteration 2: does feature engineering improve the predictions?

Iteration 1 used 9 "raw" clues (features). Iteration 2 builds 11 new clues from those
same 9 (feature engineering, see features.py) and then removes clues that do not help
(feature selection). This script runs a fair comparison:

  Feature sets compared (same buildings, same hours, same train/test split)
    1. Baseline (iteration 1)           the original 9 features
    2. Baseline + A                     + recent-use summaries
    3. Baseline + B                     + weather-derived features
    4. Baseline + C                     + time and calendar-derived features
    5. All engineered                   the original 9 + all 11 new features
    6. Selected: importance threshold   (5) minus features with < 0.5% permutation importance
    7. Selected: backward elimination   (5) minus engineered features whose removal does not
                                        make the validation error worse

  All choices are made with 2016 data ONLY, using blocked cross-validation by quarter: each
  quarter of 2016 is held out in turn, the model is fitted on the other three quarters, and
  the four errors are averaged. This covers every season (including the Christmas break), so
  no single unusual period decides. It decides which features to remove AND which feature set
  the final system uses. 2017 stays unseen, so the 2017 results are an honest check of the
  decision, not part of it. (Training hours in the 4 weeks after a held-out quarter are left
  out, because their "last week" clues contain held-out readings.)

  For every set, linear regression and random forest are trained on 2016 and tested on
  2017, scored with MAE, RMSE, CV(RMSE) and NMBE (ASHRAE Guideline 14), and compared
  with the baseline using a paired Wilcoxon signed-rank test over the 10 buildings.

Outputs
  docs/feature_engineering_report.md       results tables and the decision
  docs/feature_engineering_results.csv     every building x feature set x model
  docs/figures/fe_by_feature_set.png       average error for each feature set
  docs/figures/fe_by_building.png          baseline vs chosen set, per building
  docs/figures/fe_permutation_importance.png  which features helped (2016 validation)
  models/selected_features.json            the feature list chosen for the final system

Run after 03_train_models.py:  python 05_feature_engineering.py   (takes about 30-45 minutes)
"""
import json
import time
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression

import config
from features import (ENGINEERED_FEATURES, ENGINEERED_GROUPS, FEATURE_LABELS, FEATURES,
                      add_engineered_features, add_features)

FIGURES_DIR = config.DOCS_DIR / "figures"
REPORT_FILE = config.DOCS_DIR / "feature_engineering_report.md"
RESULTS_FILE = config.DOCS_DIR / "feature_engineering_results.csv"
SELECTED_FILE = config.PROJECT_DIR / "models" / "selected_features.json"

ALL_FEATURES = FEATURES + ENGINEERED_FEATURES
FOLDS = [("2016-01-01", "2016-04-01"), ("2016-04-01", "2016-07-01"),   # quarters of 2016 for
         ("2016-07-01", "2016-10-01"), ("2016-10-01", "2017-01-01")]   # blocked cross-validation
GAP = pd.Timedelta(days=28)                 # training hours this soon after a held-out quarter are dropped
SELECTION_TREES = 50                        # smaller forests during selection, to keep run time reasonable
SELECTION_MIN_SHARE = 0.5                  # keep a feature only if it gives >= 0.5% of total importance
ELIMINATION_TOLERANCE = 0.02               # remove a feature if validation CV(RMSE) rises by no more than this

CVRMSE_LIMIT, NMBE_LIMIT = 30.0, 10.0
BLUE, ORANGE, GREY, INK, MUTED, SURFACE = "#2a78d6", "#eb6834", "#b9b8b3", "#0b0b0b", "#52514e", "#fcfcfb"


def score(actual, predicted):
    error = predicted - actual
    rmse = np.sqrt(np.mean(error ** 2))
    return {"MAE_kWh": float(np.mean(np.abs(error))), "RMSE_kWh": float(rmse),
            "CVRMSE_pct": float(100 * rmse / actual.mean()),
            "NMBE_pct": float(100 * error.sum() / actual.sum())}


def new_forest(trees=100):
    # Same settings as iteration 1 (100 trees), so only the features change
    return RandomForestRegressor(n_estimators=trees, min_samples_leaf=5, n_jobs=-1, random_state=42)


def folds(d):
    """Yield (fit_rows, check_rows) for each quarter of 2016 (blocked cross-validation)."""
    year = d[d["timestamp"].between(config.TRAIN_START, config.TRAIN_END)]
    for start, end in FOLDS:
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        check = (year["timestamp"] >= start) & (year["timestamp"] < end)
        too_close = (year["timestamp"] >= end) & (year["timestamp"] < end + GAP)
        yield year[~check & ~too_close], year[check]


def to_markdown(df):
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    divider = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, divider] + body)


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------
# Step 1: prepare every building once, on one common set of hours
# ---------------------------------------------------------------
def prepare(data):
    """Returns {short_name: dataframe with all 20 features}. Rows missing ANY feature are
    dropped for every feature set, so all sets are tested on exactly the same hours."""
    prepared = {}
    for building_id, building_data in data.groupby("building_id"):
        d = add_engineered_features(add_features(building_data))
        d = d.dropna(subset=ALL_FEATURES + ["electricity_kwh"])
        prepared[building_id.split("_")[-1]] = d
    return prepared


# ---------------------------------------------------------------
# Step 2: feature selection using 2016 only
# ---------------------------------------------------------------
def select_features(prepared):
    rows = []
    for short, d in prepared.items():
        totals = np.zeros(len(ALL_FEATURES))
        for fit, check in folds(d):
            rf = new_forest(SELECTION_TREES).fit(fit[ALL_FEATURES], fit["electricity_kwh"])
            # Permutation importance: shuffle one feature at a time and see how much worse
            # the predictions get. A feature that never helps causes no change when shuffled.
            result = permutation_importance(rf, check[ALL_FEATURES], check["electricity_kwh"],
                                            scoring="neg_root_mean_squared_error",
                                            n_repeats=3, random_state=42, n_jobs=1)
            totals += result.importances_mean / len(FOLDS)
        for feature, value in zip(ALL_FEATURES, totals):
            rows.append({"building": short, "feature": feature, "rmse_increase_kwh": value})
        print(f"  feature importance checked on {short}")

    imp = pd.DataFrame(rows)
    # Express each building's importances as shares of that building's total, then average,
    # so big buildings do not dominate small ones
    imp["share"] = imp.groupby("building")["rmse_increase_kwh"].transform(
        lambda v: 100 * v.clip(lower=0) / v.clip(lower=0).sum())
    summary = (imp.groupby("feature")
               .agg(mean_share_pct=("share", "mean"),
                    mean_rmse_increase_kwh=("rmse_increase_kwh", "mean"),
                    buildings_where_it_helped=("rmse_increase_kwh", lambda v: int((v > 0).sum())))
               .reset_index().sort_values("mean_share_pct", ascending=False))
    summary["kept"] = summary["mean_share_pct"] >= SELECTION_MIN_SHARE
    selected = [f for f in ALL_FEATURES if f in set(summary.loc[summary["kept"], "feature"])]
    return selected, summary


def validation_error(prepared, cols):
    """Average random forest CV(RMSE) over the 10 buildings and the 4 quarters of 2016."""
    errors = []
    for d in prepared.values():
        for fit, check in folds(d):
            rf = new_forest(SELECTION_TREES).fit(fit[cols], fit["electricity_kwh"])
            errors.append(score(check["electricity_kwh"].to_numpy(), rf.predict(check[cols]))["CVRMSE_pct"])
    return float(np.mean(errors))


def backward_elimination(prepared):
    """Start with all 20 features. Each round, try removing each remaining ENGINEERED feature;
    remove the one whose removal helps most (or hurts least), but only if the validation error
    rises by no more than ELIMINATION_TOLERANCE. Stop when every removal would hurt.
    The 9 original features are always kept (they are the iteration 1 baseline).
    Unlike a one-off importance threshold, this re-checks the model after every removal, so
    features that share information (e.g. hour and its clock-face version) are judged fairly."""
    current = list(ALL_FEATURES)
    current_error = validation_error(prepared, current)
    log = [{"step": 0, "removed": "(start: all 20 features)", "n_features": len(current),
            "validation_CVRMSE_pct": round(current_error, 3)}]
    step = 0
    while True:
        candidates = [f for f in current if f in ENGINEERED_FEATURES]
        if not candidates:
            break
        trials = {f: validation_error(prepared, [c for c in current if c != f]) for f in candidates}
        best_feature = min(trials, key=trials.get)
        if trials[best_feature] > current_error + ELIMINATION_TOLERANCE:
            break
        step += 1
        current.remove(best_feature)
        current_error = trials[best_feature]
        log.append({"step": step, "removed": FEATURE_LABELS[best_feature], "n_features": len(current),
                    "validation_CVRMSE_pct": round(current_error, 3)})
        print(f"  elimination step {step}: removed {FEATURE_LABELS[best_feature]} "
              f"(validation CV(RMSE) {current_error:.3f}%)")
    return current, pd.DataFrame(log)


# ---------------------------------------------------------------
# Step 3: train and test every feature set
# ---------------------------------------------------------------
def run_comparison(prepared, feature_sets):
    rows, predictions = [], []
    for short, d in prepared.items():
        train = d[d["timestamp"].between(config.TRAIN_START, config.TRAIN_END)]
        test = d[d["timestamp"].between(config.TEST_START, config.TEST_END)]
        y_train, y_test = train["electricity_kwh"], test["electricity_kwh"].to_numpy()
        for set_name, cols in feature_sets.items():
            for model_name, model in (("Linear regression", LinearRegression()),
                                      ("Random forest", new_forest())):
                start = time.perf_counter()
                model.fit(train[cols], y_train)
                pred = model.predict(test[cols])
                seconds = time.perf_counter() - start
                r = score(y_test, pred)
                r.update({"building": short, "feature_set": set_name, "model": model_name,
                          "n_features": len(cols), "seconds": seconds,
                          "ASHRAE": "Pass" if (r["CVRMSE_pct"] <= CVRMSE_LIMIT and
                                               abs(r["NMBE_pct"]) <= NMBE_LIMIT) else "Fail"})
                rows.append(r)
                if model_name == "Random forest":
                    predictions.append(pd.DataFrame({"timestamp": test["timestamp"].to_numpy(),
                                                     "building": short, "feature_set": set_name,
                                                     "actual_kwh": y_test, "predicted_kwh": pred}))
        print(f"  compared all feature sets on {short}")
    return pd.DataFrame(rows), pd.concat(predictions)


def paired_test(results, baseline, other, model):
    """Wilcoxon signed-rank test: is 'other' consistently better than baseline across buildings?"""
    a = results[(results.feature_set == baseline) & (results.model == model)].set_index("building")["CVRMSE_pct"]
    b = results[(results.feature_set == other) & (results.model == model)].set_index("building")["CVRMSE_pct"]
    diff = (b - a.reindex(b.index))
    if (diff == 0).all():
        return diff, float("nan")
    return diff, float(wilcoxon(diff, alternative="less").pvalue)


# ---------------------------------------------------------------
# Charts
# ---------------------------------------------------------------
def chart_by_set(summary, set_order):
    fig, ax = plt.subplots(figsize=(9.5, 4.2), facecolor=SURFACE)
    x = np.arange(len(set_order))
    width = 0.38
    for i, (model, colour) in enumerate((("Linear regression", BLUE), ("Random forest", ORANGE))):
        vals = summary[summary.model == model].set_index("feature_set").loc[set_order, "mean_CVRMSE_pct"]
        bars = ax.bar(x + (i - 0.5) * (width + 0.02), vals, width, color=colour, label=model)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.2, f"{v:.1f}", ha="center",
                    fontsize=8, color=INK)
    short = {s: s.replace("Baseline (iteration 1)", "Baseline\n(iteration 1)").replace("Baseline + ", "Baseline\n+ ")
                 .replace("All engineered", "All\nengineered").replace("Selected: importance threshold", "Selected:\nthreshold")
                 .replace("Selected: backward elimination", "Selected:\nelimination") for s in set_order}
    ax.set_xticks(x, [short[s] for s in set_order], fontsize=8.5)
    ax.set_ylabel("Average CV(RMSE), 2017 test (%)", fontsize=10, color=INK)
    ax.set_title("Prediction error for each feature set (lower is better)", loc="left",
                 fontsize=12, color=INK)
    style_axes(ax)
    ax.set_ylim(0, summary["mean_CVRMSE_pct"].max() * 1.25)
    ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fe_by_feature_set.png", dpi=200)
    plt.close(fig)


def chart_by_building(results, baseline, chosen):
    rf = results[results.model == "Random forest"]
    a = rf[rf.feature_set == baseline].set_index("building")["CVRMSE_pct"]
    b = rf[rf.feature_set == chosen].set_index("building")["CVRMSE_pct"]
    order = a.sort_values().index
    x = np.arange(len(order))
    width = 0.38
    fig, ax = plt.subplots(figsize=(9.5, 4.2), facecolor=SURFACE)
    ax.bar(x - width / 2 - 0.01, a[order], width, color=GREY, label=f"{baseline}")
    ax.bar(x + width / 2 + 0.01, b[order], width, color=ORANGE, label=f"{chosen}")
    ax.set_xticks(x, order, fontsize=9)
    ax.set_ylabel("Random forest CV(RMSE), 2017 test (%)", fontsize=10, color=INK)
    ax.set_title("Random forest error per building: before and after feature engineering",
                 loc="left", fontsize=12, color=INK)
    style_axes(ax)
    ax.set_ylim(0, max(a.max(), b.max()) * 1.3)
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fe_by_building.png", dpi=200)
    plt.close(fig)


def chart_importance(importance):
    imp = importance.sort_values("mean_share_pct")
    fig, ax = plt.subplots(figsize=(9.5, 6), facecolor=SURFACE)
    colours = [ORANGE if f in ENGINEERED_FEATURES else BLUE for f in imp["feature"]]
    colours = [c if kept else GREY for c, kept in zip(colours, imp["kept"])]
    ax.barh([FEATURE_LABELS[f] for f in imp["feature"]], imp["mean_share_pct"], color=colours)
    ax.axvline(SELECTION_MIN_SHARE, color=INK, linestyle="--", linewidth=1)
    ax.text(SELECTION_MIN_SHARE * 1.08, len(imp) - 0.6, f"keep threshold {SELECTION_MIN_SHARE}%",
            fontsize=8.5, color=INK, va="top")
    ax.set_xscale("symlog", linthresh=0.1)
    ticks = [0, 0.1, 0.5, 1, 5, 10, 30]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.set_xlabel("Share of total permutation importance, 2016 cross-validation (%, log scale)",
                  fontsize=10, color=INK)
    ax.set_title("Which features helped? Blue = original, orange = engineered, grey = removed",
                 loc="left", fontsize=11.5, color=INK)
    style_axes(ax)
    ax.grid(axis="x", color="#e4e3df", linewidth=0.8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fe_permutation_importance.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------
def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(config.CLEAN_DATA_FILE, parse_dates=["timestamp"])
    print("Preparing features...")
    prepared = prepare(data)

    print("Step 1: feature selection (2016 data only)...")
    selected, importance = select_features(prepared)

    baseline = "1. Baseline (iteration 1)"
    feature_sets = {baseline: FEATURES}
    for i, (group, cols) in enumerate(ENGINEERED_GROUPS.items(), start=2):
        feature_sets[f"{i}. Baseline + {group.split('.')[0]}"] = FEATURES + cols
    feature_sets["5. All engineered"] = ALL_FEATURES
    feature_sets["6. Selected: importance threshold"] = selected

    print("Step 1b: backward elimination (2016 data only)...")
    eliminated_set, elimination_log = backward_elimination(prepared)
    feature_sets["7. Selected: backward elimination"] = eliminated_set
    set_order = list(feature_sets)

    print("Step 1c: validation error of every feature set (2016 only, used for the decision)...")
    validation = pd.DataFrame([{"feature_set": name, "n_features": len(cols),
                                "validation_CVRMSE_pct": validation_error(prepared, cols)}
                               for name, cols in feature_sets.items()])

    print("Step 2: training and testing every feature set...")
    results, predictions = run_comparison(prepared, feature_sets)
    results.to_csv(RESULTS_FILE, index=False, float_format="%.3f")

    summary = (results.groupby(["feature_set", "model"])
               .agg(n_features=("n_features", "first"),
                    mean_CVRMSE_pct=("CVRMSE_pct", "mean"), mean_NMBE_pct=("NMBE_pct", "mean"),
                    mean_MAE_kWh=("MAE_kWh", "mean"),
                    passing_ASHRAE=("ASHRAE", lambda s: f"{(s == 'Pass').sum()} of {len(s)}"),
                    fit_and_predict_seconds=("seconds", "mean"))
               .reset_index())

    # Paired tests against the baseline (random forest and linear regression)
    tests = []
    for model in ("Linear regression", "Random forest"):
        for s in set_order[1:]:
            diff, p = paired_test(results, baseline, s, model)
            tests.append({"model": model, "feature_set": s,
                          "mean_change_in_CVRMSE_points": round(diff.mean(), 2),
                          "buildings_improved": f"{int((diff < 0).sum())} of {len(diff)}",
                          "wilcoxon_p_one_sided": round(p, 4)})
    tests = pd.DataFrame(tests)
    validation["validation_CVRMSE_pct"] = validation["validation_CVRMSE_pct"].round(2)
    validation["test_2017_RF_CVRMSE_pct"] = validation["feature_set"].map(
        summary[summary.model == "Random forest"].set_index("feature_set")["mean_CVRMSE_pct"]).round(2)

    # Decision, made on the 2016 VALIDATION period only: the feature set with the lowest
    # random forest validation CV(RMSE); if sets are within 0.1 points, prefer fewer features.
    best_err = validation["validation_CVRMSE_pct"].min()
    near = validation[validation["validation_CVRMSE_pct"] <= best_err + 0.1].sort_values("n_features")
    chosen = near.iloc[0]["feature_set"]
    chosen_features = feature_sets[chosen]
    SELECTED_FILE.parent.mkdir(exist_ok=True)
    SELECTED_FILE.write_text(json.dumps({"chosen_feature_set": chosen, "features": chosen_features,
                                         "decided_on": f"{datetime.now():%d/%m/%Y}"}, indent=2))

    chart_by_set(summary, set_order)
    chart_by_building(results, baseline, chosen)
    chart_importance(importance)

    # ---- Report ----
    fmt = summary.copy()
    fmt["feature_set"] = pd.Categorical(fmt["feature_set"], set_order, ordered=True)
    fmt = fmt.sort_values(["model", "feature_set"]).round(
        {"mean_CVRMSE_pct": 1, "mean_NMBE_pct": 1, "mean_MAE_kWh": 1, "fit_and_predict_seconds": 2})
    rf_by_building = (results[results.model == "Random forest"]
                      .pivot(index="building", columns="feature_set", values="CVRMSE_pct")[set_order]
                      .round(1).reset_index())
    importance.to_csv(config.DOCS_DIR / "feature_importance_2016_cv.csv", index=False, float_format="%.4f")
    elimination_log.to_csv(config.DOCS_DIR / "feature_elimination_log.csv", index=False)
    validation.to_csv(config.DOCS_DIR / "feature_set_validation.csv", index=False)
    imp_table = importance.copy()
    imp_table["feature"] = imp_table["feature"].map(FEATURE_LABELS)
    imp_table["type"] = importance["feature"].map(lambda f: "engineered" if f in ENGINEERED_FEATURES else "original")
    imp_table = imp_table[["feature", "type", "mean_share_pct", "buildings_where_it_helped", "kept"]]
    imp_table["mean_share_pct"] = imp_table["mean_share_pct"].round(2)
    removed = [FEATURE_LABELS[f] for f in ALL_FEATURES if f not in selected]

    group_text = "\n".join(f"- **{g}:** " + ", ".join(FEATURE_LABELS[f] for f in cols)
                           for g, cols in ENGINEERED_GROUPS.items())
    n_rows = {s: len(d) for s, d in prepared.items()}
    report = f"""# Feature engineering report (iteration 2)

Generated by `05_feature_engineering.py` on {datetime.now():%d/%m/%Y %H:%M}.

## What was tested
Iteration 1 used 9 original features: {", ".join(FEATURE_LABELS[f] for f in FEATURES)}.

Iteration 2 builds 11 new features **from those same 9** (no new data sources):
{group_text}

Feature selection then removes features that do not help. Every decision uses **2016 data only**,
with blocked cross-validation by quarter (each quarter held out in turn, model fitted on the
other three, {SELECTION_TREES}-tree forests to keep run time reasonable). 2017 is used only for the final check.

Every feature set is trained on 2016 and tested on 2017 with the same models and settings as
iteration 1, on exactly the same hours (rows missing any feature are removed for all sets:
{min(n_rows.values()):,} to {max(n_rows.values()):,} hours per building).

## Feature selection, method 1: importance threshold (one-off)
Removed: {", ".join(removed) if removed else "none"}.

{to_markdown(imp_table)}

## Feature selection, method 2: backward elimination (re-checked after every removal)
Original 9 features always kept; engineered features removed one at a time while the 2016
cross-validation error does not rise by more than {ELIMINATION_TOLERANCE} points.

{to_markdown(elimination_log)}

Kept: {", ".join(FEATURE_LABELS[f] for f in eliminated_set)}.

## Decision on 2016 cross-validation (2017 not used)
{to_markdown(validation)}

## Average results by feature set (10 buildings, 2017 test data)
{to_markdown(fmt)}

## Is the improvement consistent? (paired Wilcoxon signed-rank test against the baseline)
Negative change = lower error than the baseline. One-sided p < 0.05 means the set is
better than the baseline across the 10 buildings more consistently than chance would explain.

{to_markdown(tests)}

## Random forest CV(RMSE) per building (%)
{to_markdown(rf_by_building)}

## Decision
Chosen for the final system: **{chosen}** ({len(chosen_features)} features), the feature set
with the lowest random forest error in 2016 cross-validation (sets within 0.1 points go
to the one with fewer features). The 2017 results above are the independent check.

Features: {", ".join(FEATURE_LABELS[f] for f in chosen_features)}.

## Charts
- `figures/fe_by_feature_set.png`: average error for each feature set and model
- `figures/fe_by_building.png`: random forest error per building, baseline vs chosen set
- `figures/fe_permutation_importance.png`: which features helped on the 2016 validation period
"""
    REPORT_FILE.write_text(report, encoding="utf-8")
    print("\n" + to_markdown(fmt))
    print("\n" + to_markdown(tests))
    print("\n" + to_markdown(validation))
    print(f"\nRemoved by importance threshold: {removed}")
    print(f"Kept by backward elimination: {eliminated_set}")
    print(f"Chosen: {chosen}")
    print(f"Saved: {REPORT_FILE}")


if __name__ == "__main__":
    main()
