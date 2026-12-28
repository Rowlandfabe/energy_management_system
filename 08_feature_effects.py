"""
08_feature_effects.py - what does the engineered "building open" feature actually do?

"Building open" = 1 on a weekday that is not a public holiday or the Christmas break, between
07:00 and 19:00; otherwise 0. It is built from four original features (hour, weekend, public
holiday, Christmas break). This script measures its effect four ways, all on 2017 test data with
the same random forest settings as the rest of the project:

  1. Ablation: the model with and without it (adding it to the original 9 features, and removing
     it from the final 7), per building, with a paired Wilcoxon test.
  2. Where it helps: prediction error in different kinds of hours (opening and closing hours,
     normal open hours, nights and weekends, public holidays, the first working day after a
     holiday or break).
  3. An example week with a bank holiday: actual use against both models.

Outputs: docs/feature_effects_report.md, docs/figures/building_open_by_hour_type.png,
docs/figures/building_open_example_week.png

Run after 03_train_models.py:  python 08_feature_effects.py   (about 2 minutes)
"""
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestRegressor

import config
from alerts import is_high
from features import FEATURES, HOLIDAYS, MODEL_FEATURES, add_all_features

FIG = config.DOCS_DIR / "figures"
REPORT = config.DOCS_DIR / "feature_effects_report.md"
GREY, ORANGE, BLUE, INK, MUTED, SURFACE = "#9a9994", "#eb6834", "#2a78d6", "#0b0b0b", "#52514e", "#fcfcfb"

SETS = {
    "Original 9": FEATURES,
    "Original 9 + building open": FEATURES + ["is_building_open"],
    "Final 7 without building open": [f for f in MODEL_FEATURES if f != "is_building_open"],
    "Final 7": MODEL_FEATURES,
}


def forest():
    return RandomForestRegressor(n_estimators=100, min_samples_leaf=5, oob_score=True, n_jobs=-1, random_state=42)


def cvrmse(a, p):
    return 100 * np.sqrt(np.mean((p - a) ** 2)) / a.mean()


def to_markdown(df):
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    return "\n".join([head, "|" + "---|" * len(df.columns)] + ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)])


def hour_type(d):
    """Label every 2017 hour with the kind of hour it is."""
    day = d["timestamp"].dt.normalize()
    closed_day = (d["is_holiday"] == 1) | (d["is_christmas_break"] == 1)
    prev_closed = day.map(lambda x: (x - pd.Timedelta(days=1)).date() in HOLIDAYS
                          or (x - pd.Timedelta(days=3)).date() in HOLIDAYS and x.dayofweek == 0)
    after_break = (d["timestamp"].dt.month == 1) & (d["timestamp"].dt.day.between(4, 10)) & (d["is_weekend"] == 0)
    weekday = (d["is_weekend"] == 0) & ~closed_day
    edge = d["hour"].isin([6, 7, 18, 19])
    labels = np.select(
        [d["is_holiday"] == 1,
         weekday & (prev_closed | after_break),
         weekday & edge,
         d["is_building_open"] == 1,
         True],
        ["Public holidays", "First working day after a holiday or break", "Opening and closing hours (06-08, 18-20)",
         "Other open hours", "Nights, weekends and Christmas break"], default="Other")
    return labels


def main():
    data = pd.read_csv(config.CLEAN_DATA_FILE, parse_dates=["timestamp"])
    rows, preds, alert_rows = [], [], []
    for b, bd in data.groupby("building_id"):
        short = b.split("_")[-1]
        d = add_all_features(bd).dropna(subset=list(set(sum(SETS.values(), []))) + ["electricity_kwh"])
        train = d[d["timestamp"].between(config.TRAIN_START, config.TRAIN_END)]
        test = d[d["timestamp"].between(config.TEST_START, config.TEST_END)].copy()
        test["hour_type"] = hour_type(test)
        y = test["electricity_kwh"].to_numpy()
        for name, cols in SETS.items():
            rf = forest().fit(train[cols], train["electricity_kwh"])
            p = rf.predict(test[cols])
            test[name] = p
            rows.append({"building": short, "set": name, "cvrmse": cvrmse(y, p)})
            # alerts on the real data, same rule as the system (open/closed normal error)
            err = train["electricity_kwh"].to_numpy() - rf.oob_prediction_
            op = train["is_building_open"].to_numpy() == 1
            sig = np.where(test["is_building_open"] == 1, np.std(err[op]), np.std(err[~op]))
            high = np.array([is_high(a, q, s) for a, q, s in zip(y, p, sig)])
            hi2 = high & np.r_[False, high[:-1]]
            starts = hi2 & ~np.r_[False, hi2[:-1]]
            alert_rows.append({"building": short, "set": name, "alerts": int(starts.sum()),
                               "alerts_on_holidays": int((starts & (test["is_holiday"].to_numpy() == 1)).sum())})
        test["building"] = short
        preds.append(test)
        print(f"  {short} done")
    res = pd.DataFrame(rows)
    P = pd.concat(preds)

    # ---- 1. Ablation ----
    piv = res.pivot(index="building", columns="set", values="cvrmse")
    summary = []
    for a, b in (("Original 9", "Original 9 + building open"), ("Final 7 without building open", "Final 7")):
        diff = piv[b] - piv[a]
        summary.append({"comparison": f"{a} -> {b}", "average CV(RMSE) before %": round(piv[a].mean(), 2),
                        "after %": round(piv[b].mean(), 2), "change (points)": round(diff.mean(), 2),
                        "buildings improved": f"{int((diff < 0).sum())} of 10",
                        "Wilcoxon p (one-sided)": round(float(wilcoxon(diff, alternative="less").pvalue), 4)})
    summary = pd.DataFrame(summary)

    # ---- 2. Where it helps ----
    rel = []
    for ht, g in P.groupby("hour_type"):
        base = np.abs(g["Original 9"] - g["electricity_kwh"]).mean()
        plus = np.abs(g["Original 9 + building open"] - g["electricity_kwh"]).mean()
        fin = np.abs(g["Final 7"] - g["electricity_kwh"]).mean()
        rel.append({"kind of hour": ht, "hours": len(g), "MAE original 9 (kWh)": round(base, 2),
                    "MAE + building open (kWh)": round(plus, 2), "change %": round(100 * (plus / base - 1), 1),
                    "MAE final 7 (kWh)": round(fin, 2)})
    order = ["Opening and closing hours (06-08, 18-20)", "Public holidays", "First working day after a holiday or break",
             "Other open hours", "Nights, weekends and Christmas break"]
    rel = pd.DataFrame(rel).set_index("kind of hour").loc[[o for o in order if o in set(P["hour_type"])]].reset_index()

    fig, ax = plt.subplots(figsize=(9.5, 4.2), facecolor=SURFACE)
    x = np.arange(len(rel)); w = 0.38
    ax.bar(x - w / 2 - 0.01, rel["MAE original 9 (kWh)"], w, color=GREY, label="Original 9 features")
    ax.bar(x + w / 2 + 0.01, rel["MAE + building open (kWh)"], w, color=ORANGE, label="Original 9 + building open")
    for i, r in rel.iterrows():
        ax.text(i + w / 2, r["MAE + building open (kWh)"] + 0.3, f"{r['change %']:+.0f}%", ha="center", fontsize=9, color=INK)
    ax.set_xticks(x, [o.replace(" (", "\n(").replace(" after", "\nafter").replace(", weekends", ",\nweekends") for o in rel["kind of hour"]], fontsize=8.5)
    ax.set_ylabel("Average error per hour, 2017 (kWh)", fontsize=10, color=INK)
    ax.set_title("Where 'building open' helps: average error by kind of hour (all 10 buildings)", loc="left", fontsize=11.5, color=INK)
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e4e3df"); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout(); fig.savefig(FIG / "building_open_by_hour_type.png", dpi=200); plt.close(fig)

    # ---- 3. Example week with a bank holiday (Easter Monday 17 April 2017), building with the largest gain there ----
    wk = P[(P["timestamp"] >= "2017-04-16") & (P["timestamp"] < "2017-04-20")]
    gain = wk.groupby("building").apply(lambda g: np.abs(g["Original 9"] - g["electricity_kwh"]).mean()
                                        - np.abs(g["Original 9 + building open"] - g["electricity_kwh"]).mean(), include_groups=False)
    ex = gain.idxmax()
    g = wk[wk["building"] == ex]
    fig, ax = plt.subplots(figsize=(9.5, 3.9), facecolor=SURFACE)
    ax.plot(g["timestamp"], g["electricity_kwh"], color=BLUE, lw=2.2, label="Actual")
    ax.plot(g["timestamp"], g["Original 9"], color=GREY, lw=1.8, ls="--", label="Predicted: original 9 features")
    ax.plot(g["timestamp"], g["Original 9 + building open"], color=ORANGE, lw=1.8, label="Predicted: + building open")
    ax.axvspan(pd.Timestamp("2017-04-17"), pd.Timestamp("2017-04-18"), color="#f3f2ee", zorder=0)
    ax.text(pd.Timestamp("2017-04-17 01:00"), ax.get_ylim()[1] * 0.93, "Easter Monday\n(bank holiday)", fontsize=9, color=MUTED, va="top")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%a %d %b"))
    ax.set_ylabel("kWh per hour", fontsize=10, color=INK)
    ax.set_title(f"{ex}: Easter Sunday to Wednesday 2017", loc="left", fontsize=11.5, color=INK)
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=3)
    fig.tight_layout(); fig.savefig(FIG / "building_open_example_week.png", dpi=200); plt.close(fig)
    ex_err = {k: round(float(np.abs(g[k] - g["electricity_kwh"]).mean()), 1) for k in ("Original 9", "Original 9 + building open")}
    hol = g[g["timestamp"].dt.date == pd.Timestamp("2017-04-17").date()]
    hol_err = {k: round(float(np.abs(hol[k] - hol["electricity_kwh"]).mean()), 1) for k in ("Original 9", "Original 9 + building open")}

    # ---- 4. Alerts ----

    report = f"""# The effect of the engineered feature "building open"

Generated by `08_feature_effects.py` on {datetime.now():%d/%m/%Y %H:%M}. All results are on the unseen 2017 data,
random forest, same settings as the rest of the project, the same hours for every model.

## 1. With and without the feature (ablation)
{to_markdown(summary)}

## 2. Where it helps (average absolute error per hour, all 10 buildings)
{to_markdown(rel)}

## 3. Example: {ex}, Easter Sunday to Wednesday 2017 (Easter Monday 17 April is a bank holiday)
- Average error over the four days: original 9 features {ex_err['Original 9']} kWh, with building open {ex_err['Original 9 + building open']} kWh.
- On Easter Monday itself: {hol_err['Original 9']} kWh against {hol_err['Original 9 + building open']} kWh.
- Chart: `figures/building_open_example_week.png`

"""
    REPORT.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
