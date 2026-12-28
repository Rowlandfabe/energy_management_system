"""
07_usability_results.py - Evaluation: scores the usability study (Objective O7).

Each participant uses the dashboard to complete 6 set tasks (in this study, in person
on the researcher's laptop, filling in a Microsoft Form unaided), then fills in the
System Usability Scale (SUS): 10 statements, each answered from 1 (strongly disagree)
to 5 (strongly agree). Type the answers into docs/usability/sus_responses.csv
(one row per participant, no names) and the task results into docs/usability/task_results.csv.

How a SUS score is worked out (standard method):
  odd statements (1, 3, 5, 7, 9)   positive wording:  score = answer - 1
  even statements (2, 4, 6, 8, 10) negative wording:  score = 5 - answer
  SUS = (sum of the 10 scores) x 2.5, giving a number from 0 to 100.
The Planning Review target is an average of 70 or above.

Outputs
  docs/usability_report.md         average SUS, spread, target check, task success, comments
  docs/figures/sus_scores.png      each participant's score against the 70 target

Run after collecting the forms:  python 07_usability_results.py
"""
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import config

USABILITY_DIR = config.DOCS_DIR / "usability"
SUS_FILE = USABILITY_DIR / "sus_responses.csv"
TASKS_FILE = USABILITY_DIR / "task_results.csv"
TIMES_FILE = USABILITY_DIR / "session_times.csv"   # optional: total time per participant
REPORT_FILE = config.DOCS_DIR / "usability_report.md"
FIGURE = config.DOCS_DIR / "figures" / "sus_scores.png"
TARGET = 70
ITEMS = [f"q{i}" for i in range(1, 11)]
ORANGE, INK, MUTED, SURFACE = "#eb6834", "#0b0b0b", "#52514e", "#fcfcfb"


def sus_score(row):
    total = sum((row[f"q{i}"] - 1) if i % 2 == 1 else (5 - row[f"q{i}"]) for i in range(1, 11))
    return total * 2.5


def to_markdown(df):
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    divider = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, divider] + body)


def main():
    sus = pd.read_csv(SUS_FILE)
    sus = sus.dropna(subset=ITEMS)
    if sus.empty:
        print(f"No responses yet. Fill in {SUS_FILE} first.")
        return
    out_of_range = (sus[ITEMS] < 1) | (sus[ITEMS] > 5)
    if out_of_range.to_numpy().any():
        cells = [(sus["participant"].iloc[r], ITEMS[c]) for r, c in zip(*np.nonzero(out_of_range.to_numpy()))]
        raise SystemExit(f"Answers must be 1-5. Check these cells: {cells}")
    sus["SUS"] = sus.apply(sus_score, axis=1)

    n = len(sus)
    mean, sd = sus["SUS"].mean(), sus["SUS"].std(ddof=1) if n > 1 else 0.0
    ci = stats.t.interval(0.95, n - 1, loc=mean, scale=sd / np.sqrt(n)) if n > 1 else (mean, mean)
    t_res = stats.ttest_1samp(sus["SUS"], TARGET, alternative="greater") if n > 1 else None

    tasks_md = "No task results file found."
    if TASKS_FILE.exists():
        tasks = pd.read_csv(TASKS_FILE).dropna(subset=["completed"])
        if len(tasks):
            tasks["completed"] = tasks["completed"].astype(str).str.upper().str.startswith("Y")
            t = (tasks.groupby("task")
                 .agg(participants=("participant", "nunique"),
                      completed_pct=("completed", lambda s: round(100 * s.mean(), 1)),
                      median_seconds=("seconds", "median"))
                 .reset_index())
            if t["median_seconds"].isna().all():      # online form: no per-task timing
                t = t.drop(columns="median_seconds")
            tasks_md = to_markdown(t)
            overall = 100 * tasks["completed"].mean()
            tasks_md += f"\n\nOverall task success: **{overall:.1f}%** ({int(tasks['completed'].sum())} of {len(tasks)} task attempts)."

    times_md = "Not recorded."
    if TIMES_FILE.exists():
        tm = pd.read_csv(TIMES_FILE)
        if len(tm):
            mins = tm["total_seconds"] / 60
            times_md = (f"Median {mins.median():.1f} minutes, range {mins.min():.1f} to {mins.max():.1f} minutes "
                        f"(from the form's start and completion times, so it includes reading the information page).")

    comments = []
    for col in ("most_useful", "improve"):
        if col in sus.columns:
            for p, text in zip(sus["participant"], sus[col]):
                if isinstance(text, str) and text.strip():
                    comments.append(f"- {p} ({'most useful' if col == 'most_useful' else 'improve'}): {text.strip()}")

    # Chart
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 3.8), facecolor=SURFACE)
    ordered = sus.sort_values("SUS")
    ax.bar(ordered["participant"].astype(str), ordered["SUS"], color=ORANGE)
    ax.axhline(TARGET, color=INK, linestyle="--", linewidth=1)
    ax.text(-0.4, TARGET - 5, f"target {TARGET}", fontsize=9, color=INK)
    ax.axhline(mean, color=MUTED, linewidth=1)
    ax.text(-0.4, mean + 1.5, f"mean {mean:.1f}", fontsize=9, color=MUTED)
    ax.set_ylim(0, 100)
    ax.set_ylabel("SUS score (0-100)", fontsize=10, color=INK)
    ax.set_title("System Usability Scale score per participant", loc="left", fontsize=12, color=INK)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURE, dpi=200)
    plt.close(fig)

    met = "met" if mean >= TARGET else "not met"
    t_line = (f"One-sample t-test, mean greater than {TARGET}: t = {t_res.statistic:.2f}, "
              f"p = {t_res.pvalue:.3f} (one-sided)." if t_res is not None else "")
    report = f"""# Usability study report (System Usability Scale)

Generated by `07_usability_results.py` on {datetime.now():%d/%m/%Y %H:%M}.

## Result
- Participants: **{n}**
- Mean SUS score: **{mean:.1f}** (standard deviation {sd:.1f}, range {sus['SUS'].min():.1f} to {sus['SUS'].max():.1f})
- 95% confidence interval for the mean: {ci[0]:.1f} to {ci[1]:.1f}
- Target of {TARGET} or above: **{met}**. {t_line}

## Scores per participant
{to_markdown(sus[["participant", "SUS"]])}

## Task results
{tasks_md}

## Time to complete the study
{times_md}

## Comments
{chr(10).join(comments) if comments else "None recorded."}

## Chart
- `figures/sus_scores.png`
"""
    REPORT_FILE.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
