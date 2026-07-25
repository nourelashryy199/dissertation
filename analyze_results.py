"""
analyze_results.py

Computes the "Category Fit Score" (CFS) -- a risk-adjusted metric borrowed
from the Sharpe-ratio idea in finance -- for each (strategy, category)
pair, using the raw per-row results produced by run_experiment.py.

    gain_i = accuracy(strategy, task_i) - accuracy(zero_shot, task_i)
    CFS(strategy, category) = mean(gain_i) / (std(gain_i) + EPSILON)

where task_i ranges over every task belonging to `category`.

WHAT COUNTS AS accuracy(strategy, task) HERE
---------------------------------------------
run_experiment.py produces N_REPHRASINGS x REPEATS_PER_REPHRASING = 15
generations per (strategy, task, row) -- 3 wording variants x 5 sampled
repeats each. By default this script POOLS across all of those to get one
accuracy number per (strategy, task): "what fraction of every generation,
across every wording and every sampled repeat, got the label right."

That's a simplification worth checking against what you actually want to
claim: pooling folds "sensitivity to wording" and "sampling noise" into
the same accuracy figure as ordinary task difficulty. Pass --by-rephrasing
to instead compute a separate CFS per rephrasing_id (pooling only over the
5 repeats within each wording) -- this lets you additionally report
whether a strategy's category-level reliability itself holds up across
wordings, not just across tasks.

ASSUMES manifest.csv has a column mapping each task to a category (e.g.
"rule-application", "rule-conclusion", "interpretation", ...). If your
manifest uses a different column name, change CATEGORY_COLUMN below.

USAGE
-----
    python analyze_results.py                  # pooled CFS (default)
    python analyze_results.py --by-rephrasing   # CFS per rephrasing_id

Outputs land in analysis/:
    accuracy_pooled.csv / accuracy_by_rephrasing.csv
    category_fit_scores.csv / category_fit_scores_by_rephrasing.csv
"""

from __future__ import annotations
import argparse
from pathlib import Path

import pandas as pd

MANIFEST_PATH = Path("manifest.csv")
RESULTS_DIR = Path("results")
OUTPUT_DIR = Path("analysis")

CATEGORY_COLUMN = "category"   # <-- change if manifest.csv uses a different name
TASK_COLUMN = "task"
BASELINE_STRATEGY = "zero_shot"
EPSILON = 1e-6


def load_task_categories() -> pd.DataFrame:
    manifest = pd.read_csv(MANIFEST_PATH)
    if CATEGORY_COLUMN not in manifest.columns:
        raise ValueError(
            f"manifest.csv has no '{CATEGORY_COLUMN}' column (columns present: "
            f"{list(manifest.columns)}). Set CATEGORY_COLUMN at the top of "
            f"analyze_results.py to the correct column name."
        )
    return manifest[[TASK_COLUMN, CATEGORY_COLUMN]].drop_duplicates()


def load_all_results() -> pd.DataFrame:
    """
    Reads every results/{strategy}__{task}.csv file and concatenates them,
    tagging each row with its strategy and task (parsed from the filename,
    same convention run_experiment.py uses).
    """
    frames = []
    for path in sorted(RESULTS_DIR.glob("*__*.csv")):
        strategy, task = path.stem.split("__", 1)
        df = pd.read_csv(path)
        df["strategy"] = strategy
        df["task"] = task
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No results files found in {RESULTS_DIR}/")
    return pd.concat(frames, ignore_index=True)


def pooled_accuracy_table(results: pd.DataFrame, by_rephrasing: bool) -> pd.DataFrame:
    """
    accuracy(strategy, task[, rephrasing_id]) -- always pooled over
    repeat_id; pooled over rephrasing_id too unless by_rephrasing=True.
    """
    group_cols = ["strategy", "task"] + (["rephrasing_id"] if by_rephrasing else [])
    return (
        results.groupby(group_cols)["correct"]
        .mean()
        .reset_index()
        .rename(columns={"correct": "accuracy"})
    )


def compute_category_fit_scores(
    acc_table: pd.DataFrame, task_categories: pd.DataFrame, by_rephrasing: bool
) -> pd.DataFrame:
    merged = acc_table.merge(task_categories, on="task", how="left")

    missing_mask = merged[CATEGORY_COLUMN].isna()
    if missing_mask.any():
        missing = sorted(merged.loc[missing_mask, "task"].unique())
        print(f"[WARN] {len(missing)} task(s) have no category mapping and are "
              f"dropped from the Category Fit Score calculation: {missing}")
        merged = merged.dropna(subset=[CATEGORY_COLUMN])

    baseline_key_cols = ["task"] + (["rephrasing_id"] if by_rephrasing else [])
    baseline = (
        merged[merged["strategy"] == BASELINE_STRATEGY][baseline_key_cols + ["accuracy"]]
        .rename(columns={"accuracy": "baseline_accuracy"})
    )
    if baseline.empty:
        raise ValueError(
            f"No results found for baseline strategy '{BASELINE_STRATEGY}' -- "
            f"the Category Fit Score needs it to compute gains."
        )

    gains = merged.merge(baseline, on=baseline_key_cols, how="left")
    gains["gain"] = gains["accuracy"] - gains["baseline_accuracy"]

    group_cols = ["strategy", CATEGORY_COLUMN] + (["rephrasing_id"] if by_rephrasing else [])
    cfs = (
        gains.groupby(group_cols)["gain"]
        .agg(mean_gain="mean", std_gain=lambda s: s.std(ddof=0), n_tasks="count")
        .reset_index()
    )
    cfs["category_fit_score"] = cfs["mean_gain"] / (cfs["std_gain"] + EPSILON)
    return cfs.sort_values(group_cols).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--by-rephrasing", action="store_true",
        help="Compute a separate Category Fit Score per rephrasing_id "
             "(pooling only over the 5 repeats within each wording), instead "
             "of pooling across all 3 wording variants.",
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(exist_ok=True)

    task_categories = load_task_categories()
    results = load_all_results()

    acc_table = pooled_accuracy_table(results, by_rephrasing=args.by_rephrasing)
    acc_path = OUTPUT_DIR / (
        "accuracy_by_rephrasing.csv" if args.by_rephrasing else "accuracy_pooled.csv"
    )
    acc_table.to_csv(acc_path, index=False)
    print(f"Wrote {acc_path} ({len(acc_table)} rows)")

    cfs_table = compute_category_fit_scores(acc_table, task_categories, by_rephrasing=args.by_rephrasing)
    cfs_path = OUTPUT_DIR / (
        "category_fit_scores_by_rephrasing.csv" if args.by_rephrasing else "category_fit_scores.csv"
    )
    cfs_table.to_csv(cfs_path, index=False)
    print(f"Wrote {cfs_path} ({len(cfs_table)} rows)")

    if not args.by_rephrasing:
        print("\nTop-fit strategy per category:")
        top = cfs_table.loc[cfs_table.groupby(CATEGORY_COLUMN)["category_fit_score"].idxmax()]
        print(
            top[[CATEGORY_COLUMN, "strategy", "category_fit_score", "mean_gain", "std_gain", "n_tasks"]]
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()
