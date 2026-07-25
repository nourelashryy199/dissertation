"""
run_experiment.py

Runs all 13 prompting strategies -- each with N_REPHRASINGS wording
variants, each repeated REPEATS_PER_REPHRASING times with sampling
enabled -- across all tasks in manifest.csv, using a local (HPC-hosted)
Llama-3.3-70B-Instruct checkpoint. Results are checkpointed per
(strategy, task, rephrasing_id, repeat_id, row_id) so the whole run can
be safely stopped and resumed across multiple sessions/HPC job slots.

USAGE
-----
Pilot run (fast sanity check -- 5 rows per task, all strategies, all
rephrasings/repeats):
    python run_experiment.py --pilot

Full run (resumable -- safe to scancel/Ctrl+C and re-run later):
    python run_experiment.py

Full run, only specific strategies (useful for splitting work across
multiple HPC job submissions):
    python run_experiment.py --strategies zero_shot few_shot_3 cot

Full run, only specific tasks:
    python run_experiment.py --tasks abercrombie hearsay

BEFORE RUNNING:
    - legalbench_csv/, manifest.csv, and models/Llama-3.3-70B-Instruct/
      must already exist in this directory (on HPC-mounted storage --
      70B checkpoints are large, confirm scratch/project space quota).
    - pip install torch transformers accelerate sentencepiece protobuf
    - Confirm your job has multiple GPUs allocated with combined VRAM
      well above the ~140GB bf16 weight footprint before running
      anything beyond --pilot.
    - Run --pilot first.
"""

from __future__ import annotations
import argparse
import random
import sys
from pathlib import Path

import pandas as pd
import torch

import prompts
import llm_client

LEGALBENCH_DIR = Path("legalbench_csv")
MANIFEST_PATH = Path("manifest.csv")
RESULTS_DIR = Path("results")

SAMPLE_CAP = 1500           # agreed stopping point per task
RANDOM_SEED = 42

METADATA_COLUMNS = {"legalbench_task", "split", "index"}
LABEL_COLUMN_CANDIDATES = ["answer", "label"]

N_REPHRASINGS = prompts.N_REPHRASINGS
REPEATS_PER_REPHRASING = prompts.REPEATS_PER_REPHRASING


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def load_unique_tasks() -> list[str]:
    """
    Read manifest.csv and return the list of UNIQUE task names.
    (rule-application and rule-conclusion share 5 tasks -- we only want
    to run inference on each underlying task once; category-level scoring
    happens later, downstream of this script, using the same raw outputs.)
    """
    manifest = pd.read_csv(MANIFEST_PATH)
    return sorted(manifest["task"].unique().tolist())


def detect_label_column(df: pd.DataFrame) -> str:
    for candidate in LABEL_COLUMN_CANDIDATES:
        if candidate in df.columns:
            return candidate
    raise ValueError(
        f"Could not find a label column. Columns present: {list(df.columns)}"
    )


def load_task_data(task_name: str) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """
    Returns (test_df, train_df, label_column) for a task.
    test_df is capped at SAMPLE_CAP rows (randomly sampled, fixed seed).
    train_df is used only as a source of few-shot examples.
    """
    task_dir = LEGALBENCH_DIR / task_name

    test_path = task_dir / "test.csv"
    train_path = task_dir / "train.csv"

    if not test_path.exists():
        raise FileNotFoundError(
            f"No test.csv found for task '{task_name}' at {test_path}"
        )

    test_df = pd.read_csv(test_path)
    train_df = pd.read_csv(train_path) if train_path.exists() else pd.DataFrame()

    label_col = detect_label_column(test_df)

    if len(test_df) > SAMPLE_CAP:
        test_df = test_df.sample(n=SAMPLE_CAP, random_state=RANDOM_SEED).reset_index(
            drop=True
        )

    return test_df, train_df, label_col


def get_valid_labels(test_df: pd.DataFrame, train_df: pd.DataFrame, label_col: str) -> list[str]:
    combined = pd.concat([test_df[label_col], train_df.get(label_col, pd.Series(dtype=object))])
    labels = sorted(combined.dropna().astype(str).unique().tolist())
    return labels


def get_input_columns(df: pd.DataFrame, label_col: str) -> list[str]:
    return [
        col for col in df.columns
        if col not in METADATA_COLUMNS and col != label_col
    ]


def sample_few_shot_examples(
    train_df: pd.DataFrame, label_col: str, input_cols: list[str], k: int
) -> list[dict]:
    if train_df.empty or k == 0:
        return []
    n = min(k, len(train_df))
    sampled = train_df.sample(n=n, random_state=RANDOM_SEED)
    keep_cols = input_cols + [label_col]
    keep_cols = [c for c in keep_cols if c in sampled.columns]
    return sampled[keep_cols].to_dict(orient="records")


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------
# Results schema now has two extra dimensions vs. the original single
# (strategy, task) design: rephrasing_id (which wording variant) and
# repeat_id (which of the REPEATS_PER_REPHRASING sampled generations).
# A "completed" unit of work is therefore the tuple
# (row_id, rephrasing_id, repeat_id) within a given (strategy, task) file.

RESULT_COLUMNS = [
    "row_id", "rephrasing_id", "repeat_id",
    "true_label", "predicted_label", "correct", "raw_output",
]


def results_path(strategy: str, task: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR / f"{strategy}__{task}.csv"


def load_completed_units(path: Path) -> set[tuple[int, int, int]]:
    if not path.exists():
        return set()
    existing = pd.read_csv(path)
    return set(
        zip(
            existing["row_id"].tolist(),
            existing["rephrasing_id"].tolist(),
            existing["repeat_id"].tolist(),
        )
    )


def append_result_rows(path: Path, rows: list[dict]) -> None:
    write_header = not path.exists()
    pd.DataFrame(rows, columns=RESULT_COLUMNS).to_csv(
        path, mode="a", header=write_header, index=False
    )


# ---------------------------------------------------------------------------
# Core run loop
# ---------------------------------------------------------------------------

def run_task_strategy(
    task_name: str,
    strategy: str,
    test_df: pd.DataFrame,
    train_df: pd.DataFrame,
    label_col: str,
    input_cols: list[str],
    valid_labels: list[str],
    pilot: bool,
) -> None:
    path = results_path(strategy, task_name)
    completed = load_completed_units(path)

    rows_to_run = test_df.iloc[:5] if pilot else test_df

    few_shot_k = prompts.FEW_SHOT_K.get(strategy, 0)
    few_shot_examples = sample_few_shot_examples(
        train_df, label_col, input_cols, few_shot_k
    )
    if few_shot_k > 0 and not few_shot_examples:
        print(f"    [WARN] strategy '{strategy}' needs {few_shot_k} few-shot "
              f"examples but none are available for '{task_name}' -- skipping")
        return

    batch_size = llm_client.BATCH_SIZE

    for rephrasing_id in range(N_REPHRASINGS):
        for repeat_id in range(REPEATS_PER_REPHRASING):
            # Which rows still need this exact (rephrasing, repeat) unit?
            pending = [
                idx for idx in rows_to_run.index
                if (idx, rephrasing_id, repeat_id) not in completed
            ]
            if not pending:
                continue

            pending_df = rows_to_run.loc[pending]
            total_remaining = len(pending_df)
            done_count = 0

            for batch_start in range(0, total_remaining, batch_size):
                batch_df = pending_df.iloc[batch_start : batch_start + batch_size]

                batch_row_ids = batch_df.index.tolist()
                batch_true_labels = [str(row[label_col]) for _, row in batch_df.iterrows()]
                batch_prompts = []

                for _, row in batch_df.iterrows():
                    fields = {col: row[col] for col in input_cols}
                    prompt_text = prompts.build_prompt(
                        strategy,
                        rephrasing_id=rephrasing_id,
                        fields=fields,
                        valid_labels=valid_labels,
                        few_shot_examples=few_shot_examples,
                        label_col=label_col,
                    )
                    batch_prompts.append(prompt_text)

                try:
                    raw_outputs = llm_client.generate_batch(batch_prompts)
                except Exception as error:  # noqa: BLE001
                    print(f"    [ERROR] strategy={strategy} rephrasing={rephrasing_id} "
                          f"repeat={repeat_id} batch starting at row {batch_row_ids[0]}: {error}")
                    continue

                result_rows = []
                for row_id, true_label, raw_output in zip(
                    batch_row_ids, batch_true_labels, raw_outputs
                ):
                    predicted_label = llm_client.extract_label(raw_output, valid_labels)
                    result_rows.append({
                        "row_id": row_id,
                        "rephrasing_id": rephrasing_id,
                        "repeat_id": repeat_id,
                        "true_label": true_label,
                        "predicted_label": predicted_label,
                        "correct": predicted_label == true_label,
                        "raw_output": raw_output.replace("\n", " ").strip(),
                    })
                append_result_rows(path, result_rows)

                done_count += len(batch_row_ids)
                print(f"    ...rephrasing {rephrasing_id} repeat {repeat_id}: "
                      f"{done_count}/{total_remaining} rows done "
                      f"(batch size {len(batch_row_ids)})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pilot", action="store_true",
        help="Run only 5 rows per (strategy, task) pair, for a quick sanity check.",
    )
    parser.add_argument(
        "--strategies", nargs="*", default=None,
        help="Subset of strategies to run (default: all 13).",
    )
    parser.add_argument(
        "--tasks", nargs="*", default=None,
        help="Subset of tasks to run (default: all tasks in manifest.csv).",
    )
    args = parser.parse_args()

    # Set once, at the start of the whole run: keeps the overall experiment
    # reproducible end-to-end, while individual sampled repeats of the same
    # prompt still differ from each other (the RNG advances between calls).
    random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    strategies = args.strategies or prompts.STRATEGIES
    tasks = args.tasks or load_unique_tasks()

    unknown_strategies = set(strategies) - set(prompts.STRATEGIES)
    if unknown_strategies:
        sys.exit(f"Unknown strategies: {unknown_strategies}")

    print(f"Running {len(strategies)} strategies x {len(tasks)} tasks x "
          f"{N_REPHRASINGS} rephrasings x {REPEATS_PER_REPHRASING} repeats"
          f"{' (PILOT MODE: 5 rows/task)' if args.pilot else ''}")

    for task_name in tasks:
        print(f"\n=== Task: {task_name} ===")
        try:
            test_df, train_df, label_col = load_task_data(task_name)
        except (FileNotFoundError, ValueError) as error:
            print(f"  [SKIP] {error}")
            continue

        input_cols = get_input_columns(test_df, label_col)
        valid_labels = get_valid_labels(test_df, train_df, label_col)

        print(f"  {len(test_df)} test rows | label column: '{label_col}' | "
              f"{len(valid_labels)} labels: {valid_labels}")

        for strategy in strategies:
            print(f"  -- strategy: {strategy}")
            run_task_strategy(
                task_name=task_name,
                strategy=strategy,
                test_df=test_df,
                train_df=train_df,
                label_col=label_col,
                input_cols=input_cols,
                valid_labels=valid_labels,
                pilot=args.pilot,
            )

    print("\nDone (or safely interrupted -- re-run the same command to resume).")


if __name__ == "__main__":
    main()
