from pathlib import Path
import re
import time

import pandas as pd
from datasets import get_dataset_config_names, load_dataset


DATASET_NAME = "nguha/legalbench"
OUTPUT_DIRECTORY = Path("legalbench_csv")
FAILED_TASKS_FILE = OUTPUT_DIRECTORY / "failed_tasks.csv"


def safe_filename(name: str) -> str:
    """
    Convert a dataset or split name into a safe filename.
    """
    cleaned_name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    return cleaned_name.strip("_")


def save_task_as_csv(task_name: str) -> None:
    """
    Download one LegalBench task and save each available split as CSV.
    """
    print(f"\nDownloading task: {task_name}")

    dataset = load_dataset(
        DATASET_NAME,
        task_name,
    )

    task_directory = OUTPUT_DIRECTORY / safe_filename(task_name)
    task_directory.mkdir(parents=True, exist_ok=True)

    combined_frames = []

    for split_name, split_dataset in dataset.items():
        dataframe = split_dataset.to_pandas()

        # Record which LegalBench task and split each row came from.
        dataframe.insert(0, "legalbench_task", task_name)
        dataframe.insert(1, "split", split_name)

        split_filename = f"{safe_filename(split_name)}.csv"
        split_path = task_directory / split_filename

        dataframe.to_csv(
            split_path,
            index=False,
            encoding="utf-8",
        )

        combined_frames.append(dataframe)

        print(
            f"  Saved {split_name}: "
            f"{len(dataframe):,} rows -> {split_path}"
        )

    # Save all splits of this task in one additional CSV.
    if combined_frames:
        combined_dataframe = pd.concat(
            combined_frames,
            ignore_index=True,
            sort=False,
        )

        combined_path = task_directory / "all_splits.csv"

        combined_dataframe.to_csv(
            combined_path,
            index=False,
            encoding="utf-8",
        )

        print(
            f"  Saved combined task file: "
            f"{len(combined_dataframe):,} rows -> {combined_path}"
        )


def main() -> None:
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    print(f"Finding all configurations in {DATASET_NAME}...")

    task_names = get_dataset_config_names(DATASET_NAME)

    print(f"Found {len(task_names)} LegalBench tasks.")

    failed_tasks = []
    successful_tasks = 0

    for task_number, task_name in enumerate(task_names, start=1):
        print(
            f"\n[{task_number}/{len(task_names)}] "
            f"Processing {task_name}"
        )

        try:
            save_task_as_csv(task_name)
            successful_tasks += 1

        except Exception as error:
            print(f"  ERROR: {error}")

            failed_tasks.append(
                {
                    "task": task_name,
                    "error": str(error),
                }
            )

        # Small pause to avoid sending requests too rapidly.
        time.sleep(0.2)

    if failed_tasks:
        failed_dataframe = pd.DataFrame(failed_tasks)
        failed_dataframe.to_csv(
            FAILED_TASKS_FILE,
            index=False,
            encoding="utf-8",
        )

        print(
            f"\n{len(failed_tasks)} task(s) failed. "
            f"Details saved to {FAILED_TASKS_FILE}"
        )

    print("\nDownload complete.")
    print(f"Successful tasks: {successful_tasks}")
    print(f"Failed tasks: {len(failed_tasks)}")
    print(f"CSV directory: {OUTPUT_DIRECTORY.resolve()}")


if __name__ == "__main__":
    main()