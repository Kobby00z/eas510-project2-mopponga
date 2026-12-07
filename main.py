import argparse

from config import (
    SAMPLE_DATA_DIR,
    FULL_DATA_DIR,
    SAMPLE_RESULTS_DIR,
    FULL_RESULTS_DIR
)

from src.data_processing import prepare_data
from src.models import run_models


def main():
    parser = argparse.ArgumentParser(
        description="Compare goals and xG for Premier League match predictions"
    )

    parser.add_argument(
        "--full",
        action="store_true",
        help="Run using the full dataset"
    )

    args = parser.parse_args()

    if args.full:
        data_folder = FULL_DATA_DIR
        results_folder = FULL_RESULTS_DIR
        experiment_mode = "Full"
    else:
        data_folder = SAMPLE_DATA_DIR
        results_folder = SAMPLE_RESULTS_DIR
        experiment_mode = "Sample"

    print(f"Experiment mode: {experiment_mode}")
    print(f"Dataset folder: {data_folder}")
    print(f"Results folder: {results_folder}")

    datasets = prepare_data(data_folder)

    run_models(*datasets, results_folder)


if __name__ == "__main__":
    main()
