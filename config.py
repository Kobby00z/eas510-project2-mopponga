from pathlib import Path

SAMPLE_DATA_DIR = Path("data/sample")
FULL_DATA_DIR = Path("data/raw/football_data_csv")

SAMPLE_RESULTS_DIR = Path("results/sample")
FULL_RESULTS_DIR = Path("results/full")
START_SEASON = 2014
END_SEASON = 2021
TRAIN_END_SEASON = 2019
ROLLING_WINDOW = 5
RANDOM_STATE = 42
N_ESTIMATORS = 100
MAX_ITER = 1000
MATCH_TOLERANCE = 0.00001
CLASS_LABELS = ["H", "D", "A"]
