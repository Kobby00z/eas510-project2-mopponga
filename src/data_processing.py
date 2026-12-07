import pandas as pd
from config import (
    START_SEASON, END_SEASON, TRAIN_END_SEASON,
    ROLLING_WINDOW, MATCH_TOLERANCE
)

def prepare_data(data_folder):
    csv_files = sorted(data_folder.glob("EPL_*.csv"))
    all_data = []

    for file in csv_files:
        df = pd.read_csv(file)

        parts = file.stem.split("_", 2)
        df["season"] = int(parts[1])
        df["team"] = parts[2]
        all_data.append(df)
    combined = pd.concat(all_data, ignore_index=True)

    print("CSV files loaded", len(csv_files))
    print("Total match records", len(combined))
    print("toal columns:", len(combined.columns))
    print(combined[["season","team","date","scored","missed","xG","xGA"]].head())



    print("\nMissing values in important columns:")

    important_columns = ["date", "h_a", "scored", "missed","xG", "xGA", "result", "team", "season"]
    print(combined[important_columns].isnull().sum())


    print("\nDuplicate team-match records:")

    duplicate_count = combined.duplicated(
        subset=["season", "team", "date"],
        keep=False
    ).sum()

    print("Records involved in duplicates:", duplicate_count)

    duplicates = combined[
        combined.duplicated(
            subset=["season", "team", "date"],
            keep=False
        )
    ]

    print(duplicates[["season", "team", "date"]].head(10))


    print("\nRecords per season:")

    season_counts = combined.groupby("season").size()

    print(season_counts)

    print(f"\nFiltering dataset to the seasons {START_SEASON}-{END_SEASON}")
    combined = combined[(combined["season"] >= START_SEASON) & (combined["season"] <= END_SEASON)].copy()
    print("Records after filtering:", len(combined))
    print("\nRecords per season after filtering:")
    print(combined.groupby("season").size())

    print("\nHome and away records per season:")

    home_away_counts = combined.groupby(["season", "h_a"]).size().unstack(fill_value=0)

    print(home_away_counts)


    print("\nTeams per season:")

    teams_per_season = combined.groupby("season")["team"].nunique()
    print(teams_per_season)

    print("\nTeams without exacly 38 games:")
    team_match_counts = combined.groupby(["season", "team"]).size()
    print(team_match_counts[team_match_counts != 38])


    print("\nSort by team and date")
    combined["date"] = pd.to_datetime(combined["date"])
    combined = combined.sort_values(by=["season", "team", "date"]).reset_index(drop=True)

    print(combined[["season","team","date","scored","xG"]].head(10))



    print("\nCalculating previous 5 match average")

    features = {
        "scored": "goals_last5",
        "missed": "conceded_last5",
        "xG": "xg_last5",
        "xGA": "xga_last5"
    }
    for original, new_name in features.items():
        combined[new_name] = combined.groupby(
            ["season", "team"]
        )[original].transform(
        lambda values: values.shift(1).rolling(ROLLING_WINDOW, min_periods=ROLLING_WINDOW).mean()
        )

    print(
        combined[
            ["team", "date", "goals_last5", "xg_last5"]
        ].head(8)
    )

    print("\nMissing values in rolling features:")

    rolling_columns = ["goals_last5", "conceded_last5", "xg_last5", "xga_last5"]

    print(combined[rolling_columns].isnull().sum())

    print("\nRecords with all rolling features available:")
    print(combined[rolling_columns].notna().all(axis=1).sum())


    print("\nSeparating the home and away records:")

    home = combined[combined["h_a"] == "h"].copy()
    away = combined[combined["h_a"] == "a"].copy()

    print("Home records:", len(home))
    print("Away records:", len(away))

    print("\nExample of home records:")
    print(home[["season", "team", "date", "scored", "missed", "xG", "xGA"]].head())

    print("\nExample away records:")
    print(away[["season", "team", "date", "scored", "missed", "xG", "xGA"]].head())


    print("\nidentifying potential matches:")

    candidates = home.merge(
        away,
        left_on=["season", "date", "scored", "missed"],
        right_on=["season", "date", "missed", "scored"],
        suffixes=("_home", "_away")
    )
    print("Potential matches:", len(candidates))
    print("Example matches:")
    print(candidates[
        ["season", "date", "team_home", "team_away",
         "scored_home", "scored_away"]
    ].head(10).to_string(index=False))


    print("\nRefining fixture matches using xG and xGA:")
    tolerance = MATCH_TOLERANCE
    fixtures = candidates[
        ((candidates["xG_home"] - candidates["xGA_away"]).abs() <= tolerance)
        &
        ((candidates["xGA_home"] - candidates["xG_away"]).abs() <= tolerance)].copy()
    print("Matches after new validation:", len(fixtures))
    print("\nRefined fixture match:")
    print(fixtures[
        ["season", "date", "team_home", "team_away",
         "scored_home", "scored_away",
         "xG_home", "xG_away"]
    ].head(10).to_string(index=False))


    print("\nValidating unique fixture pairings:")

    home_duplicates = fixtures.duplicated(
        subset=["season", "team_home", "date"]
    ).sum()

    away_duplicates = fixtures.duplicated(
        subset=["season", "team_away", "date"]
    ).sum()

    print("Duplicate home records:", home_duplicates)
    print("Duplicate away records:", away_duplicates)

    print("Unmatched home records:", 
        len(home) - len(fixtures.drop_duplicates(
            subset=["season", "team_home", "date"]
        )))
    print("Unmatched away records:",
        len(away) - len(fixtures.drop_duplicates(
            subset=["season", "team_away", "date"]
        )))
    print("Teams matched against themselves:",
        (fixtures["team_home"] == fixtures["team_away"]).sum())

    print("\nFixtures per season:")
    print(fixtures.groupby("season").size())

    print("\nValidating home and away team combos:")

    team_pair_counts = fixtures.groupby(
        ["season", "team_home", "team_away"]
    ).size()

    print("Unique team combinations:", len(team_pair_counts))
    print("nTeam combinations not occuring exactly once:")
    print(team_pair_counts[team_pair_counts!= 1])


    print("\nCreating target variable:")
    fixtures["target"] = "D"

    fixtures.loc[
        fixtures["scored_home"] > fixtures["scored_away"],
        "target"
    ] = "H"

    fixtures.loc[
        fixtures["scored_home"] < fixtures["scored_away"],
        "target"
    ] = "A"

    print("\Example of target values:")

    print(fixtures[
        ["team_home", "team_away", "scored_home", "scored_away", "target"]
    ].head(10).to_string(index=False))

    print("\nMatch outcome distribution:")
    print(fixtures["target"].value_counts())


    print("\nRemoving fixtures without enough data:")
    required_features = ["goals_last5_home", "conceded_last5_home", "xg_last5_home", "xga_last5_home", "goals_last5_away", "conceded_last5_away", "xg_last5_away", "xga_last5_away"]

    model_data = fixtures.dropna(
        subset = required_features
    ).copy()

    print("Fixtures before filtering:", len(fixtures))
    print("Fixtures after filtering:", len(model_data))
    print("Fixtures removed:", len(fixtures) - len(model_data))

    print("\nRemaining missing feature values:")
    print(model_data[required_features].isnull().sum())
    print("\nRemaining fixtures per season:")
    print(model_data.groupby("season").size())



    print("\nDefining the feature sets to be compared:")

    goals_features = ["goals_last5_home", "conceded_last5_home", "goals_last5_away", "conceded_last5_away"]
    xg_features = ["xg_last5_home", "xga_last5_home", "xg_last5_away", "xga_last5_away"]
    X_goals = model_data[goals_features].copy()
    X_xg = model_data[xg_features].copy()
    y = model_data["target"].copy()

    print("Actual goals feature set shape:", X_goals.shape)
    print("Expected goals feature set shape:", X_xg.shape)
    print("Target variable shape:", y.shape)

    print("\nActual goals feature set:")
    print(X_goals.head().to_string(index=False))

    print("\nExpected goals feature set:")
    print(X_xg.head().to_string(index=False))

    print("\nTrain/test split:")


    train_mask = model_data["season"] <= TRAIN_END_SEASON
    test_mask = model_data["season"] > TRAIN_END_SEASON
    X_goals_train = X_goals.loc[train_mask]
    X_goals_test = X_goals.loc[test_mask]

    X_xg_train = X_xg.loc[train_mask]
    X_xg_test = X_xg.loc[test_mask]

    y_train = y.loc[train_mask]
    y_test = y.loc[test_mask]


    print("Actual goals training shape:", X_goals_train.shape)
    print("Actual goals testing shape:", X_goals_test.shape)

    print("Expected goals training shape:", X_xg_train.shape)
    print("Expected goals testing shape:", X_xg_test.shape)

    print("Training target shape:", y_train.shape)
    print("Testing target.shape:", y_test.shape)

    print("\nTraining seasons:")
    print(sorted(model_data.loc[train_mask, "season"].unique()))

    print("\nTesting seasons:")
    print(sorted(model_data.loc[test_mask, "season"].unique()))



    print("\nValidating train/test split:")

    overlap = X_goals_train.index.intersection(
        X_goals_test.index
    )

    print("overlapping records:", len(overlap))

    latest_train_date = model_data.loc[train_mask, "date"].max()
    earliest_test_date = model_data.loc[test_mask, "date"].min()

    print("Latest training match:", latest_train_date)
    print("earliest testing match:", earliest_test_date)
    print("validate chronological split:", latest_train_date < earliest_test_date)

    print("Training datasets aligned:", X_goals_train.index.equals(y_train.index) and X_xg_train.index.equals(y_train.index))
    print("Testing datasets aligned:", X_goals_test.index.equals(y_test.index) and X_xg_test.index.equals(y_test.index))
    print("\nTraining outcome distribution:")
    print(y_train.value_counts())
    print("\nTesting outcome distribution:")
    print(y_test.value_counts())

    return (
        X_goals_train, X_goals_test,
        X_xg_train, X_xg_test,
        y_train, y_test
    )
