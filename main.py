from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

data_folder = Path("data/raw/football_data_csv")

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


print("\nFiltering dataset to the seasons 2014-2021")
combined = combined[(combined["season"] >= 2014) & (combined["season"] <= 2021)].copy()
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
        lambda values: values.shift(1).rolling(5, min_periods=5).mean()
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
tolerance = 0.00001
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

train_mask = model_data["season"] <= 2019
test_mask = model_data["season"] >= 2020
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

print("\nEstablishing the majority class baseline:")
majority_class = y_train.value_counts().idxmax()
print("Majority class:", majority_class)
baseline_predictions = [majority_class] * len(y_test)
print("Number of baseline predictions:", len(baseline_predictions))

print("First 10 baseline predictions:")
print(baseline_predictions[:10])


print("\nEvaluating majority class baseline:")
baseline_accuracy = accuracy_score(y_test, baseline_predictions)

baseline_f1 = f1_score(y_test, baseline_predictions, average="macro", zero_division=0)

print("Baseline accuracy:", round(baseline_accuracy, 4))
print("Baseline macro F1-score:", round(baseline_f1,4))


print("\nBaseline confusion matrix:")
class_labels = ["H","D","A"]
baseline_cm = confusion_matrix(y_test, baseline_predictions, labels=class_labels)

print("Class order:", class_labels)
print(baseline_cm)



print("\nTraining logistic regression for the actual goals:")

goals_lr = Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=1000, random_state=42))])

goals_lr.fit(X_goals_train, y_train)
print("Actual goals logistic regression training complete")


print("\nGenerating the actual goals model predictions:")
goals_lr_predictions = goals_lr.predict(X_goals_test)
print("Number of predictions:", len(goals_lr_predictions))
print("first 10 predictions:")
print(goals_lr_predictions[:10])

print("\nPredicted outcome distribution:")
print(pd.Series(goals_lr_predictions).value_counts())

print("\nEvaluating actual goals logistic regression:")
goals_lr_accuracy = accuracy_score(y_test, goals_lr_predictions)

goals_lr_f1 = f1_score(y_test, goals_lr_predictions, average="macro", zero_division=0)

print("Actual goals logistic regression accuracy:", round(goals_lr_accuracy, 4))
print("Actual goals logistic regression macro f1 score:", round(goals_lr_f1, 4))

print("\nConfusion matrix for actual goals logisti regression:")
goals_lr_cm = confusion_matrix(y_test, goals_lr_predictions, labels=class_labels)
print("Class order:", class_labels)
print(goals_lr_cm)


print("\nTraining xG logistic regression model:")
xg_lr = Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=1000, random_state=42))])
xg_lr.fit(X_xg_train, y_train)
print("Expected goals logistic regression training is complete")

print("\nGenerating xG model predictions:")
xg_lr_predictions = xg_lr.predict(X_xg_test)
print("Number of predictions:", len(xg_lr_predictions))
print("First 10 preditions:")
print(xg_lr_predictions[:10])
print("\nPredicted outcome distribution:")
print(pd.Series(xg_lr_predictions).value_counts())

print("\nEvaluating xg logistic regression:")
xg_lr_accuracy = accuracy_score(y_test, xg_lr_predictions)

xg_lr_f1 = f1_score(y_test, xg_lr_predictions, average="macro",zero_division=0)
print("xG logistic regression accuracy:", round(xg_lr_accuracy,4))
print("xG logistic regression macro f1 score:", round(xg_lr_f1, 4))

print("\nExpecred goals logistic regression confusion matrix:")
xg_lr_cm = confusion_matrix(y_test, xg_lr_predictions, labels=class_labels)
print("Class order:", class_labels)
print(xg_lr_cm)

print("\nLogistic regression results comparison:")
lr_results = pd.DataFrame({"Model": ["Majority class baseline","Logistic regression for goals", "Logistic regression for xG"], "Accuracy": [baseline_accuracy, goals_lr_accuracy, xg_lr_accuracy], "Macro F1":[baseline_f1, goals_lr_f1, xg_lr_f1]})
print(lr_results.round(4).to_string(index=False))


goals_rf = RandomForestClassifier(
    n_estimators = 100,
    random_state = 42
)
goals_rf.fit(X_goals_train, y_train)
print("\nGoals random forest model trained successfully.")

####  random forest classifier predictions next
goals_rf_predictions = goals_rf.predict(X_goals_test)
print("\nGoals random forest predictions:")
print(goals_rf_predictions[:10])
print("\nNumber of predictions:")
print(len(goals_rf_predictions))
print("\nGoals random forest predictino distribution:")
print(pd.Series(goals_rf_predictions).value_counts())

goals_rf_accuracy = accuracy_score(
    y_test, goals_rf_predictions
)

goals_rf_f1 = f1_score(
    y_test, goals_rf_predictions, average="macro",zero_division=0)
print("\nGoals random forest evaluation:")
print("Accuracy:", round(goals_rf_accuracy, 4))
print("Macro F1:", round(goals_rf_f1, 4))

goals_rf_conmatrix = confusion_matrix(y_test, goals_rf_predictions, labels=class_labels)

print("\nGoals random forest confusion matrix:")
print("Class order:", class_labels)
print(goals_rf_conmatrix)


xg_rf = RandomForestClassifier(
    n_estimators = 100, random_state = 42)
xg_rf.fit(X_xg_train, y_train)
xg_rf_predictions = xg_rf.predict(X_xg_test)
print("\nxG random forest predictions:")
print(xg_rf_predictions[:10])

print("\nNumber of predictions:")
print(len(xg_rf_predictions))
print("\nxG random forest prediction distribution:")
print(pd.Series(xg_rf_predictions).value_counts())

xg_rf_accuracy = accuracy_score(y_test, xg_rf_predictions)
xg_rf_f1 = f1_score(y_test, xg_rf_predictions, average="macro", zero_division=0)
print("\nxG random forest evaluation:")
print("Accuracy:", round(xg_rf_accuracy,4))
print("Macro F1:", round(xg_rf_f1,4))

xg_rf_cm = confusion_matrix(y_test, xg_rf_predictions, labels=class_labels)
print("\nxG random forest confusion matrix:")
print("Class order:", class_labels)
print(xg_rf_cm)


rf_results = pd.DataFrame({"Model": ["Majority class baseline", "Random forest for goals", "Random forest for xG"], "Accuracy": [baseline_accuracy, goals_rf_accuracy, xg_rf_accuracy], "macro F1": [baseline_f1, goals_rf_f1, xg_rf_f1]})
print("\nRandom forest results comparison:")
print(rf_results.round(4).to_string(index=False))

final_results = pd.DataFrame({"Model": ["Majority class baseline", "Logistic regression for goals", "Logistic regression for xG", "Random forest for goals", "Random forest for xG"], "Accuracy": [baseline_accuracy, goals_lr_accuracy, xg_lr_accuracy, goals_rf_accuracy, xg_rf_accuracy], "Macro F1": [baseline_f1, goals_lr_f1, xg_lr_f1, goals_rf_f1, xg_rf_f1]})
print("\nFinal model results comparison:")
print(final_results.round(4).to_string(index=False))

lr_accuracy_improvement = (xg_lr_accuracy - goals_lr_accuracy) * 100
lr_f1_improvement = xg_lr_f1 - goals_lr_f1

rf_accuracy_improvement = (xg_rf_accuracy - goals_rf_accuracy) * 100
rf_f1_improvement = xg_rf_f1 - goals_rf_f1

print("\nPerformance improvements from using xG:")
print("\nLogistic Regression:")
print("Accuracy improvement:", round(lr_accuracy_improvement, 2), "percentage points")
print("Macro F1 improvement:", round(lr_f1_improvement, 4))

print("\nRandom forest:")
print("Accuracy improvement:", round(rf_accuracy_improvement, 2), "percentage points")
print("Macro F1 improvement:", round(rf_f1_improvement, 4))


results_folder = Path("results/full")
results_folder.mkdir(parents=True, exist_ok=True)
final_results.to_csv(
    results_folder / "model_comparison.csv", index=False)


confusion_matrices = {"baseline": baseline_cm, "goals_lr": goals_lr_cm, "xg_lr": xg_lr_cm, "goals_rf": goals_rf_conmatrix, "xg_rf": xg_rf_cm}
for model_name, matrix in confusion_matrices.items():
    matrix_df = pd.DataFrame( matrix, index=class_labels, columns=class_labels)
    matrix_df.to_csv(results_folder / f"{model_name}_confusion_matrix.csv", index_label="Actual/Predicted")



improvement_results = pd.DataFrame({
    "Algorithm": [
        "Logistic regression",
        "Random forest"
    ],
    "Accuracy improvement (percentage points)": [
        lr_accuracy_improvement,
        rf_accuracy_improvement
    ],
    "Macro F1 improvement": [ lr_f1_improvement, rf_f1_improvement ]
})

improvement_results.to_csv(
    results_folder / "xg_improvements.csv", index=False
)

print("\nxG performance improvements saved")
