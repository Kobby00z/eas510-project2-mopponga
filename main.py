from pathlib import Path
import pandas as pd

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
