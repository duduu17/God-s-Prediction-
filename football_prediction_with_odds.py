"""
Extended Football Prediction Script
=================================

This module extends the simple match prediction example by incorporating
match data from multiple major European leagues and adding betting odds
information.  Many gambling companies use bookmakers' odds as a key
predictor of match outcomes because they reflect the collective wisdom of
punters and market makers.  The `football-data.co.uk` archive provides
season‑by‑season CSV files for leagues across Europe, including the
Premier League (E0), La Liga (SP1), Serie A (I1), Bundesliga (D1) and
Ligue 1 (F1), with numerous statistical columns and bookmaker odds.

The functions defined here demonstrate how to:

* Programmatically download multiple seasons of data for the selected
  leagues (if network access permits),
* Parse and clean the data,
* Convert bookmaker odds into implied probabilities, and
* Train a random forest classifier using both match statistics and
  betting odds to predict home wins.

Usage:

```
python football_prediction_with_odds.py --seasons 2122 2223 --leagues E0 SP1 I1 D1 F1
```

This will attempt to download the 2021–22 and 2022–23 seasons for the
five major leagues, train a model and print its evaluation.  Note that
the `football-data.co.uk` server may block automated downloads; if so,
the user will need to download the CSV files manually and place them in
a local directory for ingestion.

References
----------
* The `football-data.co.uk` notes that each match file includes full time
  results, half time results, goals, shots, shots on target, fouls,
  corners, cards and betting odds from various bookmakers.  This rich
  information can improve predictive models but must be used ethically.
* The original Premier League dataset we used earlier contains similar
  match statistics【515441760337381†L265-L280】, but no betting odds.  Betting odds are added here to
  emulate the data sources used by gambling companies.
* To ensure reproducibility, this module uses only open data and avoids
  any proprietary APIs.
"""

import argparse
import os
import pandas as pd
import numpy as np
import requests
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


def fetch_csv(url: str, dest: str) -> bool:
    """Download a CSV file from a URL to the given destination path.

    Returns True on success, False on failure (e.g. HTTP 403).
    """
    try:
        r = requests.get(url, timeout=30)
        if r.status_code == 200:
            with open(dest, "wb") as f:
                f.write(r.content)
            return True
        else:
            print(f"Failed to fetch {url} (status {r.status_code})")
            return False
    except Exception as e:
        print(f"Error fetching {url}: {e}")
        return False


def download_league_season(league: str, season: str, out_dir: str) -> str:
    """Attempt to download a specific league/season CSV from football-data.co.uk.

    Parameters
    ----------
    league : str
        League code (e.g. 'E0' for Premier League, 'SP1' for La Liga).
    season : str
        Season code (e.g. '2324' for 2023/24, '2223' for 2022/23).
    out_dir : str
        Directory to save the CSV.

    Returns
    -------
    str
        Path to the downloaded file, or an empty string if download failed.
    """
    url = f"https://www.football-data.co.uk/mmz4281/{season}/{league}.csv"
    filename = f"{league}_{season}.csv"
    dest = os.path.join(out_dir, filename)
    if os.path.exists(dest):
        return dest
    ok = fetch_csv(url, dest)
    return dest if ok else ""


def load_and_clean(files: list) -> pd.DataFrame:
    """Load multiple football-data CSV files and return a unified DataFrame.

    Only a subset of columns are retained: team names, goals, shots, shots on
    target, fouls, corners, cards and Bet365 odds.  Odds columns may differ
    slightly across seasons; missing columns are filled with NaN.

    Returns
    -------
    pd.DataFrame
        Combined DataFrame with consistent column names.
    """
    dfs = []
    for file in files:
        try:
            df = pd.read_csv(file)
        except Exception as e:
            print(f"Cannot read {file}: {e}")
            continue
        # Keep a subset of features that are commonly present.  Many other
        # bookmakers are available but Bet365 (B365H, B365D, B365A) is
        # consistently provided.
        columns = {
            "HomeTeam": "HomeTeam",
            "AwayTeam": "AwayTeam",
            "FTR": "FullTimeResult",  # result (H/D/A)
            "FTHG": "HomeGoals",
            "FTAG": "AwayGoals",
            "HS": "HomeShots",
            "AS": "AwayShots",
            "HST": "HomeShotsOnTarget",
            "AST": "AwayShotsOnTarget",
            "HF": "HomeFouls",
            "AF": "AwayFouls",
            "HC": "HomeCorners",
            "AC": "AwayCorners",
            "HY": "HomeYellowCards",
            "AY": "AwayYellowCards",
            "HR": "HomeRedCards",
            "AR": "AwayRedCards",
            "B365H": "B365H",
            "B365D": "B365D",
            "B365A": "B365A",
        }
        # Subset to the available columns.
        existing = {k: v for k, v in columns.items() if k in df.columns}
        df = df[list(existing.keys())].rename(columns=existing)
        dfs.append(df)
    if not dfs:
        return pd.DataFrame()
    data = pd.concat(dfs, ignore_index=True)
    # Drop rows with missing result or odds.
    data = data.dropna(subset=["FullTimeResult", "B365H", "B365D", "B365A"])
    # Convert result to binary home win target.
    data["Target"] = data["FullTimeResult"].map({"H": 1, "D": 0, "A": 0})
    # Convert odds to implied probabilities and normalise.
    odds_cols = ["B365H", "B365D", "B365A"]
    for col in odds_cols:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    # Compute implied probabilities; invert odds and normalise across the row.
    inv = 1 / data[odds_cols]
    inv_sum = inv.sum(axis=1)
    implied = inv.div(inv_sum, axis=0)
    implied.columns = [c + "_prob" for c in implied.columns]
    data = pd.concat([data, implied], axis=1)
    return data


def train_model(data: pd.DataFrame) -> None:
    """Train a random forest on the combined dataset and print evaluation."""
    # Select numeric features including odds probabilities and match stats.
    feature_cols = [
        "HomeShots", "AwayShots", "HomeShotsOnTarget", "AwayShotsOnTarget",
        "HomeCorners", "AwayCorners", "HomeFouls", "AwayFouls",
        "HomeYellowCards", "AwayYellowCards", "HomeRedCards", "AwayRedCards",
        "B365H_prob", "B365D_prob", "B365A_prob",
    ]
    # Some columns may be missing in certain seasons; fill with zeros.
    for col in feature_cols:
        if col not in data.columns:
            data[col] = 0
    X = data[feature_cols].fillna(0)
    y = data["Target"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    clf = RandomForestClassifier(n_estimators=300, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print("Model evaluation (with betting odds):")
    print(classification_report(y_test, y_pred, target_names=["No Home Win", "Home Win"]))
    print(f"Accuracy: {acc:.3f}")


def main():
    parser = argparse.ArgumentParser(description="Football prediction with odds")
    parser.add_argument(
        "--seasons", nargs="+", default=["2324"],
        help="Season codes to download (e.g., 2324 for 2023/24)"
    )
    parser.add_argument(
        "--leagues", nargs="+", default=["E0", "SP1", "I1", "D1", "F1"],
        help="League codes to include (E0=England, SP1=Spain, I1=Italy, D1=Germany, F1=France)"
    )
    parser.add_argument(
        "--out", default="./data", help="Directory to store downloaded CSV files"
    )
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    files = []
    for season in args.seasons:
        for league in args.leagues:
            path = download_league_season(league, season, args.out)
            if path:
                files.append(path)
    if not files:
        print("No data files available. Please download the CSVs manually from football-data.co.uk.")
        return
    data = load_and_clean(files)
    if data.empty:
        print("Loaded data is empty. Ensure the CSVs contain the expected columns.")
        return
    train_model(data)


if __name__ == "__main__":
    main()