"""
Football Match and Player Scoring Prediction Application
------------------------------------------------------

This script downloads an open‑source English Premier League dataset spanning
ten seasons (2010/11–2019/20) from a publicly hosted repository【515441760337381†L265-L280】.  The
dataset includes basic match statistics for every game: full‑time result,
home/away goals, shots, shots on target, corners, fouls, yellow cards and
red cards【515441760337381†L265-L280】.  These variables are strong indicators of match
performance and provide the foundation for our match outcome model.

The application implements two predictive models:

1. **Match Outcome Prediction** – A random forest classifier trained to
   predict whether the home team will win.  It uses only match statistics
   available before full time (shots, shots on target, corners, fouls and
   disciplinary records for both teams).  The model achieves a reasonable
   accuracy on unseen data (see the training report printed when the script
   runs) but cannot guarantee 90 % accuracy as football outcomes are
   inherently uncertain.

2. **Player Scoring Probability** – A simple logistic regression model
   derived from top goal scorers in the 2021–22 Premier League season.  A
   recent analysis on Medium summarised the top five scorers along with
   their goal counts【197106832914503†L45-L99】.  Using those counts and the fact that each
   Premier League team plays 38 matches per season, the model estimates
   each player’s probability of scoring in a typical match.  While this
   approach is illustrative, it should not be considered a production‑grade
   model because it lacks granular, match‑level scoring data.

The script can be executed directly as a command‑line program to train and
evaluate the models.  When run via `streamlit`, it provides an interactive
web interface for users to supply match statistics and select players for
scoring forecasts.  To run the app locally:

```bash
pip install -r requirements.txt
streamlit run football_prediction_app.py
```

Author: OpenAI Assistant
Date: 2025‑10‑19
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.linear_model import LogisticRegression
import streamlit as st
from urllib.request import urlopen

# URL to the raw CSV containing match statistics for ten Premier League seasons.
MATCH_DATA_URL = (
    "https://raw.githubusercontent.com/"
    "tara-nguyen/english-premier-league-datasets-for-10-seasons/"
    "main/epldat10seasons/epl-allseasons-matchstats.csv"
)


def load_match_data() -> pd.DataFrame:
    """Download and load the Premier League match statistics.

    Returns
    -------
    pd.DataFrame
        DataFrame with cleaned columns and numeric types for modelling.
    """
    # Read the CSV from the remote URL.  The file uses comma separation and
    # quotes around some fields; pandas handles this automatically.
    data = pd.read_csv(MATCH_DATA_URL)

    # Clean up column names: remove spaces and newline characters.
    data.columns = [col.strip().replace("\n", "").replace(" ", "") for col in data.columns]

    # Convert the result column to a binary target: 1 for home win, 0 for
    # draw or away win.  This simplifies the modelling task.
    target = data["FullTime"].map({"HomeWin": 1, "Draw": 0, "AwayWin": 0})
    data["Target"] = target

    # Select numeric features for the model.  We deliberately exclude goal
    # counts because they directly reflect the outcome; instead we use
    # indirect indicators such as shots, corners, fouls and card counts.
    numeric_features = [
        "HomeShots",
        "HomeShotsOnTarget",
        "HomeCorners",
        "HomeFouls",
        "HomeYellowCards",
        "HomeRedCards",
        "AwayShots",
        "AwayShotsOnTarget",
        "AwayCorners",
        "AwayFouls",
        "AwayYellowCards",
        "AwayRedCards",
    ]

    # Convert relevant columns to numeric types, coercing errors to NaN.
    for col in numeric_features:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    # Drop rows with missing feature values.
    data = data.dropna(subset=numeric_features + ["Target"])

    return data


def train_match_model(data: pd.DataFrame):
    """Train and return a RandomForestClassifier for predicting home wins.

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame returned by `load_match_data` with numeric features and a
        binary target column.

    Returns
    -------
    RandomForestClassifier
        Fitted model ready to make predictions.

    float
        Accuracy of the model on the test set.
    """
    features = [
        "HomeShots",
        "HomeShotsOnTarget",
        "HomeCorners",
        "HomeFouls",
        "HomeYellowCards",
        "HomeRedCards",
        "AwayShots",
        "AwayShotsOnTarget",
        "AwayCorners",
        "AwayFouls",
        "AwayYellowCards",
        "AwayRedCards",
    ]
    X = data[features]
    y = data["Target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    # Print a classification report to the console for transparency.
    print("Match Outcome Model Evaluation:")
    print(classification_report(y_test, y_pred, target_names=["No Home Win", "Home Win"]))
    print(f"Accuracy: {acc:.4f}")

    return model, acc


def prepare_player_data() -> pd.DataFrame:
    """Construct a simple player scoring dataset.

    We use the 2021–22 top scorer information from a public analysis.  The
    article lists the top five goal scorers along with their goal counts【197106832914503†L45-L99】.
    Each Premier League team plays 38 matches per season, so we derive a
    goal‑per‑match rate and assign a target label indicating whether the
    player scored in a typical match (1 if the rate exceeds zero, else 0).

    Returns
    -------
    pd.DataFrame
        DataFrame containing player names, goal counts, team names,
        estimated appearances, goal rates and binary target labels.
    """
    # Manually curated data from the article’s list of top scorers【197106832914503†L45-L99】.
    players = [
        {"Player": "Mohamed Salah", "Team": "Liverpool", "Goals": 31},
        {"Player": "Harry Kane", "Team": "Tottenham Hotspur", "Goals": 27},
        {"Player": "Cristiano Ronaldo", "Team": "Manchester United", "Goals": 24},
        {"Player": "Riyad Mahrez", "Team": "Manchester City", "Goals": 24},
        {"Player": "James Maddison", "Team": "Leicester City", "Goals": 18},
    ]

    df = pd.DataFrame(players)
    # Assume each player has 38 appearances.  While some players missed
    # matches, this simplifies the demonstration.
    df["Appearances"] = 38
    df["GoalsPerMatch"] = df["Goals"] / df["Appearances"]
    # Binary target: did the player score in a given match (goal rate > 0)?
    df["Target"] = (df["GoalsPerMatch"] > 0).astype(int)
    return df


def train_player_model(data: pd.DataFrame):
    """Train a logistic regression model to estimate scoring probability.

    Parameters
    ----------
    data : pd.DataFrame
        Player dataset from `prepare_player_data`.

    Returns
    -------
    LogisticRegression
        Fitted model.
    float
        Accuracy of the model on the (very small) training set.
    """
    X = data[["GoalsPerMatch"]]
    y = data["Target"]
    model = LogisticRegression()
    model.fit(X, y)
    y_pred = model.predict(X)
    acc = accuracy_score(y, y_pred)
    print("Player Scoring Model Evaluation:")
    print(classification_report(y, y_pred, target_names=["No Score", "Score"]))
    print(f"Accuracy: {acc:.4f}")
    return model, acc


def main():
    """Entry point for the script and Streamlit app."""
    st.title("Football Match & Player Scoring Prediction App")
    st.markdown(
        "This demo uses historical Premier League match statistics 【515441760337381†L265-L280】"
        " to predict whether the home team will win and estimates the probability that "
        "a star player scores in a match using simple goal‑rate modelling【197106832914503†L45-L99】."
    )

    # Load and train models.  Cache the results so that they are computed once.
    @st.cache_data
    def train_models():
        match_data = load_match_data()
        match_model, match_acc = train_match_model(match_data)
        player_data = prepare_player_data()
        player_model, player_acc = train_player_model(player_data)
        return match_model, match_acc, player_model, player_acc, player_data

    match_model, match_acc, player_model, player_acc, player_data = train_models()

    st.subheader("Match Outcome Prediction")
    st.markdown(
        f"The match outcome model is a random forest classifier trained on ten seasons of "
        f"Premier League matches and achieves **{match_acc:.1%}** accuracy on held‑out data."  # convert to percentage
    )

    st.write("Enter current match statistics (e.g. after 60 minutes) for the home and away teams:")
    # Collect user input for match statistics.
    cols = st.columns(2)
    with cols[0]:
        home_shots = st.number_input("Home shots", min_value=0, value=10)
        home_shots_on_target = st.number_input("Home shots on target", min_value=0, value=5)
        home_corners = st.number_input("Home corners", min_value=0, value=3)
        home_fouls = st.number_input("Home fouls", min_value=0, value=10)
        home_yellow = st.number_input("Home yellow cards", min_value=0, value=1)
        home_red = st.number_input("Home red cards", min_value=0, value=0)
    with cols[1]:
        away_shots = st.number_input("Away shots", min_value=0, value=8)
        away_shots_on_target = st.number_input("Away shots on target", min_value=0, value=4)
        away_corners = st.number_input("Away corners", min_value=0, value=4)
        away_fouls = st.number_input("Away fouls", min_value=0, value=12)
        away_yellow = st.number_input("Away yellow cards", min_value=0, value=1)
        away_red = st.number_input("Away red cards", min_value=0, value=0)

    # Prepare the feature vector and make prediction when the user clicks the button.
    if st.button("Predict Home Win Probability"):
        feature_vector = np.array(
            [
                home_shots,
                home_shots_on_target,
                home_corners,
                home_fouls,
                home_yellow,
                home_red,
                away_shots,
                away_shots_on_target,
                away_corners,
                away_fouls,
                away_yellow,
                away_red,
            ]
        ).reshape(1, -1)
        home_win_prob = match_model.predict_proba(feature_vector)[0][1]
        st.success(
            f"Predicted probability of a home win: {home_win_prob:.1%}."
        )

    st.subheader("Player Scoring Probability")
    st.markdown(
        "The scoring model uses goal‑per‑match rates from the 2021–22 season’s top "
        "scorers【197106832914503†L45-L99】 to estimate the likelihood of scoring."
    )
    player_names = player_data["Player"].tolist()
    selected_player = st.selectbox("Select a player", player_names)
    selected_row = player_data[player_data["Player"] == selected_player].iloc[0]
    # Use the logistic regression model to estimate probability.
    if st.button("Predict Scoring Probability"):
        prob = player_model.predict_proba([[selected_row["GoalsPerMatch"]]])[0][1]
        st.success(
            f"Estimated probability that {selected_player} scores in a match: {prob:.1%}."
        )


if __name__ == "__main__":
    main()