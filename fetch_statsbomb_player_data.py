"""
Script to extract per‑player metrics from StatsBomb open data.

This script demonstrates how to use the `statsbombpy` package to
download event‑level data from the StatsBomb open data repository
and aggregate it into match‑level and season‑level statistics for
individual players.  The resulting dataset can be merged with
team‑level match statistics and betting odds to build more refined
prediction models.

Usage:

    python fetch_statsbomb_player_data.py --competition_id 16 --season_id 4 --out players.csv

The example above fetches the 2018/19 UEFA Champions League (competition
ID 16, season ID 4) and writes per‑player metrics to `players.csv`.  You
can find valid competition and season IDs in the `competitions.json` file
in StatsBomb’s open data repo【782390272516143†L1-L12】.

Note: You must install the `statsbombpy` library (pip install
statsbombpy) and have an internet connection to download the data.

References:
  * StatsBomb Open Data structure: competitions, matches, events and
    lineups are available as JSON files【782390272516143†L1-L12】.  We use
    the `statsbombpy` package to access these files directly.
"""

import argparse
import pandas as pd
from statsbombpy import sb


def compute_player_metrics(events: pd.DataFrame) -> pd.DataFrame:
    """Compute per‑player metrics from an events DataFrame.

    Parameters
    ----------
    events : pandas.DataFrame
        Event‑level data returned by statsbombpy for a single match or
        multiple matches.  Must contain columns `player_name`,
        `team_name`, `type_name`, `shot_statsbomb_xg` and
        `pass_outcome_name`.

    Returns
    -------
    pandas.DataFrame
        Aggregated per‑player statistics with one row per player.
    """
    # Filter events with a player name (skip some referee events).
    df = events.dropna(subset=["player_name"]).copy()
    # Shots: count events of type "Shot".
    df["is_shot"] = (df["type_name"] == "Shot").astype(int)
    # Total passes and completed passes.
    df["is_pass"] = (df["type_name"] == "Pass").astype(int)
    df["is_pass_completed"] = (
        (df["type_name"] == "Pass") & (df["pass_outcome_name"].isna())
    ).astype(int)
    # Goals: shot outcome name "Goal".
    df["is_goal"] = (
        (df["type_name"] == "Shot") & (df["shot_outcome_name"] == "Goal")
    ).astype(int)
    # Expected goals (xG) is provided for shots only; fill NaN with 0.
    df["xg"] = df["shot_statsbomb_xg"].fillna(0)
    # Group by player and team.
    grouped = df.groupby(["team_name", "player_name"]).agg(
        shots=("is_shot", "sum"),
        goals=("is_goal", "sum"),
        passes=("is_pass", "sum"),
        completed_passes=("is_pass_completed", "sum"),
        xg=("xg", "sum"),
        minutes=("minute", "max"),
    ).reset_index()
    # Compute derived metrics
    grouped["pass_completion_rate"] = grouped["completed_passes"] / grouped["passes"].replace(0, pd.NA)
    return grouped


def main():
    parser = argparse.ArgumentParser(description="Fetch per-player metrics from StatsBomb open data")
    parser.add_argument("--competition_id", type=int, help="Competition ID (e.g., 16 for Champions League)")
    parser.add_argument("--season_id", type=int, help="Season ID (e.g., 4 for 2018/19)")
    parser.add_argument("--out", default="players.csv", help="Output CSV filename")
    args = parser.parse_args()
    # Fetch matches for the specified competition and season
    matches = sb.matches(competition_id=args.competition_id, season_id=args.season_id)
    # Loop through matches and collect events
    all_metrics = []
    for match_id in matches["match_id"]:
        events = sb.events(match_id=match_id, freeze_frame=False, include_360=False)
        metrics = compute_player_metrics(events)
        metrics["match_id"] = match_id
        all_metrics.append(metrics)
    # Concatenate and save
    if not all_metrics:
        print("No metrics computed. Check competition and season IDs.")
        return
    result = pd.concat(all_metrics, ignore_index=True)
    result.to_csv(args.out, index=False)
    print(f"Saved {len(result)} player-match rows to {args.out}")


if __name__ == "__main__":
    main()