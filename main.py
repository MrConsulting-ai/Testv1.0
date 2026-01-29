#!/usr/bin/env python3
"""
NHL Game Prediction Model - Main Entry Point

Usage:
    python main.py train          Train the prediction model
    python main.py predict TOR BOS    Predict a single game
    python main.py schedule       Predict upcoming games
    python main.py standings      Show current standings
"""

import argparse
import sys
from datetime import datetime

from nhl_predictor import NHLDataFetcher, NHLPredictor


def train_model(args):
    """Train the prediction model."""
    print("=" * 60)
    print("NHL Game Prediction Model - Training")
    print("=" * 60)

    predictor = NHLPredictor()

    try:
        metrics = predictor.train()
        predictor.save_model()

        print("\n" + "=" * 60)
        print("Training complete! Model saved.")
        print("=" * 60)

        # Show feature importance
        print("\nTop Feature Importance:")
        importance = predictor.get_feature_importance()
        for _, row in importance.head(10).iterrows():
            print(f"  {row['feature']}: {row['importance']:.4f}")

    except Exception as e:
        print(f"Error during training: {e}")
        sys.exit(1)


def predict_game(args):
    """Predict outcome of a single game."""
    home_team = args.home_team.upper()
    away_team = args.away_team.upper()

    print(f"\nPredicting: {away_team} @ {home_team}")
    print("-" * 40)

    predictor = NHLPredictor()

    try:
        predictor.load_model()
    except FileNotFoundError:
        print("No trained model found. Training new model...")
        predictor.train()
        predictor.save_model()

    try:
        result = predictor.predict_game(home_team, away_team)

        print(f"\n{result['away_team_name']} @ {result['home_team_name']}")
        print(f"\nPredicted Winner: {result['predicted_winner']}")
        print(f"Confidence: {result['confidence'] * 100:.1f}%")
        print(f"\nWin Probabilities:")
        print(f"  {home_team} (Home): {result['home_win_probability'] * 100:.1f}%")
        print(f"  {away_team} (Away): {result['away_win_probability'] * 100:.1f}%")

    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)


def predict_schedule(args):
    """Predict upcoming games."""
    print("=" * 60)
    print("NHL Game Predictions - Upcoming Schedule")
    print("=" * 60)

    predictor = NHLPredictor()

    try:
        predictor.load_model()
    except FileNotFoundError:
        print("No trained model found. Training new model...")
        predictor.train()
        predictor.save_model()

    predictions = predictor.predict_schedule()

    if not predictions:
        print("\nNo upcoming games found.")
        return

    current_date = None
    for pred in predictions:
        game_date = pred.get("date", "Unknown")

        if game_date != current_date:
            current_date = game_date
            print(f"\n{game_date}")
            print("-" * 50)

        winner = pred["predicted_winner"]
        conf = pred["confidence"] * 100
        home_prob = pred["home_win_probability"] * 100
        away_prob = pred["away_win_probability"] * 100

        print(f"  {pred['away_team']:3s} @ {pred['home_team']:3s}  |  "
              f"Winner: {winner:3s} ({conf:.0f}%)  |  "
              f"Home: {home_prob:.0f}% Away: {away_prob:.0f}%")


def show_standings(args):
    """Display current NHL standings."""
    print("=" * 60)
    print("Current NHL Standings")
    print("=" * 60)

    fetcher = NHLDataFetcher()
    standings = fetcher.get_standings()

    if standings.empty:
        print("Could not fetch standings.")
        return

    # Group by division
    for division in standings["division"].unique():
        div_teams = standings[standings["division"] == division].sort_values(
            "points", ascending=False
        )

        print(f"\n{division}")
        print("-" * 50)
        print(f"{'Team':<25} {'GP':>4} {'W':>4} {'L':>4} {'OT':>4} {'PTS':>5} {'PCT':>6}")
        print("-" * 50)

        for _, team in div_teams.iterrows():
            print(
                f"{team['team_name']:<25} "
                f"{team['games_played']:>4} "
                f"{team['wins']:>4} "
                f"{team['losses']:>4} "
                f"{team['ot_losses']:>4} "
                f"{team['points']:>5} "
                f"{team['points_pct']:>6.3f}"
            )


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="NHL Game Prediction Model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py train              Train the model
  python main.py predict TOR BOS    Predict Toronto vs Boston
  python main.py schedule           Predict upcoming games
  python main.py standings          Show current standings

Team abbreviations: TOR, BOS, NYR, MTL, DET, CHI, etc.
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Train command
    train_parser = subparsers.add_parser("train", help="Train the prediction model")
    train_parser.set_defaults(func=train_model)

    # Predict command
    predict_parser = subparsers.add_parser("predict", help="Predict a single game")
    predict_parser.add_argument("home_team", help="Home team abbreviation (e.g., TOR)")
    predict_parser.add_argument("away_team", help="Away team abbreviation (e.g., BOS)")
    predict_parser.set_defaults(func=predict_game)

    # Schedule command
    schedule_parser = subparsers.add_parser("schedule", help="Predict upcoming games")
    schedule_parser.set_defaults(func=predict_schedule)

    # Standings command
    standings_parser = subparsers.add_parser("standings", help="Show current standings")
    standings_parser.set_defaults(func=show_standings)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    args.func(args)


if __name__ == "__main__":
    main()
