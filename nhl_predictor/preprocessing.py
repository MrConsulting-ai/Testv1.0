"""Feature Engineering for NHL Game Predictions."""

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .config import TEAM_STATS_FEATURES


class FeatureEngineer:
    """Transforms raw NHL data into features for prediction models."""

    def __init__(self):
        """Initialize the feature engineer."""
        self.scaler = StandardScaler()
        self.feature_columns = []
        self._fitted = False

    def create_matchup_features(
        self,
        home_stats: pd.Series,
        away_stats: pd.Series,
    ) -> dict:
        """
        Create features for a single matchup between two teams.

        Args:
            home_stats: Statistics for the home team
            away_stats: Statistics for the away team

        Returns:
            Dictionary of features for the matchup
        """
        features = {}

        # Basic stats differential
        features["goals_diff"] = (
            home_stats.get("goals_per_game", 0) -
            away_stats.get("goals_per_game", 0)
        )
        features["goals_against_diff"] = (
            away_stats.get("goals_against_per_game", 0) -
            home_stats.get("goals_against_per_game", 0)
        )

        # Points percentage comparison
        features["points_pct_diff"] = (
            home_stats.get("points_pct", 0) -
            away_stats.get("points_pct", 0)
        )

        # Home/away performance
        home_home_record = home_stats.get("home_wins", 0) / max(
            home_stats.get("home_wins", 0) +
            home_stats.get("home_losses", 0) + 1, 1
        )
        away_away_record = away_stats.get("away_wins", 0) / max(
            away_stats.get("away_wins", 0) +
            away_stats.get("away_losses", 0) + 1, 1
        )
        features["home_away_diff"] = home_home_record - away_away_record

        # Streak differential
        features["streak_diff"] = (
            home_stats.get("streak_value", 0) -
            away_stats.get("streak_value", 0)
        )

        # Goal differential comparison
        home_goal_diff = (
            home_stats.get("goals_per_game", 0) -
            home_stats.get("goals_against_per_game", 0)
        )
        away_goal_diff = (
            away_stats.get("goals_per_game", 0) -
            away_stats.get("goals_against_per_game", 0)
        )
        features["goal_diff_comparison"] = home_goal_diff - away_goal_diff

        # Recent form (L10)
        home_l10_pct = home_stats.get("l10_wins", 0) / 10 if "l10_wins" in home_stats.index else 0.5
        away_l10_pct = away_stats.get("l10_wins", 0) / 10 if "l10_wins" in away_stats.index else 0.5
        features["recent_form_diff"] = home_l10_pct - away_l10_pct

        # Absolute stats for context
        features["home_points_pct"] = home_stats.get("points_pct", 0.5)
        features["away_points_pct"] = away_stats.get("points_pct", 0.5)
        features["home_goals_per_game"] = home_stats.get("goals_per_game", 2.5)
        features["away_goals_per_game"] = away_stats.get("goals_per_game", 2.5)
        features["home_goals_against_per_game"] = home_stats.get("goals_against_per_game", 2.5)
        features["away_goals_against_per_game"] = away_stats.get("goals_against_per_game", 2.5)

        # Home ice advantage factor (constant baseline)
        features["home_ice_advantage"] = 1.0

        return features

    def prepare_training_data(
        self,
        standings: pd.DataFrame,
        games: pd.DataFrame = None,
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare training data from standings and game results.

        Args:
            standings: DataFrame with team standings
            games: Optional DataFrame with game results

        Returns:
            Tuple of (features DataFrame, target Series)
        """
        if games is not None and not games.empty:
            return self._prepare_from_games(standings, games)

        return self._generate_training_data(standings)

    def _prepare_from_games(
        self,
        standings: pd.DataFrame,
        games: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Prepare training data from actual game results."""
        features_list = []
        targets = []

        standings_dict = standings.set_index("team_id").to_dict("index")

        for _, game in games.iterrows():
            home_team = game.get("home_team")
            away_team = game.get("away_team")

            if home_team not in standings_dict or away_team not in standings_dict:
                continue

            home_stats = pd.Series(standings_dict[home_team])
            away_stats = pd.Series(standings_dict[away_team])

            features = self.create_matchup_features(home_stats, away_stats)
            features_list.append(features)

            # Target: 1 if home team wins
            targets.append(game.get("home_win", 0))

        X = pd.DataFrame(features_list)
        y = pd.Series(targets)

        self.feature_columns = X.columns.tolist()
        return X, y

    def _generate_training_data(
        self,
        standings: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Generate training data from standings (for bootstrapping)."""
        features_list = []
        targets = []

        teams = standings.set_index("team_id")
        team_ids = teams.index.tolist()

        for i, home_team in enumerate(team_ids):
            for away_team in team_ids[i + 1:]:
                home_stats = teams.loc[home_team]
                away_stats = teams.loc[away_team]

                features = self.create_matchup_features(home_stats, away_stats)
                features_list.append(features)

                # Determine winner based on adjusted points percentage
                home_strength = home_stats.get("points_pct", 0.5) * 1.05  # Home advantage
                away_strength = away_stats.get("points_pct", 0.5)
                targets.append(1 if home_strength > away_strength else 0)

                # Also add reverse matchup
                features_reverse = self.create_matchup_features(away_stats, home_stats)
                features_list.append(features_reverse)
                targets.append(1 if away_strength * 1.05 > home_strength / 1.05 else 0)

        X = pd.DataFrame(features_list)
        y = pd.Series(targets)

        self.feature_columns = X.columns.tolist()
        return X, y

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        Fit scaler and transform features.

        Args:
            X: Features DataFrame

        Returns:
            Scaled numpy array
        """
        self._fitted = True
        return self.scaler.fit_transform(X)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        Transform features using fitted scaler.

        Args:
            X: Features DataFrame

        Returns:
            Scaled numpy array
        """
        if not self._fitted:
            raise ValueError("Scaler not fitted. Call fit_transform first.")
        return self.scaler.transform(X)

    def prepare_prediction_features(
        self,
        home_stats: pd.Series,
        away_stats: pd.Series,
    ) -> pd.DataFrame:
        """
        Prepare features for a single game prediction.

        Args:
            home_stats: Home team statistics
            away_stats: Away team statistics

        Returns:
            DataFrame with features for prediction
        """
        features = self.create_matchup_features(home_stats, away_stats)
        df = pd.DataFrame([features])

        # Ensure column order matches training
        if self.feature_columns:
            for col in self.feature_columns:
                if col not in df.columns:
                    df[col] = 0
            df = df[self.feature_columns]

        return df

    def get_feature_importance_names(self) -> list:
        """Return list of feature names for importance analysis."""
        return self.feature_columns
