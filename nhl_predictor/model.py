"""NHL Game Prediction Model using XGBoost."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from xgboost import XGBClassifier

from .config import MODEL_PARAMS, MODELS_DIR
from .data_fetcher import NHLDataFetcher
from .preprocessing import FeatureEngineer


class NHLPredictor:
    """Machine learning model for predicting NHL game outcomes."""

    def __init__(self, model_params: dict = None):
        """
        Initialize the predictor.

        Args:
            model_params: Optional XGBoost parameters override
        """
        self.params = model_params or MODEL_PARAMS
        self.model = XGBClassifier(**self.params)
        self.feature_engineer = FeatureEngineer()
        self.data_fetcher = NHLDataFetcher()
        self._trained = False
        self._standings = None

    def train(
        self,
        standings: pd.DataFrame = None,
        games: pd.DataFrame = None,
        test_size: float = 0.2,
    ) -> Dict[str, float]:
        """
        Train the prediction model.

        Args:
            standings: Team standings data (fetched if not provided)
            games: Historical games data (generated if not provided)
            test_size: Fraction of data for testing

        Returns:
            Dictionary with training metrics
        """
        # Fetch standings if not provided
        if standings is None:
            print("Fetching current NHL standings...")
            standings = self.data_fetcher.get_standings()

        if standings.empty:
            raise ValueError("Could not fetch standings data")

        self._standings = standings

        # Prepare training data
        print("Preparing training features...")
        X, y = self.feature_engineer.prepare_training_data(standings, games)

        if X.empty:
            raise ValueError("No training data available")

        # Scale features
        X_scaled = self.feature_engineer.fit_transform(X)

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y,
            test_size=test_size,
            random_state=42,
            stratify=y,
        )

        # Train model
        print("Training XGBoost model...")
        self.model.fit(X_train, y_train)
        self._trained = True

        # Evaluate
        train_pred = self.model.predict(X_train)
        test_pred = self.model.predict(X_test)
        test_proba = self.model.predict_proba(X_test)[:, 1]

        # Cross-validation
        cv_scores = cross_val_score(
            self.model, X_scaled, y,
            cv=5, scoring="accuracy"
        )

        metrics = {
            "train_accuracy": accuracy_score(y_train, train_pred),
            "test_accuracy": accuracy_score(y_test, test_pred),
            "test_roc_auc": roc_auc_score(y_test, test_proba),
            "cv_accuracy_mean": cv_scores.mean(),
            "cv_accuracy_std": cv_scores.std(),
        }

        print(f"\nTraining Results:")
        print(f"  Train Accuracy: {metrics['train_accuracy']:.3f}")
        print(f"  Test Accuracy:  {metrics['test_accuracy']:.3f}")
        print(f"  Test ROC-AUC:   {metrics['test_roc_auc']:.3f}")
        print(f"  CV Accuracy:    {metrics['cv_accuracy_mean']:.3f} ± {metrics['cv_accuracy_std']:.3f}")

        return metrics

    def predict_game(
        self,
        home_team: str,
        away_team: str,
        standings: pd.DataFrame = None,
    ) -> Dict:
        """
        Predict the outcome of a single game.

        Args:
            home_team: Home team abbreviation (e.g., "TOR")
            away_team: Away team abbreviation (e.g., "BOS")
            standings: Optional standings data

        Returns:
            Prediction results dictionary
        """
        if not self._trained:
            raise ValueError("Model not trained. Call train() first.")

        standings = standings if standings is not None else self._standings

        if standings is None or standings.empty:
            standings = self.data_fetcher.get_standings()
            self._standings = standings

        # Get team stats
        home_stats = standings[standings["team_id"] == home_team]
        away_stats = standings[standings["team_id"] == away_team]

        if home_stats.empty:
            raise ValueError(f"Team not found: {home_team}")
        if away_stats.empty:
            raise ValueError(f"Team not found: {away_team}")

        home_stats = home_stats.iloc[0]
        away_stats = away_stats.iloc[0]

        # Prepare features
        features = self.feature_engineer.prepare_prediction_features(
            home_stats, away_stats
        )
        features_scaled = self.feature_engineer.transform(features)

        # Predict
        prediction = self.model.predict(features_scaled)[0]
        probabilities = self.model.predict_proba(features_scaled)[0]

        result = {
            "home_team": home_team,
            "away_team": away_team,
            "predicted_winner": home_team if prediction == 1 else away_team,
            "home_win_probability": round(probabilities[1], 3),
            "away_win_probability": round(probabilities[0], 3),
            "confidence": round(max(probabilities), 3),
            "home_team_name": home_stats.get("team_name", home_team),
            "away_team_name": away_stats.get("team_name", away_team),
        }

        return result

    def predict_schedule(
        self,
        start_date: str = None,
        end_date: str = None,
    ) -> List[Dict]:
        """
        Predict outcomes for all scheduled games.

        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)

        Returns:
            List of prediction dictionaries
        """
        schedule = self.data_fetcher.get_schedule(start_date, end_date)

        if schedule.empty:
            return []

        predictions = []
        for _, game in schedule.iterrows():
            if game.get("game_state") in ["FUT", "PRE"]:  # Future/Pregame
                try:
                    pred = self.predict_game(
                        game["home_team"],
                        game["away_team"],
                    )
                    pred["date"] = game["date"]
                    pred["game_id"] = game["game_id"]
                    predictions.append(pred)
                except ValueError as e:
                    print(f"Skipping game: {e}")

        return predictions

    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get feature importance from the trained model.

        Returns:
            DataFrame with feature names and importance scores
        """
        if not self._trained:
            raise ValueError("Model not trained.")

        feature_names = self.feature_engineer.get_feature_importance_names()
        importance = self.model.feature_importances_

        df = pd.DataFrame({
            "feature": feature_names,
            "importance": importance,
        }).sort_values("importance", ascending=False)

        return df

    def save_model(self, filename: str = "nhl_predictor.joblib"):
        """
        Save the trained model and feature engineer.

        Args:
            filename: Name of the model file
        """
        if not self._trained:
            raise ValueError("Model not trained.")

        filepath = MODELS_DIR / filename
        model_data = {
            "model": self.model,
            "feature_engineer": self.feature_engineer,
            "standings": self._standings,
        }
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")

    def load_model(self, filename: str = "nhl_predictor.joblib"):
        """
        Load a trained model.

        Args:
            filename: Name of the model file
        """
        filepath = MODELS_DIR / filename
        if not filepath.exists():
            raise FileNotFoundError(f"Model not found: {filepath}")

        model_data = joblib.load(filepath)
        self.model = model_data["model"]
        self.feature_engineer = model_data["feature_engineer"]
        self._standings = model_data.get("standings")
        self._trained = True
        print(f"Model loaded from {filepath}")

    def evaluate_predictions(
        self,
        predictions: List[Dict],
        actual_results: pd.DataFrame,
    ) -> Dict[str, float]:
        """
        Evaluate prediction accuracy against actual results.

        Args:
            predictions: List of prediction dictionaries
            actual_results: DataFrame with actual game results

        Returns:
            Evaluation metrics
        """
        correct = 0
        total = 0

        for pred in predictions:
            game_id = pred.get("game_id")
            actual = actual_results[actual_results["game_id"] == game_id]

            if actual.empty:
                continue

            actual = actual.iloc[0]
            predicted_winner = pred["predicted_winner"]

            # Determine actual winner
            if actual.get("home_score", 0) > actual.get("away_score", 0):
                actual_winner = pred["home_team"]
            else:
                actual_winner = pred["away_team"]

            if predicted_winner == actual_winner:
                correct += 1
            total += 1

        accuracy = correct / total if total > 0 else 0

        return {
            "accuracy": accuracy,
            "correct": correct,
            "total": total,
        }
