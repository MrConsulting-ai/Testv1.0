"""Configuration settings for the NHL prediction model."""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

# Ensure directories exist
DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

# NHL API configuration
NHL_API_BASE_URL = "https://api-web.nhle.com/v1"
NHL_STATS_API_URL = "https://api.nhle.com/stats/rest/en"

# Model configuration
MODEL_PARAMS = {
    "n_estimators": 100,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
}

# Features used for prediction
TEAM_STATS_FEATURES = [
    "goals_per_game",
    "goals_against_per_game",
    "shots_per_game",
    "shots_against_per_game",
    "powerplay_pct",
    "penalty_kill_pct",
    "faceoff_win_pct",
    "wins",
    "losses",
    "ot_losses",
    "points_pct",
    "home_wins",
    "home_losses",
    "away_wins",
    "away_losses",
    "goals_for_pct",
    "streak_value",
]

# Current NHL season
DEFAULT_SEASON = "20242025"
