"""
NHL Game Prediction Model

A machine learning system for predicting NHL game outcomes
based on team statistics and historical performance.
"""

__version__ = "1.0.0"

from .data_fetcher import NHLDataFetcher
from .preprocessing import FeatureEngineer
from .model import NHLPredictor

__all__ = ["NHLDataFetcher", "FeatureEngineer", "NHLPredictor"]
