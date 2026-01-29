"""NHL Data Fetcher - Retrieves team and game data from NHL APIs."""

import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

from .config import (
    DATA_DIR,
    DEFAULT_SEASON,
    NHL_API_BASE_URL,
    NHL_STATS_API_URL,
)


class NHLDataFetcher:
    """Fetches NHL team statistics and game data from the NHL API."""

    def __init__(self, season: str = DEFAULT_SEASON):
        """
        Initialize the data fetcher.

        Args:
            season: NHL season in format YYYYYYYY (e.g., "20242025")
        """
        self.season = season
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "NHL-Predictor/1.0",
            "Accept": "application/json",
        })

    def _make_request(self, url: str, retries: int = 3) -> Optional[dict]:
        """Make an API request with retry logic."""
        for attempt in range(retries):
            try:
                response = self.session.get(url, timeout=30)
                response.raise_for_status()
                return response.json()
            except requests.RequestException as e:
                if attempt < retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                print(f"Error fetching {url}: {e}")
                return None

    def get_standings(self) -> pd.DataFrame:
        """
        Fetch current NHL standings with team statistics.

        Returns:
            DataFrame with team standings and statistics
        """
        url = f"{NHL_API_BASE_URL}/standings/now"
        data = self._make_request(url)

        if not data or "standings" not in data:
            return pd.DataFrame()

        teams = []
        for team in data["standings"]:
            team_data = {
                "team_id": team.get("teamAbbrev", {}).get("default", ""),
                "team_name": team.get("teamName", {}).get("default", ""),
                "conference": team.get("conferenceName", ""),
                "division": team.get("divisionName", ""),
                "games_played": team.get("gamesPlayed", 0),
                "wins": team.get("wins", 0),
                "losses": team.get("losses", 0),
                "ot_losses": team.get("otLosses", 0),
                "points": team.get("points", 0),
                "points_pct": team.get("pointPctg", 0),
                "goals_for": team.get("goalFor", 0),
                "goals_against": team.get("goalAgainst", 0),
                "goal_diff": team.get("goalDifferential", 0),
                "goals_per_game": team.get("goalFor", 0) / max(team.get("gamesPlayed", 1), 1),
                "goals_against_per_game": team.get("goalAgainst", 0) / max(team.get("gamesPlayed", 1), 1),
                "home_wins": team.get("homeWins", 0),
                "home_losses": team.get("homeLosses", 0),
                "home_ot_losses": team.get("homeOtLosses", 0),
                "away_wins": team.get("roadWins", 0),
                "away_losses": team.get("roadLosses", 0),
                "away_ot_losses": team.get("roadOtLosses", 0),
                "streak_code": team.get("streakCode", ""),
                "streak_count": team.get("streakCount", 0),
                "l10_wins": team.get("l10Wins", 0),
                "l10_losses": team.get("l10Losses", 0),
                "l10_ot_losses": team.get("l10OtLosses", 0),
            }
            # Calculate streak value (positive for wins, negative for losses)
            if team_data["streak_code"] == "W":
                team_data["streak_value"] = team_data["streak_count"]
            elif team_data["streak_code"] == "L":
                team_data["streak_value"] = -team_data["streak_count"]
            else:
                team_data["streak_value"] = 0

            teams.append(team_data)

        return pd.DataFrame(teams)

    def get_team_stats(self, team_abbrev: str) -> dict:
        """
        Fetch detailed statistics for a specific team.

        Args:
            team_abbrev: Team abbreviation (e.g., "TOR", "BOS")

        Returns:
            Dictionary with detailed team statistics
        """
        url = f"{NHL_API_BASE_URL}/club-stats/{team_abbrev}/now"
        data = self._make_request(url)

        if not data:
            return {}

        stats = {
            "team_id": team_abbrev,
            "faceoff_win_pct": 0,
            "powerplay_pct": 0,
            "penalty_kill_pct": 0,
            "shots_per_game": 0,
            "shots_against_per_game": 0,
            "goals_for_pct": 0,
        }

        # Extract team totals if available
        if "skaters" in data:
            skaters = data["skaters"]
            if skaters:
                total_fow = sum(s.get("faceoffWinPct", 0) * s.get("gamesPlayed", 0) for s in skaters)
                total_games = sum(s.get("gamesPlayed", 0) for s in skaters)
                if total_games > 0:
                    stats["faceoff_win_pct"] = total_fow / total_games

        return stats

    def get_schedule(self, start_date: str = None, end_date: str = None) -> pd.DataFrame:
        """
        Fetch NHL game schedule.

        Args:
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format

        Returns:
            DataFrame with scheduled games
        """
        if not start_date:
            start_date = datetime.now().strftime("%Y-%m-%d")
        if not end_date:
            end_date = (datetime.now() + timedelta(days=7)).strftime("%Y-%m-%d")

        url = f"{NHL_API_BASE_URL}/schedule/{start_date}"
        data = self._make_request(url)

        if not data or "gameWeek" not in data:
            return pd.DataFrame()

        games = []
        for day in data["gameWeek"]:
            for game in day.get("games", []):
                game_data = {
                    "game_id": game.get("id"),
                    "date": day.get("date"),
                    "home_team": game.get("homeTeam", {}).get("abbrev", ""),
                    "away_team": game.get("awayTeam", {}).get("abbrev", ""),
                    "venue": game.get("venue", {}).get("default", ""),
                    "game_type": game.get("gameType"),
                    "game_state": game.get("gameState"),
                }
                games.append(game_data)

        return pd.DataFrame(games)

    def get_game_results(self, team_abbrev: str, num_games: int = 20) -> pd.DataFrame:
        """
        Fetch recent game results for a team.

        Args:
            team_abbrev: Team abbreviation
            num_games: Number of recent games to fetch

        Returns:
            DataFrame with game results
        """
        url = f"{NHL_API_BASE_URL}/club-schedule-season/{team_abbrev}/now"
        data = self._make_request(url)

        if not data or "games" not in data:
            return pd.DataFrame()

        games = []
        for game in data["games"]:
            if game.get("gameState") == "OFF":  # Completed games
                home_team = game.get("homeTeam", {})
                away_team = game.get("awayTeam", {})
                is_home = home_team.get("abbrev") == team_abbrev

                game_data = {
                    "game_id": game.get("id"),
                    "date": game.get("gameDate"),
                    "opponent": away_team.get("abbrev") if is_home else home_team.get("abbrev"),
                    "is_home": is_home,
                    "goals_for": home_team.get("score", 0) if is_home else away_team.get("score", 0),
                    "goals_against": away_team.get("score", 0) if is_home else home_team.get("score", 0),
                    "result": "W" if (
                        (is_home and home_team.get("score", 0) > away_team.get("score", 0)) or
                        (not is_home and away_team.get("score", 0) > home_team.get("score", 0))
                    ) else "L",
                }
                games.append(game_data)

        df = pd.DataFrame(games)
        if not df.empty:
            df = df.sort_values("date", ascending=False).head(num_games)
        return df

    def get_historical_games(self, season: str = None) -> pd.DataFrame:
        """
        Fetch historical game data for model training.

        Args:
            season: Season in format YYYYYYYY

        Returns:
            DataFrame with historical game data
        """
        season = season or self.season
        # Get standings which include cumulative stats
        standings = self.get_standings()

        if standings.empty:
            return pd.DataFrame()

        # Create synthetic historical data based on current standings
        # In production, you'd want to fetch actual historical game data
        games = []
        teams = standings["team_id"].tolist()

        for i, home_team in enumerate(teams):
            for away_team in teams[i + 1:]:
                home_stats = standings[standings["team_id"] == home_team].iloc[0]
                away_stats = standings[standings["team_id"] == away_team].iloc[0]

                # Calculate expected outcome based on points percentage
                home_strength = home_stats["points_pct"] * 1.05  # Home ice advantage
                away_strength = away_stats["points_pct"]

                game = {
                    "home_team": home_team,
                    "away_team": away_team,
                    "home_points_pct": home_stats["points_pct"],
                    "away_points_pct": away_stats["points_pct"],
                    "home_goals_per_game": home_stats["goals_per_game"],
                    "away_goals_per_game": away_stats["goals_per_game"],
                    "home_goals_against_per_game": home_stats["goals_against_per_game"],
                    "away_goals_against_per_game": away_stats["goals_against_per_game"],
                    "home_wins": home_stats["wins"],
                    "away_wins": away_stats["wins"],
                    "home_streak_value": home_stats["streak_value"],
                    "away_streak_value": away_stats["streak_value"],
                    # Target: 1 if home team wins, 0 if away team wins
                    "home_win": 1 if home_strength > away_strength else 0,
                }
                games.append(game)

        return pd.DataFrame(games)

    def save_data(self, df: pd.DataFrame, filename: str):
        """Save DataFrame to CSV in data directory."""
        filepath = DATA_DIR / filename
        df.to_csv(filepath, index=False)
        print(f"Data saved to {filepath}")

    def load_data(self, filename: str) -> pd.DataFrame:
        """Load DataFrame from CSV in data directory."""
        filepath = DATA_DIR / filename
        if filepath.exists():
            return pd.read_csv(filepath)
        return pd.DataFrame()
