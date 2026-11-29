from models.base import BaseModel
from data import GameData
from typing import Tuple
import optuna

# rates games purely using MVP points (control)
class MVPModel(BaseModel):
    def rate(self, game: GameData) -> None:
        """
        Abstract method to rate a game and update player ratings based on the outcome of the game.
        """
        pass

    def predict(self, game: GameData) -> Tuple[float, float]:
        """
        Abstract method to predict the outcome of a game based on player ratings.

        Returns a win probability for each team as a tuple (team1_win_prob, team2_win_prob).
        """
        pass

    @classmethod
    def model_performance(cls, dataset: list[GameData], trial: optuna.trial.Trial, validate: bool = False):
        """
        Abstract method to measure the performance of the rating model
        by comparing model predictions to actual results.

        Returns a performance metric (like brier skill score) across all games
        """
        pass