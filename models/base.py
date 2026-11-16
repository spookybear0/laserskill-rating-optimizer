from abc import ABC, abstractmethod
from typing import DefaultDict, Tuple
from data import GameData
import time
import optuna
import math

class BaseModel(ABC):
    # dict of player ratings {id: rating}, player id to rating object
    # default is base rating
    players: DefaultDict[str, type]

    @abstractmethod
    def rate(self, game: GameData) -> None:
        """
        Abstract method to rate a game and update player ratings based on the outcome of the game.
        """
        pass

    @abstractmethod
    def predict(self, game: GameData) -> Tuple[float, float]:
        """
        Abstract method to predict the outcome of a game based on player ratings.

        Returns a win probability for each team as a tuple (team1_win_prob, team2_win_prob).
        """
        pass

    @classmethod
    @abstractmethod
    def model_performance(cls, dataset: list[GameData], trial: optuna.trial.Trial):
        """
        Abstract method to measure the performance of the rating model
        by comparing model predictions to actual results.

        Returns a performance metric (like log loss skill score) across all games
        """
        pass


class ControlModel(BaseModel):
    def rate(self, game: GameData) -> None:
        pass # control model does not update ratings, it is used as a baseline for comparison

    def predict(self, game: GameData) -> Tuple[float, float]:
        # control model predicts a 50/50 chance for each team
        return (0.5, 0.5)
    @classmethod
    def model_performance(cls, dataset: list[GameData], trial: optuna.trial.Trial):
        """
        Function that measures the performance of the rating model
        by comparing model predictions to actual results.

        Returns the average log loss skill score across all games in the dataset.
        """

        total_log_loss = 0.0
        correct_predictions = 0

        # set up model and parameters
        model = cls()

        t1 = time.time()

        for i, game in enumerate(dataset):
            team1, team2 = game.team1_enum, game.team2_enum
            prediction = model.predict(game)  # (team1_win, team2_win)
            # find winner
            winner = game.winner  # Team object

            correct = winner == team1 if prediction[0] > prediction[1] else winner == team2

            if correct:
                correct_predictions += 1

            # use log loss to measure accuracy of prediction
            # log loss = - (actual_outcome * log(predicted_prob) + (1 - actual_outcome) * log(1 - predicted_prob))

            if winner == team1:
                actual_outcome = [1.0, 0.0]
            elif winner == team2:
                actual_outcome = [0.0, 1.0]
            else:
                actual_outcome = [0.5, 0.5]

            eps = 1e-15
            p0 = min(max(prediction[0], eps), 1 - eps)
            p1 = min(max(prediction[1], eps), 1 - eps)

            log_loss_score = -(
                actual_outcome[0] * math.log(p0) + actual_outcome[1] * math.log(p1)
            )
            total_log_loss += log_loss_score

            model.rate(game)

        return 1 - (total_log_loss / len(dataset)) / 0.693 # return log loss skill score