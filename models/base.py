from abc import ABC, abstractmethod
from typing import DefaultDict, Tuple
from data import GameData
import time
import optuna
import numpy as np

class BaseModel(ABC):
    # dict of player ratings {id: rating}, player id to rating object
    # default is base rating
    players: DefaultDict[str, type]
    train_split: Tuple[float, float, float] = (0.2, 0.6, 0.2) # warmup, train, validate split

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
    def model_performance(cls, dataset: list[GameData], trial: optuna.trial.Trial, validate: bool = False):
        """
        Abstract method to measure the performance of the rating model
        by comparing model predictions to actual results.

        Returns a performance metric (like brier skill score) across all games
        """
        pass


class ControlModel(BaseModel):
    def rate(self, game: GameData) -> None:
        pass # control model does not update ratings, it is used as a baseline for comparison

    def predict(self, game: GameData) -> Tuple[float, float]:
        # control model predicts a 50/50 chance for each team
        return (0.5, 0.5)

    @classmethod
    def model_performance(cls, dataset: list[GameData], trial: optuna.trial.Trial, validate: bool = False):
        """
        Function that measures the performance of the rating model
        by comparing model predictions to actual results.

        Returns the average brier skill score across all games in the dataset.
        """

        correct_predictions = 0

        y_true = []
        y_pred = []

        # set up model and parameters
        model = cls()

        if validate:
            # warmup on first part of training split and validate on train_split[2]%
            warmup_end = int(len(dataset) * (cls.train_split[0] + cls.train_split[1]))
            val_end = len(dataset)
        else:
            warmup_end = int(len(dataset) * cls.train_split[0])
            val_end = int(len(dataset) * (cls.train_split[0] + cls.train_split[1]))

        for i, game in enumerate(dataset[:val_end]):
            if i >= warmup_end:
                team1, team2 = game.team1_enum, game.team2_enum
                prob_team1, prob_team2 = model.predict(game)
                # find winner
                winner = game.winner # Team object

                correct = winner == team1 if prob_team1 > prob_team2 else winner == team2

                if correct:
                    correct_predictions += 1

                # use brier score to measure accuracy of prediction

                # actual_outcome is 1 if team1 wins, 0 if team2 wins, and 0.5 if draw
                if winner == team1:
                    actual_outcome = 1.0
                elif winner == team2:
                    actual_outcome = 0.0
                else:
                    actual_outcome = 0.5

                y_pred.append(prob_team1)
                y_true.append(actual_outcome)
            model.rate(game)

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        bs_model = np.mean((y_pred - y_true) ** 2)
        bs_ref = np.mean((0.5 - y_true) ** 2) # baseline

        bss = 1.0 - (bs_model / bs_ref)
        
        return bss