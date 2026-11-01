from abc import ABC, abstractmethod
from typing import DefaultDict, Tuple
from data import GameData
import time
import optuna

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

        Returns a performance metric (like Brier skill score) across all games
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

        returns the average Brier score across all games in the dataset.
        """

        total_score = 0.0
        correct_predictions = 0

        # set up model and parameters

        model = cls()

        # loop through the sample of games and rate each game,
        # while keeping track of player's ratings
        # use what the model's learned this far to predict the outcome.

        # then compare that to the actual outcome and update the fitness score accordingly.
        # (fitness score is impacted by how far off the model's prediction was from the actual outcome)

        t1 = time.time()    

        for i, game in enumerate(dataset):
            team1, team2 = game.team1_enum, game.team2_enum
            prediction = model.predict(game) # (team1_win, team2_win)
            # find winner
            winner = game.winner # Team object

            correct = winner == team1 if prediction[0] > prediction[1] else winner == team2

            if correct:
                correct_predictions += 1

            # use brier score to measure accuracy of prediction

            # brier score = (predicted probability - actual outcome)^2

            # from team1 perspective, actual outcome is 1 if team1 wins, 0 if team2 wins

            if winner == team1:
                actual_outcome = 1.0
            elif winner == team2:
                actual_outcome = 0.0
            else:
                actual_outcome = 0.5 # tie

            brier_score = (prediction[0] - actual_outcome) ** 2

            total_score += brier_score

            model.rate(game)
        
        #print(f"Average Brier Score: {total_score / len(dataset):.4f}, Correct Predictions: {correct_predictions}/{len(dataset)} ({correct_predictions/len(dataset)*100:.2f}%)")
        #print(f"Time taken for model_performance: {time.time() - t1:.4f} seconds")

        return 1 - (total_score / len(dataset)) / 0.25 # return brier skill score