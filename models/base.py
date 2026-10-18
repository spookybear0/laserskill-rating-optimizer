from abc import ABC, abstractmethod
from laserforce_ranking.models import SM5Game
from typing import DefaultDict, Tuple

class BaseModel(ABC):
    # dict of player ratings {id: rating}, player id to rating object
    # default is base rating
    players: DefaultDict[str, type]

    @abstractmethod
    def rate(self, game: SM5Game) -> None:
        """
        Abstract method to rate a game and update player ratings based on the outcome of the game.
        """
        pass

    @abstractmethod
    def predict(self, game: SM5Game) -> Tuple[float, float]:
        """
        Abstract method to predict the outcome of a game based on player ratings.

        Returns a win probability for each team as a tuple (team1_win_prob, team2_win_prob).
        """
        pass


class ControlModel(BaseModel):
    def rate(self, game: SM5Game) -> None:
        pass # control model does not update ratings, it is used as a baseline for comparison

    def predict(self, game: SM5Game) -> Tuple[float, float]:
        # control model predicts a 50/50 chance for each team
        return (0.5, 0.5)