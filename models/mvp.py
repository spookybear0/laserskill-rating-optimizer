from models.base import BaseModel
from laserforce_ranking.models import SM5Game
from typing import Tuple

# rates games purely using MVP points (control)
class MVPModel(BaseModel):
    def rate(self, game: SM5Game) -> None:
        """
        Abstract method to rate a game and update player ratings based on the outcome of the game.
        """
        pass

    def predict(self, game: SM5Game) -> Tuple[float, float]:
        """
        Abstract method to predict the outcome of a game based on player ratings.

        Returns a win probability for each team as a tuple (team1_win_prob, team2_win_prob).
        """
        pass