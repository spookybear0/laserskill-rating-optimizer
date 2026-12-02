from openskill.models.weng_lin import PlackettLuce, PlackettLuceRating, \
                                      BradleyTerryFull, BradleyTerryFullRating, \
                                      BradleyTerryPart, BradleyTerryPartRating, \
                                      ThurstoneMostellerFull, ThurstoneMostellerFullRating, \
                                      ThurstoneMostellerPart, ThurstoneMostellerPartRating
from models.base import BaseModel
from data import GameData
import time
import optuna
import numpy as np

# general model for using any openskill model
class OpenSkillModel(BaseModel):
    # openskill model
    model: type
    # openskill model rating
    rating: type

    def __init__(self, beta: float, tau: float):
        from laserskill.rating import BLANK_RATING_PER_SITE
        from collections import defaultdict
        from copy import deepcopy

        self.BETA = beta
        self.TAU = tau

        # entity_id: rating_dict
        self.players: defaultdict[str, dict] = defaultdict(lambda: {
            "global": deepcopy(BLANK_RATING_PER_SITE),
        })

        self.match_model = self.model(beta=self.BETA, tau=self.TAU)

    def rate(self, game: GameData) -> None:
        team1 = []
        team2 = []

        for entity_id in game.team1_ids:
            team1.append(self.rating(
                self.players[entity_id]["global"]["sm5"]["mu"],
                self.players[entity_id]["global"]["sm5"]["sigma"]
            ))

        for entity_id in game.team2_ids:
            team2.append(self.rating(
                self.players[entity_id]["global"]["sm5"]["mu"],
                self.players[entity_id]["global"]["sm5"]["sigma"]
            ))

        # update ratings based on the game outcome
        if game.winner == game.team1_enum:
            new_ratings = self.match_model.rate([team1, team2], ranks=[0, 1])
        elif game.winner == game.team2_enum:
            new_ratings = self.match_model.rate([team1, team2], ranks=[1, 0])
        else:
            # if no winner, treat as a tie
            new_ratings = self.match_model.rate([team1, team2], ranks=[0, 0])

        # update player ratings
        for i, entity_id in enumerate(game.team1_ids):
            self.players[entity_id]["global"]["sm5"]["mu"] = new_ratings[0][i].mu
            self.players[entity_id]["global"]["sm5"]["sigma"] = new_ratings[0][i].sigma

        for i, entity_id in enumerate(game.team2_ids):
            self.players[entity_id]["global"]["sm5"]["mu"] = new_ratings[1][i].mu
            self.players[entity_id]["global"]["sm5"]["sigma"] = new_ratings[1][i].sigma

    def predict(self, game: GameData) -> tuple[float, float]:
        team1 = []
        team2 = []

        for entity_id in game.team1_ids:
            team1.append(self.rating(
                self.players[entity_id]["global"]["sm5"]["mu"],
                self.players[entity_id]["global"]["sm5"]["sigma"]
            ))

        for entity_id in game.team2_ids:
            team2.append(self.rating(
                self.players[entity_id]["global"]["sm5"]["mu"],
                self.players[entity_id]["global"]["sm5"]["sigma"]
            ))
        
        return self.match_model.predict_win([team1, team2])
    
    @classmethod
    def model_performance(
        cls, dataset: list[GameData], trial: optuna.trial.Trial, validate: bool = False
    ):
        """
        Function that measures the performance of the rating model
        by comparing model predictions to actual results.

        returns the average brier skill score across all games in the dataset.
        """

        y_true = []
        y_pred = []

        correct_predictions = 0

        # set up model and parameters

        BETA = trial.suggest_float("BETA", 0.1, 20.0, log=True)
        TAU = trial.suggest_float("TAU", 0.01, 1.0, log=True)

        model = cls(
            BETA, TAU
        )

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

# game-level PlackettLuce model
class PlackettLuceModel(OpenSkillModel):
    model = PlackettLuce
    rating = PlackettLuceRating

# game-level Bradley-Terry (full) model
class BradleyTerryModel(OpenSkillModel):
    model = BradleyTerryFull
    rating = BradleyTerryFullRating

# game-level Thurstone-Mosteller (full) model
class ThurstoneMostellerModel(OpenSkillModel):
    model = ThurstoneMostellerFull
    rating = ThurstoneMostellerFullRating