from openskill.models.weng_lin import PlackettLuce, PlackettLuceRating, \
                                      BradleyTerryFull, BradleyTerryFullRating, \
                                      BradleyTerryPart, BradleyTerryPartRating, \
                                      ThurstoneMostellerFull, ThurstoneMostellerFullRating, \
                                      ThurstoneMostellerPart, ThurstoneMostellerPartRating
from models.base import BaseModel
from data import GameData
import time
import optuna
import math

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

        self.model = self.model(beta=self.BETA, tau=self.TAU)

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
            new_ratings = self.model.rate([team1, team2], ranks=[0, 1])
        elif game.winner == game.team2_enum:
            new_ratings = self.model.rate([team1, team2], ranks=[1, 0])
        else:
            # if no winner, treat as a tie
            new_ratings = self.model.rate([team1, team2], ranks=[0, 0])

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
        
        return self.model.predict_win([team1, team2])
    
    @classmethod
    def model_performance(
        cls, dataset: list[GameData], trial: optuna.trial.Trial
    ):
        """
        Function that measures the performance of the rating model
        by comparing model predictions to actual results.

        returns the average log loss skill score across all games in the dataset.
        """

        total_log_loss = 0.0
        correct_predictions = 0

        # set up model and parameters

        BETA = trial.suggest_float("BETA", 0.1, 20.0)
        TAU = trial.suggest_float("TAU", 0.01, 0.5)

        model = cls(
            BETA, TAU
        )

        # print params

        #print(f"Testing model with parameters: {BETA=}, {TAU=}")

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

            # use log loss to measure accuracy of prediction

            # log loss = - (actual_outcome * log(predicted_probability) + (1 - actual_outcome) * log(1 - predicted_probability))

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