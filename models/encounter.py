from openskill.models.weng_lin import PlackettLuce, PlackettLuceRating, \
                                      BradleyTerryFull, BradleyTerryFullRating, \
                                      ThurstoneMostellerFull, ThurstoneMostellerFullRating
from models.openskill import OpenSkillModel
from typing import DefaultDict
from copy import deepcopy
from collections import defaultdict
from data import GameData, Encounter
import optuna
import time

def introle_to_name(role: int):
    from laserforce_ranking.models.types import IntRole
    return IntRole(role).to_role().value

# base class for the 5 openskill models
# using encounter-based rating updates
class EncounterOpenSkillModel(OpenSkillModel):
    def __init__(self, beta: float, tau: float,
                 sm5_hit_weight_mu: float, sm5_hit_weight_sigma: float,
                 sm5_hit_medic_weight_mu: float, sm5_hit_medic_weight_sigma: float,
                 sm5_missile_weight_mu: float, sm5_missile_weight_sigma: float,
                 sm5_missile_medic_weight_mu: float, sm5_missile_medic_weight_sigma: float):
        self.BETA = beta
        self.TAU = tau
        self.SM5_HIT_WEIGHT_MU = sm5_hit_weight_mu
        self.SM5_HIT_WEIGHT_SIGMA = sm5_hit_weight_sigma
        self.SM5_HIT_MEDIC_WEIGHT_MU = sm5_hit_medic_weight_mu
        self.SM5_HIT_MEDIC_WEIGHT_SIGMA = sm5_hit_medic_weight_sigma
        self.SM5_MISSILE_WEIGHT_MU = sm5_missile_weight_mu
        self.SM5_MISSILE_WEIGHT_SIGMA = sm5_missile_weight_sigma
        self.SM5_MISSILE_MEDIC_WEIGHT_MU = sm5_missile_medic_weight_mu
        self.SM5_MISSILE_MEDIC_WEIGHT_SIGMA = sm5_missile_medic_weight_sigma

        from laserforce_ranking.rating import BLANK_RATING_PER_SITE

        # entity_id: rating_dict
        self.players: DefaultDict[str, dict] = defaultdict(lambda: {
            "global": deepcopy(BLANK_RATING_PER_SITE),
        })

        self.model = self.model(beta=self.BETA, tau=self.TAU)

    def rate(self, game: GameData) -> None:
        """
        Optimized and simplifed version of the encounter-based rating update process.
        This method processes each encounter in the game, updating player ratings based
        on the outcome of each encounter and the overall game result.
        """
        from laserforce_ranking.models import Event, EventType, IntRole
        from laserforce_ranking.models import EntityType
        from laserforce_ranking.rating import BLANK_RATING_PER_SITE

        # assume the game is ranked

        # go through all events for each game
        
        def process_event(encounter: Encounter):
            if encounter.event_type in [EventType.DAMAGED_OPPONENT, EventType.DOWNED_OPPONENT]:
                hit_mu = self.SM5_HIT_WEIGHT_MU
                hit_sigma = self.SM5_HIT_WEIGHT_SIGMA
                medic_hit_mu = self.SM5_HIT_MEDIC_WEIGHT_MU
                medic_hit_sigma = self.SM5_HIT_MEDIC_WEIGHT_SIGMA
            elif encounter.event_type in [EventType.MISSILE_DAMAGE_OPPONENT, EventType.MISSILE_DOWN_OPPONENT]:
                hit_mu = self.SM5_MISSILE_WEIGHT_MU
                hit_sigma = self.SM5_MISSILE_WEIGHT_SIGMA
                medic_hit_mu = self.SM5_MISSILE_MEDIC_WEIGHT_MU
                medic_hit_sigma = self.SM5_MISSILE_MEDIC_WEIGHT_SIGMA
            else:
                return

            shooter_rating = self.players.get(encounter.shooter_id)
            if not shooter_rating:
                self.players[encounter.shooter_id] = {
                    "global": deepcopy(BLANK_RATING_PER_SITE),
                }
                shooter_rating = self.players[encounter.shooter_id]

            target_rating = self.players.get(encounter.target_id)
            if not target_rating:
                self.players[encounter.target_id] = {
                    "global": deepcopy(BLANK_RATING_PER_SITE),
                }
                target_rating = self.players[encounter.target_id]

            # global

            global_out = self.model.rate(
                [
                    [self.rating(shooter_rating["global"]["sm5"]["mu"], shooter_rating["global"]["sm5"]["sigma"])],
                    [self.rating(target_rating["global"]["sm5"]["mu"], target_rating["global"]["sm5"]["sigma"])]
                ],
                ranks=[0, 1]
            )

            # update shooter ratings

            # weights

            weight_mu = hit_mu
            weight_sigma = hit_sigma
            # medic hits are important, so give them more weight
            if encounter.target_role and IntRole(encounter.target_role) == IntRole.MEDIC:
                weight_mu = medic_hit_mu
                weight_sigma = medic_hit_sigma

            shooter_rating["global"]["sm5"].update({
                "mu": (global_out[0][0].mu - shooter_rating["global"]["sm5"]["mu"]) * weight_mu + shooter_rating["global"]["sm5"]["mu"],
                "sigma": (global_out[0][0].sigma - shooter_rating["global"]["sm5"]["sigma"]) * weight_sigma + shooter_rating["global"]["sm5"]["sigma"]
            })

            # update target ratings

            # weights

            # don't penalize medics extra just for being medic
            if encounter.target_role and IntRole(encounter.target_role) == IntRole.MEDIC:
                weight_mu = hit_mu
                weight_sigma = hit_sigma

            target_rating["global"]["sm5"].update({
                "mu": (global_out[1][0].mu - target_rating["global"]["sm5"]["mu"]) * weight_mu + target_rating["global"]["sm5"]["mu"],
                "sigma": (global_out[1][0].sigma - target_rating["global"]["sm5"]["sigma"]) * weight_sigma + target_rating["global"]["sm5"]["sigma"]
            })
            
            
            # save ratings

            self.players[encounter.shooter_id] = shooter_rating
            self.players[encounter.target_id] = target_rating
        
        for encounter in game.encounters:
            process_event(encounter)

        # rate game

        team1 = []
        team1_rating = []

        team2 = []
        team2_rating = []


        for entity_id in game.team1_ids:
            if rating := self.players.get(entity_id):
                team1.append(entity_id)
                team1_rating.append(self.rating(rating["global"]["sm5"]["mu"], rating["global"]["sm5"]["sigma"]))
            else:
                team1.append(None)
                team1_rating.append(self.rating())

        for entity_id in game.team2_ids:
            if rating := self.players.get(entity_id):
                team2.append(entity_id)
                team2_rating.append(self.rating(rating["global"]["sm5"]["mu"], rating["global"]["sm5"]["sigma"]))
            else:
                team2.append(None)
                team2_rating.append(self.rating())

        # general ratings

        if game.winner == game.team1_enum:
            ranks = [0, 1] # team 1 won, team 2 lost
        elif game.winner == game.team2_enum:
            ranks = [1, 0] # team 2 won, team 1 lost
        else:
            ranks = [0, 0] # tie
        
        team1_general_new, team2_general_new = self.model.rate([team1_rating, team2_rating], ranks=ranks)

        for entity_id, rating in zip(team1, team1_general_new):
            if entity_id is None:
                continue

            self.players[entity_id]["global"]["sm5"]["mu"] = rating.mu
            self.players[entity_id]["global"]["sm5"]["sigma"] = rating.sigma
            

        for entity_id, rating in zip(team2, team2_general_new):
            if entity_id is None:
                continue

            self.players[entity_id]["global"]["sm5"]["mu"] = rating.mu
            self.players[entity_id]["global"]["sm5"]["sigma"] = rating.sigma

        return True
    
    @classmethod
    def model_performance(
        cls, dataset: list[GameData], trial: optuna.trial.Trial
    ):
        """
        Function that measures the performance of the rating model
        by comparing model predictions to actual results.

        Returns the Brier skill score across all games in the dataset.
        """

        total_score = 0.0
        correct_predictions = 0

        # set up model and parameters

        BETA = trial.suggest_float("BETA", 0.1, 20.0)
        TAU = trial.suggest_float("TAU", 0.01, 1.0)
        SM5_HIT_WEIGHT_MU = trial.suggest_float("SM5_HIT_WEIGHT_MU", 0.01, 2.0)
        SM5_HIT_WEIGHT_SIGMA = trial.suggest_float("SM5_HIT_WEIGHT_SIGMA", 0.01, 2.0)
        SM5_HIT_MEDIC_WEIGHT_MU = trial.suggest_float("SM5_HIT_MEDIC_WEIGHT_MU", 0.01, 2.0)
        SM5_HIT_MEDIC_WEIGHT_SIGMA = trial.suggest_float("SM5_HIT_MEDIC_WEIGHT_SIGMA", 0.01, 2.0)
        SM5_MISSILE_WEIGHT_MU = trial.suggest_float("SM5_MISSILE_WEIGHT_MU", 0.01, 2.0)
        SM5_MISSILE_WEIGHT_SIGMA = trial.suggest_float("SM5_MISSILE_WEIGHT_SIGMA", 0.01, 2.0)
        SM5_MISSILE_MEDIC_WEIGHT_MU = trial.suggest_float("SM5_MISSILE_MEDIC_WEIGHT_MU", 0.01, 2.0)
        SM5_MISSILE_MEDIC_WEIGHT_SIGMA = trial.suggest_float("SM5_MISSILE_MEDIC_WEIGHT_SIGMA", 0.01, 2.0)

        model = cls(
            BETA, TAU, SM5_HIT_WEIGHT_MU, SM5_HIT_WEIGHT_SIGMA,
            SM5_HIT_MEDIC_WEIGHT_MU, SM5_HIT_MEDIC_WEIGHT_SIGMA,
            SM5_MISSILE_WEIGHT_MU, SM5_MISSILE_WEIGHT_SIGMA,
            SM5_MISSILE_MEDIC_WEIGHT_MU, SM5_MISSILE_MEDIC_WEIGHT_SIGMA
        )

        #print(f"Testing model with parameters: BETA={BETA}, TAU={TAU}, SM5_HIT_WEIGHT_MU={SM5_HIT_WEIGHT_MU}, SM5_HIT_WEIGHT_SIGMA={SM5_HIT_WEIGHT_SIGMA}, SM5_HIT_MEDIC_WEIGHT_MU={SM5_HIT_MEDIC_WEIGHT_MU}, SM5_HIT_MEDIC_WEIGHT_SIGMA={SM5_HIT_MEDIC_WEIGHT_SIGMA}, SM5_MISSILE_WEIGHT_MU={SM5_MISSILE_WEIGHT_MU}, SM5_MISSILE_WEIGHT_SIGMA={SM5_MISSILE_WEIGHT_SIGMA}, SM5_MISSILE_MEDIC_WEIGHT_MU={SM5_MISSILE_MEDIC_WEIGHT_MU}, SM5_MISSILE_MEDIC_WEIGHT_SIGMA={SM5_MISSILE_MEDIC_WEIGHT_SIGMA}")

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
                actual_outcome = 0.5 # if tie, treat as 0.5

            brier_score = (prediction[0] - actual_outcome) ** 2

            total_score += brier_score

            #print(f"Game {i}/{len(dataset)}: Prediction: {prediction}, Actual: {actual_outcome}, Brier Score: {brier_score:.4f}, Correct: {correct} ({correct_predictions/(i+1):.2%})")
            model.rate(game)
        
        #print(f"Average Brier Score: {total_score / len(dataset):.4f}, Correct Predictions: {correct_predictions}/{len(dataset)} ({correct_predictions/len(dataset)*100:.2f}%)")
        #print(f"Time taken for model_performance: {time.time() - t1:.4f} seconds")

        return 1 - (total_score / len(dataset)) / 0.25 # return brier skill score

# encounter-based PlackettLuce model
class EncounterPlackettLuceModel(EncounterOpenSkillModel):
    model = PlackettLuce
    rating = PlackettLuceRating

# encounter-based Bradley-Terry (full) model
class EncounterBradleyTerry(EncounterOpenSkillModel):
    model = BradleyTerryFull
    rating = BradleyTerryFullRating


# encounter-based Thurstone-Mosteller (full) model
class EncounterThurstoneMosteller(EncounterOpenSkillModel):
    model = ThurstoneMostellerFull
    rating = ThurstoneMostellerFullRating