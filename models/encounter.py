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
import numpy as np

def introle_to_name(role: int):
    from laserskill.models.types import IntRole
    return IntRole(role).to_role().value

# base class for the 5 openskill models
# using encounter-based rating updates
class EncounterOpenSkillModel(OpenSkillModel):
    def __init__(self, beta: float, tau: float,
                 sm5_hit_weight_mu: float, sm5_hit_weight_sigma: float,
                 sm5_hit_medic_weight_mu: float, sm5_hit_medic_weight_sigma: float,
                 sm5_missile_weight_mu: float, sm5_missile_weight_sigma: float,
                 sm5_missile_medic_weight_mu: float, sm5_missile_medic_weight_sigma: float,
                 margin: float):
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

        self.MARGIN = margin
        self.SCORE_SCALE = 5000.0

        from laserskill.rating import BLANK_RATING_PER_SITE

        # entity_id: rating_dict
        self.players: DefaultDict[str, dict] = defaultdict(lambda: {
            "global": deepcopy(BLANK_RATING_PER_SITE),
        })

        # don't increase uncertainty for individual encounters, only for overall game result
        self.encounter_model = self.model(beta=self.BETA, tau=0, limit_sigma=True)
        # normal model for overall game result
        self.match_model = self.model(beta=self.BETA, tau=self.TAU, margin=self.MARGIN, limit_sigma=True)

    def rate(self, game: GameData) -> None:
        """
        Optimized and simplified version of the encounter-based rating update process.
        This method processes each encounter in the game, updating player ratings based
        on the outcome of each encounter and the overall game result.
        """
        from laserskill.models import EventType, IntRole
        from laserskill.rating import BLANK_RATING_PER_SITE

        def get_normalized_scores(game) -> list[float]:
            raw1 = float(game.team1_score or 0)
            raw2 = float(game.team2_score or 0)
            norm_diff = (raw1 - raw2) / self.SCORE_SCALE

            if game.winner == game.team1_enum:
                norm_diff = max(norm_diff, 0.25)
            elif game.winner == game.team2_enum:
                norm_diff = min(norm_diff, -0.25)
            else:
                return [0.0, 0.0]

            norm_diff = float(np.clip(norm_diff, -3.0, 3.0))
            return [norm_diff, 0.0] if norm_diff > 0 else [0.0, -norm_diff]

        # assume the game is ranked

        # go through all events for each game

        team1_medic_debt = 0.0
        team2_medic_debt = 0.0
        team1_set = set(game.team1_ids)
        
        for encounter in game.encounters:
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

            global_out = self.encounter_model.rate(
                [
                    [self.rating(shooter_rating["global"]["sm5"]["mu"], shooter_rating["global"]["sm5"]["sigma"])],
                    [self.rating(target_rating["global"]["sm5"]["mu"], target_rating["global"]["sm5"]["sigma"])]
                ],
                ranks=[0, 1],
            )

            is_target_medic = encounter.target_role and IntRole(encounter.target_role) == IntRole.MEDIC

            # update shooter ratings

            # weights

            weight_mu = hit_mu
            weight_sigma = hit_sigma
            # medic hits are important, so give them more weight
            if is_target_medic:
                weight_mu = medic_hit_mu
                weight_sigma = medic_hit_sigma

            shooter_delta_mu = (global_out[0][0].mu - shooter_rating["global"]["sm5"]["mu"]) * weight_mu

            shooter_rating["global"]["sm5"].update({
                "mu": shooter_rating["global"]["sm5"]["mu"] + shooter_delta_mu,
                "sigma": (global_out[0][0].sigma - shooter_rating["global"]["sm5"]["sigma"]) * weight_sigma + shooter_rating["global"]["sm5"]["sigma"]
            })

            # update target ratings

            # weights

            # don't penalize medics extra just for being medic
            if is_target_medic:
                weight_mu = hit_mu
                weight_sigma = hit_sigma
            
            target_delta_mu = (global_out[1][0].mu - target_rating["global"]["sm5"]["mu"]) * hit_mu

            target_rating["global"]["sm5"].update({
                "mu": target_rating["global"]["sm5"]["mu"] + target_delta_mu,
                "sigma": (global_out[1][0].sigma - target_rating["global"]["sm5"]["sigma"]) * weight_sigma + target_rating["global"]["sm5"]["sigma"]
            })

            if is_target_medic:
                net_injected = shooter_delta_mu + target_delta_mu
                if encounter.target_id in team1_set:
                    team1_medic_debt += net_injected
                else:
                    team2_medic_debt += net_injected
            
            # save ratings

            self.players[encounter.shooter_id] = shooter_rating
            self.players[encounter.target_id] = target_rating

        # distribute each team's medic-protection debt evenly across that team's players
        valid_team1 = [pid for pid in game.team1_ids if pid in self.players]
        if team1_medic_debt != 0.0 and valid_team1:
            share1 = team1_medic_debt / len(valid_team1)
            for pid in valid_team1:
                self.players[pid]["global"]["sm5"]["mu"] -= share1

        valid_team2 = [pid for pid in game.team2_ids if pid in self.players]
        if team2_medic_debt != 0.0 and valid_team2:
            share2 = team2_medic_debt / len(valid_team2)
            for pid in valid_team2:
                self.players[pid]["global"]["sm5"]["mu"] -= share2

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
                team1_rating.append(self.rating(25, 25/3))

        for entity_id in game.team2_ids:
            if rating := self.players.get(entity_id):
                team2.append(entity_id)
                team2_rating.append(self.rating(rating["global"]["sm5"]["mu"], rating["global"]["sm5"]["sigma"]))
            else:
                team2.append(None)
                team2_rating.append(self.rating(25, 25/3))

        # general ratings

        scores = get_normalized_scores(game)
        
        team1_general_new, team2_general_new = self.match_model.rate([team1_rating, team2_rating], scores=scores)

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
        cls, dataset: list[GameData], trial: optuna.trial.Trial, validate: bool = False
    ):
        """
        Function that measures the performance of the rating model
        by comparing model predictions to actual results.

        validate is a boolean that indicates whether to use the validation set or the training set for evaluation.
        if True, it will only count games in the validation set (after the warmup period) for evaluation.

        Returns the brier skill score across all games in the dataset.
        """

        y_true = []
        y_pred = []
        
        correct_predictions = 0

        # set up model and parameters
        BETA = trial.suggest_float("BETA", 0.5, 15.0, log=True)
        TAU = trial.suggest_float("TAU", 0.005, 0.5, log=True)

        # normal hit
        SM5_HIT_WEIGHT_MU = trial.suggest_float("SM5_HIT_WEIGHT_MU", 0.01, 0.35, log=True)
        SM5_HIT_WEIGHT_SIGMA = SM5_HIT_WEIGHT_MU * trial.suggest_float("SM5_HIT_SIGMA_RATIO", 0.1, 1.0, log=True)

        # medic hit multipliers
        medic_mu_mult = trial.suggest_float("SM5_HIT_MEDIC_MU_MULT", 0.5, 3.0, log=True)
        medic_sigma_mult = trial.suggest_float("SM5_HIT_MEDIC_SIGMA_MULT", 0.5, 2.0, log=True)
        SM5_HIT_MEDIC_WEIGHT_MU = SM5_HIT_WEIGHT_MU * medic_mu_mult
        SM5_HIT_MEDIC_WEIGHT_SIGMA = SM5_HIT_WEIGHT_SIGMA * medic_sigma_mult

        # missile multipliers
        missile_mu_mult = trial.suggest_float("SM5_MISSILE_MU_MULT", 1.0, 4.0, log=True)
        missile_sigma_mult = trial.suggest_float("SM5_MISSILE_SIGMA_MULT", 0.5, 2.5, log=True)
        SM5_MISSILE_WEIGHT_MU = SM5_HIT_WEIGHT_MU * missile_mu_mult
        SM5_MISSILE_WEIGHT_SIGMA = SM5_HIT_WEIGHT_SIGMA * missile_sigma_mult

        # medic missile multipliers (auto-calculated from medic and missile multipliers)
        SM5_MISSILE_MEDIC_WEIGHT_MU = SM5_HIT_WEIGHT_MU * missile_mu_mult * medic_mu_mult
        SM5_MISSILE_MEDIC_WEIGHT_SIGMA = SM5_HIT_WEIGHT_SIGMA * missile_sigma_mult * medic_sigma_mult

        MARGIN = trial.suggest_float("MARGIN", 0.1, 2.5)

        model = cls(
            BETA, TAU, SM5_HIT_WEIGHT_MU, SM5_HIT_WEIGHT_SIGMA,
            SM5_HIT_MEDIC_WEIGHT_MU, SM5_HIT_MEDIC_WEIGHT_SIGMA,
            SM5_MISSILE_WEIGHT_MU, SM5_MISSILE_WEIGHT_SIGMA,
            SM5_MISSILE_MEDIC_WEIGHT_MU, SM5_MISSILE_MEDIC_WEIGHT_SIGMA,
            MARGIN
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

        return 1.0 - (bs_model / bs_ref)

# encounter-based PlackettLuce model
class EncounterPlackettLuceModel(EncounterOpenSkillModel):
    model = PlackettLuce
    rating = PlackettLuceRating

# encounter-based Bradley-Terry (full) model
class EncounterBradleyTerryModel(EncounterOpenSkillModel):
    model = BradleyTerryFull
    rating = BradleyTerryFullRating


# encounter-based Thurstone-Mosteller (full) model
class EncounterThurstoneMostellerModel(EncounterOpenSkillModel):
    model = ThurstoneMostellerFull
    rating = ThurstoneMostellerFullRating