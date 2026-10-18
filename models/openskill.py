from openskill.models.weng_lin import PlackettLuce, PlackettLuceRating, \
                                      BradleyTerryFull, BradleyTerryFullRating, \
                                      BradleyTerryPart, BradleyTerryPartRating, \
                                      ThurstoneMostellerFull, ThurstoneMostellerFullRating, \
                                      ThurstoneMostellerPart, ThurstoneMostellerPartRating
from models import BaseModel
from laserforce_ranking.models import SM5Game
from abc import ABC

# general model for using any openskill model
class OpenSkillModel(ABC, BaseModel):
    # openskill model
    model: type
    # openskill model rating
    rating: type

    def predict(self, game: SM5Game) -> tuple[float, float]:
        # model.predict_win(team1, team2)
        pass

# game-level PlackettLuce model
class PLModel(OpenSkillModel):
    model = PlackettLuce
    rating = PlackettLuceRating

# game-level Bradley-Terry (full) model
class BTFull(OpenSkillModel):
    model = BradleyTerryFull
    rating = BradleyTerryFullRating

# game-level Bradley-Terry (partial) model
class BTPart(OpenSkillModel):
    model = BradleyTerryPart
    rating = BradleyTerryPartRating

# game-level Thurstone-Mosteller (full) model
class MTFull(OpenSkillModel):
    model = ThurstoneMostellerFull
    rating = ThurstoneMostellerFullRating

# game-level Thurstone-Mosteller (partial) model
class MTPart(OpenSkillModel):
    model = ThurstoneMostellerPart
    rating = ThurstoneMostellerPartRating