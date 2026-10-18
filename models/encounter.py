from openskill.models.weng_lin import PlackettLuce, PlackettLuceRating, \
                                      BradleyTerryFull, BradleyTerryFullRating, \
                                      BradleyTerryPart, BradleyTerryPartRating, \
                                      ThurstoneMostellerFull, ThurstoneMostellerFullRating, \
                                      ThurstoneMostellerPart, ThurstoneMostellerPartRating
from models.openskill import OpenSkillModel
from laserforce_ranking.models import SM5Game
from abc import ABC

# base class for the 5 openskill models
# using encounter-based rating updates
class EncounterOpenSkillModel(ABC, OpenSkillModel):
    def rate(self, game: SM5Game) -> None:
        # implement encounter based rating using self.model and self.rating
        pass

# encounter-based PlackettLuce model
class EncounterPLModel(EncounterOpenSkillModel):
    model = PlackettLuce
    rating = PlackettLuceRating

# encounter-based Bradley-Terry (full) model
class EncounterBTFull(EncounterOpenSkillModel):
    model = BradleyTerryFull
    rating = BradleyTerryFullRating

# encounter-based Bradley-Terry (partial) model
class EncounterBTPart(EncounterOpenSkillModel):
    model = BradleyTerryPart
    rating = BradleyTerryPartRating

# encounter-based Thurstone-Mosteller (full) model
class EncounterMTFull(EncounterOpenSkillModel):
    model = ThurstoneMostellerFull
    rating = ThurstoneMostellerFullRating

# encounter-based Thurstone-Mosteller (partial) model
class EncounterMTPart(EncounterOpenSkillModel):
    model = ThurstoneMostellerPart
    rating = ThurstoneMostellerPartRating