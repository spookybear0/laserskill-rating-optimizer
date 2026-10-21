from dataclasses import dataclass
from asgiref.sync import async_to_sync
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from laserforce_ranking.models import SM5Game

@dataclass(slots=True)
class Encounter:
    time: float
    event_type: int
    shooter_id: int
    target_id: int
    target_role: int

@dataclass(slots=True)
class GameData:
    game_id: int
    site_id: int
    team1_ids: tuple
    team2_ids: tuple
    encounters: tuple
    winner: int
    team1_score: int
    team2_score: int
    team1_enum: int
    team2_enum: int

def load_game_data(game: "SM5Game") -> GameData:
    from laserforce_ranking.models import SM5Game, EntityStart, EntityType, EventType, IntRole

    entity_starts = {entity.entity_id: entity for entity in EntityStart.objects.filter(game=game, type=EntityType.PLAYER).all()}
    encounters = []
    for event in game.events.filter(
        type__in=[EventType.DAMAGED_OPPONENT, EventType.DOWNED_OPPONENT,
                   EventType.MISSILE_DAMAGE_OPPONENT, EventType.MISSILE_DOWN_OPPONENT]
    ).order_by("time").all():
        target_entity = entity_starts.get(event.entity2)
        encounters.append(Encounter(
            time=event.time,
            event_type=event.type,
            shooter_id=event.entity1,
            target_id=event.entity2,
            target_role=IntRole(target_entity.role) if target_entity else None
        ))

    teams = async_to_sync(game.get_teams)()
    
    team1_ids = tuple(entity.entity_id for entity in entity_starts.values() if entity.team.color_name == teams[0].color_name)
    team2_ids = tuple(entity.entity_id for entity in entity_starts.values() if entity.team.color_name == teams[1].color_name)

    print(f"Loaded game data for game {game.id}: team1_ids={team1_ids}, team2_ids={team2_ids}, encounters={len(encounters)}")

    return GameData(
        game_id=game.id,
        site_id=game.site.id,
        team1_ids=team1_ids,
        team2_ids=team2_ids,
        encounters=tuple(encounters),
        winner=game.winner.enum if game.winner else None,
        team1_score=teams[0].score if teams else None,
        team2_score=teams[1].score if teams else None,
        team1_enum=teams[0].enum if teams else None,
        team2_enum=teams[1].enum if teams else None
    )

def save_dataset(games: list[SM5Game], filename: str) -> None:
    import pickle
    dataset = [load_game_data(game) for game in games]
    with open(filename, 'wb') as f:
        pickle.dump(dataset, f)

def load_dataset(filename: str) -> list[GameData]:
    import pickle
    with open(filename, 'rb') as f:
        dataset = pickle.load(f)
    return dataset

"""
save_dataset(
    SM5Game.objects.filter(
        site_id="4-19",
        ranked=True,
        start_time__gte="2026-04-01",
        start_time__lte="2026-11-01"
    ).order_by("start_time"),
    "datasets/loveland_recent6m.pkl"
)

save_dataset(
    SM5Game.objects.filter(
        site_id="4-19",
        ranked=True,
    ).order_by("start_time"),
    "datasets/loveland_all.pkl"
)
"""