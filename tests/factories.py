"""
Factory classes for generating test data using factory_boy.

These factories provide flexible, reusable test data generation for all
Sleeper MCP Server models and API responses.
"""

from typing import Any, Dict

import factory
from factory import Factory, Faker, LazyAttribute, Sequence, SubFactory


class PlayerDataFactory(Factory):
    """Factory for player data dictionaries."""

    class Meta:
        model = dict

    player_id = Sequence(lambda n: str(4000 + n))
    first_name = Faker("first_name")
    last_name = Faker("last_name")
    full_name = LazyAttribute(lambda obj: f"{obj.first_name} {obj.last_name}")
    position = Faker("random_element", elements=["QB", "RB", "WR", "TE", "K", "DEF"])
    team = Faker(
        "random_element",
        elements=["BUF", "MIN", "KC", "SF", "DAL", "PHI", "NE", "GB", "CHI", "DET"],
    )
    # Use valid PlayerStatus enum values from models.py
    status = Faker(
        "random_element",
        elements=[
            "Active",
            "Inactive",
            "Injured Reserve",
            "Non Football Injury",
            "Physically Unable to Perform",
            "Practice Squad",
            "Suspended",
        ],
    )
    age = Faker("random_int", min=21, max=38)
    years_exp = Faker("random_int", min=0, max=15)


class LeagueDataFactory(Factory):
    """Factory for league data dictionaries."""

    class Meta:
        model = dict

    league_id = Sequence(lambda n: str(100000000 + n))
    name = Faker("catch_phrase")
    season = "2024"
    status = "in_season"
    sport = "nfl"
    total_rosters = 12
    roster_positions = [
        "QB",
        "RB",
        "RB",
        "WR",
        "WR",
        "TE",
        "FLEX",
        "K",
        "DEF",
        "BN",
        "BN",
        "BN",
        "BN",
    ]
    settings = factory.LazyFunction(
        lambda: {"num_teams": 12, "playoff_teams": 6, "waiver_type": 0}
    )
    scoring_settings = factory.LazyFunction(
        lambda: {
            "pass_yd": 0.04,
            "pass_td": 4,
            "rush_yd": 0.1,
            "rush_td": 6,
            "rec": 1,
            "rec_yd": 0.1,
            "rec_td": 6,
        }
    )


class RosterDataFactory(Factory):
    """Factory for roster data dictionaries."""

    class Meta:
        model = dict

    roster_id = Sequence(lambda n: n + 1)
    owner_id = Sequence(lambda n: f"user{n}")
    league_id = "123456789"
    players = factory.LazyFunction(lambda: ["4046", "7564", "8110"])
    starters = factory.LazyFunction(lambda: ["4046", "7564"])
    reserve = factory.LazyFunction(lambda: ["8110"])
    settings = factory.LazyFunction(
        lambda: {"wins": 5, "losses": 3, "ties": 0, "fpts": 950.5}
    )


class UserDataFactory(Factory):
    """Factory for user data dictionaries."""

    class Meta:
        model = dict

    user_id = Sequence(lambda n: f"user{n}")
    username = Faker("user_name")
    display_name = Faker("name")
    avatar = Faker("image_url")


class DraftPickFactory(Factory):
    """Factory for draft pick dictionaries."""

    class Meta:
        model = dict

    pick_no = Sequence(lambda n: n + 1)
    round = LazyAttribute(lambda obj: ((obj.pick_no - 1) // 12) + 1)
    roster_id = Sequence(lambda n: (n % 12) + 1)
    player_id = Sequence(lambda n: str(4000 + n))
    picked_by = Sequence(lambda n: f"user{(n % 12) + 1}")
    metadata = factory.LazyFunction(lambda: {"years_kept": 0, "is_keeper": False})


class MatchupDataFactory(Factory):
    """Factory for matchup data dictionaries."""

    class Meta:
        model = dict

    matchup_id = Sequence(lambda n: (n % 6) + 1)
    roster_id = Sequence(lambda n: n + 1)
    points = Faker("pyfloat", min_value=60.0, max_value=180.0, right_digits=1)
    starters = factory.LazyFunction(lambda: ["4046", "7564"])
    starters_points = factory.LazyFunction(lambda: [25.5, 18.2])
    players_points = factory.LazyFunction(lambda: {"4046": 25.5, "7564": 18.2})


class TrendingPlayerFactory(Factory):
    """Factory for trending player data dictionaries."""

    class Meta:
        model = dict

    player_id = Sequence(lambda n: str(4000 + n))
    count = Faker("random_int", min=50, max=300)


class PlayerStatsFactory(Factory):
    """Factory for player stats dictionaries."""

    class Meta:
        model = dict

    gp = Faker("random_int", min=1, max=17)
    pass_yd = Faker("random_int", min=0, max=5000)
    pass_td = Faker("random_int", min=0, max=50)
    pass_int = Faker("random_int", min=0, max=20)
    rush_yd = Faker("random_int", min=0, max=2000)
    rush_td = Faker("random_int", min=0, max=20)
    rec = Faker("random_int", min=0, max=150)
    rec_yd = Faker("random_int", min=0, max=2000)
    rec_td = Faker("random_int", min=0, max=20)
    pts_ppr = Faker("pyfloat", min_value=0.0, max_value=400.0, right_digits=1)


class TradeDataFactory(Factory):
    """Factory for trade data dictionaries."""

    class Meta:
        model = dict

    transaction_id = Sequence(lambda n: str(900000000 + n))
    type = "trade"
    status = "complete"
    roster_ids = factory.LazyFunction(lambda: [1, 2])
    adds = factory.LazyFunction(lambda: {"4046": 1, "7564": 2})
    drops = factory.LazyFunction(lambda: {"8110": 1, "9226": 2})
    draft_picks = factory.LazyFunction(lambda: [])
    created = Faker("random_int", min=1600000000, max=1700000000)


# Helper functions for creating multiple objects
def create_player_dict(player_id: str = "4046", **kwargs) -> Dict[str, Any]:
    """Create a single player data dictionary with optional overrides."""
    return PlayerDataFactory.build(player_id=player_id, **kwargs)


def create_players_dict(count: int = 2) -> Dict[str, Dict[str, Any]]:
    """Create a dictionary of player data keyed by player_id."""
    players = [PlayerDataFactory.build() for _ in range(count)]
    return {player["player_id"]: player for player in players}


def create_league_dict(**kwargs) -> Dict[str, Any]:
    """Create a league data dictionary with optional overrides."""
    return LeagueDataFactory.build(**kwargs)


def create_roster_list(count: int = 2, **kwargs) -> list:
    """Create a list of roster data dictionaries."""
    return [RosterDataFactory.build(**kwargs) for _ in range(count)]


def create_user_list(count: int = 2) -> list:
    """Create a list of user data dictionaries."""
    return [UserDataFactory.build() for _ in range(count)]


def create_draft_picks(count: int = 24) -> list:
    """Create a list of draft pick dictionaries."""
    return [DraftPickFactory.build() for _ in range(count)]


def create_matchup_list(count: int = 2, matchup_id: int = 1) -> list:
    """Create a list of matchup data dictionaries for the same matchup."""
    return [MatchupDataFactory.build(matchup_id=matchup_id) for _ in range(count)]


def create_trending_list(count: int = 10) -> list:
    """Create a list of trending player dictionaries."""
    return [TrendingPlayerFactory.build() for _ in range(count)]


def create_stats_dict(**kwargs) -> Dict[str, Any]:
    """Create a player stats dictionary with optional overrides."""
    return PlayerStatsFactory.build(**kwargs)
