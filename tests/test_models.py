"""
Unit tests for Pydantic models in sleeper_mcp_server.models.

Tests cover:
- Model initialization with valid data
- Validation errors with invalid data
- Field type validation
- Required vs optional fields
- Default values
- Enum validation
- Nested model validation
- JSON serialization/deserialization
- Custom validators
"""

import pytest
from pydantic import ValidationError

from sleeper_mcp_server.models import (
    ErrorResponse,
    League,
    LeagueSettings,
    LeagueStatus,
    Matchup,
    MatchupScore,
    Player,
    PlayerStats,
    PlayerStatus,
    Roster,
    RosterAnalysis,
    TradeAnalysis,
    TradeProposal,
    TrendingPlayer,
    User,
)


# ============================================================================
# Enum Tests
# ============================================================================


class TestLeagueStatus:
    """Test suite for LeagueStatus enum."""

    def test_enum_values(self):
        """Test that LeagueStatus has expected values."""
        assert LeagueStatus.PRE_DRAFT == "pre_draft"
        assert LeagueStatus.DRAFTING == "drafting"
        assert LeagueStatus.IN_SEASON == "in_season"
        assert LeagueStatus.COMPLETE == "complete"

    def test_enum_uniqueness(self):
        """Test that enum values are unique."""
        values = [
            LeagueStatus.PRE_DRAFT,
            LeagueStatus.DRAFTING,
            LeagueStatus.IN_SEASON,
            LeagueStatus.COMPLETE,
        ]
        assert len(values) == len(set(values))


class TestPlayerStatus:
    """Test suite for PlayerStatus enum."""

    def test_enum_values(self):
        """Test that PlayerStatus has expected values."""
        assert PlayerStatus.ACTIVE == "Active"
        assert PlayerStatus.INACTIVE == "Inactive"
        assert PlayerStatus.INJURED_RESERVE == "Injured Reserve"
        assert PlayerStatus.NON_FOOTBALL_INJURY == "Non Football Injury"
        assert PlayerStatus.PHYSICALLY_UNABLE_TO_PERFORM == "Physically Unable to Perform"
        assert PlayerStatus.PRACTICE_SQUAD == "Practice Squad"
        assert PlayerStatus.SUSPENDED == "Suspended"

    def test_enum_uniqueness(self):
        """Test that enum values are unique."""
        values = [
            PlayerStatus.ACTIVE,
            PlayerStatus.INACTIVE,
            PlayerStatus.INJURED_RESERVE,
            PlayerStatus.NON_FOOTBALL_INJURY,
            PlayerStatus.PHYSICALLY_UNABLE_TO_PERFORM,
            PlayerStatus.PRACTICE_SQUAD,
            PlayerStatus.SUSPENDED,
        ]
        assert len(values) == len(set(values))


# ============================================================================
# LeagueSettings Tests
# ============================================================================


class TestLeagueSettings:
    """Test suite for LeagueSettings model."""

    def test_valid_initialization(self):
        """Test LeagueSettings initialization with valid data."""
        settings = LeagueSettings(
            num_teams=12,
            playoff_teams=6,
            playoff_weeks=[15, 16, 17],
        )
        assert settings.num_teams == 12
        assert settings.playoff_teams == 6
        assert settings.playoff_weeks == [15, 16, 17]

    def test_default_values(self):
        """Test default values for optional fields."""
        settings = LeagueSettings(num_teams=10, playoff_teams=4)
        assert settings.playoff_round_type == 0
        assert settings.playoff_seed_type == 0
        assert settings.daily_waivers == 0
        assert settings.waiver_type == 0
        assert settings.waiver_clear_days == 1
        assert settings.reserve_slots == 0
        assert settings.taxi_slots == 0
        assert settings.bench_lock == 0

    def test_num_teams_validation_min(self):
        """Test num_teams validation rejects values below minimum."""
        with pytest.raises(ValidationError) as exc_info:
            LeagueSettings(num_teams=1, playoff_teams=2)
        errors = exc_info.value.errors()
        assert any("num_teams" in str(e["loc"]) for e in errors)

    def test_num_teams_validation_max(self):
        """Test num_teams validation rejects values above maximum."""
        with pytest.raises(ValidationError) as exc_info:
            LeagueSettings(num_teams=33, playoff_teams=2)
        errors = exc_info.value.errors()
        assert any("num_teams" in str(e["loc"]) for e in errors)

    def test_playoff_teams_validation_min(self):
        """Test playoff_teams validation rejects values below minimum."""
        with pytest.raises(ValidationError) as exc_info:
            LeagueSettings(num_teams=10, playoff_teams=1)
        errors = exc_info.value.errors()
        assert any("playoff_teams" in str(e["loc"]) for e in errors)

    def test_reserve_slots_validation(self):
        """Test reserve_slots validation rejects negative values."""
        with pytest.raises(ValidationError) as exc_info:
            LeagueSettings(num_teams=10, playoff_teams=4, reserve_slots=-1)
        errors = exc_info.value.errors()
        assert any("reserve_slots" in str(e["loc"]) for e in errors)

    def test_taxi_slots_validation(self):
        """Test taxi_slots validation rejects negative values."""
        with pytest.raises(ValidationError) as exc_info:
            LeagueSettings(num_teams=10, playoff_teams=4, taxi_slots=-1)
        errors = exc_info.value.errors()
        assert any("taxi_slots" in str(e["loc"]) for e in errors)

    def test_optional_fields(self):
        """Test optional fields can be None."""
        settings = LeagueSettings(num_teams=10, playoff_teams=4, playoff_weeks=None)
        assert settings.playoff_weeks is None
        assert settings.daily_waivers_last_ran is None


# ============================================================================
# League Tests
# ============================================================================


class TestLeague:
    """Test suite for League model."""

    def test_valid_initialization(self, mock_league_data):
        """Test League initialization with valid data."""
        # Add required nested settings
        mock_league_data["settings"] = {
            "num_teams": 12,
            "playoff_teams": 6,
        }
        league = League(**mock_league_data)
        assert league.league_id == "123456789"
        assert league.name == "Test League"
        assert league.season == "2024"
        assert league.status == LeagueStatus.IN_SEASON

    def test_required_fields(self):
        """Test that required fields cannot be omitted."""
        with pytest.raises(ValidationError) as exc_info:
            League()
        errors = exc_info.value.errors()
        # Check that multiple required fields are missing
        assert len(errors) > 0

    def test_name_validation_min_length(self):
        """Test name validation rejects empty strings."""
        with pytest.raises(ValidationError) as exc_info:
            League(
                league_id="123",
                name="",
                season="2024",
                status=LeagueStatus.IN_SEASON,
                settings=LeagueSettings(num_teams=10, playoff_teams=4),
                roster_positions=["QB"],
                total_rosters=10,
            )
        errors = exc_info.value.errors()
        assert any("name" in str(e["loc"]) for e in errors)

    def test_name_validation_max_length(self):
        """Test name validation rejects strings over max length."""
        with pytest.raises(ValidationError) as exc_info:
            League(
                league_id="123",
                name="x" * 101,
                season="2024",
                status=LeagueStatus.IN_SEASON,
                settings=LeagueSettings(num_teams=10, playoff_teams=4),
                roster_positions=["QB"],
                total_rosters=10,
            )
        errors = exc_info.value.errors()
        assert any("name" in str(e["loc"]) for e in errors)

    def test_season_validation_pattern(self):
        """Test season validation enforces 4-digit year format."""
        with pytest.raises(ValidationError) as exc_info:
            League(
                league_id="123",
                name="Test League",
                season="24",
                status=LeagueStatus.IN_SEASON,
                settings=LeagueSettings(num_teams=10, playoff_teams=4),
                roster_positions=["QB"],
                total_rosters=10,
            )
        errors = exc_info.value.errors()
        assert any("season" in str(e["loc"]) for e in errors)

    def test_status_enum_validation(self):
        """Test status field accepts valid enum values."""
        league = League(
            league_id="123",
            name="Test League",
            season="2024",
            status="in_season",  # String that matches enum
            settings=LeagueSettings(num_teams=10, playoff_teams=4),
            roster_positions=["QB"],
            total_rosters=10,
        )
        assert league.status == LeagueStatus.IN_SEASON

    def test_roster_positions_validation(self):
        """Test roster_positions validation rejects empty list."""
        with pytest.raises(ValidationError) as exc_info:
            League(
                league_id="123",
                name="Test League",
                season="2024",
                status=LeagueStatus.IN_SEASON,
                settings=LeagueSettings(num_teams=10, playoff_teams=4),
                roster_positions=[],
                total_rosters=10,
            )
        errors = exc_info.value.errors()
        # Custom validator raises ValueError
        assert any(e["type"] == "value_error" for e in errors)

    def test_total_rosters_validation_min(self):
        """Test total_rosters validation rejects values below minimum."""
        with pytest.raises(ValidationError) as exc_info:
            League(
                league_id="123",
                name="Test League",
                season="2024",
                status=LeagueStatus.IN_SEASON,
                settings=LeagueSettings(num_teams=10, playoff_teams=4),
                roster_positions=["QB"],
                total_rosters=1,
            )
        errors = exc_info.value.errors()
        assert any("total_rosters" in str(e["loc"]) for e in errors)

    def test_total_rosters_validation_max(self):
        """Test total_rosters validation rejects values above maximum."""
        with pytest.raises(ValidationError) as exc_info:
            League(
                league_id="123",
                name="Test League",
                season="2024",
                status=LeagueStatus.IN_SEASON,
                settings=LeagueSettings(num_teams=10, playoff_teams=4),
                roster_positions=["QB"],
                total_rosters=33,
            )
        errors = exc_info.value.errors()
        assert any("total_rosters" in str(e["loc"]) for e in errors)

    def test_default_values(self):
        """Test default values for optional fields."""
        league = League(
            league_id="123",
            name="Test League",
            season="2024",
            status=LeagueStatus.IN_SEASON,
            settings=LeagueSettings(num_teams=10, playoff_teams=4),
            roster_positions=["QB"],
            total_rosters=10,
        )
        assert league.season_type == "regular"
        assert league.sport == "nfl"
        assert league.scoring_settings == {}
        assert league.draft_id is None
        assert league.avatar is None

    def test_nested_settings_validation(self):
        """Test nested LeagueSettings validation."""
        league = League(
            league_id="123",
            name="Test League",
            season="2024",
            status=LeagueStatus.IN_SEASON,
            settings=LeagueSettings(num_teams=12, playoff_teams=6),
            roster_positions=["QB", "RB"],
            total_rosters=12,
        )
        assert isinstance(league.settings, LeagueSettings)
        assert league.settings.num_teams == 12


# ============================================================================
# User Tests
# ============================================================================


class TestUser:
    """Test suite for User model."""

    def test_valid_initialization(self):
        """Test User initialization with valid data."""
        user = User(
            user_id="user123",
            username="testuser",
            display_name="Test User",
        )
        assert user.user_id == "user123"
        assert user.username == "testuser"
        assert user.display_name == "Test User"

    def test_required_fields(self):
        """Test that required fields cannot be omitted."""
        with pytest.raises(ValidationError) as exc_info:
            User()
        errors = exc_info.value.errors()
        assert len(errors) > 0

    def test_username_validation_alphanumeric(self):
        """Test username validation accepts valid characters."""
        user = User(
            user_id="123",
            username="test_user-123",
            display_name="Test",
        )
        assert user.username == "test_user-123"

    def test_username_validation_invalid_chars(self):
        """Test username validation rejects invalid characters."""
        with pytest.raises(ValidationError) as exc_info:
            User(
                user_id="123",
                username="test@user",
                display_name="Test",
            )
        errors = exc_info.value.errors()
        assert any(e["type"] == "value_error" for e in errors)

    def test_username_min_length(self):
        """Test username validation rejects empty strings."""
        with pytest.raises(ValidationError) as exc_info:
            User(
                user_id="123",
                username="",
                display_name="Test",
            )
        errors = exc_info.value.errors()
        assert any("username" in str(e["loc"]) for e in errors)

    def test_username_max_length(self):
        """Test username validation rejects strings over max length."""
        with pytest.raises(ValidationError) as exc_info:
            User(
                user_id="123",
                username="x" * 51,
                display_name="Test",
            )
        errors = exc_info.value.errors()
        assert any("username" in str(e["loc"]) for e in errors)

    def test_display_name_min_length(self):
        """Test display_name validation rejects empty strings."""
        with pytest.raises(ValidationError) as exc_info:
            User(
                user_id="123",
                display_name="",
            )
        errors = exc_info.value.errors()
        assert any("display_name" in str(e["loc"]) for e in errors)

    def test_display_name_max_length(self):
        """Test display_name validation rejects strings over max length."""
        with pytest.raises(ValidationError) as exc_info:
            User(
                user_id="123",
                display_name="x" * 101,
            )
        errors = exc_info.value.errors()
        assert any("display_name" in str(e["loc"]) for e in errors)

    def test_optional_fields(self):
        """Test optional fields can be None."""
        user = User(
            user_id="123",
            display_name="Test",
        )
        assert user.username is None
        assert user.avatar is None
        assert user.is_owner is None

    def test_default_metadata(self):
        """Test metadata defaults to empty dict."""
        user = User(
            user_id="123",
            display_name="Test",
        )
        assert user.metadata == {}


# ============================================================================
# Player Tests
# ============================================================================


class TestPlayer:
    """Test suite for Player model."""

    def test_valid_initialization(self):
        """Test Player initialization with valid data."""
        player = Player(
            player_id="4046",
            full_name="Josh Allen",
            first_name="Josh",
            last_name="Allen",
            position="QB",
            team="BUF",
        )
        assert player.player_id == "4046"
        assert player.full_name == "Josh Allen"
        assert player.position == "QB"

    def test_required_fields(self):
        """Test that required fields cannot be omitted."""
        with pytest.raises(ValidationError) as exc_info:
            Player()
        errors = exc_info.value.errors()
        assert len(errors) > 0

    def test_full_name_min_length(self):
        """Test full_name validation rejects empty strings."""
        with pytest.raises(ValidationError) as exc_info:
            Player(
                player_id="123",
                full_name="",
                position="QB",
            )
        errors = exc_info.value.errors()
        assert any("full_name" in str(e["loc"]) for e in errors)

    def test_position_validation_fantasy_positions(self):
        """Test position validation accepts fantasy positions."""
        positions = ["QB", "RB", "WR", "TE", "K", "DEF"]
        for pos in positions:
            player = Player(
                player_id="123",
                full_name="Test Player",
                position=pos,
            )
            assert player.position == pos

    def test_position_validation_defensive_positions(self):
        """Test position validation accepts defensive positions."""
        positions = ["DL", "LB", "DB", "CB", "SS", "FS", "DE", "DT"]
        for pos in positions:
            player = Player(
                player_id="123",
                full_name="Test Player",
                position=pos,
            )
            assert player.position == pos

    def test_position_validation_unknown_position(self):
        """Test position validation allows unknown positions with warning."""
        # Unknown positions log warning but don't raise error
        player = Player(
            player_id="123",
            full_name="Test Player",
            position="UNKNOWN",
        )
        assert player.position == "UNKNOWN"

    def test_age_validation_min(self):
        """Test age validation rejects values below minimum."""
        with pytest.raises(ValidationError) as exc_info:
            Player(
                player_id="123",
                full_name="Test Player",
                position="QB",
                age=17,
            )
        errors = exc_info.value.errors()
        assert any("age" in str(e["loc"]) for e in errors)

    def test_age_validation_max(self):
        """Test age validation rejects values above maximum."""
        with pytest.raises(ValidationError) as exc_info:
            Player(
                player_id="123",
                full_name="Test Player",
                position="QB",
                age=51,
            )
        errors = exc_info.value.errors()
        assert any("age" in str(e["loc"]) for e in errors)

    def test_years_exp_validation_min(self):
        """Test years_exp validation rejects negative values."""
        with pytest.raises(ValidationError) as exc_info:
            Player(
                player_id="123",
                full_name="Test Player",
                position="QB",
                years_exp=-1,
            )
        errors = exc_info.value.errors()
        assert any("years_exp" in str(e["loc"]) for e in errors)

    def test_status_enum_validation(self):
        """Test status field accepts valid enum values."""
        player = Player(
            player_id="123",
            full_name="Test Player",
            position="QB",
            status=PlayerStatus.ACTIVE,
        )
        assert player.status == PlayerStatus.ACTIVE

    def test_optional_fields(self):
        """Test optional fields can be None."""
        player = Player(
            player_id="123",
            full_name="Test Player",
            position="QB",
        )
        assert player.first_name is None
        assert player.last_name is None
        assert player.team is None
        assert player.status is None
        assert player.injury_status is None

    def test_default_stats(self):
        """Test stats defaults to empty dict."""
        player = Player(
            player_id="123",
            full_name="Test Player",
            position="QB",
        )
        assert player.stats == {}


# ============================================================================
# TrendingPlayer Tests
# ============================================================================


class TestTrendingPlayer:
    """Test suite for TrendingPlayer model."""

    def test_valid_initialization(self):
        """Test TrendingPlayer initialization with valid data."""
        trending = TrendingPlayer(player_id="4046", count=150)
        assert trending.player_id == "4046"
        assert trending.count == 150

    def test_required_fields(self):
        """Test that required fields cannot be omitted."""
        with pytest.raises(ValidationError) as exc_info:
            TrendingPlayer()
        errors = exc_info.value.errors()
        assert len(errors) > 0

    def test_count_validation_min(self):
        """Test count validation rejects negative values."""
        with pytest.raises(ValidationError) as exc_info:
            TrendingPlayer(player_id="123", count=-1)
        errors = exc_info.value.errors()
        assert any("count" in str(e["loc"]) for e in errors)

    def test_count_validation_zero(self):
        """Test count validation accepts zero."""
        trending = TrendingPlayer(player_id="123", count=0)
        assert trending.count == 0


# ============================================================================
# PlayerStats Tests
# ============================================================================


class TestPlayerStats:
    """Test suite for PlayerStats model."""

    def test_valid_initialization(self):
        """Test PlayerStats initialization with valid data."""
        stats = PlayerStats(
            player_id="4046",
            season="2024",
            stats={"pass_yd": 2100, "pass_td": 18},
        )
        assert stats.player_id == "4046"
        assert stats.season == "2024"
        assert stats.stats["pass_yd"] == 2100

    def test_required_fields(self):
        """Test that required fields cannot be omitted."""
        with pytest.raises(ValidationError) as exc_info:
            PlayerStats()
        errors = exc_info.value.errors()
        assert len(errors) > 0

    def test_season_validation_pattern(self):
        """Test season validation enforces 4-digit year format."""
        with pytest.raises(ValidationError) as exc_info:
            PlayerStats(
                player_id="123",
                season="24",
                stats={"pts": 100},
            )
        errors = exc_info.value.errors()
        assert any("season" in str(e["loc"]) for e in errors)

    def test_week_validation_min(self):
        """Test week validation rejects values below minimum."""
        with pytest.raises(ValidationError) as exc_info:
            PlayerStats(
                player_id="123",
                season="2024",
                week=0,
                stats={"pts": 100},
            )
        errors = exc_info.value.errors()
        assert any("week" in str(e["loc"]) for e in errors)

    def test_week_validation_max(self):
        """Test week validation rejects values above maximum."""
        with pytest.raises(ValidationError) as exc_info:
            PlayerStats(
                player_id="123",
                season="2024",
                week=19,
                stats={"pts": 100},
            )
        errors = exc_info.value.errors()
        assert any("week" in str(e["loc"]) for e in errors)

    def test_stats_validation_empty(self):
        """Test stats validation rejects empty dict."""
        with pytest.raises(ValidationError) as exc_info:
            PlayerStats(
                player_id="123",
                season="2024",
                stats={},
            )
        errors = exc_info.value.errors()
        assert any(e["type"] == "value_error" for e in errors)

    def test_default_season_type(self):
        """Test season_type defaults to 'regular'."""
        stats = PlayerStats(
            player_id="123",
            season="2024",
            stats={"pts": 100},
        )
        assert stats.season_type == "regular"


# ============================================================================
# Roster Tests
# ============================================================================


class TestRoster:
    """Test suite for Roster model."""

    def test_valid_initialization(self):
        """Test Roster initialization with valid data."""
        roster = Roster(
            roster_id=1,
            owner_id="user123",
            league_id="league123",
            players=["4046", "7564"],
            starters=["4046"],
        )
        assert roster.roster_id == 1
        assert roster.owner_id == "user123"
        assert len(roster.players) == 2

    def test_required_fields(self):
        """Test that required fields cannot be omitted."""
        with pytest.raises(ValidationError) as exc_info:
            Roster()
        errors = exc_info.value.errors()
        assert len(errors) > 0

    def test_roster_id_validation_min(self):
        """Test roster_id validation rejects values below minimum."""
        with pytest.raises(ValidationError) as exc_info:
            Roster(
                roster_id=0,
                owner_id="user123",
                league_id="league123",
            )
        errors = exc_info.value.errors()
        assert any("roster_id" in str(e["loc"]) for e in errors)

    def test_default_lists(self):
        """Test default values for list fields."""
        roster = Roster(
            roster_id=1,
            owner_id="user123",
            league_id="league123",
        )
        assert roster.players == []
        assert roster.starters == []
        assert roster.reserve == []
        assert roster.taxi == []

    def test_default_dicts(self):
        """Test default values for dict fields."""
        roster = Roster(
            roster_id=1,
            owner_id="user123",
            league_id="league123",
        )
        assert roster.settings == {}
        assert roster.metadata == {}

    def test_starters_subset_validation_warning(self):
        """Test starters validation logs warning for non-subset but doesn't fail."""
        # This should create a warning but not fail
        roster = Roster(
            roster_id=1,
            owner_id="user123",
            league_id="league123",
            players=["4046"],
            starters=["4046", "7564"],  # 7564 not in players
        )
        # Should succeed with warning
        assert roster.roster_id == 1

    def test_starters_subset_validation_empty_lists(self):
        """Test starters validation skips check for empty lists."""
        roster = Roster(
            roster_id=1,
            owner_id="user123",
            league_id="league123",
            players=[],
            starters=[],
        )
        assert roster.roster_id == 1


# ============================================================================
# Matchup Tests
# ============================================================================


class TestMatchup:
    """Test suite for Matchup model."""

    def test_valid_initialization(self):
        """Test Matchup initialization with valid data."""
        matchup = Matchup(
            matchup_id=1,
            roster_id=1,
            points=125.5,
            players=["4046", "7564"],
            starters=["4046"],
        )
        assert matchup.matchup_id == 1
        assert matchup.roster_id == 1
        assert matchup.points == 125.5

    def test_required_fields(self):
        """Test that required field roster_id cannot be omitted."""
        with pytest.raises(ValidationError) as exc_info:
            Matchup()
        errors = exc_info.value.errors()
        assert any("roster_id" in str(e["loc"]) for e in errors)

    def test_roster_id_validation_min(self):
        """Test roster_id validation rejects values below minimum."""
        with pytest.raises(ValidationError) as exc_info:
            Matchup(roster_id=0)
        errors = exc_info.value.errors()
        assert any("roster_id" in str(e["loc"]) for e in errors)

    def test_points_validation_min(self):
        """Test points validation rejects negative values."""
        with pytest.raises(ValidationError) as exc_info:
            Matchup(roster_id=1, points=-10.0)
        errors = exc_info.value.errors()
        assert any("points" in str(e["loc"]) for e in errors)

    def test_default_values(self):
        """Test default values for optional fields."""
        matchup = Matchup(roster_id=1)
        assert matchup.matchup_id is None
        assert matchup.points == 0.0
        assert matchup.points_bonus == 0.0
        assert matchup.players == []
        assert matchup.starters == []

    def test_starters_in_players_validation_success(self):
        """Test starters validation passes when starters are subset of players."""
        matchup = Matchup(
            roster_id=1,
            players=["4046", "7564", "8110"],
            starters=["4046", "7564"],
        )
        assert matchup.roster_id == 1

    def test_starters_in_players_validation_failure(self):
        """Test starters validation fails when starters not in players."""
        with pytest.raises(ValidationError) as exc_info:
            Matchup(
                roster_id=1,
                players=["4046"],
                starters=["4046", "7564"],  # 7564 not in players
            )
        errors = exc_info.value.errors()
        assert any(e["type"] == "value_error" for e in errors)

    def test_starters_validation_empty_lists(self):
        """Test starters validation skips check for empty lists."""
        matchup = Matchup(
            roster_id=1,
            players=[],
            starters=[],
        )
        assert matchup.roster_id == 1


# ============================================================================
# MatchupScore Tests
# ============================================================================


class TestMatchupScore:
    """Test suite for MatchupScore model."""

    def test_valid_initialization(self):
        """Test MatchupScore initialization with valid data."""
        score = MatchupScore(
            matchup_id=1,
            roster_id=1,
            points=125.5,
            players_points={"4046": 25.5, "7564": 18.2},
            starters_points=[25.5, 18.2],
        )
        assert score.matchup_id == 1
        assert score.roster_id == 1
        assert score.points == 125.5

    def test_required_fields(self):
        """Test that required fields cannot be omitted."""
        with pytest.raises(ValidationError) as exc_info:
            MatchupScore()
        errors = exc_info.value.errors()
        assert len(errors) > 0

    def test_roster_id_validation_min(self):
        """Test roster_id validation rejects values below minimum."""
        with pytest.raises(ValidationError) as exc_info:
            MatchupScore(
                matchup_id=1,
                roster_id=0,
                points=100.0,
                players_points={},
                starters_points=[],
            )
        errors = exc_info.value.errors()
        assert any("roster_id" in str(e["loc"]) for e in errors)

    def test_points_validation_min(self):
        """Test points validation rejects negative values."""
        with pytest.raises(ValidationError) as exc_info:
            MatchupScore(
                matchup_id=1,
                roster_id=1,
                points=-10.0,
                players_points={},
                starters_points=[],
            )
        errors = exc_info.value.errors()
        assert any("points" in str(e["loc"]) for e in errors)


# ============================================================================
# TradeProposal Tests
# ============================================================================


class TestTradeProposal:
    """Test suite for TradeProposal model."""

    def test_valid_initialization(self):
        """Test TradeProposal initialization with valid data."""
        proposal = TradeProposal(
            target_roster_id=2,
            give_players=["4046"],
            receive_players=["7564"],
            trade_value=5.5,
            confidence=0.85,
        )
        assert proposal.target_roster_id == 2
        assert len(proposal.give_players) == 1
        assert proposal.confidence == 0.85

    def test_required_fields(self):
        """Test that required fields cannot be omitted."""
        with pytest.raises(ValidationError) as exc_info:
            TradeProposal()
        errors = exc_info.value.errors()
        assert len(errors) > 0

    def test_confidence_validation_min(self):
        """Test confidence validation rejects values below minimum."""
        with pytest.raises(ValidationError) as exc_info:
            TradeProposal(
                target_roster_id=1,
                give_players=["123"],
                receive_players=["456"],
                trade_value=5.0,
                confidence=-0.1,
            )
        errors = exc_info.value.errors()
        assert any("confidence" in str(e["loc"]) for e in errors)

    def test_confidence_validation_max(self):
        """Test confidence validation rejects values above maximum."""
        with pytest.raises(ValidationError) as exc_info:
            TradeProposal(
                target_roster_id=1,
                give_players=["123"],
                receive_players=["456"],
                trade_value=5.0,
                confidence=1.1,
            )
        errors = exc_info.value.errors()
        assert any("confidence" in str(e["loc"]) for e in errors)


# ============================================================================
# TradeAnalysis Tests
# ============================================================================


class TestTradeAnalysis:
    """Test suite for TradeAnalysis model."""

    def test_valid_initialization(self):
        """Test TradeAnalysis initialization with valid data."""
        analysis = TradeAnalysis(
            roster_id=1,
            target_teams=[2, 3],
            suggested_trades=[],
            positional_needs={"QB": 8, "RB": 5},
            trade_value_analysis={"4046": 95.5},
        )
        assert analysis.roster_id == 1
        assert len(analysis.target_teams) == 2

    def test_required_fields(self):
        """Test that required fields cannot be omitted."""
        with pytest.raises(ValidationError) as exc_info:
            TradeAnalysis()
        errors = exc_info.value.errors()
        assert len(errors) > 0


# ============================================================================
# RosterAnalysis Tests
# ============================================================================


class TestRosterAnalysis:
    """Test suite for RosterAnalysis model."""

    def test_valid_initialization(self):
        """Test RosterAnalysis initialization with valid data."""
        analysis = RosterAnalysis(
            roster_id=1,
            positional_strength={"QB": 0.9, "RB": 0.6},
            weakest_positions=["RB", "TE"],
            strongest_positions=["QB", "WR"],
            overall_rating=0.75,
            recommendations=["Target RB depth"],
        )
        assert analysis.roster_id == 1
        assert analysis.overall_rating == 0.75

    def test_required_fields(self):
        """Test that required fields cannot be omitted."""
        with pytest.raises(ValidationError) as exc_info:
            RosterAnalysis()
        errors = exc_info.value.errors()
        assert len(errors) > 0

    def test_overall_rating_validation_min(self):
        """Test overall_rating validation rejects values below minimum."""
        with pytest.raises(ValidationError) as exc_info:
            RosterAnalysis(
                roster_id=1,
                positional_strength={},
                weakest_positions=[],
                strongest_positions=[],
                overall_rating=-0.1,
                recommendations=[],
            )
        errors = exc_info.value.errors()
        assert any("overall_rating" in str(e["loc"]) for e in errors)

    def test_overall_rating_validation_max(self):
        """Test overall_rating validation rejects values above maximum."""
        with pytest.raises(ValidationError) as exc_info:
            RosterAnalysis(
                roster_id=1,
                positional_strength={},
                weakest_positions=[],
                strongest_positions=[],
                overall_rating=1.1,
                recommendations=[],
            )
        errors = exc_info.value.errors()
        assert any("overall_rating" in str(e["loc"]) for e in errors)


# ============================================================================
# ErrorResponse Tests
# ============================================================================


class TestErrorResponse:
    """Test suite for ErrorResponse model."""

    def test_valid_initialization(self):
        """Test ErrorResponse initialization with valid data."""
        error = ErrorResponse(
            error_type="ValidationError",
            message="Invalid input provided",
            suggestions=["Check your input", "Retry with valid data"],
        )
        assert error.error_type == "ValidationError"
        assert error.message == "Invalid input provided"
        assert len(error.suggestions) == 2

    def test_required_fields(self):
        """Test that required fields cannot be omitted."""
        with pytest.raises(ValidationError) as exc_info:
            ErrorResponse()
        errors = exc_info.value.errors()
        assert len(errors) > 0

    def test_optional_fields(self):
        """Test optional fields can be None."""
        error = ErrorResponse(
            error_type="Error",
            message="Something went wrong",
        )
        assert error.suggestions is None
        assert error.retry_after is None

    def test_retry_after_value(self):
        """Test retry_after field accepts integer values."""
        error = ErrorResponse(
            error_type="RateLimitError",
            message="Too many requests",
            retry_after=60,
        )
        assert error.retry_after == 60


# ============================================================================
# JSON Serialization Tests
# ============================================================================


class TestModelSerialization:
    """Test suite for model JSON serialization/deserialization."""

    def test_league_json_round_trip(self):
        """Test League model can serialize and deserialize to/from JSON."""
        league = League(
            league_id="123",
            name="Test League",
            season="2024",
            status=LeagueStatus.IN_SEASON,
            settings=LeagueSettings(num_teams=10, playoff_teams=4),
            roster_positions=["QB", "RB"],
            total_rosters=10,
        )
        # Serialize
        json_data = league.model_dump()
        # Deserialize
        league_copy = League(**json_data)
        assert league_copy.league_id == league.league_id
        assert league_copy.name == league.name

    def test_player_json_round_trip(self):
        """Test Player model can serialize and deserialize to/from JSON."""
        player = Player(
            player_id="4046",
            full_name="Josh Allen",
            position="QB",
            team="BUF",
        )
        # Serialize
        json_data = player.model_dump()
        # Deserialize
        player_copy = Player(**json_data)
        assert player_copy.player_id == player.player_id
        assert player_copy.full_name == player.full_name

    def test_roster_json_round_trip(self):
        """Test Roster model can serialize and deserialize to/from JSON."""
        roster = Roster(
            roster_id=1,
            owner_id="user123",
            league_id="league123",
            players=["4046", "7564"],
            starters=["4046"],
        )
        # Serialize
        json_data = roster.model_dump()
        # Deserialize
        roster_copy = Roster(**json_data)
        assert roster_copy.roster_id == roster.roster_id
        assert roster_copy.players == roster.players

    def test_matchup_json_round_trip(self):
        """Test Matchup model can serialize and deserialize to/from JSON."""
        matchup = Matchup(
            matchup_id=1,
            roster_id=1,
            points=125.5,
            players=["4046"],
            starters=["4046"],
        )
        # Serialize
        json_data = matchup.model_dump()
        # Deserialize
        matchup_copy = Matchup(**json_data)
        assert matchup_copy.matchup_id == matchup.matchup_id
        assert matchup_copy.points == matchup.points
