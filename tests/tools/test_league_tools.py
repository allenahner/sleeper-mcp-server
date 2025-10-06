"""
Unit tests for the LeagueTools class.

Tests cover:
- get_user_leagues: User league retrieval with caching
- get_league_info: League information retrieval
- get_league_rosters: Roster data with player enrichment
- get_league_users: User/participant retrieval
- get_roster_user_mapping: Roster-to-user mapping
- get_league_draft: Draft information retrieval
- get_league_rosters_with_draft_info: Rosters with draft metadata
- API error handling
- Cache behavior
- Data transformation
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from sleeper_mcp_server.cache import CacheDataType, CacheManager
from sleeper_mcp_server.models import (
    League,
    LeagueSettings,
    LeagueStatus,
    Player,
    PlayerStatus,
    Roster,
    User,
)
from sleeper_mcp_server.sleeper_client import SleeperAPIError, SleeperClient
from sleeper_mcp_server.tools.league_tools import LeagueTools


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def mock_client():
    """Create a mocked SleeperClient."""
    return AsyncMock(spec=SleeperClient)


@pytest.fixture
def cache_manager():
    """Create a fresh CacheManager instance."""
    return CacheManager()


@pytest.fixture
def league_tools(mock_client, cache_manager):
    """Create LeagueTools instance with mocked dependencies."""
    return LeagueTools(client=mock_client, cache=cache_manager)


@pytest.fixture
def sample_user():
    """Create a sample User object."""
    return User(
        user_id="user123",
        username="testuser",
        display_name="Test User",
        avatar="avatar_id",
        is_owner=True,
        metadata={"key": "value"},
    )


@pytest.fixture
def sample_league():
    """Create a sample League object."""
    return League(
        league_id="league123",
        name="Test League",
        season="2024",
        season_type="regular",
        status=LeagueStatus.IN_SEASON,
        sport="nfl",
        total_rosters=12,
        draft_id="draft123",
        avatar="league_avatar",
        settings=LeagueSettings(
            num_teams=12,
            playoff_teams=6,
            playoff_weeks=[14, 15, 16],  # Must be a list
            daily_waivers=1,  # Must be an int
            waiver_type=2,  # Must be an int
            waiver_clear_days=2,
            reserve_slots=3,
            taxi_slots=2,
            bench_lock=0,  # Must be an int
        ),
        roster_positions=["QB", "RB", "WR", "TE", "FLEX", "K", "DEF"],
        scoring_settings={"pass_td": 4, "rush_td": 6, "rec": 1},
        metadata={},
    )


@pytest.fixture
def sample_roster():
    """Create a sample Roster object."""
    return Roster(
        roster_id=1,
        owner_id="user123",
        league_id="league123",  # Required field
        players=["4046", "7564"],
        starters=["4046"],
        reserve=["7564"],
        taxi=[],
        settings={"wins": 5, "losses": 3},
        metadata={},
    )


@pytest.fixture
def sample_player():
    """Create a sample Player object."""
    return Player(
        player_id="4046",
        first_name="Josh",
        last_name="Allen",
        full_name="Josh Allen",
        position="QB",
        team="BUF",
        status=PlayerStatus.ACTIVE,
        age=27,
        years_exp=6,
        metadata={},
    )


# ============================================================================
# Test get_user_leagues
# ============================================================================


class TestGetUserLeagues:
    """Tests for get_user_leagues method."""

    @pytest.mark.asyncio
    async def test_successful_retrieval(
        self, league_tools, mock_client, sample_user, sample_league
    ):
        """Test successful league retrieval for a user."""
        # Setup
        mock_client.get_user.return_value = sample_user
        mock_client.get_user_leagues.return_value = [sample_league]

        # Execute
        result = await league_tools.get_user_leagues("testuser", "2024")

        # Verify
        assert result["username"] == "testuser"
        assert result["user_id"] == "user123"
        assert result["season"] == "2024"
        assert len(result["leagues"]) == 1
        assert result["leagues"][0]["league_id"] == "league123"
        assert result["leagues"][0]["name"] == "Test League"
        assert result["leagues"][0]["status"] == "in_season"
        assert result["leagues"][0]["total_rosters"] == 12

        # Verify API calls
        mock_client.get_user.assert_called_once_with("testuser")
        mock_client.get_user_leagues.assert_called_once_with("user123", "2024")

    @pytest.mark.asyncio
    async def test_user_not_found(self, league_tools, mock_client):
        """Test when user is not found."""
        # Setup
        mock_client.get_user.return_value = None

        # Execute
        result = await league_tools.get_user_leagues("nonexistent", "2024")

        # Verify
        assert "error" in result
        assert "not found" in result["error"]
        assert "suggestions" in result

    @pytest.mark.asyncio
    async def test_cache_hit(self, league_tools, cache_manager, sample_user, sample_league):
        """Test cache hit behavior."""
        # Setup cached result
        cached_result = {
            "username": "testuser",
            "user_id": "user123",
            "season": "2024",
            "leagues": [{"league_id": "league123", "name": "Test League"}],
        }
        cache_key = "user_leagues:testuser:2024"
        cache_manager.set(cache_key, cached_result, CacheDataType.LEAGUE_SETTINGS)

        # Execute
        result = await league_tools.get_user_leagues("testuser", "2024")

        # Verify - should return cached result without API calls
        assert result == cached_result

    @pytest.mark.asyncio
    async def test_api_error(self, league_tools, mock_client):
        """Test handling of SleeperAPIError."""
        # Setup
        error = SleeperAPIError("API rate limited", status_code=429)
        error.retry_after = 60
        mock_client.get_user.side_effect = error

        # Execute
        result = await league_tools.get_user_leagues("testuser", "2024")

        # Verify
        assert "error" in result
        assert "rate limited" in result["error"]
        assert result["retry_after"] == 60

    @pytest.mark.asyncio
    async def test_unexpected_error(self, league_tools, mock_client):
        """Test handling of unexpected exceptions."""
        # Setup
        mock_client.get_user.side_effect = ValueError("Unexpected error")

        # Execute
        result = await league_tools.get_user_leagues("testuser", "2024")

        # Verify
        assert "error" in result
        assert "unexpected" in result["error"].lower()
        assert "suggestions" in result

    @pytest.mark.asyncio
    async def test_empty_leagues(self, league_tools, mock_client, sample_user):
        """Test user with no leagues."""
        # Setup
        mock_client.get_user.return_value = sample_user
        mock_client.get_user_leagues.return_value = []

        # Execute
        result = await league_tools.get_user_leagues("testuser", "2024")

        # Verify
        assert result["username"] == "testuser"
        assert result["leagues"] == []


# ============================================================================
# Test get_league_info
# ============================================================================


class TestGetLeagueInfo:
    """Tests for get_league_info method."""

    @pytest.mark.asyncio
    async def test_successful_retrieval(self, league_tools, mock_client, sample_league):
        """Test successful league info retrieval."""
        # Setup
        mock_client.get_league.return_value = sample_league

        # Execute
        result = await league_tools.get_league_info("league123")

        # Verify
        assert result["league_id"] == "league123"
        assert result["name"] == "Test League"
        assert result["season"] == "2024"
        assert result["status"] == "in_season"
        assert result["total_rosters"] == 12
        assert result["draft_id"] == "draft123"
        assert "settings" in result
        assert result["settings"]["num_teams"] == 12
        assert result["settings"]["playoff_teams"] == 6
        assert "roster_positions" in result
        assert "scoring_settings" in result

        mock_client.get_league.assert_called_once_with("league123")

    @pytest.mark.asyncio
    async def test_league_not_found(self, league_tools, mock_client):
        """Test when league is not found."""
        # Setup
        mock_client.get_league.return_value = None

        # Execute
        result = await league_tools.get_league_info("nonexistent")

        # Verify
        assert "error" in result
        assert "not found" in result["error"]
        assert "suggestions" in result

    @pytest.mark.asyncio
    async def test_cache_behavior(self, league_tools, cache_manager, sample_league):
        """Test caching with 24-hour TTL."""
        # Setup cached result
        cached_result = {"league_id": "league123", "name": "Cached League"}
        cache_key = "league_info:league123"
        cache_manager.set(cache_key, cached_result, CacheDataType.LEAGUE_SETTINGS)

        # Execute
        result = await league_tools.get_league_info("league123")

        # Verify - returns cached result
        assert result == cached_result

    @pytest.mark.asyncio
    async def test_api_error(self, league_tools, mock_client):
        """Test API error handling."""
        # Setup
        mock_client.get_league.side_effect = SleeperAPIError("Server error", status_code=500)

        # Execute
        result = await league_tools.get_league_info("league123")

        # Verify
        assert "error" in result
        assert "Server error" in result["error"]


# ============================================================================
# Test get_league_rosters
# ============================================================================


class TestGetLeagueRosters:
    """Tests for get_league_rosters method."""

    @pytest.mark.asyncio
    async def test_successful_retrieval(
        self, league_tools, mock_client, sample_roster, sample_user, sample_player
    ):
        """Test successful roster retrieval with enrichment."""
        # Setup
        mock_client.get_league_rosters.return_value = [sample_roster]
        mock_client.get_league_users.return_value = [sample_user]
        mock_client.get_players.return_value = {"4046": sample_player}

        # Execute
        result = await league_tools.get_league_rosters("league123")

        # Verify
        assert result["league_id"] == "league123"
        assert len(result["rosters"]) == 1

        roster = result["rosters"][0]
        assert roster["roster_id"] == 1
        assert roster["owner_id"] == "user123"
        assert roster["owner_info"]["username"] == "testuser"
        assert roster["owner_info"]["display_name"] == "Test User"
        assert roster["player_count"] == 2
        assert roster["starter_count"] == 1

        # Check player enrichment
        assert len(roster["players"]) == 2
        player = roster["players"][0]
        assert player["player_id"] == "4046"
        assert player["player_info"]["full_name"] == "Josh Allen"
        assert player["player_info"]["position"] == "QB"
        assert player["player_info"]["team"] == "BUF"

    @pytest.mark.asyncio
    async def test_no_rosters_found(self, league_tools, mock_client):
        """Test when no rosters are found."""
        # Setup
        mock_client.get_league_rosters.return_value = []

        # Execute
        result = await league_tools.get_league_rosters("league123")

        # Verify
        assert "error" in result
        assert "No rosters found" in result["error"]
        assert "suggestions" in result

    @pytest.mark.asyncio
    async def test_users_api_error(
        self, league_tools, mock_client, sample_roster, sample_player
    ):
        """Test handling when users API call fails."""
        # Setup
        mock_client.get_league_rosters.return_value = [sample_roster]
        mock_client.get_league_users.side_effect = SleeperAPIError("User API error")
        mock_client.get_players.return_value = {"4046": sample_player}

        # Execute
        result = await league_tools.get_league_rosters("league123")

        # Verify - should still return rosters with fallback user info
        assert result["league_id"] == "league123"
        assert len(result["rosters"]) == 1
        roster = result["rosters"][0]
        assert roster["owner_info"]["display_name"] == "User user123"

    @pytest.mark.asyncio
    async def test_players_api_error(
        self, league_tools, mock_client, sample_roster, sample_user
    ):
        """Test handling when players API call fails."""
        # Setup
        mock_client.get_league_rosters.return_value = [sample_roster]
        mock_client.get_league_users.return_value = [sample_user]
        mock_client.get_players.side_effect = SleeperAPIError("Player API error")

        # Execute
        result = await league_tools.get_league_rosters("league123")

        # Verify - should still return rosters with fallback player info
        assert result["league_id"] == "league123"
        roster = result["rosters"][0]
        player = roster["players"][0]
        assert player["player_info"]["full_name"] == "Player 4046"
        assert player["player_info"]["position"] == "Unknown"

    @pytest.mark.asyncio
    async def test_cache_behavior(self, league_tools, cache_manager):
        """Test cache behavior with 15-minute TTL."""
        # Setup
        cached_result = {"league_id": "league123", "rosters": []}
        cache_key = "league_rosters:league123"
        cache_manager.set(cache_key, cached_result, CacheDataType.ROSTER_DATA)

        # Execute
        result = await league_tools.get_league_rosters("league123")

        # Verify
        assert result == cached_result


# ============================================================================
# Test get_league_users
# ============================================================================


class TestGetLeagueUsers:
    """Tests for get_league_users method."""

    @pytest.mark.asyncio
    async def test_successful_retrieval(self, league_tools, mock_client, sample_user):
        """Test successful user retrieval."""
        # Setup
        mock_client.get_league_users.return_value = [sample_user]

        # Execute
        result = await league_tools.get_league_users("league123")

        # Verify
        assert result["league_id"] == "league123"
        assert len(result["users"]) == 1
        user = result["users"][0]
        assert user["user_id"] == "user123"
        assert user["username"] == "testuser"
        assert user["display_name"] == "Test User"
        assert user["is_owner"] is True

        mock_client.get_league_users.assert_called_once_with("league123")

    @pytest.mark.asyncio
    async def test_no_users_found(self, league_tools, mock_client):
        """Test when no users are found."""
        # Setup
        mock_client.get_league_users.return_value = []

        # Execute
        result = await league_tools.get_league_users("league123")

        # Verify
        assert "error" in result
        assert "No users found" in result["error"]
        assert "suggestions" in result

    @pytest.mark.asyncio
    async def test_api_error(self, league_tools, mock_client):
        """Test API error handling."""
        # Setup
        mock_client.get_league_users.side_effect = SleeperAPIError("Server error")

        # Execute
        result = await league_tools.get_league_users("league123")

        # Verify
        assert "error" in result

    @pytest.mark.asyncio
    async def test_cache_behavior(self, league_tools, cache_manager):
        """Test cache behavior with 1-hour TTL."""
        # Setup
        cached_result = {"league_id": "league123", "users": []}
        cache_key = "league_users:league123"
        cache_manager.set(cache_key, cached_result, CacheDataType.LEAGUE_SETTINGS)

        # Execute
        result = await league_tools.get_league_users("league123")

        # Verify
        assert result == cached_result


# ============================================================================
# Test get_roster_user_mapping
# ============================================================================


class TestGetRosterUserMapping:
    """Tests for get_roster_user_mapping method."""

    @pytest.mark.asyncio
    async def test_successful_mapping(
        self, league_tools, mock_client, sample_roster, sample_user
    ):
        """Test successful roster-user mapping."""
        # Setup
        mock_client.get_league_rosters.return_value = [sample_roster]
        mock_client.get_league_users.return_value = [sample_user]

        # Execute
        result = await league_tools.get_roster_user_mapping("league123")

        # Verify
        assert result["league_id"] == "league123"
        assert result["roster_count"] == 1
        assert len(result["roster_user_mapping"]) == 1

        mapping = result["roster_user_mapping"][0]
        assert mapping["roster_id"] == 1
        assert mapping["owner_id"] == "user123"
        assert mapping["user_info"]["username"] == "testuser"
        assert mapping["player_count"] == 2
        assert mapping["starter_count"] == 1

    @pytest.mark.asyncio
    async def test_roster_sorting(self, league_tools, mock_client, sample_user):
        """Test that rosters are sorted by roster_id."""
        # Setup - create rosters in reverse order
        roster1 = Roster(
            roster_id=3, owner_id="user1", league_id="league123",
            players=["p1"], starters=["p1"], settings={}, metadata={}
        )
        roster2 = Roster(
            roster_id=1, owner_id="user2", league_id="league123",
            players=["p2"], starters=["p2"], settings={}, metadata={}
        )
        roster3 = Roster(
            roster_id=2, owner_id="user3", league_id="league123",
            players=["p3"], starters=["p3"], settings={}, metadata={}
        )

        mock_client.get_league_rosters.return_value = [roster1, roster2, roster3]
        mock_client.get_league_users.return_value = [sample_user]

        # Execute
        result = await league_tools.get_roster_user_mapping("league123")

        # Verify sorted order
        mappings = result["roster_user_mapping"]
        assert mappings[0]["roster_id"] == 1
        assert mappings[1]["roster_id"] == 2
        assert mappings[2]["roster_id"] == 3

    @pytest.mark.asyncio
    async def test_no_rosters(self, league_tools, mock_client):
        """Test when no rosters are found."""
        # Setup
        mock_client.get_league_rosters.return_value = []

        # Execute
        result = await league_tools.get_roster_user_mapping("league123")

        # Verify
        assert "error" in result

    @pytest.mark.asyncio
    async def test_users_api_failure(self, league_tools, mock_client, sample_roster):
        """Test handling when users API fails."""
        # Setup
        mock_client.get_league_rosters.return_value = [sample_roster]
        mock_client.get_league_users.side_effect = SleeperAPIError("User API error")

        # Execute
        result = await league_tools.get_roster_user_mapping("league123")

        # Verify - should use fallback user info
        assert result["league_id"] == "league123"
        mapping = result["roster_user_mapping"][0]
        assert mapping["user_info"]["display_name"] == "User user123"

    @pytest.mark.asyncio
    async def test_cache_behavior(self, league_tools, cache_manager):
        """Test cache behavior with 15-minute TTL."""
        # Setup
        cached_result = {
            "league_id": "league123",
            "roster_count": 1,
            "roster_user_mapping": [],
        }
        cache_key = "roster_user_mapping:league123"
        cache_manager.set(cache_key, cached_result, CacheDataType.ROSTER_DATA)

        # Execute
        result = await league_tools.get_roster_user_mapping("league123")

        # Verify
        assert result == cached_result


# ============================================================================
# Test get_league_draft
# ============================================================================


class TestGetLeagueDraft:
    """Tests for get_league_draft method."""

    @pytest.mark.asyncio
    async def test_successful_draft_retrieval(
        self, league_tools, mock_client, sample_league, sample_user, sample_player
    ):
        """Test successful draft information retrieval."""
        # Setup
        mock_client.get_league.return_value = sample_league
        mock_client.get_draft.return_value = {
            "draft_id": "draft123",
            "type": "snake",
            "status": "complete",
            "season": "2024",
            "draft_order": ["user123", "user456"],
        }
        mock_client.get_draft_picks.return_value = [
            {
                "pick_no": 1,
                "round": 1,
                "draft_slot": 1,
                "player_id": "4046",
                "picked_by": "user123",
                "is_keeper": False,
                "metadata": {},
            }
        ]
        mock_client.get_league_users.return_value = [sample_user]
        mock_client.get_players.return_value = {"4046": sample_player}

        # Execute
        result = await league_tools.get_league_draft("league123")

        # Verify
        assert result["league_id"] == "league123"
        assert result["draft_id"] == "draft123"
        assert result["draft_type"] == "snake"
        assert result["status"] == "complete"
        assert result["season"] == "2024"
        assert result["total_picks"] == 1

        pick = result["draft_picks"][0]
        assert pick["pick_no"] == 1
        assert pick["round"] == 1
        assert pick["player_id"] == "4046"
        assert pick["player_info"]["full_name"] == "Josh Allen"
        assert pick["user_info"]["username"] == "testuser"

    @pytest.mark.asyncio
    async def test_no_draft_id(self, league_tools, mock_client):
        """Test when league has no draft_id."""
        # Setup
        league_no_draft = League(
            league_id="league123",
            name="Test League",
            season="2024",
            season_type="regular",
            status=LeagueStatus.IN_SEASON,
            sport="nfl",
            total_rosters=12,
            draft_id=None,  # No draft ID
            settings=LeagueSettings(
                num_teams=12,
                playoff_teams=6,
            ),
            roster_positions=["QB"],  # Cannot be empty
            scoring_settings={},
        )
        mock_client.get_league.return_value = league_no_draft

        # Execute
        result = await league_tools.get_league_draft("league123")

        # Verify
        assert "error" in result
        assert "No draft found" in result["error"]
        assert "suggestions" in result

    @pytest.mark.asyncio
    async def test_draft_picks_sorted(
        self, league_tools, mock_client, sample_league, sample_user, sample_player
    ):
        """Test that draft picks are sorted by pick_no."""
        # Setup
        mock_client.get_league.return_value = sample_league
        mock_client.get_draft.return_value = {
            "type": "snake",
            "status": "complete",
            "season": "2024",
            "draft_order": [],
        }
        # Return picks in wrong order
        mock_client.get_draft_picks.return_value = [
            {"pick_no": 3, "round": 1, "player_id": "p3", "picked_by": "u1"},
            {"pick_no": 1, "round": 1, "player_id": "p1", "picked_by": "u1"},
            {"pick_no": 2, "round": 1, "player_id": "p2", "picked_by": "u1"},
        ]
        mock_client.get_league_users.return_value = [sample_user]
        mock_client.get_players.return_value = {}

        # Execute
        result = await league_tools.get_league_draft("league123")

        # Verify sorted
        picks = result["draft_picks"]
        assert picks[0]["pick_no"] == 1
        assert picks[1]["pick_no"] == 2
        assert picks[2]["pick_no"] == 3

    @pytest.mark.asyncio
    async def test_cache_behavior(self, league_tools, cache_manager):
        """Test cache behavior with 24-hour TTL."""
        # Setup
        cached_result = {"league_id": "league123", "draft_picks": []}
        cache_key = "league_draft:league123"
        cache_manager.set(cache_key, cached_result, CacheDataType.LEAGUE_SETTINGS)

        # Execute
        result = await league_tools.get_league_draft("league123")

        # Verify
        assert result == cached_result


# ============================================================================
# Test get_league_rosters_with_draft_info
# ============================================================================


class TestGetLeagueRostersWithDraftInfo:
    """Tests for get_league_rosters_with_draft_info method."""

    @pytest.mark.asyncio
    async def test_successful_retrieval_with_draft(
        self, league_tools, mock_client, sample_league, sample_roster, sample_user, sample_player
    ):
        """Test successful roster retrieval with draft information."""
        # Setup
        mock_client.get_league.return_value = sample_league
        mock_client.get_league_rosters.return_value = [sample_roster]
        mock_client.get_league_users.return_value = [sample_user]
        mock_client.get_players.return_value = {"4046": sample_player}
        mock_client.get_draft_picks.return_value = [
            {
                "pick_no": 1,
                "round": 1,
                "draft_slot": 1,
                "player_id": "4046",
                "picked_by": "user123",
                "is_keeper": False,
            }
        ]

        # Execute
        result = await league_tools.get_league_rosters_with_draft_info("league123")

        # Verify
        assert result["league_id"] == "league123"
        assert result["draft_available"] is True
        assert result["total_drafted_players"] == 1
        assert len(result["rosters"]) == 1

        roster = result["rosters"][0]
        assert roster["drafted_players"] == 1  # One player was drafted
        assert roster["free_agent_pickups"] == 1  # One player was not drafted

        # Check draft info in player
        player = roster["players"][0]
        if player["player_id"] == "4046":
            assert player["player_info"]["draft_info"] is not None
            assert player["player_info"]["draft_info"]["pick_no"] == 1
            assert player["player_info"]["draft_info"]["drafted_by_name"] == "Test User"
            assert player["player_info"]["acquisition_type"] == "draft"

    @pytest.mark.asyncio
    async def test_no_draft_available(
        self, league_tools, mock_client, sample_roster, sample_user, sample_player
    ):
        """Test when league has no draft information."""
        # Setup
        league_no_draft = League(
            league_id="league123",
            name="Test League",
            season="2024",
            season_type="regular",
            status=LeagueStatus.IN_SEASON,
            sport="nfl",
            total_rosters=12,
            draft_id=None,  # No draft
            settings=LeagueSettings(
                num_teams=12,
                playoff_teams=6,
            ),
            roster_positions=["QB"],  # Cannot be empty
            scoring_settings={},
        )
        mock_client.get_league.return_value = league_no_draft
        mock_client.get_league_rosters.return_value = [sample_roster]
        mock_client.get_league_users.return_value = [sample_user]
        mock_client.get_players.return_value = {"4046": sample_player}

        # Execute
        result = await league_tools.get_league_rosters_with_draft_info("league123")

        # Verify
        assert result["draft_available"] is False
        assert result["total_drafted_players"] == 0

        # All players should be marked as free agents
        roster = result["rosters"][0]
        assert roster["free_agent_pickups"] == 2
        assert roster["drafted_players"] == 0

        player = roster["players"][0]
        assert player["player_info"]["draft_info"] is None
        assert player["player_info"]["acquisition_type"] == "free_agent"

    @pytest.mark.asyncio
    async def test_no_rosters_found(self, league_tools, mock_client):
        """Test when no rosters are found."""
        # Setup
        mock_client.get_league_rosters.return_value = []

        # Execute
        result = await league_tools.get_league_rosters_with_draft_info("league123")

        # Verify
        assert "error" in result
        assert "No rosters found" in result["error"]

    @pytest.mark.asyncio
    async def test_draft_picks_error_handling(
        self, league_tools, mock_client, sample_league, sample_roster, sample_user, sample_player
    ):
        """Test handling when draft picks API fails."""
        # Setup
        mock_client.get_league.return_value = sample_league
        mock_client.get_league_rosters.return_value = [sample_roster]
        mock_client.get_league_users.return_value = [sample_user]
        mock_client.get_players.return_value = {"4046": sample_player}
        mock_client.get_draft_picks.side_effect = SleeperAPIError("Draft picks error")

        # Execute
        result = await league_tools.get_league_rosters_with_draft_info("league123")

        # Verify - should continue without draft info
        assert result["draft_available"] is False
        assert result["total_drafted_players"] == 0

    @pytest.mark.asyncio
    async def test_cache_behavior(self, league_tools, cache_manager):
        """Test cache behavior with 15-minute TTL."""
        # Setup
        cached_result = {
            "league_id": "league123",
            "draft_available": False,
            "rosters": [],
        }
        cache_key = "league_rosters_with_draft:league123"
        cache_manager.set(cache_key, cached_result, CacheDataType.ROSTER_DATA)

        # Execute
        result = await league_tools.get_league_rosters_with_draft_info("league123")

        # Verify
        assert result == cached_result

    @pytest.mark.asyncio
    async def test_api_error(self, league_tools, mock_client):
        """Test API error handling."""
        # Setup - rosters call returns exception, handled by asyncio.gather
        mock_client.get_league_rosters.side_effect = SleeperAPIError("Server error")

        # Execute
        result = await league_tools.get_league_rosters_with_draft_info("league123")

        # Verify - get_league_rosters_with_draft_info catches exceptions from gather
        # and returns "No rosters found" error
        assert "error" in result
        assert "No rosters found" in result["error"]


class TestEdgeCases:
    """Test suite for edge cases and exception handling."""

    @pytest.mark.asyncio
    async def test_get_league_info_generic_exception(self, league_tools, mock_client):
        """Test generic exception handling in get_league_info."""
        # Setup - raise a non-SleeperAPIError exception
        mock_client.get_league.side_effect = ValueError("Database error")

        # Execute
        result = await league_tools.get_league_info("league123")

        # Verify - should catch generic exception
        assert "error" in result
        assert "unexpected error" in result["error"].lower()

    @pytest.mark.asyncio
    async def test_get_league_users_generic_exception(self, league_tools, mock_client):
        """Test generic exception handling in get_league_users."""
        # Setup
        mock_client.get_league_users.side_effect = TimeoutError("Request timeout")

        # Execute
        result = await league_tools.get_league_users("league123")

        # Verify
        assert "error" in result
        assert "unexpected error" in result["error"].lower()
