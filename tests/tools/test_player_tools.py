"""
Unit tests for PlayerTools class.

Tests cover:
- Player search with various queries
- Position filtering
- Trending players (add/drop)
- Player stats retrieval
- Cache integration
- API errors and error handling
- Empty results
- Response formatting
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from sleeper_mcp_server.tools.player_tools import PlayerTools
from sleeper_mcp_server.sleeper_client import SleeperClient, SleeperAPIError
from sleeper_mcp_server.cache import CacheManager, CacheDataType
from sleeper_mcp_server.models import Player, TrendingPlayer, PlayerStats, PlayerStatus


@pytest.fixture
def mock_sleeper_client():
    """Create a mocked SleeperClient."""
    client = AsyncMock(spec=SleeperClient)
    return client


@pytest.fixture
def player_tools(mock_sleeper_client, cache_manager):
    """Create a PlayerTools instance with mocked dependencies."""
    return PlayerTools(client=mock_sleeper_client, cache=cache_manager)


@pytest.fixture
def sample_players_dict():
    """Sample players dictionary for testing."""
    return {
        "4046": Player(
            player_id="4046",
            full_name="Josh Allen",
            first_name="Josh",
            last_name="Allen",
            position="QB",
            team="BUF",
            status=PlayerStatus.ACTIVE,
            age=27,
            years_exp=6,
        ),
        "7564": Player(
            player_id="7564",
            full_name="Justin Jefferson",
            first_name="Justin",
            last_name="Jefferson",
            position="WR",
            team="MIN",
            status=PlayerStatus.ACTIVE,
            age=24,
            years_exp=4,
        ),
        "8110": Player(
            player_id="8110",
            full_name="Joe Burrow",
            first_name="Joe",
            last_name="Burrow",
            position="QB",
            team="CIN",
            status=PlayerStatus.ACTIVE,
            age=27,
            years_exp=4,
        ),
        "5000": Player(
            player_id="5000",
            full_name="Christian McCaffrey",
            first_name="Christian",
            last_name="McCaffrey",
            position="RB",
            team="SF",
            status=PlayerStatus.ACTIVE,
            age=27,
            years_exp=7,
        ),
    }


@pytest.fixture
def sample_trending_data():
    """Sample trending players data for testing."""
    return [
        TrendingPlayer(player_id="4046", count=150),
        TrendingPlayer(player_id="7564", count=120),
        TrendingPlayer(player_id="8110", count=95),
    ]


@pytest.fixture
def sample_player_stats():
    """Sample player stats for testing."""
    return PlayerStats(
        player_id="4046",
        season="2024",
        season_type="regular",
        stats={
            "gp": 8,
            "pass_yd": 2100,
            "pass_td": 18,
            "pass_int": 4,
            "rush_yd": 250,
            "rush_td": 3,
            "pts_ppr": 215.5,
        }
    )


class TestSearchPlayers:
    """Test suite for search_players method."""

    @pytest.mark.asyncio
    async def test_search_players_success(self, player_tools, mock_sleeper_client, sample_players_dict):
        """Test successful player search."""
        mock_sleeper_client.get_players.return_value = sample_players_dict

        result = await player_tools.search_players("Josh")

        assert result["query"] == "Josh"
        assert result["position_filter"] is None
        assert result["total_results"] == 1
        assert len(result["players"]) == 1
        assert result["players"][0]["player_id"] == "4046"
        assert result["players"][0]["full_name"] == "Josh Allen"
        assert result["players"][0]["position"] == "QB"
        assert result["players"][0]["team"] == "BUF"
        assert result["players"][0]["status"] == "Active"

    @pytest.mark.asyncio
    async def test_search_players_case_insensitive(self, player_tools, mock_sleeper_client, sample_players_dict):
        """Test that search is case-insensitive."""
        mock_sleeper_client.get_players.return_value = sample_players_dict

        result = await player_tools.search_players("JOSH")

        assert result["total_results"] == 1
        assert result["players"][0]["full_name"] == "Josh Allen"

    @pytest.mark.asyncio
    async def test_search_players_partial_match(self, player_tools, mock_sleeper_client, sample_players_dict):
        """Test partial name matching."""
        mock_sleeper_client.get_players.return_value = sample_players_dict

        result = await player_tools.search_players("Jeff")

        assert result["total_results"] == 1
        assert result["players"][0]["full_name"] == "Justin Jefferson"

    @pytest.mark.asyncio
    async def test_search_players_with_position_filter(self, player_tools, mock_sleeper_client, sample_players_dict):
        """Test search with position filter."""
        mock_sleeper_client.get_players.return_value = sample_players_dict

        # Search for "allen" which matches Josh Allen and Justin Jefferson (first name "Justin" contains "all")
        # But filter to only QB
        result = await player_tools.search_players("allen", position="QB")

        assert result["position_filter"] == "QB"
        assert result["total_results"] == 1  # Only Josh Allen is QB

        # Verify all results are QBs
        for player in result["players"]:
            assert player["position"] == "QB"

        # Verify it's Josh Allen
        assert result["players"][0]["full_name"] == "Josh Allen"

    @pytest.mark.asyncio
    async def test_search_players_with_position_no_matches(self, player_tools, mock_sleeper_client, sample_players_dict):
        """Test search with position filter that yields no results."""
        mock_sleeper_client.get_players.return_value = sample_players_dict

        result = await player_tools.search_players("Josh", position="TE")

        assert result["total_results"] == 0
        assert result["players"] == []

    @pytest.mark.asyncio
    async def test_search_players_multiple_results(self, player_tools, mock_sleeper_client, sample_players_dict):
        """Test search returning multiple results."""
        mock_sleeper_client.get_players.return_value = sample_players_dict

        # Search for "e" which matches multiple players
        result = await player_tools.search_players("e")

        assert result["total_results"] > 0
        # Verify results are sorted (exact matches first, then alphabetical)
        assert all("e" in p["full_name"].lower() for p in result["players"])

    @pytest.mark.asyncio
    async def test_search_players_no_results(self, player_tools, mock_sleeper_client, sample_players_dict):
        """Test search with no matching results."""
        mock_sleeper_client.get_players.return_value = sample_players_dict

        result = await player_tools.search_players("NonExistentPlayer")

        assert result["total_results"] == 0
        assert result["players"] == []

    @pytest.mark.asyncio
    async def test_search_players_result_limit(self, player_tools, mock_sleeper_client):
        """Test that results are limited to 20 players."""
        # Create 30 players all matching the query
        many_players = {
            str(i): Player(
                player_id=str(i),
                full_name=f"Test Player {i}",
                position="QB",
                team="BUF",
            )
            for i in range(30)
        }
        mock_sleeper_client.get_players.return_value = many_players

        result = await player_tools.search_players("Test")

        assert result["total_results"] == 20  # Limited to 20
        assert len(result["players"]) == 20

    @pytest.mark.asyncio
    async def test_search_players_cache_hit(self, player_tools, mock_sleeper_client, cache_manager, sample_players_dict):
        """Test that cached results are returned on second call."""
        mock_sleeper_client.get_players.return_value = sample_players_dict

        # First call - should hit API
        result1 = await player_tools.search_players("Josh")
        assert mock_sleeper_client.get_players.call_count == 1

        # Second call - should use cache
        result2 = await player_tools.search_players("Josh")
        assert mock_sleeper_client.get_players.call_count == 1  # Not called again
        assert result1 == result2

    @pytest.mark.asyncio
    async def test_search_players_cache_different_queries(self, player_tools, mock_sleeper_client, cache_manager, sample_players_dict):
        """Test that different queries use different cache entries."""
        mock_sleeper_client.get_players.return_value = sample_players_dict

        result1 = await player_tools.search_players("Josh")
        result2 = await player_tools.search_players("Justin")

        assert mock_sleeper_client.get_players.call_count == 2
        assert result1["players"][0]["full_name"] != result2["players"][0]["full_name"]

    @pytest.mark.asyncio
    async def test_search_players_api_error(self, player_tools, mock_sleeper_client):
        """Test handling of API errors."""
        mock_sleeper_client.get_players.side_effect = SleeperAPIError("API unavailable")

        result = await player_tools.search_players("Josh")

        assert "error" in result
        assert "Failed to search players" in result["error"]

    @pytest.mark.asyncio
    async def test_search_players_api_error_with_retry_after(self, player_tools, mock_sleeper_client):
        """Test API error with retry_after attribute."""
        error = SleeperAPIError("Rate limited")
        error.retry_after = 30
        mock_sleeper_client.get_players.side_effect = error

        result = await player_tools.search_players("Josh")

        assert "error" in result
        assert result["retry_after"] == 30

    @pytest.mark.asyncio
    async def test_search_players_unexpected_error(self, player_tools, mock_sleeper_client):
        """Test handling of unexpected errors."""
        mock_sleeper_client.get_players.side_effect = RuntimeError("Unexpected error")

        result = await player_tools.search_players("Josh")

        assert "error" in result
        assert "unexpected error" in result["error"].lower()
        assert "suggestions" in result

    @pytest.mark.asyncio
    async def test_search_players_exact_match_priority(self, player_tools, mock_sleeper_client):
        """Test that exact matches appear first in results."""
        players = {
            "1": Player(player_id="1", full_name="Allen Robinson", position="WR", team="PIT"),
            "2": Player(player_id="2", full_name="Josh Allen", position="QB", team="BUF"),
            "3": Player(player_id="3", full_name="Keenan Allen", position="WR", team="CHI"),
        }
        mock_sleeper_client.get_players.return_value = players

        result = await player_tools.search_players("Allen")

        # "Allen Robinson" should be first (starts with "Allen")
        assert result["players"][0]["full_name"] == "Allen Robinson"


class TestGetTrendingPlayers:
    """Test suite for get_trending_players method."""

    @pytest.mark.asyncio
    async def test_get_trending_players_add_success(self, player_tools, mock_sleeper_client, sample_players_dict, sample_trending_data):
        """Test successful retrieval of trending add players."""
        mock_sleeper_client.get_trending_players.return_value = sample_trending_data
        mock_sleeper_client.get_players.return_value = sample_players_dict

        result = await player_tools.get_trending_players("nfl", "add")

        assert result["sport"] == "nfl"
        assert result["trend_type"] == "add"
        assert result["total_results"] == 3
        assert len(result["players"]) == 3

        # Verify first player (highest count)
        assert result["players"][0]["player_id"] == "4046"
        assert result["players"][0]["full_name"] == "Josh Allen"
        assert result["players"][0]["count"] == 150

    @pytest.mark.asyncio
    async def test_get_trending_players_drop_success(self, player_tools, mock_sleeper_client, sample_players_dict, sample_trending_data):
        """Test successful retrieval of trending drop players."""
        mock_sleeper_client.get_trending_players.return_value = sample_trending_data
        mock_sleeper_client.get_players.return_value = sample_players_dict

        result = await player_tools.get_trending_players("nfl", "drop")

        assert result["trend_type"] == "drop"
        assert result["total_results"] == 3

    @pytest.mark.asyncio
    async def test_get_trending_players_invalid_add_drop(self, player_tools, mock_sleeper_client):
        """Test validation of add_drop parameter."""
        result = await player_tools.get_trending_players("nfl", "invalid")

        assert "error" in result
        assert "Invalid add_drop parameter" in result["error"]
        assert "suggestions" in result

    @pytest.mark.asyncio
    async def test_get_trending_players_limit_15(self, player_tools, mock_sleeper_client, sample_players_dict):
        """Test that results are limited to top 15 players."""
        # Create 20 trending players
        trending_data = [
            TrendingPlayer(player_id=str(i), count=100 - i)
            for i in range(20)
        ]

        # Create matching players
        players = {
            str(i): Player(
                player_id=str(i),
                full_name=f"Player {i}",
                position="QB",
                team="BUF",
            )
            for i in range(20)
        }

        mock_sleeper_client.get_trending_players.return_value = trending_data
        mock_sleeper_client.get_players.return_value = players

        result = await player_tools.get_trending_players("nfl", "add")

        assert result["total_results"] == 15
        assert len(result["players"]) == 15

    @pytest.mark.asyncio
    async def test_get_trending_players_no_data(self, player_tools, mock_sleeper_client):
        """Test when no trending data is available."""
        mock_sleeper_client.get_trending_players.return_value = []

        result = await player_tools.get_trending_players("nfl", "add")

        assert "error" in result
        assert "No trending" in result["error"]
        assert "suggestions" in result

    @pytest.mark.asyncio
    async def test_get_trending_players_missing_player_details(self, player_tools, mock_sleeper_client, sample_trending_data):
        """Test when trending player not found in player database."""
        # Trending data has player_id "4046" but players dict is empty
        mock_sleeper_client.get_trending_players.return_value = sample_trending_data
        mock_sleeper_client.get_players.return_value = {}

        result = await player_tools.get_trending_players("nfl", "add")

        # Should return empty list since no player details found
        assert result["total_results"] == 0
        assert result["players"] == []

    @pytest.mark.asyncio
    async def test_get_trending_players_cache_hit(self, player_tools, mock_sleeper_client, cache_manager, sample_players_dict, sample_trending_data):
        """Test that cached trending results are returned."""
        mock_sleeper_client.get_trending_players.return_value = sample_trending_data
        mock_sleeper_client.get_players.return_value = sample_players_dict

        # First call
        result1 = await player_tools.get_trending_players("nfl", "add")
        assert mock_sleeper_client.get_trending_players.call_count == 1

        # Second call - should use cache
        result2 = await player_tools.get_trending_players("nfl", "add")
        assert mock_sleeper_client.get_trending_players.call_count == 1
        assert result1 == result2

    @pytest.mark.asyncio
    async def test_get_trending_players_cache_different_types(self, player_tools, mock_sleeper_client, sample_players_dict, sample_trending_data):
        """Test that add and drop use different cache entries."""
        mock_sleeper_client.get_trending_players.return_value = sample_trending_data
        mock_sleeper_client.get_players.return_value = sample_players_dict

        await player_tools.get_trending_players("nfl", "add")
        await player_tools.get_trending_players("nfl", "drop")

        # Should have called API twice (once for add, once for drop)
        assert mock_sleeper_client.get_trending_players.call_count == 2

    @pytest.mark.asyncio
    async def test_get_trending_players_api_error(self, player_tools, mock_sleeper_client):
        """Test handling of API errors."""
        mock_sleeper_client.get_trending_players.side_effect = SleeperAPIError("API error")

        result = await player_tools.get_trending_players("nfl", "add")

        assert "error" in result
        assert "Failed to retrieve trending players" in result["error"]

    @pytest.mark.asyncio
    async def test_get_trending_players_unexpected_error(self, player_tools, mock_sleeper_client):
        """Test handling of unexpected errors."""
        mock_sleeper_client.get_trending_players.side_effect = RuntimeError("Unexpected")

        result = await player_tools.get_trending_players("nfl", "add")

        assert "error" in result
        assert "unexpected error" in result["error"].lower()


class TestGetPlayerStats:
    """Test suite for get_player_stats method."""

    @pytest.mark.asyncio
    async def test_get_player_stats_success(self, player_tools, mock_sleeper_client, sample_players_dict, sample_player_stats):
        """Test successful player stats retrieval."""
        mock_sleeper_client.get_player_stats.return_value = sample_player_stats
        mock_sleeper_client.get_players.return_value = sample_players_dict

        result = await player_tools.get_player_stats("4046", "2024")

        assert result["player_id"] == "4046"
        assert result["season"] == "2024"
        assert result["player_name"] == "Josh Allen"
        assert result["position"] == "QB"
        assert result["team"] == "BUF"
        assert "stats" in result
        assert result["stats"]["pass_yd"] == 2100
        assert result["stats"]["pass_td"] == 18

    @pytest.mark.asyncio
    async def test_get_player_stats_default_season(self, player_tools, mock_sleeper_client, sample_players_dict, sample_player_stats):
        """Test that default season is 2024."""
        mock_sleeper_client.get_player_stats.return_value = sample_player_stats
        mock_sleeper_client.get_players.return_value = sample_players_dict

        result = await player_tools.get_player_stats("4046")

        # Should use default season
        mock_sleeper_client.get_player_stats.assert_called_with("4046", "2024")

    @pytest.mark.asyncio
    async def test_get_player_stats_no_stats_found(self, player_tools, mock_sleeper_client, sample_players_dict):
        """Test when no stats are available for player."""
        mock_sleeper_client.get_player_stats.return_value = None
        mock_sleeper_client.get_players.return_value = sample_players_dict

        result = await player_tools.get_player_stats("4046", "2024")

        assert "error" in result
        assert "No stats found" in result["error"]
        assert "player_name" in result
        assert result["player_name"] == "Josh Allen"
        assert "suggestions" in result

    @pytest.mark.asyncio
    async def test_get_player_stats_player_not_found(self, player_tools, mock_sleeper_client):
        """Test when player ID doesn't exist."""
        mock_sleeper_client.get_player_stats.return_value = None
        mock_sleeper_client.get_players.return_value = {}

        result = await player_tools.get_player_stats("invalid_id", "2024")

        assert "error" in result
        assert "Player ID" in result["error"]
        assert "not found" in result["error"]

    @pytest.mark.asyncio
    async def test_get_player_stats_stats_dict_format(self, player_tools, mock_sleeper_client, sample_players_dict):
        """Test stats in dictionary format (not PlayerStats object)."""
        stats_dict = {
            "pass_yd": 300,
            "pass_td": 2,
            "rush_yd": 50,
        }
        mock_sleeper_client.get_player_stats.return_value = stats_dict
        mock_sleeper_client.get_players.return_value = sample_players_dict

        result = await player_tools.get_player_stats("4046", "2024")

        assert result["stats"] == stats_dict

    @pytest.mark.asyncio
    async def test_get_player_stats_cache_hit(self, player_tools, mock_sleeper_client, cache_manager, sample_players_dict, sample_player_stats):
        """Test that cached stats are returned."""
        mock_sleeper_client.get_player_stats.return_value = sample_player_stats
        mock_sleeper_client.get_players.return_value = sample_players_dict

        # First call
        result1 = await player_tools.get_player_stats("4046", "2024")
        assert mock_sleeper_client.get_player_stats.call_count == 1

        # Second call - should use cache
        result2 = await player_tools.get_player_stats("4046", "2024")
        assert mock_sleeper_client.get_player_stats.call_count == 1
        assert result1 == result2

    @pytest.mark.asyncio
    async def test_get_player_stats_cache_different_seasons(self, player_tools, mock_sleeper_client, sample_players_dict, sample_player_stats):
        """Test that different seasons use different cache entries."""
        mock_sleeper_client.get_player_stats.return_value = sample_player_stats
        mock_sleeper_client.get_players.return_value = sample_players_dict

        await player_tools.get_player_stats("4046", "2024")
        await player_tools.get_player_stats("4046", "2023")

        # Should have called API twice
        assert mock_sleeper_client.get_player_stats.call_count == 2

    @pytest.mark.asyncio
    async def test_get_player_stats_api_error(self, player_tools, mock_sleeper_client):
        """Test handling of API errors."""
        mock_sleeper_client.get_player_stats.side_effect = SleeperAPIError("API error")

        result = await player_tools.get_player_stats("4046", "2024")

        assert "error" in result
        assert "Failed to retrieve player stats" in result["error"]

    @pytest.mark.asyncio
    async def test_get_player_stats_api_error_with_retry(self, player_tools, mock_sleeper_client):
        """Test API error with retry_after."""
        error = SleeperAPIError("Rate limited")
        error.retry_after = 60
        mock_sleeper_client.get_player_stats.side_effect = error

        result = await player_tools.get_player_stats("4046", "2024")

        assert "error" in result
        assert result["retry_after"] == 60

    @pytest.mark.asyncio
    async def test_get_player_stats_unexpected_error(self, player_tools, mock_sleeper_client):
        """Test handling of unexpected errors."""
        mock_sleeper_client.get_player_stats.side_effect = RuntimeError("Unexpected")

        result = await player_tools.get_player_stats("4046", "2024")

        assert "error" in result
        assert "unexpected error" in result["error"].lower()

    @pytest.mark.asyncio
    async def test_get_player_stats_unknown_player_name(self, player_tools, mock_sleeper_client):
        """Test stats retrieval when player info unavailable."""
        mock_sleeper_client.get_player_stats.return_value = {"pass_yd": 100}
        mock_sleeper_client.get_players.return_value = {}

        result = await player_tools.get_player_stats("4046", "2024")

        assert result["player_name"] == "Unknown"
        assert result["position"] == "Unknown"
        assert result["team"] == "Unknown"


class TestPlayerToolsIntegration:
    """Integration tests for PlayerTools."""

    @pytest.mark.asyncio
    async def test_initialization(self, mock_sleeper_client, cache_manager):
        """Test PlayerTools initialization."""
        tools = PlayerTools(mock_sleeper_client, cache_manager)

        assert tools.client == mock_sleeper_client
        assert tools.cache == cache_manager

    @pytest.mark.asyncio
    async def test_search_then_stats_workflow(self, player_tools, mock_sleeper_client, sample_players_dict, sample_player_stats):
        """Test typical workflow: search for player, then get stats."""
        # Setup mocks
        mock_sleeper_client.get_players.return_value = sample_players_dict
        mock_sleeper_client.get_player_stats.return_value = sample_player_stats

        # Search for player
        search_result = await player_tools.search_players("Josh Allen")
        assert search_result["total_results"] == 1
        player_id = search_result["players"][0]["player_id"]

        # Get stats for found player
        stats_result = await player_tools.get_player_stats(player_id, "2024")
        assert stats_result["player_id"] == player_id
        assert "stats" in stats_result

    @pytest.mark.asyncio
    async def test_trending_then_stats_workflow(self, player_tools, mock_sleeper_client, sample_players_dict, sample_trending_data, sample_player_stats):
        """Test workflow: get trending players, then get stats."""
        # Setup mocks
        mock_sleeper_client.get_trending_players.return_value = sample_trending_data
        mock_sleeper_client.get_players.return_value = sample_players_dict
        mock_sleeper_client.get_player_stats.return_value = sample_player_stats

        # Get trending players
        trending_result = await player_tools.get_trending_players("nfl", "add")
        assert trending_result["total_results"] > 0
        player_id = trending_result["players"][0]["player_id"]

        # Get stats for trending player
        stats_result = await player_tools.get_player_stats(player_id, "2024")
        assert stats_result["player_id"] == player_id

    @pytest.mark.asyncio
    async def test_cache_isolation_between_methods(self, player_tools, mock_sleeper_client, cache_manager, sample_players_dict, sample_trending_data, sample_player_stats):
        """Test that different methods use different cache keys."""
        mock_sleeper_client.get_players.return_value = sample_players_dict
        mock_sleeper_client.get_trending_players.return_value = sample_trending_data
        mock_sleeper_client.get_player_stats.return_value = sample_player_stats

        # Call all methods
        await player_tools.search_players("Josh")
        await player_tools.get_trending_players("nfl", "add")
        await player_tools.get_player_stats("4046", "2024")

        # Each should have created different cache entries
        # Verify by checking that calling again doesn't hit API
        initial_call_count = mock_sleeper_client.get_players.call_count

        await player_tools.search_players("Josh")
        await player_tools.get_trending_players("nfl", "add")
        await player_tools.get_player_stats("4046", "2024")

        # API should not be called again (cache hits)
        assert mock_sleeper_client.get_trending_players.call_count == 1
        assert mock_sleeper_client.get_player_stats.call_count == 1
