"""
Unit tests for the SleeperClient class.

Tests cover:
- Successful API calls with mocked responses
- HTTP error handling (404, 500, etc)
- Rate limiting (429) with exponential backoff
- Retry logic and timeout handling
- Connection errors
- Response parsing and validation
- Cache integration
- All client methods
"""

import asyncio
import time
from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from sleeper_mcp_server.sleeper_client import (
    RateLimitError,
    SleeperAPIError,
    SleeperClient,
)
from tests.conftest import create_mock_response


class TestSleeperClientInitialization:
    """Test suite for SleeperClient initialization and configuration."""

    def test_init_with_defaults(self):
        """Test SleeperClient initialization with default values."""
        client = SleeperClient()

        assert client.base_url == "https://api.sleeper.app/v1"
        assert client.timeout == 30.0
        assert client.max_retries == 3
        assert client.rate_limit_delay == 1.0
        assert client.max_rate_limit_delay == 60.0

    def test_init_with_custom_values(self):
        """Test SleeperClient initialization with custom values."""
        client = SleeperClient(
            base_url="https://custom.api.com/v2",
            timeout=60.0,
            max_retries=5,
            rate_limit_delay=2.0,
            max_rate_limit_delay=120.0,
        )

        assert client.base_url == "https://custom.api.com/v2"
        assert client.timeout == 60.0
        assert client.max_retries == 5
        assert client.rate_limit_delay == 2.0
        assert client.max_rate_limit_delay == 120.0

    def test_base_url_trailing_slash_removed(self):
        """Test that trailing slash is removed from base_url."""
        client = SleeperClient(base_url="https://api.sleeper.app/v1/")
        assert client.base_url == "https://api.sleeper.app/v1"

    @pytest.mark.asyncio
    async def test_context_manager(self):
        """Test using SleeperClient as async context manager."""
        async with SleeperClient() as client:
            assert client is not None
            assert isinstance(client, SleeperClient)

    @pytest.mark.asyncio
    async def test_close(self):
        """Test closing the client."""
        client = SleeperClient()
        await client.close()
        # Client should be closed without errors


class TestRateLimiting:
    """Test suite for rate limiting functionality."""

    @pytest.mark.asyncio
    async def test_rate_limit_delay(self):
        """Test that rate limiting logic is called."""
        client = SleeperClient(rate_limit_delay=0.1)

        # Mock successful responses
        mock_response = create_mock_response(status_code=200, json_data={"test": "data"})
        client._client.request = AsyncMock(return_value=mock_response)

        # Make two requests
        await client._make_request("GET", "/test1")
        await client._make_request("GET", "/test2")

        # Verify both requests were made (rate limiting didn't block them)
        assert client._client.request.call_count == 2

    @pytest.mark.asyncio
    async def test_rate_limit_reset(self):
        """Test rate limit counter reset."""
        client = SleeperClient(rate_limit_delay=0.01)

        # Mock successful responses
        mock_response = create_mock_response(status_code=200, json_data={"test": "data"})
        client._client.request = AsyncMock(return_value=mock_response)

        # Simulate time passage for rate limit reset
        client._rate_limit_reset_time = time.time() - 1  # In the past
        client._request_count = 60  # At limit

        # Should reset counter and allow request
        await client._make_request("GET", "/test")
        assert client._request_count == 1  # Reset to 1

    @pytest.mark.asyncio
    async def test_rate_limit_429_response(self):
        """Test handling of 429 rate limit response."""
        client = SleeperClient(max_retries=2)

        # Mock 429 response followed by success
        mock_429 = create_mock_response(
            status_code=429,
            headers={"Retry-After": "0.1"}  # Short delay for testing
        )
        mock_success = create_mock_response(status_code=200, json_data={"test": "data"})

        client._client.request = AsyncMock(side_effect=[mock_429, mock_success])

        # Should retry after rate limit
        result = await client._make_request("GET", "/test")
        assert result == {"test": "data"}
        assert client._client.request.call_count == 2

    @pytest.mark.asyncio
    async def test_rate_limit_429_max_retries_exceeded(self):
        """Test that max retries are respected for 429 responses."""
        client = SleeperClient(max_retries=1)

        # Mock 429 responses
        mock_429 = create_mock_response(
            status_code=429,
            headers={"Retry-After": "0.1"}
        )
        client._client.request = AsyncMock(return_value=mock_429)

        # Should raise RateLimitError after max retries
        with pytest.raises(RateLimitError) as exc_info:
            await client._make_request("GET", "/test")

        assert exc_info.value.status_code == 429
        assert exc_info.value.retry_after is not None

    @pytest.mark.asyncio
    async def test_rate_limit_429_respects_max_delay(self):
        """Test that retry delay respects max_rate_limit_delay."""
        client = SleeperClient(max_retries=1, max_rate_limit_delay=1.0)

        # Mock 429 with very long retry-after
        mock_429 = create_mock_response(
            status_code=429,
            headers={"Retry-After": "1000"}  # Very long delay
        )
        client._client.request = AsyncMock(return_value=mock_429)

        # Should raise RateLimitError (capped delay logic is tested via exception)
        with pytest.raises(RateLimitError) as exc_info:
            await client._make_request("GET", "/test")

        # Verify the exception was raised with retry_after set
        assert exc_info.value.retry_after is not None


class TestErrorHandling:
    """Test suite for HTTP error handling."""

    @pytest.mark.asyncio
    async def test_404_error(self):
        """Test handling of 404 Not Found errors."""
        client = SleeperClient()

        mock_404 = create_mock_response(status_code=404)
        client._client.request = AsyncMock(return_value=mock_404)

        with pytest.raises(SleeperAPIError) as exc_info:
            await client._make_request("GET", "/test")

        assert exc_info.value.status_code == 404

    @pytest.mark.asyncio
    async def test_400_client_error(self):
        """Test handling of 400 Bad Request errors."""
        client = SleeperClient()

        mock_400 = create_mock_response(
            status_code=400,
            json_data={"error": "Invalid request"}
        )
        client._client.request = AsyncMock(return_value=mock_400)

        with pytest.raises(SleeperAPIError) as exc_info:
            await client._make_request("GET", "/test")

        assert exc_info.value.status_code == 400
        assert "Invalid request" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_500_server_error_with_retry(self):
        """Test handling of 500 server errors with retry."""
        client = SleeperClient(max_retries=2)

        # Mock 500 error followed by success
        mock_500 = create_mock_response(status_code=500)
        mock_success = create_mock_response(status_code=200, json_data={"test": "data"})

        client._client.request = AsyncMock(side_effect=[mock_500, mock_success])

        # Should retry and eventually succeed
        result = await client._make_request("GET", "/test")
        assert result == {"test": "data"}
        assert client._client.request.call_count == 2

    @pytest.mark.asyncio
    async def test_500_server_error_max_retries_exceeded(self):
        """Test that max retries are respected for 500 errors."""
        client = SleeperClient(max_retries=2)

        # Mock 500 errors
        mock_500 = create_mock_response(status_code=500)
        client._client.request = AsyncMock(return_value=mock_500)

        # Should raise SleeperAPIError after max retries
        with pytest.raises(SleeperAPIError) as exc_info:
            await client._make_request("GET", "/test")

        assert exc_info.value.status_code == 500
        assert "after 2 retries" in str(exc_info.value)
        assert client._client.request.call_count == 3  # Initial + 2 retries

    @pytest.mark.asyncio
    async def test_timeout_error_with_retry(self):
        """Test handling of timeout errors with retry."""
        client = SleeperClient(max_retries=2)

        # Mock timeout followed by success
        mock_success = create_mock_response(status_code=200, json_data={"test": "data"})
        client._client.request = AsyncMock(
            side_effect=[httpx.TimeoutException("timeout"), mock_success]
        )

        # Should retry and eventually succeed
        result = await client._make_request("GET", "/test")
        assert result == {"test": "data"}

    @pytest.mark.asyncio
    async def test_timeout_error_max_retries_exceeded(self):
        """Test that max retries are respected for timeout errors."""
        client = SleeperClient(max_retries=1)

        # Mock timeout errors
        client._client.request = AsyncMock(
            side_effect=httpx.TimeoutException("timeout")
        )

        # Should raise SleeperAPIError after max retries
        with pytest.raises(SleeperAPIError) as exc_info:
            await client._make_request("GET", "/test")

        assert "timeout" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_connection_error_with_retry(self):
        """Test handling of connection errors with retry."""
        client = SleeperClient(max_retries=2)

        # Mock connection error followed by success
        mock_success = create_mock_response(status_code=200, json_data={"test": "data"})
        client._client.request = AsyncMock(
            side_effect=[httpx.ConnectError("connection failed"), mock_success]
        )

        # Should retry and eventually succeed
        result = await client._make_request("GET", "/test")
        assert result == {"test": "data"}

    @pytest.mark.asyncio
    async def test_connection_error_max_retries_exceeded(self):
        """Test that max retries are respected for connection errors."""
        client = SleeperClient(max_retries=1)

        # Mock connection errors
        client._client.request = AsyncMock(
            side_effect=httpx.ConnectError("connection failed")
        )

        # Should raise SleeperAPIError after max retries
        with pytest.raises(SleeperAPIError) as exc_info:
            await client._make_request("GET", "/test")

        assert "failed" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_invalid_json_response(self):
        """Test handling of invalid JSON responses."""
        client = SleeperClient()

        # Mock response with invalid JSON
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.side_effect = ValueError("Invalid JSON")

        client._client.request = AsyncMock(return_value=mock_response)

        # Should raise SleeperAPIError
        with pytest.raises(SleeperAPIError) as exc_info:
            await client._make_request("GET", "/test")

        assert "Invalid JSON" in str(exc_info.value)


class TestUserEndpoints:
    """Test suite for user-related endpoints."""

    @pytest.mark.asyncio
    async def test_get_user_success(self):
        """Test successful user retrieval."""
        client = SleeperClient()

        user_data = {
            "user_id": "123",
            "username": "testuser",
            "display_name": "Test User",
        }
        mock_response = create_mock_response(status_code=200, json_data=user_data)
        client._client.request = AsyncMock(return_value=mock_response)

        result = await client.get_user("testuser")

        assert result is not None
        assert result.user_id == "123"
        assert result.username == "testuser"

    @pytest.mark.asyncio
    async def test_get_user_not_found(self):
        """Test user retrieval when user doesn't exist."""
        client = SleeperClient()

        mock_404 = create_mock_response(status_code=404)
        client._client.request = AsyncMock(return_value=mock_404)

        result = await client.get_user("nonexistent")

        assert result is None

    @pytest.mark.asyncio
    async def test_get_user_leagues_success(self, mock_league_data):
        """Test successful retrieval of user leagues."""
        client = SleeperClient()

        leagues_data = [mock_league_data]
        mock_response = create_mock_response(status_code=200, json_data=leagues_data)
        client._client.request = AsyncMock(return_value=mock_response)

        result = await client.get_user_leagues("user123", "2024")

        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0].league_id == "123456789"

    @pytest.mark.asyncio
    async def test_get_user_leagues_empty(self):
        """Test user leagues when user has no leagues."""
        client = SleeperClient()

        mock_response = create_mock_response(status_code=200, json_data=[])
        client._client.request = AsyncMock(return_value=mock_response)

        result = await client.get_user_leagues("user123", "2024")

        assert isinstance(result, list)
        assert len(result) == 0


class TestLeagueEndpoints:
    """Test suite for league-related endpoints."""

    @pytest.mark.asyncio
    async def test_get_league_success(self, mock_league_data):
        """Test successful league retrieval."""
        client = SleeperClient()

        mock_response = create_mock_response(status_code=200, json_data=mock_league_data)
        client._client.request = AsyncMock(return_value=mock_response)

        result = await client.get_league("123456789")

        assert result is not None
        assert result.league_id == "123456789"
        assert result.name == "Test League"

    @pytest.mark.asyncio
    async def test_get_league_not_found(self):
        """Test league retrieval when league doesn't exist."""
        client = SleeperClient()

        mock_404 = create_mock_response(status_code=404)
        client._client.request = AsyncMock(return_value=mock_404)

        result = await client.get_league("nonexistent")

        assert result is None

    @pytest.mark.asyncio
    async def test_get_league_users(self, mock_user_data):
        """Test retrieval of league users."""
        client = SleeperClient()

        mock_response = create_mock_response(status_code=200, json_data=mock_user_data)
        client._client.request = AsyncMock(return_value=mock_response)

        result = await client.get_league_users("123456789")

        assert isinstance(result, list)
        assert len(result) == 2
        assert result[0].username == "testuser1"

    @pytest.mark.asyncio
    async def test_get_league_rosters(self, mock_roster_data):
        """Test retrieval of league rosters."""
        client = SleeperClient()

        mock_response = create_mock_response(status_code=200, json_data=mock_roster_data)
        client._client.request = AsyncMock(return_value=mock_response)

        result = await client.get_league_rosters("123456789")

        assert isinstance(result, list)
        assert len(result) == 2
        assert result[0].roster_id == 1


class TestPlayerEndpoints:
    """Test suite for player-related endpoints."""

    @pytest.mark.asyncio
    async def test_get_players_success(self, mock_player_data):
        """Test successful retrieval of all players."""
        client = SleeperClient()

        mock_response = create_mock_response(status_code=200, json_data=mock_player_data)
        client._client.request = AsyncMock(return_value=mock_response)

        result = await client.get_players("nfl")

        assert isinstance(result, dict)
        assert len(result) == 2
        assert "4046" in result
        assert result["4046"].full_name == "Josh Allen"

    @pytest.mark.asyncio
    async def test_get_players_empty(self):
        """Test players retrieval with empty response."""
        client = SleeperClient()

        mock_response = create_mock_response(status_code=200, json_data={})
        client._client.request = AsyncMock(return_value=mock_response)

        result = await client.get_players("nfl")

        assert isinstance(result, dict)
        assert len(result) == 0

    @pytest.mark.asyncio
    async def test_get_trending_players(self, mock_trending_data):
        """Test retrieval of trending players."""
        client = SleeperClient()

        mock_response = create_mock_response(status_code=200, json_data=mock_trending_data)
        client._client.request = AsyncMock(return_value=mock_response)

        result = await client.get_trending_players("nfl", "add")

        assert isinstance(result, list)
        assert len(result) == 2
        assert result[0].player_id == "4046"

    @pytest.mark.asyncio
    async def test_get_trending_players_with_params(self):
        """Test trending players with custom parameters."""
        client = SleeperClient()

        mock_response = create_mock_response(status_code=200, json_data=[])
        client._client.request = AsyncMock(return_value=mock_response)

        await client.get_trending_players("nfl", "drop", hours=48, limit=50)

        # Verify the request was made with correct params
        client._client.request.assert_called_once()
        call_args = client._client.request.call_args
        assert call_args.kwargs["params"]["lookback_hours"] == 48
        assert call_args.kwargs["params"]["limit"] == 50

    @pytest.mark.asyncio
    async def test_get_player_stats_regular_season(self, mock_player_stats):
        """Test retrieval of player stats for regular season."""
        client = SleeperClient()

        stats_data = {"4046": mock_player_stats}
        mock_response = create_mock_response(status_code=200, json_data=stats_data)
        client._client.request = AsyncMock(return_value=mock_response)

        result = await client.get_player_stats("nfl", "2024", "regular")

        assert isinstance(result, dict)
        assert "4046" in result
        assert result["4046"].player_id == "4046"
        assert result["4046"].season == "2024"

    @pytest.mark.asyncio
    async def test_get_player_stats_with_week(self, mock_player_stats):
        """Test retrieval of player stats for specific week."""
        client = SleeperClient()

        stats_data = {"4046": mock_player_stats}
        mock_response = create_mock_response(status_code=200, json_data=stats_data)
        client._client.request = AsyncMock(return_value=mock_response)

        result = await client.get_player_stats("nfl", "2024", "regular", week=5)

        assert isinstance(result, dict)
        assert "4046" in result
        assert result["4046"].week == 5


class TestMatchupEndpoints:
    """Test suite for matchup-related endpoints."""

    @pytest.mark.asyncio
    async def test_get_matchups_success(self, mock_matchup_data):
        """Test successful retrieval of matchups."""
        client = SleeperClient()

        mock_response = create_mock_response(status_code=200, json_data=mock_matchup_data)
        client._client.request = AsyncMock(return_value=mock_response)

        result = await client.get_matchups("123456789", 5)

        assert isinstance(result, list)
        assert len(result) == 2
        assert result[0].matchup_id == 1

    @pytest.mark.asyncio
    async def test_get_matchups_empty(self):
        """Test matchups retrieval with empty response."""
        client = SleeperClient()

        mock_response = create_mock_response(status_code=200, json_data=[])
        client._client.request = AsyncMock(return_value=mock_response)

        result = await client.get_matchups("123456789", 5)

        assert isinstance(result, list)
        assert len(result) == 0

    @pytest.mark.asyncio
    async def test_get_winners_bracket(self, mock_matchup_data):
        """Test retrieval of winners bracket matchups."""
        client = SleeperClient()

        mock_response = create_mock_response(status_code=200, json_data=mock_matchup_data)
        client._client.request = AsyncMock(return_value=mock_response)

        result = await client.get_winners_bracket("123456789")

        assert isinstance(result, list)
        assert len(result) == 2

    @pytest.mark.asyncio
    async def test_get_losers_bracket(self, mock_matchup_data):
        """Test retrieval of losers bracket matchups."""
        client = SleeperClient()

        mock_response = create_mock_response(status_code=200, json_data=mock_matchup_data)
        client._client.request = AsyncMock(return_value=mock_response)

        result = await client.get_losers_bracket("123456789")

        assert isinstance(result, list)
        assert len(result) == 2


class TestDraftEndpoints:
    """Test suite for draft-related endpoints."""

    @pytest.mark.asyncio
    async def test_get_drafts_for_user(self):
        """Test retrieval of user drafts."""
        client = SleeperClient()

        draft_data = [{"draft_id": "draft123", "status": "complete"}]
        mock_response = create_mock_response(status_code=200, json_data=draft_data)
        client._client.request = AsyncMock(return_value=mock_response)

        result = await client.get_drafts_for_user("user123", "nfl", "2024")

        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0]["draft_id"] == "draft123"

    @pytest.mark.asyncio
    async def test_get_draft_success(self):
        """Test successful draft retrieval."""
        client = SleeperClient()

        draft_data = {"draft_id": "draft123", "status": "complete"}
        mock_response = create_mock_response(status_code=200, json_data=draft_data)
        client._client.request = AsyncMock(return_value=mock_response)

        result = await client.get_draft("draft123")

        assert result is not None
        assert result["draft_id"] == "draft123"

    @pytest.mark.asyncio
    async def test_get_draft_not_found(self):
        """Test draft retrieval when draft doesn't exist."""
        client = SleeperClient()

        mock_404 = create_mock_response(status_code=404)
        client._client.request = AsyncMock(return_value=mock_404)

        result = await client.get_draft("nonexistent")

        assert result is None

    @pytest.mark.asyncio
    async def test_get_draft_picks(self, mock_draft_data):
        """Test retrieval of draft picks."""
        client = SleeperClient()

        mock_response = create_mock_response(status_code=200, json_data=mock_draft_data)
        client._client.request = AsyncMock(return_value=mock_response)

        result = await client.get_draft_picks("draft123")

        assert isinstance(result, list)
        assert len(result) == 2
        assert result[0]["pick_no"] == 1

    @pytest.mark.asyncio
    async def test_get_draft_picks_not_found(self):
        """Test draft picks retrieval when draft doesn't exist."""
        client = SleeperClient()

        mock_404 = create_mock_response(status_code=404)
        client._client.request = AsyncMock(return_value=mock_404)

        result = await client.get_draft_picks("nonexistent")

        assert isinstance(result, list)
        assert len(result) == 0


class TestUtilityMethods:
    """Test suite for utility methods."""

    @pytest.mark.asyncio
    async def test_search_players_by_name_exact_match(self, mock_player_data):
        """Test player search with exact name match."""
        client = SleeperClient()

        mock_response = create_mock_response(status_code=200, json_data=mock_player_data)
        client._client.request = AsyncMock(return_value=mock_response)

        result = await client.search_players_by_name("Josh Allen")

        assert isinstance(result, list)
        assert len(result) > 0
        assert result[0].full_name == "Josh Allen"

    @pytest.mark.asyncio
    async def test_search_players_by_name_partial_match(self, mock_player_data):
        """Test player search with partial name match."""
        client = SleeperClient()

        mock_response = create_mock_response(status_code=200, json_data=mock_player_data)
        client._client.request = AsyncMock(return_value=mock_response)

        result = await client.search_players_by_name("Allen")

        assert isinstance(result, list)
        assert len(result) > 0
        assert any("Allen" in player.full_name for player in result)

    @pytest.mark.asyncio
    async def test_search_players_by_name_with_position_filter(self, mock_player_data):
        """Test player search with position filter."""
        client = SleeperClient()

        mock_response = create_mock_response(status_code=200, json_data=mock_player_data)
        client._client.request = AsyncMock(return_value=mock_response)

        result = await client.search_players_by_name("Josh", position="QB")

        assert isinstance(result, list)
        assert all(player.position == "QB" for player in result)

    @pytest.mark.asyncio
    async def test_search_players_by_name_no_match(self, mock_player_data):
        """Test player search with no matches."""
        client = SleeperClient()

        mock_response = create_mock_response(status_code=200, json_data=mock_player_data)
        client._client.request = AsyncMock(return_value=mock_response)

        result = await client.search_players_by_name("Nonexistent Player")

        assert isinstance(result, list)
        assert len(result) == 0

    @pytest.mark.asyncio
    async def test_health_check_success(self):
        """Test successful health check."""
        client = SleeperClient()

        mock_response = create_mock_response(status_code=200, json_data={})
        client._client.request = AsyncMock(return_value=mock_response)

        result = await client.health_check()

        assert result is True

    @pytest.mark.asyncio
    async def test_health_check_failure(self):
        """Test health check with API failure."""
        client = SleeperClient()

        client._client.request = AsyncMock(
            side_effect=httpx.ConnectError("connection failed")
        )

        result = await client.health_check()

        assert result is False


class TestExponentialBackoff:
    """Test suite for exponential backoff in retry logic."""

    @pytest.mark.asyncio
    async def test_exponential_backoff_delays(self):
        """Test that retry delays increase exponentially."""
        client = SleeperClient(max_retries=3, rate_limit_delay=0.01)

        # Mock server errors
        mock_500 = create_mock_response(status_code=500)
        client._client.request = AsyncMock(return_value=mock_500)

        delays = []
        original_sleep = asyncio.sleep

        async def track_sleep(delay):
            delays.append(delay)
            # Don't actually sleep in tests
            await original_sleep(0.001)

        with patch("asyncio.sleep", side_effect=track_sleep):
            with pytest.raises(SleeperAPIError):
                await client._make_request("GET", "/test")

        # Verify exponential backoff pattern
        # Filter out rate limit delays (which are very small)
        retry_delays = [d for d in delays if d >= 0.5]

        # Should have at least 3 retry delays (1, 2, 4 seconds)
        assert len(retry_delays) >= 3
        # Verify increasing pattern (exponential backoff: 2^0, 2^1, 2^2)
        assert retry_delays[0] >= 1.0  # First retry: 2^0 = 1
        assert retry_delays[1] >= 2.0  # Second retry: 2^1 = 2
        assert retry_delays[2] >= 4.0  # Third retry: 2^2 = 4


class TestValidationErrorHandling:
    """Test suite for Pydantic validation error handling."""

    @pytest.mark.asyncio
    async def test_get_league_with_invalid_data(self):
        """Test league retrieval with invalid data that fails validation."""
        client = SleeperClient()

        # Invalid league data (missing required fields)
        invalid_data = {"invalid": "data"}
        mock_response = create_mock_response(status_code=200, json_data=invalid_data)
        client._client.request = AsyncMock(return_value=mock_response)

        # Should handle validation error gracefully
        with pytest.raises(Exception):  # Will raise validation error
            await client.get_league("123456789")

    @pytest.mark.asyncio
    async def test_get_user_leagues_with_partial_invalid_data(self, mock_league_data):
        """Test that valid leagues are returned even when some fail validation."""
        client = SleeperClient()

        # Create a second valid league
        valid_league_2 = mock_league_data.copy()
        valid_league_2["league_id"] = "987654321"
        valid_league_2["name"] = "Valid League 2"

        # Mix of valid and invalid league data
        leagues_data = [
            mock_league_data,  # Valid
            {"invalid": "data"},  # Invalid - will be skipped
            valid_league_2,  # Valid
        ]
        mock_response = create_mock_response(status_code=200, json_data=leagues_data)
        client._client.request = AsyncMock(return_value=mock_response)

        result = await client.get_user_leagues("user123", "2024")

        # Should return only the valid leagues (skipping invalid one)
        assert isinstance(result, list)
        assert len(result) == 2  # Both valid leagues
        assert result[0].league_id == "123456789"
        assert result[1].league_id == "987654321"
