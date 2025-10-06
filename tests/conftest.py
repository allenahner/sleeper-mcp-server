"""
Pytest configuration and shared fixtures for Sleeper MCP Server tests.

This module provides common fixtures and test utilities for all test modules.
"""

from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from sleeper_mcp_server.cache import CacheManager
from sleeper_mcp_server.sleeper_client import SleeperClient

# Import factory functions for flexible test data generation
from tests.factories import (
    UserDataFactory,
    create_draft_picks,
    create_league_dict,
    create_matchup_list,
    create_player_dict,
    create_players_dict,
    create_roster_list,
    create_stats_dict,
    create_trending_list,
    create_user_list,
)

# ============================================================================
# Mock Data Fixtures (Using Factories)
# ============================================================================


@pytest.fixture
def mock_player_data() -> Dict[str, Any]:
    """Sample player data from Sleeper API using factories with specific IDs for tests."""
    # Create specific players for backward compatibility with existing tests
    return {
        "4046": create_player_dict(
            player_id="4046",
            first_name="Josh",
            last_name="Allen",
            full_name="Josh Allen",
            position="QB",
            team="BUF",
            status="Active",
            age=27,
            years_exp=6,
        ),
        "7564": create_player_dict(
            player_id="7564",
            first_name="Justin",
            last_name="Jefferson",
            full_name="Justin Jefferson",
            position="WR",
            team="MIN",
            status="Active",
            age=24,
            years_exp=4,
        ),
    }


@pytest.fixture
def mock_league_data() -> Dict[str, Any]:
    """Sample league data from Sleeper API using factories."""
    return create_league_dict(league_id="123456789", name="Test League")


@pytest.fixture
def mock_roster_data() -> List[Dict[str, Any]]:
    """Sample roster data from Sleeper API using factories."""
    return create_roster_list(count=2, league_id="123456789")


@pytest.fixture
def mock_user_data() -> List[Dict[str, Any]]:
    """Sample user data from Sleeper API using factories with specific data for tests."""
    return [
        UserDataFactory.build(
            user_id="user123", username="testuser1", display_name="Test User 1"
        ),
        UserDataFactory.build(
            user_id="user456", username="testuser2", display_name="Test User 2"
        ),
    ]


@pytest.fixture
def mock_draft_data() -> List[Dict[str, Any]]:
    """Sample draft picks data from Sleeper API using factories."""
    return create_draft_picks(count=2)


@pytest.fixture
def mock_matchup_data() -> List[Dict[str, Any]]:
    """Sample matchup data from Sleeper API using factories."""
    return create_matchup_list(count=2, matchup_id=1)


@pytest.fixture
def mock_trending_data() -> List[Dict[str, Any]]:
    """Sample trending players data from Sleeper API using factories with specific IDs."""
    from tests.factories import TrendingPlayerFactory

    return [
        TrendingPlayerFactory.build(player_id="4046", count=150),
        TrendingPlayerFactory.build(player_id="7564", count=120),
    ]


@pytest.fixture
def mock_player_stats() -> Dict[str, Any]:
    """Sample player stats data from Sleeper API using factories."""
    return create_stats_dict(
        gp=8,
        pass_yd=2100,
        pass_td=18,
        pass_int=4,
        rush_yd=250,
        rush_td=3,
        pts_ppr=215.5,
    )


# ============================================================================
# Client and Server Fixtures
# ============================================================================


@pytest.fixture
def cache_manager() -> CacheManager:
    """Create a CacheManager instance for testing."""
    return CacheManager()


@pytest.fixture
def mock_httpx_client() -> AsyncMock:
    """Create a mocked httpx.AsyncClient."""
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    # Create a mock response object
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = {}
    mock_response.raise_for_status = MagicMock()

    mock_client.get = AsyncMock(return_value=mock_response)
    mock_client.aclose = AsyncMock()

    return mock_client


@pytest.fixture
async def sleeper_client(mock_httpx_client: AsyncMock) -> SleeperClient:
    """Create a SleeperClient with mocked HTTP client."""
    client = SleeperClient()
    # Replace the real client with our mock
    client.client = mock_httpx_client
    yield client
    await client.close()


# ============================================================================
# HTTP Response Helpers
# ============================================================================


def create_mock_response(
    status_code: int = 200,
    json_data: Any = None,
    headers: Dict[str, str] = None,
) -> MagicMock:
    """
    Create a mock httpx.Response object.

    Args:
        status_code: HTTP status code
        json_data: Data to return from .json()
        headers: Response headers

    Returns:
        Mock response object
    """
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = status_code
    mock_response.headers = headers or {}

    if json_data is not None:
        mock_response.json.return_value = json_data

    # Add raise_for_status method
    if 400 <= status_code < 600:
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            message=f"HTTP {status_code}",
            request=MagicMock(),
            response=mock_response,
        )
    else:
        mock_response.raise_for_status = MagicMock()

    return mock_response


def create_rate_limited_response() -> MagicMock:
    """Create a mock 429 rate limit response."""
    return create_mock_response(
        status_code=429,
        headers={"Retry-After": "5"},
    )


# ============================================================================
# Async Test Helpers
# ============================================================================


@pytest.fixture
def event_loop():
    """Create an instance of the default event loop for the test session."""
    import asyncio

    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(autouse=True)
def mock_asyncio_sleep(monkeypatch):
    """Mock asyncio.sleep to speed up tests by avoiding actual delays.

    This fixture is automatically used for all tests to eliminate sleep delays
    in retry logic, rate limiting, and other time-based operations.
    """
    async def instant_sleep(_seconds):
        """Instant sleep that completes immediately."""
        pass

    monkeypatch.setattr("asyncio.sleep", instant_sleep)


# ============================================================================
# Pytest Configuration
# ============================================================================


def pytest_configure(config):
    """Configure pytest with custom markers."""
    config.addinivalue_line("markers", "slow: marks tests as slow")
    config.addinivalue_line("markers", "integration: marks integration tests")
    config.addinivalue_line("markers", "unit: marks unit tests")


# ============================================================================
# Assertion Helpers
# ============================================================================


def assert_valid_tool_response(response: Dict[str, Any]) -> None:
    """
    Assert that a tool response has the expected structure.

    Args:
        response: Tool response dictionary
    """
    assert isinstance(response, dict), "Response must be a dictionary"
    assert "content" in response, "Response must have 'content' key"

    content = response["content"]
    assert isinstance(content, list), "Content must be a list"
    assert len(content) > 0, "Content must not be empty"

    # Check first item is text
    first_item = content[0]
    assert "type" in first_item, "Content item must have 'type'"
    assert first_item["type"] == "text", "First content item must be text"
    assert "text" in first_item, "Text content must have 'text' field"


def assert_error_response(response: Dict[str, Any], expected_error: str = None) -> None:
    """
    Assert that a response contains an error.

    Args:
        response: Tool response dictionary
        expected_error: Optional substring to check in error message
    """
    assert isinstance(response, dict), "Response must be a dictionary"

    # Could be in various formats
    if "error" in response:
        error_msg = response["error"]
    elif "content" in response:
        content = response["content"][0]["text"]
        assert "error" in content.lower() or "failed" in content.lower()
        error_msg = content
    else:
        raise AssertionError("No error found in response")

    if expected_error:
        assert expected_error.lower() in error_msg.lower()
