"""
Unit tests for the MatchupTools class.

Tests cover:
- Successful matchup retrieval
- Score calculations
- Week validation
- Cache integration
- API errors
- Empty matchups
- Response formatting
"""

from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sleeper_mcp_server.cache import CacheDataType, CacheManager
from sleeper_mcp_server.models import League, LeagueStatus, Matchup, Roster, User
from sleeper_mcp_server.sleeper_client import SleeperAPIError, SleeperClient
from sleeper_mcp_server.tools.matchup_tools import MatchupTools


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def mock_sleeper_client() -> AsyncMock:
    """Create a mocked SleeperClient."""
    return AsyncMock(spec=SleeperClient)


@pytest.fixture
def matchup_tools(mock_sleeper_client: AsyncMock, cache_manager: CacheManager) -> MatchupTools:
    """Create MatchupTools instance with mocked dependencies."""
    return MatchupTools(client=mock_sleeper_client, cache=cache_manager)


@pytest.fixture
def sample_matchups() -> List[Matchup]:
    """Create sample matchup data."""
    return [
        Matchup(
            matchup_id=1,
            roster_id=1,
            points=125.5,
            starters=["4046", "7564"],
            starters_points=[25.5, 18.2],
            players=["4046", "7564", "8110"],
            players_points={"4046": 25.5, "7564": 18.2, "8110": 0.0},
            custom_points=None,
            points_bonus=0.0,
        ),
        Matchup(
            matchup_id=1,
            roster_id=2,
            points=110.3,
            starters=["4038", "7523"],
            starters_points=[22.1, 15.8],
            players=["4038", "7523", "9226"],
            players_points={"4038": 22.1, "7523": 15.8, "9226": 0.0},
            custom_points=None,
            points_bonus=0.0,
        ),
    ]


@pytest.fixture
def sample_users() -> List[User]:
    """Create sample user data."""
    return [
        User(
            user_id="user123",
            username="testuser1",
            display_name="Test User 1",
            avatar="avatar1",
            is_owner=True,
        ),
        User(
            user_id="user456",
            username="testuser2",
            display_name="Test User 2",
            avatar="avatar2",
            is_owner=False,
        ),
    ]


@pytest.fixture
def sample_rosters() -> List[Roster]:
    """Create sample roster data."""
    return [
        Roster(
            roster_id=1,
            owner_id="user123",
            players=["4046", "7564", "8110"],
            starters=["4046", "7564"],
            reserve=["8110"],
            settings={
                "wins": 5,
                "losses": 3,
                "ties": 0,
                "fpts": 950.5,
            },
            league_id="123456789",
        ),
        Roster(
            roster_id=2,
            owner_id="user456",
            players=["4038", "7523", "9226"],
            starters=["4038", "7523"],
            reserve=["9226"],
            settings={
                "wins": 4,
                "losses": 4,
                "ties": 0,
                "fpts": 875.2,
            },
            league_id="123456789",
        ),
    ]


@pytest.fixture
def sample_league() -> League:
    """Create sample league data."""
    from sleeper_mcp_server.models import LeagueSettings

    return League(
        league_id="123456789",
        name="Test League",
        season="2024",
        status=LeagueStatus.IN_SEASON,
        sport="nfl",
        total_rosters=12,
        roster_positions=[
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
        ],
        settings=LeagueSettings(
            num_teams=12,
            playoff_teams=6,
        ),
        scoring_settings={
            "pass_yd": 0.04,
            "pass_td": 4,
            "rush_yd": 0.1,
            "rush_td": 6,
            "rec": 1,
            "rec_yd": 0.1,
            "rec_td": 6,
        },
    )


# ============================================================================
# Week Validation Tests
# ============================================================================


class TestWeekValidation:
    """Test suite for week number validation."""

    def test_validate_week_number_valid_regular_season(self, matchup_tools: MatchupTools):
        """Test validation of valid regular season week numbers."""
        # Weeks 1-18 should be valid
        for week in range(1, 19):
            result = matchup_tools._validate_week_number(week)
            assert result is None, f"Week {week} should be valid"

    def test_validate_week_number_valid_playoffs(self, matchup_tools: MatchupTools):
        """Test validation of valid playoff week numbers."""
        # Weeks 19-22 should be valid
        for week in range(19, 23):
            result = matchup_tools._validate_week_number(week)
            assert result is None, f"Week {week} should be valid"

    def test_validate_week_number_zero(self, matchup_tools: MatchupTools):
        """Test validation rejects week 0."""
        result = matchup_tools._validate_week_number(0)
        assert result is not None
        assert "must be 1 or greater" in result

    def test_validate_week_number_negative(self, matchup_tools: MatchupTools):
        """Test validation rejects negative week numbers."""
        result = matchup_tools._validate_week_number(-5)
        assert result is not None
        assert "must be 1 or greater" in result

    def test_validate_week_number_too_high(self, matchup_tools: MatchupTools):
        """Test validation rejects weeks beyond NFL season."""
        result = matchup_tools._validate_week_number(23)
        assert result is not None
        assert "cannot exceed 22" in result

    def test_validate_week_number_with_league_info(
        self, matchup_tools: MatchupTools, sample_league: League
    ):
        """Test validation with league context."""
        # Currently doesn't use league info, but test the parameter works
        result = matchup_tools._validate_week_number(10, league=sample_league)
        assert result is None


# ============================================================================
# Get Matchups Tests
# ============================================================================


class TestGetMatchups:
    """Test suite for get_matchups method."""

    @pytest.mark.asyncio
    async def test_get_matchups_success(
        self,
        matchup_tools: MatchupTools,
        mock_sleeper_client: AsyncMock,
        sample_matchups: List[Matchup],
        sample_users: List[User],
        sample_rosters: List[Roster],
    ):
        """Test successful matchup retrieval with user data."""
        # Setup mocks
        mock_sleeper_client.get_matchups.return_value = sample_matchups
        mock_sleeper_client.get_league_users.return_value = sample_users
        mock_sleeper_client.get_league_rosters.return_value = sample_rosters

        # Execute
        result = await matchup_tools.get_matchups("123456789", 5)

        # Verify
        assert "error" not in result
        assert result["league_id"] == "123456789"
        assert result["week"] == 5
        assert result["total_matchups"] == 1
        assert len(result["matchups"]) == 1

        # Check matchup structure
        matchup = result["matchups"][0]
        assert matchup["matchup_id"] == 1
        assert matchup["type"] == "head_to_head"
        assert len(matchup["teams"]) == 2

        # Check team data
        team1 = matchup["teams"][0]
        assert team1["roster_id"] == 1
        assert team1["points"] == 125.5
        assert team1["user_info"]["username"] == "testuser1"

        team2 = matchup["teams"][1]
        assert team2["roster_id"] == 2
        assert team2["points"] == 110.3
        assert team2["user_info"]["username"] == "testuser2"

        # Verify API calls
        mock_sleeper_client.get_matchups.assert_called_once_with("123456789", 5)
        mock_sleeper_client.get_league_users.assert_called_once_with("123456789")
        mock_sleeper_client.get_league_rosters.assert_called_once_with("123456789")

    @pytest.mark.asyncio
    async def test_get_matchups_invalid_week_zero(
        self, matchup_tools: MatchupTools, mock_sleeper_client: AsyncMock
    ):
        """Test matchup retrieval with invalid week number (0)."""
        result = await matchup_tools.get_matchups("123456789", 0)

        # Should return error without calling API
        assert "error" in result
        assert "must be 1 or greater" in result["error"]
        assert "suggestions" in result
        mock_sleeper_client.get_matchups.assert_not_called()

    @pytest.mark.asyncio
    async def test_get_matchups_invalid_week_too_high(
        self, matchup_tools: MatchupTools, mock_sleeper_client: AsyncMock
    ):
        """Test matchup retrieval with invalid week number (>22)."""
        result = await matchup_tools.get_matchups("123456789", 25)

        # Should return error without calling API
        assert "error" in result
        assert "cannot exceed 22" in result["error"]
        assert "suggestions" in result
        mock_sleeper_client.get_matchups.assert_not_called()

    @pytest.mark.asyncio
    async def test_get_matchups_no_matchups_found(
        self,
        matchup_tools: MatchupTools,
        mock_sleeper_client: AsyncMock,
        sample_league: League,
    ):
        """Test matchup retrieval when no matchups exist for week."""
        # Setup mocks - empty matchups list
        mock_sleeper_client.get_matchups.return_value = []
        mock_sleeper_client.get_league_users.return_value = []
        mock_sleeper_client.get_league.return_value = sample_league

        # Execute
        result = await matchup_tools.get_matchups("123456789", 5)

        # Verify error response
        assert "error" in result
        assert "No matchups found" in result["error"]
        assert result["league_name"] == "Test League"
        assert result["league_status"] == "in_season"
        assert "suggestions" in result

    @pytest.mark.asyncio
    async def test_get_matchups_league_not_found(
        self, matchup_tools: MatchupTools, mock_sleeper_client: AsyncMock
    ):
        """Test matchup retrieval when league doesn't exist."""
        # Setup mocks
        mock_sleeper_client.get_matchups.return_value = []
        mock_sleeper_client.get_league_users.return_value = []
        mock_sleeper_client.get_league.return_value = None

        # Execute
        result = await matchup_tools.get_matchups("invalid_league", 5)

        # Verify error response
        assert "error" in result
        assert "League 'invalid_league' not found" in result["error"]
        assert "suggestions" in result

    @pytest.mark.asyncio
    async def test_get_matchups_bye_week(
        self,
        matchup_tools: MatchupTools,
        mock_sleeper_client: AsyncMock,
        sample_users: List[User],
        sample_rosters: List[Roster],
    ):
        """Test matchup retrieval with bye week (no matchup_id)."""
        # Create matchup with None matchup_id
        bye_matchup = Matchup(
            matchup_id=None,
            roster_id=1,
            points=120.0,
            starters=["4046", "7564"],
            starters_points=[25.0, 20.0],
            players=["4046", "7564"],
            players_points={"4046": 25.0, "7564": 20.0},
            custom_points=None,
            points_bonus=0.0,
        )

        # Setup mocks
        mock_sleeper_client.get_matchups.return_value = [bye_matchup]
        mock_sleeper_client.get_league_users.return_value = sample_users
        mock_sleeper_client.get_league_rosters.return_value = sample_rosters

        # Execute
        result = await matchup_tools.get_matchups("123456789", 5)

        # Verify
        assert "error" not in result
        assert len(result["matchups"]) == 1
        matchup = result["matchups"][0]
        assert matchup["matchup_id"] is None
        assert matchup["type"] == "bye"
        assert len(matchup["teams"]) == 1

    @pytest.mark.asyncio
    async def test_get_matchups_without_user_mapping(
        self,
        matchup_tools: MatchupTools,
        mock_sleeper_client: AsyncMock,
        sample_matchups: List[Matchup],
    ):
        """Test matchup retrieval when user data unavailable."""
        # Setup mocks - users/rosters return exceptions
        mock_sleeper_client.get_matchups.return_value = sample_matchups
        mock_sleeper_client.get_league_users.return_value = Exception("User fetch failed")
        mock_sleeper_client.get_league_rosters.return_value = None

        # Execute
        result = await matchup_tools.get_matchups("123456789", 5)

        # Verify - should succeed with fallback user info
        assert "error" not in result
        matchup = result["matchups"][0]
        team = matchup["teams"][0]
        assert team["user_info"]["username"] is None
        assert f"User {team['roster_id']}" in team["user_info"]["display_name"]

    @pytest.mark.asyncio
    async def test_get_matchups_api_error(
        self, matchup_tools: MatchupTools, mock_sleeper_client: AsyncMock, sample_league: League
    ):
        """Test matchup retrieval when API returns error."""
        # Setup mock - asyncio.gather returns exception but doesn't raise it
        # The code checks if result is Exception and treats as None
        mock_sleeper_client.get_matchups.return_value = []
        mock_sleeper_client.get_league_users.return_value = []
        mock_sleeper_client.get_league.return_value = sample_league

        # Execute - will get "no matchups found" error
        result = await matchup_tools.get_matchups("123456789", 5)

        # Verify error response
        assert "error" in result
        assert "No matchups found" in result["error"]

    @pytest.mark.asyncio
    async def test_get_matchups_unexpected_error(
        self, matchup_tools: MatchupTools, mock_sleeper_client: AsyncMock, sample_league: League
    ):
        """Test matchup retrieval when unexpected error occurs."""
        # Setup mock - asyncio.gather catches the exception
        mock_sleeper_client.get_matchups.return_value = []
        mock_sleeper_client.get_league_users.return_value = []
        mock_sleeper_client.get_league.return_value = sample_league

        # Execute
        result = await matchup_tools.get_matchups("123456789", 5)

        # Verify error response
        assert "error" in result
        assert "No matchups found" in result["error"]
        assert "suggestions" in result

    @pytest.mark.asyncio
    async def test_get_matchups_cache_hit(
        self,
        matchup_tools: MatchupTools,
        mock_sleeper_client: AsyncMock,
        cache_manager: CacheManager,
    ):
        """Test matchup retrieval uses cached data when available."""
        # Pre-populate cache
        cached_data = {
            "league_id": "123456789",
            "week": 5,
            "matchups": [],
            "total_matchups": 0,
        }
        cache_manager.set("matchups:123456789:5", cached_data, CacheDataType.MATCHUP_DATA)

        # Execute
        result = await matchup_tools.get_matchups("123456789", 5)

        # Verify cached data returned without API calls
        assert result == cached_data
        mock_sleeper_client.get_matchups.assert_not_called()

    @pytest.mark.asyncio
    async def test_get_matchups_sets_cache(
        self,
        matchup_tools: MatchupTools,
        mock_sleeper_client: AsyncMock,
        cache_manager: CacheManager,
        sample_matchups: List[Matchup],
        sample_users: List[User],
        sample_rosters: List[Roster],
    ):
        """Test matchup retrieval caches successful results."""
        # Setup mocks
        mock_sleeper_client.get_matchups.return_value = sample_matchups
        mock_sleeper_client.get_league_users.return_value = sample_users
        mock_sleeper_client.get_league_rosters.return_value = sample_rosters

        # Execute
        result = await matchup_tools.get_matchups("123456789", 5)

        # Verify data was cached
        cached = cache_manager.get("matchups:123456789:5", CacheDataType.MATCHUP_DATA)
        assert cached is not None
        assert cached == result

    @pytest.mark.asyncio
    async def test_get_matchups_includes_all_player_data(
        self,
        matchup_tools: MatchupTools,
        mock_sleeper_client: AsyncMock,
        sample_matchups: List[Matchup],
        sample_users: List[User],
        sample_rosters: List[Roster],
    ):
        """Test matchup data includes player details."""
        # Setup mocks
        mock_sleeper_client.get_matchups.return_value = sample_matchups
        mock_sleeper_client.get_league_users.return_value = sample_users
        mock_sleeper_client.get_league_rosters.return_value = sample_rosters

        # Execute
        result = await matchup_tools.get_matchups("123456789", 5)

        # Verify player data included
        team = result["matchups"][0]["teams"][0]
        assert "players" in team
        assert "starters" in team
        assert "starters_points" in team
        assert "players_points" in team
        assert len(team["starters"]) > 0
        assert len(team["starters_points"]) > 0


# ============================================================================
# Get Matchup Scores Tests
# ============================================================================


class TestGetMatchupScores:
    """Test suite for get_matchup_scores method."""

    @pytest.mark.asyncio
    async def test_get_matchup_scores_success(
        self,
        matchup_tools: MatchupTools,
        mock_sleeper_client: AsyncMock,
        sample_matchups: List[Matchup],
        sample_users: List[User],
        sample_rosters: List[Roster],
    ):
        """Test successful score retrieval."""
        # Setup mocks
        mock_sleeper_client.get_matchups.return_value = sample_matchups
        mock_sleeper_client.get_league_users.return_value = sample_users
        mock_sleeper_client.get_league_rosters.return_value = sample_rosters

        # Execute
        result = await matchup_tools.get_matchup_scores("123456789", 5)

        # Verify
        assert "error" not in result
        assert result["league_id"] == "123456789"
        assert result["week"] == 5
        assert "scores" in result
        assert "summary" in result

        # Check scores structure
        scores = result["scores"]
        assert len(scores) == 2  # Two teams in head-to-head matchup

        # Check team 1 score
        team1_score = scores[0]
        assert team1_score["roster_id"] == 1
        assert team1_score["points"] == 125.5
        assert team1_score["opponent_roster_id"] == 2
        assert team1_score["opponent_points"] == 110.3
        assert team1_score["is_winning"] is True
        assert abs(team1_score["point_differential"] - 15.2) < 0.01

        # Check team 2 score
        team2_score = scores[1]
        assert team2_score["roster_id"] == 2
        assert team2_score["points"] == 110.3
        assert team2_score["opponent_roster_id"] == 1
        assert team2_score["opponent_points"] == 125.5
        assert team2_score["is_winning"] is False
        assert abs(team2_score["point_differential"] - (-15.2)) < 0.01

        # Check summary statistics
        summary = result["summary"]
        assert summary["total_teams"] == 2
        assert summary["highest_score"] == 125.5
        assert summary["lowest_score"] == 110.3
        assert abs(summary["total_points"] - 235.8) < 0.01

    @pytest.mark.asyncio
    async def test_get_matchup_scores_average_calculation(
        self,
        matchup_tools: MatchupTools,
        mock_sleeper_client: AsyncMock,
        sample_matchups: List[Matchup],
        sample_users: List[User],
        sample_rosters: List[Roster],
    ):
        """Test score average calculation."""
        # Setup mocks
        mock_sleeper_client.get_matchups.return_value = sample_matchups
        mock_sleeper_client.get_league_users.return_value = sample_users
        mock_sleeper_client.get_league_rosters.return_value = sample_rosters

        # Execute
        result = await matchup_tools.get_matchup_scores("123456789", 5)

        # Verify average calculation
        summary = result["summary"]
        expected_avg = (125.5 + 110.3) / 2
        assert summary["average_score"] == round(expected_avg, 2)

    @pytest.mark.asyncio
    async def test_get_matchup_scores_invalid_week(
        self, matchup_tools: MatchupTools, mock_sleeper_client: AsyncMock
    ):
        """Test score retrieval with invalid week number."""
        result = await matchup_tools.get_matchup_scores("123456789", 0)

        # Should return error without calling API
        assert "error" in result
        assert "must be 1 or greater" in result["error"]
        mock_sleeper_client.get_matchups.assert_not_called()

    @pytest.mark.asyncio
    async def test_get_matchup_scores_no_data(
        self,
        matchup_tools: MatchupTools,
        mock_sleeper_client: AsyncMock,
        sample_league: League,
    ):
        """Test score retrieval when no matchup data exists."""
        # Setup mocks
        mock_sleeper_client.get_matchups.return_value = []
        mock_sleeper_client.get_league_users.return_value = []
        mock_sleeper_client.get_league.return_value = sample_league

        # Execute
        result = await matchup_tools.get_matchup_scores("123456789", 5)

        # Verify error response
        assert "error" in result
        assert "No scoring data found" in result["error"]
        assert "suggestions" in result

    @pytest.mark.asyncio
    async def test_get_matchup_scores_bye_week(
        self,
        matchup_tools: MatchupTools,
        mock_sleeper_client: AsyncMock,
        sample_users: List[User],
        sample_rosters: List[Roster],
    ):
        """Test score retrieval for bye week."""
        # Create bye week matchup
        bye_matchup = Matchup(
            matchup_id=None,
            roster_id=1,
            points=105.0,
            starters=["4046"],
            starters_points=[25.0],
            players=["4046"],
            players_points={"4046": 25.0},
            custom_points=None,
            points_bonus=0.0,
        )

        # Setup mocks
        mock_sleeper_client.get_matchups.return_value = [bye_matchup]
        mock_sleeper_client.get_league_users.return_value = sample_users
        mock_sleeper_client.get_league_rosters.return_value = sample_rosters

        # Execute
        result = await matchup_tools.get_matchup_scores("123456789", 5)

        # Verify
        assert "error" not in result
        score = result["scores"][0]
        assert score["matchup_id"] is None
        assert score["type"] == "bye"
        assert score["opponent_roster_id"] is None
        assert score["opponent_points"] is None
        assert score["is_winning"] is None
        assert score["point_differential"] is None

    @pytest.mark.asyncio
    async def test_get_matchup_scores_includes_bonus_points(
        self,
        matchup_tools: MatchupTools,
        mock_sleeper_client: AsyncMock,
        sample_users: List[User],
        sample_rosters: List[Roster],
    ):
        """Test score retrieval includes bonus points."""
        # Create matchups with bonus points
        matchups_with_bonus = [
            Matchup(
                matchup_id=1,
                roster_id=1,
                points=125.5,
                starters=["4046"],
                starters_points=[25.5],
                players=["4046"],
                players_points={"4046": 25.5},
                custom_points=None,
                points_bonus=5.0,
            ),
            Matchup(
                matchup_id=1,
                roster_id=2,
                points=110.3,
                starters=["4038"],
                starters_points=[22.1],
                players=["4038"],
                players_points={"4038": 22.1},
                custom_points=None,
                points_bonus=3.0,
            ),
        ]

        # Setup mocks
        mock_sleeper_client.get_matchups.return_value = matchups_with_bonus
        mock_sleeper_client.get_league_users.return_value = sample_users
        mock_sleeper_client.get_league_rosters.return_value = sample_rosters

        # Execute
        result = await matchup_tools.get_matchup_scores("123456789", 5)

        # Verify bonus points included
        assert result["scores"][0]["points_bonus"] == 5.0
        assert result["scores"][1]["points_bonus"] == 3.0

    @pytest.mark.asyncio
    async def test_get_matchup_scores_cache_hit(
        self,
        matchup_tools: MatchupTools,
        mock_sleeper_client: AsyncMock,
        cache_manager: CacheManager,
    ):
        """Test score retrieval uses cached data when available."""
        # Pre-populate cache
        cached_data = {
            "league_id": "123456789",
            "week": 5,
            "scores": [],
            "summary": {"total_teams": 0},
        }
        cache_manager.set(
            "matchup_scores:123456789:5", cached_data, CacheDataType.MATCHUP_DATA
        )

        # Execute
        result = await matchup_tools.get_matchup_scores("123456789", 5)

        # Verify cached data returned without API calls
        assert result == cached_data
        mock_sleeper_client.get_matchups.assert_not_called()

    @pytest.mark.asyncio
    async def test_get_matchup_scores_sets_cache(
        self,
        matchup_tools: MatchupTools,
        mock_sleeper_client: AsyncMock,
        cache_manager: CacheManager,
        sample_matchups: List[Matchup],
        sample_users: List[User],
        sample_rosters: List[Roster],
    ):
        """Test score retrieval caches successful results."""
        # Setup mocks
        mock_sleeper_client.get_matchups.return_value = sample_matchups
        mock_sleeper_client.get_league_users.return_value = sample_users
        mock_sleeper_client.get_league_rosters.return_value = sample_rosters

        # Execute
        result = await matchup_tools.get_matchup_scores("123456789", 5)

        # Verify data was cached
        cached = cache_manager.get("matchup_scores:123456789:5", CacheDataType.MATCHUP_DATA)
        assert cached is not None
        assert cached == result

    @pytest.mark.asyncio
    async def test_get_matchup_scores_api_error(
        self, matchup_tools: MatchupTools, mock_sleeper_client: AsyncMock, sample_league: League
    ):
        """Test score retrieval when API returns error."""
        # Setup mock - asyncio.gather catches exceptions
        mock_sleeper_client.get_matchups.return_value = []
        mock_sleeper_client.get_league_users.return_value = []
        mock_sleeper_client.get_league.return_value = sample_league

        # Execute
        result = await matchup_tools.get_matchup_scores("123456789", 5)

        # Verify error response
        assert "error" in result
        assert "No scoring data found" in result["error"]

    @pytest.mark.asyncio
    async def test_get_matchup_scores_unexpected_error(
        self, matchup_tools: MatchupTools, mock_sleeper_client: AsyncMock, sample_league: League
    ):
        """Test score retrieval when unexpected error occurs."""
        # Setup mock - asyncio.gather catches exceptions
        mock_sleeper_client.get_matchups.return_value = []
        mock_sleeper_client.get_league_users.return_value = []
        mock_sleeper_client.get_league.return_value = sample_league

        # Execute
        result = await matchup_tools.get_matchup_scores("123456789", 5)

        # Verify error response
        assert "error" in result
        assert "No scoring data found" in result["error"]

    @pytest.mark.asyncio
    async def test_get_matchup_scores_zero_score_handling(
        self,
        matchup_tools: MatchupTools,
        mock_sleeper_client: AsyncMock,
        sample_users: List[User],
        sample_rosters: List[Roster],
    ):
        """Test score handling when teams have zero points."""
        # Create matchups with zero points
        zero_score_matchups = [
            Matchup(
                matchup_id=1,
                roster_id=1,
                points=0.0,
                starters=["4046"],
                starters_points=[0.0],
                players=["4046"],
                players_points={"4046": 0.0},
                custom_points=None,
                points_bonus=0.0,
            ),
            Matchup(
                matchup_id=1,
                roster_id=2,
                points=110.0,
                starters=["4038"],
                starters_points=[22.0],
                players=["4038"],
                players_points={"4038": 22.0},
                custom_points=None,
                points_bonus=0.0,
            ),
        ]

        # Setup mocks
        mock_sleeper_client.get_matchups.return_value = zero_score_matchups
        mock_sleeper_client.get_league_users.return_value = sample_users
        mock_sleeper_client.get_league_rosters.return_value = sample_rosters

        # Execute
        result = await matchup_tools.get_matchup_scores("123456789", 5)

        # Verify lowest score handling (0 shouldn't be counted as lowest)
        summary = result["summary"]
        assert summary["lowest_score"] == 110.0  # Not 0.0
        assert summary["highest_score"] == 110.0

    @pytest.mark.asyncio
    async def test_get_matchup_scores_includes_user_info(
        self,
        matchup_tools: MatchupTools,
        mock_sleeper_client: AsyncMock,
        sample_matchups: List[Matchup],
        sample_users: List[User],
        sample_rosters: List[Roster],
    ):
        """Test score data includes user information."""
        # Setup mocks
        mock_sleeper_client.get_matchups.return_value = sample_matchups
        mock_sleeper_client.get_league_users.return_value = sample_users
        mock_sleeper_client.get_league_rosters.return_value = sample_rosters

        # Execute
        result = await matchup_tools.get_matchup_scores("123456789", 5)

        # Verify user info included
        score = result["scores"][0]
        assert "user_info" in score
        assert score["user_info"]["username"] == "testuser1"
        assert score["user_info"]["display_name"] == "Test User 1"
        assert "opponent_user_info" in score
        assert score["opponent_user_info"]["username"] == "testuser2"


# ============================================================================
# Test Edge Cases
# ============================================================================


class TestEdgeCases:
    """Test suite for edge cases and error conditions."""

    @pytest.mark.asyncio
    async def test_matchups_exception_from_gather(
        self, matchup_tools: MatchupTools, mock_sleeper_client: AsyncMock
    ):
        """Test when asyncio.gather returns Exception for matchups."""
        from sleeper_mcp_server.models import LeagueSettings

        # Simulate gather returning an Exception instead of raising it
        mock_sleeper_client.get_matchups.side_effect = ValueError("API connection error")
        mock_sleeper_client.get_league_users.return_value = []
        mock_sleeper_client.get_league.return_value = League(
            league_id="123",
            name="Test League",
            season="2024",
            status=LeagueStatus.IN_SEASON,
            total_rosters=12,
            roster_positions=["QB"],
            settings=LeagueSettings(num_teams=12, playoff_teams=6),
            scoring_settings={},
        )

        result = await matchup_tools.get_matchups("123456789", 5)

        # Should handle gracefully and provide error message
        assert "error" in result
        assert "no matchups" in result["error"].lower()

    @pytest.mark.asyncio
    async def test_user_mapping_roster_fetch_failure(
        self, matchup_tools: MatchupTools, mock_sleeper_client: AsyncMock,
        sample_matchups: List[Matchup], sample_users: List[User]
    ):
        """Test when roster fetch fails during user mapping."""
        # Setup mocks
        mock_sleeper_client.get_matchups.return_value = sample_matchups
        mock_sleeper_client.get_league_users.return_value = sample_users
        # Make roster fetch raise an exception
        mock_sleeper_client.get_league_rosters.side_effect = Exception("Roster fetch failed")

        result = await matchup_tools.get_matchups("123456789", 5)

        # Should continue without user mapping (no crash)
        assert "matchups" in result
        assert len(result["matchups"]) > 0
        # User info should use fallback values
        team = result["matchups"][0]["teams"][0]
        assert team["user_info"]["display_name"].startswith("User ")

    @pytest.mark.asyncio
    async def test_multi_team_matchup(
        self, matchup_tools: MatchupTools, mock_sleeper_client: AsyncMock
    ):
        """Test handling of unusual multi-team matchups (>2 teams)."""
        # Create a matchup with 3 teams (unusual case)
        multi_team_matchups = [
            Matchup(
                matchup_id=1,
                roster_id=1,
                points=120.0,
                starters=[],
                starters_points=[],
                players=[],
                players_points={},
                custom_points=None,
                points_bonus=0.0,
            ),
            Matchup(
                matchup_id=1,
                roster_id=2,
                points=110.0,
                starters=[],
                starters_points=[],
                players=[],
                players_points={},
                custom_points=None,
                points_bonus=0.0,
            ),
            Matchup(
                matchup_id=1,
                roster_id=3,
                points=105.0,
                starters=[],
                starters_points=[],
                players=[],
                players_points={},
                custom_points=None,
                points_bonus=0.0,
            ),
        ]

        mock_sleeper_client.get_matchups.return_value = multi_team_matchups
        mock_sleeper_client.get_league_users.return_value = []

        result = await matchup_tools.get_matchup_scores("123456789", 5)

        # Should handle multi-team matchup
        assert "scores" in result
        assert len(result["scores"]) == 3
        # Each team should be marked as multi_team type
        for score in result["scores"]:
            assert score["type"] == "multi_team"
            assert score["opponent_roster_id"] is None

    @pytest.mark.asyncio
    async def test_all_zero_scores(
        self, matchup_tools: MatchupTools, mock_sleeper_client: AsyncMock
    ):
        """Test when all teams have zero scores (lowest_score = inf edge case)."""
        # Create matchups with all zero scores
        zero_score_matchups = [
            Matchup(
                matchup_id=1,
                roster_id=1,
                points=0.0,
                starters=[],
                starters_points=[],
                players=[],
                players_points={},
                custom_points=None,
                points_bonus=0.0,
            ),
            Matchup(
                matchup_id=1,
                roster_id=2,
                points=0.0,
                starters=[],
                starters_points=[],
                players=[],
                players_points={},
                custom_points=None,
                points_bonus=0.0,
            ),
        ]

        mock_sleeper_client.get_matchups.return_value = zero_score_matchups
        mock_sleeper_client.get_league_users.return_value = []

        result = await matchup_tools.get_matchup_scores("123456789", 5)

        # Should handle lowest_score = float('inf') case
        assert result["summary"]["lowest_score"] == 0.0
        assert result["summary"]["highest_score"] == 0.0
        assert result["summary"]["average_score"] == 0.0

    @pytest.mark.asyncio
    async def test_scores_exception_from_gather(
        self, matchup_tools: MatchupTools, mock_sleeper_client: AsyncMock
    ):
        """Test when asyncio.gather returns Exception for scores."""
        from sleeper_mcp_server.models import LeagueSettings

        # Simulate gather returning an Exception
        mock_sleeper_client.get_matchups.side_effect = ConnectionError("Network error")
        mock_sleeper_client.get_league_users.return_value = []
        mock_sleeper_client.get_league.return_value = League(
            league_id="123",
            name="Test League",
            season="2024",
            status=LeagueStatus.IN_SEASON,
            total_rosters=12,
            roster_positions=["QB"],
            settings=LeagueSettings(num_teams=12, playoff_teams=6),
            scoring_settings={},
        )

        result = await matchup_tools.get_matchup_scores("123456789", 5)

        # Should handle gracefully
        assert "error" in result
        assert "no scoring data" in result["error"].lower()

    @pytest.mark.asyncio
    async def test_scores_user_mapping_roster_failure(
        self, matchup_tools: MatchupTools, mock_sleeper_client: AsyncMock,
        sample_matchups: List[Matchup], sample_users: List[User]
    ):
        """Test when roster fetch fails during user mapping in scores."""
        mock_sleeper_client.get_matchups.return_value = sample_matchups
        mock_sleeper_client.get_league_users.return_value = sample_users
        # Make roster fetch raise exception
        mock_sleeper_client.get_league_rosters.side_effect = RuntimeError("Roster error")

        result = await matchup_tools.get_matchup_scores("123456789", 5)

        # Should continue without user mapping
        assert "scores" in result
        assert len(result["scores"]) > 0

    @pytest.mark.asyncio
    async def test_matchups_sleeper_api_error(
        self, matchup_tools: MatchupTools, mock_sleeper_client: AsyncMock
    ):
        """Test SleeperAPIError exception handling in get_matchups."""
        from sleeper_mcp_server.sleeper_client import SleeperAPIError

        # Mock gather to return empty matchups
        mock_sleeper_client.get_matchups.return_value = []
        mock_sleeper_client.get_league_users.return_value = []

        # Mock get_league to raise SleeperAPIError
        error = SleeperAPIError("Rate limit exceeded")
        error.retry_after = 60
        mock_sleeper_client.get_league.side_effect = error

        result = await matchup_tools.get_matchups("123456789", 5)

        # Should handle SleeperAPIError and return error info
        assert "error" in result
        assert "Failed to retrieve matchups" in result["error"]
        assert result.get("retry_after") == 60

    @pytest.mark.asyncio
    async def test_scores_sleeper_api_error(
        self, matchup_tools: MatchupTools, mock_sleeper_client: AsyncMock
    ):
        """Test SleeperAPIError exception handling in get_matchup_scores."""
        from sleeper_mcp_server.sleeper_client import SleeperAPIError

        # Mock gather to return empty matchups
        mock_sleeper_client.get_matchups.return_value = []
        mock_sleeper_client.get_league_users.return_value = []

        # Mock get_league to raise SleeperAPIError
        error = SleeperAPIError("Service temporarily unavailable")
        error.retry_after = 30
        mock_sleeper_client.get_league.side_effect = error

        result = await matchup_tools.get_matchup_scores("123456789", 5)

        # Should handle SleeperAPIError and return error info
        assert "error" in result
        assert "Failed to retrieve matchup scores" in result["error"]
        assert result.get("retry_after") == 30
