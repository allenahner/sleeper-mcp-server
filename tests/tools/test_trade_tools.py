"""
Unit tests for the TradeTools class.

Tests cover:
- Trade target analysis with various scenarios
- Roster needs evaluation
- Position filtering
- Cache integration
- API error handling
- Empty roster scenarios
- Response formatting and validation
"""

from typing import Dict, List
from unittest.mock import AsyncMock, MagicMock

import pytest

from sleeper_mcp_server.cache import CacheDataType, CacheManager
from sleeper_mcp_server.models import League, LeagueSettings, Player, Roster
from sleeper_mcp_server.sleeper_client import SleeperAPIError, SleeperClient
from sleeper_mcp_server.tools.trade_tools import TradeTools


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def trade_tools(cache_manager) -> TradeTools:
    """Create TradeTools instance with mocked client and real cache."""
    mock_client = AsyncMock(spec=SleeperClient)
    return TradeTools(client=mock_client, cache=cache_manager)


@pytest.fixture
def mock_league() -> League:
    """Create a mock League object."""
    return League(
        league_id="123456789",
        name="Test League",
        season="2024",
        status="in_season",
        sport="nfl",
        total_rosters=12,
        roster_positions=["QB", "RB", "RB", "WR", "WR", "TE", "FLEX", "K", "DEF", "BN", "BN"],
        scoring_settings={"pass_td": 4, "rec": 1},
        settings=LeagueSettings(
            num_teams=12,
            playoff_teams=6,
            playoff_weeks=[15, 16, 17],
        ),
    )


@pytest.fixture
def mock_rosters() -> List[Roster]:
    """Create mock Roster objects."""
    return [
        Roster(
            roster_id=1,
            owner_id="user123",
            league_id="123456789",
            players=["4046", "7564", "8110", "9001", "9002"],
            starters=["4046", "7564"],
            reserve=["8110"],
            settings={"wins": 5, "losses": 3, "fpts": 950.5},
        ),
        Roster(
            roster_id=2,
            owner_id="user456",
            league_id="123456789",
            players=["4038", "7523", "9226", "9003", "9004"],
            starters=["4038", "7523"],
            reserve=["9226"],
            settings={"wins": 4, "losses": 4, "fpts": 875.2},
        ),
        Roster(
            roster_id=3,
            owner_id="user789",
            league_id="123456789",
            players=["5000", "5001", "5002", "5003"],
            starters=["5000", "5001"],
            reserve=[],
            settings={"wins": 6, "losses": 2, "fpts": 1025.0},
        ),
    ]


@pytest.fixture
def mock_players() -> Dict[str, Player]:
    """Create mock Player objects."""
    return {
        "4046": Player(
            player_id="4046",
            full_name="Josh Allen",
            position="QB",
            team="BUF",
            status="Active",
        ),
        "7564": Player(
            player_id="7564",
            full_name="Justin Jefferson",
            position="WR",
            team="MIN",
            status="Active",
        ),
        "8110": Player(
            player_id="8110",
            full_name="Christian McCaffrey",
            position="RB",
            team="SF",
            status="Active",
        ),
        "4038": Player(
            player_id="4038",
            full_name="Patrick Mahomes",
            position="QB",
            team="KC",
            status="Active",
        ),
        "7523": Player(
            player_id="7523",
            full_name="CeeDee Lamb",
            position="WR",
            team="DAL",
            status="Active",
        ),
        "9226": Player(
            player_id="9226",
            full_name="Travis Kelce",
            position="TE",
            team="KC",
            status="Active",
        ),
        "9001": Player(
            player_id="9001",
            full_name="Saquon Barkley",
            position="RB",
            team="PHI",
            status="Active",
        ),
        "9002": Player(
            player_id="9002",
            full_name="Mark Andrews",
            position="TE",
            team="BAL",
            status="Active",
        ),
        "9003": Player(
            player_id="9003",
            full_name="Tyreek Hill",
            position="WR",
            team="MIA",
            status="Active",
        ),
        "9004": Player(
            player_id="9004",
            full_name="George Kittle",
            position="TE",
            team="SF",
            status="Active",
        ),
        "5000": Player(
            player_id="5000",
            full_name="Derrick Henry",
            position="RB",
            team="TEN",
            status="Active",
        ),
        "5001": Player(
            player_id="5001",
            full_name="Davante Adams",
            position="WR",
            team="LV",
            status="Active",
        ),
        "5002": Player(
            player_id="5002",
            full_name="Lamar Jackson",
            position="QB",
            team="BAL",
            status="Active",
        ),
        "5003": Player(
            player_id="5003",
            full_name="Nick Chubb",
            position="RB",
            team="CLE",
            status="Injured Reserve",
        ),
    }


# ============================================================================
# Test TradeTools Initialization
# ============================================================================


class TestTradeToolsInitialization:
    """Test suite for TradeTools initialization."""

    def test_init(self, trade_tools):
        """Test TradeTools initialization."""
        assert trade_tools is not None
        assert hasattr(trade_tools, "client")
        assert hasattr(trade_tools, "cache")
        assert hasattr(trade_tools, "position_groups")
        assert hasattr(trade_tools, "position_scarcity")

    def test_position_groups_defined(self, trade_tools):
        """Test that position groups are properly defined."""
        assert "QB" in trade_tools.position_groups
        assert "RB" in trade_tools.position_groups
        assert "WR" in trade_tools.position_groups
        assert "TE" in trade_tools.position_groups
        assert "FLEX" in trade_tools.position_groups
        assert trade_tools.position_groups["FLEX"] == ["RB", "WR", "TE"]

    def test_position_scarcity_weights(self, trade_tools):
        """Test that position scarcity weights are defined."""
        assert trade_tools.position_scarcity["TE"] > trade_tools.position_scarcity["RB"]
        assert trade_tools.position_scarcity["RB"] > trade_tools.position_scarcity["WR"]
        assert trade_tools.position_scarcity["WR"] > trade_tools.position_scarcity["QB"]


# ============================================================================
# Test analyze_trade_targets
# ============================================================================


class TestAnalyzeTradeTargets:
    """Test suite for analyze_trade_targets method."""

    @pytest.mark.asyncio
    async def test_successful_analysis(
        self, trade_tools, mock_league, mock_rosters, mock_players
    ):
        """Test successful trade target analysis."""
        # Setup mocks
        trade_tools.client.get_league = AsyncMock(return_value=mock_league)
        trade_tools.client.get_league_rosters = AsyncMock(return_value=mock_rosters)
        trade_tools.client.get_players = AsyncMock(return_value=mock_players)

        result = await trade_tools.analyze_trade_targets(
            league_id="123456789", roster_id=1, position=None
        )

        # Verify result structure
        assert isinstance(result, dict)
        assert "league_id" in result
        assert "roster_id" in result
        assert "roster_analysis" in result
        assert "target_teams" in result
        assert "suggested_trades" in result
        assert "player_values" in result
        assert "analysis_summary" in result

        # Verify league and roster IDs
        assert result["league_id"] == "123456789"
        assert result["roster_id"] == 1

        # Verify API calls
        trade_tools.client.get_league.assert_called_once_with("123456789")
        trade_tools.client.get_league_rosters.assert_called_once_with("123456789")
        trade_tools.client.get_players.assert_called_once_with("nfl")

    @pytest.mark.asyncio
    async def test_position_filtered_analysis(
        self, trade_tools, mock_league, mock_rosters, mock_players
    ):
        """Test trade analysis with position filter."""
        trade_tools.client.get_league = AsyncMock(return_value=mock_league)
        trade_tools.client.get_league_rosters = AsyncMock(return_value=mock_rosters)
        trade_tools.client.get_players = AsyncMock(return_value=mock_players)

        result = await trade_tools.analyze_trade_targets(
            league_id="123456789", roster_id=1, position="TE"
        )

        assert result["target_position"] == "TE"
        assert isinstance(result["suggested_trades"], list)

    @pytest.mark.asyncio
    async def test_league_not_found(self, trade_tools):
        """Test error handling when league is not found."""
        trade_tools.client.get_league = AsyncMock(return_value=None)

        result = await trade_tools.analyze_trade_targets(
            league_id="invalid", roster_id=1, position=None
        )

        assert "error" in result
        assert "not found" in result["error"].lower()
        assert "suggestions" in result

    @pytest.mark.asyncio
    async def test_empty_rosters(self, trade_tools, mock_league):
        """Test error handling when no rosters exist."""
        trade_tools.client.get_league = AsyncMock(return_value=mock_league)
        trade_tools.client.get_league_rosters = AsyncMock(return_value=[])

        result = await trade_tools.analyze_trade_targets(
            league_id="123456789", roster_id=1, position=None
        )

        assert "error" in result
        assert "no rosters" in result["error"].lower()

    @pytest.mark.asyncio
    async def test_roster_not_found(self, trade_tools, mock_league, mock_rosters):
        """Test error handling when roster ID doesn't exist."""
        trade_tools.client.get_league = AsyncMock(return_value=mock_league)
        trade_tools.client.get_league_rosters = AsyncMock(return_value=mock_rosters)

        result = await trade_tools.analyze_trade_targets(
            league_id="123456789", roster_id=999, position=None
        )

        assert "error" in result
        assert "roster id" in result["error"].lower()
        assert "not found" in result["error"].lower()

    @pytest.mark.asyncio
    async def test_cache_integration(
        self, trade_tools, mock_league, mock_rosters, mock_players, cache_manager
    ):
        """Test that results are cached properly."""
        trade_tools.client.get_league = AsyncMock(return_value=mock_league)
        trade_tools.client.get_league_rosters = AsyncMock(return_value=mock_rosters)
        trade_tools.client.get_players = AsyncMock(return_value=mock_players)

        # First call - should hit API
        result1 = await trade_tools.analyze_trade_targets(
            league_id="123456789", roster_id=1, position=None
        )

        # Second call - should hit cache
        result2 = await trade_tools.analyze_trade_targets(
            league_id="123456789", roster_id=1, position=None
        )

        # Results should be identical
        assert result1 == result2

        # API should only be called once
        assert trade_tools.client.get_league.call_count == 1

    @pytest.mark.asyncio
    async def test_api_error_handling(self, trade_tools):
        """Test handling of API errors."""
        error = SleeperAPIError("API error occurred")
        trade_tools.client.get_league = AsyncMock(side_effect=error)

        result = await trade_tools.analyze_trade_targets(
            league_id="123456789", roster_id=1, position=None
        )

        assert "error" in result
        assert "failed to analyze trade targets" in result["error"].lower()

    @pytest.mark.asyncio
    async def test_unexpected_error_handling(self, trade_tools):
        """Test handling of unexpected errors."""
        trade_tools.client.get_league = AsyncMock(side_effect=Exception("Unexpected"))

        result = await trade_tools.analyze_trade_targets(
            league_id="123456789", roster_id=1, position=None
        )

        assert "error" in result
        assert "unexpected error" in result["error"].lower()


# ============================================================================
# Test evaluate_roster_needs
# ============================================================================


class TestEvaluateRosterNeeds:
    """Test suite for evaluate_roster_needs method."""

    @pytest.mark.asyncio
    async def test_successful_evaluation(
        self, trade_tools, mock_league, mock_rosters, mock_players
    ):
        """Test successful roster needs evaluation."""
        trade_tools.client.get_league = AsyncMock(return_value=mock_league)
        trade_tools.client.get_league_rosters = AsyncMock(return_value=mock_rosters)
        trade_tools.client.get_players = AsyncMock(return_value=mock_players)

        result = await trade_tools.evaluate_roster_needs(
            league_id="123456789", roster_id=1
        )

        # Verify result structure
        assert isinstance(result, dict)
        assert "league_id" in result
        assert "roster_id" in result
        assert "positional_strength" in result
        assert "weakest_positions" in result
        assert "strongest_positions" in result
        assert "overall_rating" in result
        assert "recommendations" in result
        assert "league_comparison" in result
        assert "depth_analysis" in result
        assert "starter_quality" in result

        # Verify data types
        assert isinstance(result["positional_strength"], dict)
        assert isinstance(result["weakest_positions"], list)
        assert isinstance(result["strongest_positions"], list)
        assert isinstance(result["overall_rating"], float)
        assert isinstance(result["recommendations"], list)

    @pytest.mark.asyncio
    async def test_roster_comparison(
        self, trade_tools, mock_league, mock_rosters, mock_players
    ):
        """Test league comparison in roster evaluation."""
        trade_tools.client.get_league = AsyncMock(return_value=mock_league)
        trade_tools.client.get_league_rosters = AsyncMock(return_value=mock_rosters)
        trade_tools.client.get_players = AsyncMock(return_value=mock_players)

        result = await trade_tools.evaluate_roster_needs(
            league_id="123456789", roster_id=1
        )

        # Verify league comparison exists and has position data
        assert "league_comparison" in result
        assert isinstance(result["league_comparison"], dict)
        # Should have comparisons for standard positions
        assert any(pos in result["league_comparison"] for pos in ["QB", "RB", "WR", "TE"])

    @pytest.mark.asyncio
    async def test_depth_analysis(
        self, trade_tools, mock_league, mock_rosters, mock_players
    ):
        """Test depth analysis in roster evaluation."""
        trade_tools.client.get_league = AsyncMock(return_value=mock_league)
        trade_tools.client.get_league_rosters = AsyncMock(return_value=mock_rosters)
        trade_tools.client.get_players = AsyncMock(return_value=mock_players)

        result = await trade_tools.evaluate_roster_needs(
            league_id="123456789", roster_id=1
        )

        # Verify depth analysis
        assert "depth_analysis" in result
        assert isinstance(result["depth_analysis"], dict)
        for position in ["QB", "RB", "WR", "TE"]:
            assert position in result["depth_analysis"]
            assert isinstance(result["depth_analysis"][position], int)

    @pytest.mark.asyncio
    async def test_starter_quality(
        self, trade_tools, mock_league, mock_rosters, mock_players
    ):
        """Test starter quality assessment."""
        trade_tools.client.get_league = AsyncMock(return_value=mock_league)
        trade_tools.client.get_league_rosters = AsyncMock(return_value=mock_rosters)
        trade_tools.client.get_players = AsyncMock(return_value=mock_players)

        result = await trade_tools.evaluate_roster_needs(
            league_id="123456789", roster_id=1
        )

        # Verify starter quality
        assert "starter_quality" in result
        assert isinstance(result["starter_quality"], dict)
        for position in ["QB", "RB", "WR", "TE"]:
            assert position in result["starter_quality"]
            assert isinstance(result["starter_quality"][position], str)

    @pytest.mark.asyncio
    async def test_league_not_found(self, trade_tools):
        """Test error when league doesn't exist."""
        trade_tools.client.get_league = AsyncMock(return_value=None)

        result = await trade_tools.evaluate_roster_needs(
            league_id="invalid", roster_id=1
        )

        assert "error" in result
        assert "not found" in result["error"].lower()

    @pytest.mark.asyncio
    async def test_empty_rosters(self, trade_tools, mock_league):
        """Test error when no rosters exist."""
        trade_tools.client.get_league = AsyncMock(return_value=mock_league)
        trade_tools.client.get_league_rosters = AsyncMock(return_value=[])

        result = await trade_tools.evaluate_roster_needs(
            league_id="123456789", roster_id=1
        )

        assert "error" in result
        assert "no rosters" in result["error"].lower()

    @pytest.mark.asyncio
    async def test_roster_not_found(self, trade_tools, mock_league, mock_rosters):
        """Test error when roster doesn't exist."""
        trade_tools.client.get_league = AsyncMock(return_value=mock_league)
        trade_tools.client.get_league_rosters = AsyncMock(return_value=mock_rosters)

        result = await trade_tools.evaluate_roster_needs(
            league_id="123456789", roster_id=999
        )

        assert "error" in result
        assert "roster id" in result["error"].lower()

    @pytest.mark.asyncio
    async def test_cache_integration(
        self, trade_tools, mock_league, mock_rosters, mock_players
    ):
        """Test caching of roster evaluation results."""
        trade_tools.client.get_league = AsyncMock(return_value=mock_league)
        trade_tools.client.get_league_rosters = AsyncMock(return_value=mock_rosters)
        trade_tools.client.get_players = AsyncMock(return_value=mock_players)

        # First call
        result1 = await trade_tools.evaluate_roster_needs(
            league_id="123456789", roster_id=1
        )

        # Second call - should hit cache
        result2 = await trade_tools.evaluate_roster_needs(
            league_id="123456789", roster_id=1
        )

        assert result1 == result2
        assert trade_tools.client.get_league.call_count == 1

    @pytest.mark.asyncio
    async def test_api_error_handling(self, trade_tools):
        """Test API error handling."""
        error = SleeperAPIError("API error")
        trade_tools.client.get_league = AsyncMock(side_effect=error)

        result = await trade_tools.evaluate_roster_needs(
            league_id="123456789", roster_id=1
        )

        assert "error" in result
        assert "failed to evaluate roster needs" in result["error"].lower()

    @pytest.mark.asyncio
    async def test_unexpected_error_handling(self, trade_tools):
        """Test unexpected error handling."""
        trade_tools.client.get_league = AsyncMock(side_effect=Exception("Unexpected"))

        result = await trade_tools.evaluate_roster_needs(
            league_id="123456789", roster_id=1
        )

        assert "error" in result
        assert "unexpected error" in result["error"].lower()


# ============================================================================
# Test Private Helper Methods
# ============================================================================


class TestPrivateHelperMethods:
    """Test suite for private helper methods."""

    @pytest.mark.asyncio
    async def test_analyze_roster_strength(
        self, trade_tools, mock_league, mock_rosters, mock_players
    ):
        """Test roster strength analysis."""
        roster = mock_rosters[0]
        analysis = await trade_tools._analyze_roster_strength(
            roster, mock_league, mock_players
        )

        # Verify structure
        assert "positional_strength" in analysis
        assert "weakest_positions" in analysis
        assert "strongest_positions" in analysis
        assert "overall_rating" in analysis
        assert "recommendations" in analysis

        # Verify data types
        assert isinstance(analysis["positional_strength"], dict)
        assert isinstance(analysis["overall_rating"], float)
        assert 0.0 <= analysis["overall_rating"] <= 1.0

    @pytest.mark.asyncio
    async def test_calculate_complementary_score(self, trade_tools):
        """Test complementary score calculation."""
        analysis1 = {
            "strongest_positions": ["QB", "WR"],
            "weakest_positions": ["RB", "TE"],
        }
        analysis2 = {
            "strongest_positions": ["RB", "TE"],
            "weakest_positions": ["QB", "WR"],
        }

        score = trade_tools._calculate_complementary_score(analysis1, analysis2)

        # Should have high complementary score
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0
        assert score > 0.3  # Should be viable trade partner

    @pytest.mark.asyncio
    async def test_calculate_complementary_score_with_target(self, trade_tools):
        """Test complementary score with target position."""
        analysis1 = {
            "strongest_positions": ["QB"],
            "weakest_positions": ["TE"],
        }
        analysis2 = {
            "strongest_positions": ["TE"],
            "weakest_positions": ["QB"],
        }

        score = trade_tools._calculate_complementary_score(
            analysis1, analysis2, target_position="TE"
        )

        # Should have bonus for target position match
        assert score > 0.3

    @pytest.mark.asyncio
    async def test_find_mutual_benefit_positions(self, trade_tools):
        """Test finding mutual benefit positions."""
        analysis1 = {
            "strongest_positions": ["QB", "WR"],
            "weakest_positions": ["RB"],
        }
        analysis2 = {
            "strongest_positions": ["RB"],
            "weakest_positions": ["WR"],
        }

        positions = trade_tools._find_mutual_benefit_positions(analysis1, analysis2)

        assert isinstance(positions, list)
        assert "RB" in positions  # Roster1 weak, Roster2 strong
        assert "WR" in positions  # Roster1 strong, Roster2 weak

    @pytest.mark.asyncio
    async def test_calculate_player_values(self, trade_tools, mock_players):
        """Test player value calculation."""
        player_ids = ["4046", "7564", "8110"]
        values = await trade_tools._calculate_player_values(player_ids, mock_players)

        assert isinstance(values, dict)
        assert len(values) == 3
        for player_id in player_ids:
            assert player_id in values
            assert isinstance(values[player_id], float)
            assert values[player_id] > 0.0

    @pytest.mark.asyncio
    async def test_calculate_player_values_with_injured(self, trade_tools, mock_players):
        """Test player value calculation with injured player."""
        # Player 5003 is injured
        values = await trade_tools._calculate_player_values(["5003"], mock_players)

        # Injured player should have reduced value
        assert values["5003"] < 1.0

    @pytest.mark.asyncio
    async def test_generate_analysis_summary(self, trade_tools):
        """Test analysis summary generation."""
        roster_analysis = {
            "overall_rating": 0.75,
            "weakest_positions": ["TE"],
            "strongest_positions": ["QB", "WR"],
        }
        trade_partners = [{"roster_id": 2}, {"roster_id": 3}]

        summary = trade_tools._generate_analysis_summary(
            roster_analysis, trade_partners, target_position="TE"
        )

        assert isinstance(summary, str)
        assert len(summary) > 0
        assert "TE" in summary  # Should mention target position

    @pytest.mark.asyncio
    async def test_compare_to_league_average(
        self, trade_tools, mock_league, mock_rosters, mock_players
    ):
        """Test league average comparison."""
        roster = mock_rosters[0]
        comparison = await trade_tools._compare_to_league_average(
            roster, mock_rosters, mock_league, mock_players
        )

        assert isinstance(comparison, dict)
        # Should have comparisons for positions
        assert any(pos in comparison for pos in ["QB", "RB", "WR", "TE"])
        # Values should be difference from average (can be positive or negative)
        for value in comparison.values():
            assert isinstance(value, float)

    @pytest.mark.asyncio
    async def test_analyze_roster_depth(
        self, trade_tools, mock_league, mock_rosters, mock_players
    ):
        """Test roster depth analysis."""
        roster = mock_rosters[0]
        depth = await trade_tools._analyze_roster_depth(
            roster, mock_league, mock_players
        )

        assert isinstance(depth, dict)
        for position in ["QB", "RB", "WR", "TE", "K", "DEF"]:
            assert position in depth
            assert isinstance(depth[position], int)
            assert depth[position] >= 0

    @pytest.mark.asyncio
    async def test_analyze_starter_quality(
        self, trade_tools, mock_league, mock_rosters, mock_players
    ):
        """Test starter quality analysis."""
        roster = mock_rosters[0]
        quality = await trade_tools._analyze_starter_quality(
            roster, mock_league, mock_players
        )

        assert isinstance(quality, dict)
        for position in ["QB", "RB", "WR", "TE", "K", "DEF"]:
            assert position in quality
            assert isinstance(quality[position], str)
            # Should contain quality descriptor
            assert any(
                word in quality[position].lower()
                for word in ["good", "poor", "average", "none"]
            )


# ============================================================================
# Test Edge Cases and Special Scenarios
# ============================================================================


class TestEdgeCases:
    """Test suite for edge cases and special scenarios."""

    @pytest.mark.asyncio
    async def test_empty_roster(self, trade_tools, mock_league, mock_players):
        """Test analysis with empty roster."""
        empty_roster = Roster(
            roster_id=99,
            owner_id="empty_user",
            league_id="123456789",
            players=[],
            starters=[],
            reserve=[],
            settings={},
        )

        analysis = await trade_tools._analyze_roster_strength(
            empty_roster, mock_league, mock_players
        )

        # Should still return valid structure
        assert "positional_strength" in analysis
        assert "overall_rating" in analysis
        # Empty roster should have low rating
        assert analysis["overall_rating"] < 0.5

    @pytest.mark.asyncio
    async def test_roster_with_unknown_players(
        self, trade_tools, mock_league, mock_players
    ):
        """Test roster with player IDs not in player data."""
        roster = Roster(
            roster_id=99,
            owner_id="test_user",
            league_id="123456789",
            players=["unknown1", "unknown2", "4046"],  # Mix of unknown and known
            starters=["4046"],
            reserve=[],
            settings={},
        )

        # Should not crash
        analysis = await trade_tools._analyze_roster_strength(
            roster, mock_league, mock_players
        )

        assert "positional_strength" in analysis
        # Should still analyze the known player

    @pytest.mark.asyncio
    async def test_single_roster_league(
        self, trade_tools, mock_league, mock_players
    ):
        """Test trade analysis with only one roster."""
        single_roster = [
            Roster(
                roster_id=1,
                owner_id="solo",
                league_id="123456789",
                players=["4046"],
                starters=[],
                reserve=[],
                settings={},
            )
        ]

        trade_tools.client.get_league = AsyncMock(return_value=mock_league)
        trade_tools.client.get_league_rosters = AsyncMock(return_value=single_roster)
        trade_tools.client.get_players = AsyncMock(return_value=mock_players)

        result = await trade_tools.analyze_trade_targets(
            league_id="123456789", roster_id=1
        )

        # Should return valid result but with no trade partners
        assert "target_teams" in result
        assert len(result["target_teams"]) == 0

    @pytest.mark.asyncio
    async def test_all_inactive_players(self, trade_tools, mock_league):
        """Test roster with all inactive players."""
        inactive_players = {
            "inactive1": Player(
                player_id="inactive1",
                full_name="Injured Player",
                position="RB",
                team="INJ",
                status="Injured Reserve",
            ),
            "inactive2": Player(
                player_id="inactive2",
                full_name="Out Player",
                position="WR",
                team="OUT",
                status="Inactive",
            ),
        }

        roster = Roster(
            roster_id=1,
            owner_id="injured",
            league_id="123456789",
            players=["inactive1", "inactive2"],
            starters=[],
            reserve=[],
            settings={},
        )

        quality = await trade_tools._analyze_starter_quality(
            roster, mock_league, inactive_players
        )

        # Should identify poor quality
        for position in ["RB", "WR"]:
            assert "poor" in quality[position].lower() or "no active" in quality[position].lower()

    @pytest.mark.asyncio
    async def test_position_filter_no_matches(
        self, trade_tools, mock_league, mock_rosters, mock_players
    ):
        """Test trade analysis with position filter that matches no opportunities."""
        trade_tools.client.get_league = AsyncMock(return_value=mock_league)
        trade_tools.client.get_league_rosters = AsyncMock(return_value=mock_rosters)
        trade_tools.client.get_players = AsyncMock(return_value=mock_players)

        result = await trade_tools.analyze_trade_targets(
            league_id="123456789", roster_id=1, position="K"
        )

        # Should still return valid structure
        assert "target_position" in result
        assert result["target_position"] == "K"
        assert "suggested_trades" in result

    @pytest.mark.asyncio
    async def test_position_not_required_in_league(self, trade_tools, mock_players):
        """Test roster analysis when position is not required in league."""
        # Create league with no K or DEF positions
        league = League(
            league_id="123456789",
            name="No Kicker League",
            season="2024",
            status="in_season",
            sport="nfl",
            total_rosters=12,
            roster_positions=["QB", "RB", "RB", "WR", "WR", "TE", "FLEX", "BN", "BN"],  # No K or DEF
            scoring_settings={"pass_td": 4, "rec": 1},
            settings=LeagueSettings(num_teams=12, playoff_teams=6, playoff_weeks=[15, 16, 17]),
        )

        roster = Roster(
            roster_id=1,
            owner_id="user1",
            league_id="123456789",
            players=["4046", "7564"],
            starters=[],
            reserve=[],
            settings={},
        )

        analysis = await trade_tools._analyze_roster_strength(roster, league, mock_players)

        # Positions not required should have strength of 1.0
        assert analysis["positional_strength"]["K"] == 1.0
        assert analysis["positional_strength"]["DEF"] == 1.0

    @pytest.mark.asyncio
    async def test_coverage_ratio_scenarios(self, trade_tools, mock_players):
        """Test different coverage ratio scenarios for position needs."""
        league = League(
            league_id="123456789",
            name="Test League",
            season="2024",
            status="in_season",
            sport="nfl",
            total_rosters=12,
            roster_positions=["QB", "RB", "RB", "WR", "WR", "WR", "TE", "FLEX", "K", "DEF", "BN", "BN"],
            scoring_settings={"pass_td": 4, "rec": 1},
            settings=LeagueSettings(num_teams=12, playoff_teams=6, playoff_weeks=[15, 16, 17]),
        )

        # Create roster with different coverage ratios
        # 1 QB (required: 1) - ratio = 1.0
        # 2 RB (required: 2 + FLEX) - ratio < 1.0 (need more)
        # 4 WR (required: 3 + FLEX) - ratio > 1.0 but < 1.5
        # 1 TE (required: 1 + FLEX) - ratio < 1.0
        roster = Roster(
            roster_id=1,
            owner_id="user1",
            league_id="123456789",
            players=["4046", "8110", "9001", "7564", "7523", "9003", "5001", "9226"],
            starters=[],
            reserve=[],
            settings={},
        )

        analysis = await trade_tools._analyze_roster_strength(roster, league, mock_players)

        # Verify position needs are calculated correctly
        assert "position_needs" in analysis
        # QB coverage ratio = 1.0, which is < 1.5, so need = 2 (medium)
        assert analysis["position_needs"]["QB"] == 2
        # RB and TE should have high need (coverage ratio < 1.0)
        assert analysis["position_needs"]["RB"] >= 2
        assert analysis["position_needs"]["TE"] >= 2

    @pytest.mark.asyncio
    async def test_well_balanced_roster(self, trade_tools, mock_players):
        """Test roster that is well-balanced with no weaknesses."""
        league = League(
            league_id="123456789",
            name="Test League",
            season="2024",
            status="in_season",
            sport="nfl",
            total_rosters=12,
            roster_positions=["QB", "RB", "WR", "TE", "K", "DEF", "BN", "BN", "BN", "BN", "BN", "BN"],
            scoring_settings={"pass_td": 4, "rec": 1},
            settings=LeagueSettings(num_teams=12, playoff_teams=6, playoff_weeks=[15, 16, 17]),
        )

        # Create roster with good depth at all positions
        # Multiple players at each position to ensure strength > 0.7
        well_balanced_players = {
            "qb1": Player(player_id="qb1", full_name="QB One", position="QB", team="TM1", status="Active"),
            "qb2": Player(player_id="qb2", full_name="QB Two", position="QB", team="TM2", status="Active"),
            "rb1": Player(player_id="rb1", full_name="RB One", position="RB", team="TM1", status="Active"),
            "rb2": Player(player_id="rb2", full_name="RB Two", position="RB", team="TM2", status="Active"),
            "rb3": Player(player_id="rb3", full_name="RB Three", position="RB", team="TM3", status="Active"),
            "wr1": Player(player_id="wr1", full_name="WR One", position="WR", team="TM1", status="Active"),
            "wr2": Player(player_id="wr2", full_name="WR Two", position="WR", team="TM2", status="Active"),
            "wr3": Player(player_id="wr3", full_name="WR Three", position="WR", team="TM3", status="Active"),
            "te1": Player(player_id="te1", full_name="TE One", position="TE", team="TM1", status="Active"),
            "te2": Player(player_id="te2", full_name="TE Two", position="TE", team="TM2", status="Active"),
            "k1": Player(player_id="k1", full_name="K One", position="K", team="TM1", status="Active"),
            "k2": Player(player_id="k2", full_name="K Two", position="K", team="TM2", status="Active"),
            "def1": Player(player_id="def1", full_name="DEF One", position="DEF", team="TM1", status="Active"),
            "def2": Player(player_id="def2", full_name="DEF Two", position="DEF", team="TM2", status="Active"),
        }

        roster = Roster(
            roster_id=1,
            owner_id="user1",
            league_id="123456789",
            players=list(well_balanced_players.keys()),
            starters=[],
            reserve=[],
            settings={},
        )

        analysis = await trade_tools._analyze_roster_strength(roster, league, well_balanced_players)

        # Well-balanced roster should have the default recommendation
        assert "recommendations" in analysis
        assert any("well-balanced" in rec.lower() for rec in analysis["recommendations"])

    @pytest.mark.asyncio
    async def test_low_complementary_score(self, trade_tools):
        """Test rosters with low complementary score (not viable trade partners)."""
        # Similar strengths and weaknesses - poor trade match
        analysis1 = {
            "strongest_positions": ["QB", "WR"],
            "weakest_positions": ["RB", "TE"],
        }
        analysis2 = {
            "strongest_positions": ["QB", "WR"],  # Same strengths
            "weakest_positions": ["RB", "TE"],  # Same weaknesses
        }

        score = trade_tools._calculate_complementary_score(analysis1, analysis2)

        # Should have low complementary score due to similarity penalty
        assert score < 0.3  # Below viable threshold

    @pytest.mark.asyncio
    async def test_target_position_in_requester_strengths(self, trade_tools):
        """Test complementary score when target position is requester's strength."""
        analysis1 = {
            "strongest_positions": ["RB"],  # Requester is strong at RB
            "weakest_positions": ["WR"],
        }
        analysis2 = {
            "strongest_positions": ["WR"],
            "weakest_positions": ["RB"],  # Partner needs RB
        }

        score = trade_tools._calculate_complementary_score(
            analysis1, analysis2, target_position="RB"
        )

        # Should get 0.2 bonus for having target position as strength vs partner weakness
        assert score > 0.0
        assert isinstance(score, float)

    @pytest.mark.asyncio
    async def test_generate_trade_proposals_with_filter(
        self, trade_tools, mock_league, mock_rosters, mock_players
    ):
        """Test trade proposal generation with position filter."""
        requesting_roster = mock_rosters[0]

        # Create trade partners with mutual benefit positions
        trade_partners = [
            {
                "roster_id": 2,
                "owner_id": "user456",
                "complementary_score": 0.8,
                "their_strengths": ["TE"],
                "their_weaknesses": ["QB"],
                "mutual_benefit_positions": ["TE", "QB", "WR"],
            },
            {
                "roster_id": 3,
                "owner_id": "user789",
                "complementary_score": 0.7,
                "their_strengths": ["RB"],
                "their_weaknesses": ["WR"],
                "mutual_benefit_positions": ["RB", "WR"],
            },
        ]

        # Generate proposals with TE filter
        proposals = await trade_tools._generate_trade_proposals(
            requesting_roster, trade_partners, mock_league, mock_players, target_position="TE"
        )

        # Should only include TE-related proposals
        assert isinstance(proposals, list)
        for proposal in proposals:
            assert proposal["target_position"] == "TE"

    @pytest.mark.asyncio
    async def test_analysis_summary_very_strong_roster(self, trade_tools):
        """Test analysis summary for very strong roster (>0.8 rating)."""
        roster_analysis = {
            "overall_rating": 0.85,  # Very strong
            "weakest_positions": [],
            "strongest_positions": ["QB", "RB", "WR"],
        }
        trade_partners = [{"roster_id": 2}]

        summary = trade_tools._generate_analysis_summary(
            roster_analysis, trade_partners, target_position=None
        )

        # Should mention roster is very strong
        assert "very strong" in summary.lower()

    @pytest.mark.asyncio
    async def test_starter_quality_mixed_players(self, trade_tools, mock_league):
        """Test starter quality with mix of active and inactive players."""
        # Create mix of active and inactive players at same position
        mixed_players = {
            "active1": Player(
                player_id="active1",
                full_name="Active RB",
                position="RB",
                team="TM1",
                status="Active",
            ),
            "active2": Player(
                player_id="active2",
                full_name="Another Active RB",
                position="RB",
                team="TM2",
                status="Active",
            ),
            "inactive1": Player(
                player_id="inactive1",
                full_name="Injured RB",
                position="RB",
                team="TM3",
                status="Injured Reserve",
            ),
            "active3": Player(
                player_id="active3",
                full_name="Active WR",
                position="WR",
                team="TM1",
                status="Active",
            ),
            "active4": Player(
                player_id="active4",
                full_name="Another Active WR",
                position="WR",
                team="TM2",
                status="Active",
            ),
            "active5": Player(
                player_id="active5",
                full_name="Third Active WR",
                position="WR",
                team="TM3",
                status="Active",
            ),
            "active6": Player(
                player_id="active6",
                full_name="Fourth Active WR",
                position="WR",
                team="TM4",
                status="Active",
            ),
            "active7": Player(
                player_id="active7",
                full_name="Fifth Active WR",
                position="WR",
                team="TM5",
                status="Active",
            ),
        }

        roster = Roster(
            roster_id=1,
            owner_id="user1",
            league_id="123456789",
            players=list(mixed_players.keys()),
            starters=[],
            reserve=[],
            settings={},
        )

        quality = await trade_tools._analyze_starter_quality(
            roster, mock_league, mixed_players
        )

        # RB should be "Average" (2/3 active = 66.7%)
        assert "average" in quality["RB"].lower() or "mixed" in quality["RB"].lower()
        # WR should be "Good" (5/5 active = 100%)
        assert "good" in quality["WR"].lower()

    @pytest.mark.asyncio
    async def test_find_trade_partners_below_threshold(
        self, trade_tools, mock_league, mock_rosters, mock_players
    ):
        """Test finding trade partners when all scores are below threshold."""
        # Create rosters with very similar composition (low complementary scores)
        similar_rosters = [
            Roster(
                roster_id=1,
                owner_id="user1",
                league_id="123456789",
                players=["4046", "7564", "8110"],
                starters=[],
                reserve=[],
                settings={},
            ),
            Roster(
                roster_id=2,
                owner_id="user2",
                league_id="123456789",
                players=["4038", "7523", "9001"],  # Similar positions
                starters=[],
                reserve=[],
                settings={},
            ),
        ]

        partners = await trade_tools._find_trade_partners(
            similar_rosters[0], similar_rosters, mock_league, mock_players
        )

        # Should filter out partners below 0.3 threshold
        # Even if returned, they should have low scores
        for partner in partners:
            assert partner["complementary_score"] > 0.3
