"""
Unit tests for the SleeperMCPServer class.

Tests cover:
- Server initialization
- Tool listing
- Tool execution routing
- Response formatting (success and error)
- MCP protocol compliance
- Draft info formatting
"""

from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from mcp.types import TextContent, Tool

from sleeper_mcp_server.server import SleeperMCPServer


class TestSleeperMCPServerInitialization:
    """Test suite for SleeperMCPServer initialization."""

    def test_init(self):
        """Test server initialization."""
        server = SleeperMCPServer()

        assert server is not None
        assert server.server is not None
        assert server.client is None  # Not initialized until initialize() called
        assert server.cache is None
        assert server.league_tools is None
        assert server.matchup_tools is None
        assert server.trade_tools is None
        assert server.player_tools is None

    @pytest.mark.asyncio
    async def test_initialize(self):
        """Test server component initialization."""
        server = SleeperMCPServer()

        await server.initialize()

        # All components should be initialized
        assert server.client is not None
        assert server.cache is not None
        assert server.league_tools is not None
        assert server.matchup_tools is not None
        assert server.trade_tools is not None
        assert server.player_tools is not None

    @pytest.mark.asyncio
    async def test_initialize_error_handling(self):
        """Test initialization error handling."""
        server = SleeperMCPServer()

        # Mock one of the components to raise an error
        with patch("sleeper_mcp_server.server.SleeperClient") as mock_client:
            mock_client.side_effect = RuntimeError("Initialization failed")

            with pytest.raises(RuntimeError, match="Initialization failed"):
                await server.initialize()


class TestSleeperMCPServerToolListing:
    """Test suite for tool listing functionality."""

    @pytest.mark.asyncio
    async def test_list_tools(self):
        """Test listing all available tools."""
        server = SleeperMCPServer()
        tools = await server._list_tools()

        # Should return a list of Tool objects
        assert isinstance(tools, list)
        assert len(tools) > 0
        assert all(isinstance(tool, Tool) for tool in tools)

    @pytest.mark.asyncio
    async def test_list_tools_league_tools(self):
        """Test that league tools are included in tool list."""
        server = SleeperMCPServer()
        tools = await server._list_tools()
        tool_names = [tool.name for tool in tools]

        # Verify league tools are present
        assert "get_user_leagues" in tool_names
        assert "get_league_info" in tool_names
        assert "get_league_rosters" in tool_names
        assert "get_league_rosters_with_draft_info" in tool_names
        assert "get_league_users" in tool_names
        assert "get_roster_user_mapping" in tool_names
        assert "get_league_draft" in tool_names

    @pytest.mark.asyncio
    async def test_list_tools_player_tools(self):
        """Test that player tools are included in tool list."""
        server = SleeperMCPServer()
        tools = await server._list_tools()
        tool_names = [tool.name for tool in tools]

        # Verify player tools are present
        assert "search_players" in tool_names
        assert "get_trending_players" in tool_names
        assert "get_player_stats" in tool_names

    @pytest.mark.asyncio
    async def test_list_tools_matchup_tools(self):
        """Test that matchup tools are included in tool list."""
        server = SleeperMCPServer()
        tools = await server._list_tools()
        tool_names = [tool.name for tool in tools]

        # Verify matchup tools are present
        assert "get_matchups" in tool_names
        assert "get_matchup_scores" in tool_names

    @pytest.mark.asyncio
    async def test_list_tools_trade_tools(self):
        """Test that trade tools are included in tool list."""
        server = SleeperMCPServer()
        tools = await server._list_tools()
        tool_names = [tool.name for tool in tools]

        # Verify trade tools are present
        assert "analyze_trade_targets" in tool_names
        assert "evaluate_roster_needs" in tool_names

    @pytest.mark.asyncio
    async def test_list_tools_schema_validation(self):
        """Test that tools have valid schemas."""
        server = SleeperMCPServer()
        tools = await server._list_tools()

        for tool in tools:
            # Each tool should have required fields
            assert tool.name is not None
            assert tool.description is not None
            assert tool.inputSchema is not None

            # Input schema should be a dictionary
            assert isinstance(tool.inputSchema, dict)
            assert "type" in tool.inputSchema
            assert tool.inputSchema["type"] == "object"
            assert "properties" in tool.inputSchema


class TestSleeperMCPServerToolExecution:
    """Test suite for tool execution routing."""

    @pytest.mark.asyncio
    async def test_call_tool_initializes_server(self):
        """Test that calling a tool initializes the server if needed."""
        server = SleeperMCPServer()

        # Mock the tool execution
        with patch.object(server, "_route_tool_call", new_callable=AsyncMock) as mock_route:
            with patch.object(server, "_format_response", new_callable=AsyncMock) as mock_format:
                mock_route.return_value = {"test": "result"}
                mock_format.return_value = [TextContent(type="text", text="Test")]

                result = await server._call_tool("test_tool", {})

                # Server should be initialized
                assert server.client is not None
                assert server.cache is not None

    @pytest.mark.asyncio
    async def test_call_tool_handles_errors(self):
        """Test error handling during tool execution."""
        server = SleeperMCPServer()
        await server.initialize()

        # Mock route to raise an error
        with patch.object(server, "_route_tool_call", new_callable=AsyncMock) as mock_route:
            mock_route.side_effect = ValueError("Test error")

            result = await server._call_tool("test_tool", {})

            # Should return error response
            assert isinstance(result, list)
            assert len(result) > 0
            assert isinstance(result[0], TextContent)
            assert "error" in result[0].text.lower()

    @pytest.mark.asyncio
    async def test_route_tool_call_league_tools(self):
        """Test routing for league tools."""
        server = SleeperMCPServer()
        await server.initialize()

        # Mock the league tools
        server.league_tools.get_user_leagues = AsyncMock(return_value={"test": "data"})
        server.league_tools.get_league_info = AsyncMock(return_value={"test": "data"})

        # Test get_user_leagues
        result = await server._route_tool_call(
            "get_user_leagues",
            {"username": "testuser", "season": "2024"}
        )
        assert result == {"test": "data"}
        server.league_tools.get_user_leagues.assert_called_once_with(
            username="testuser",
            season="2024"
        )

        # Test get_league_info
        result = await server._route_tool_call(
            "get_league_info",
            {"league_id": "123"}
        )
        assert result == {"test": "data"}
        server.league_tools.get_league_info.assert_called_once_with(
            league_id="123"
        )

    @pytest.mark.asyncio
    async def test_route_tool_call_player_tools(self):
        """Test routing for player tools."""
        server = SleeperMCPServer()
        await server.initialize()

        # Mock the player tools
        server.player_tools.search_players = AsyncMock(return_value={"test": "data"})
        server.player_tools.get_trending_players = AsyncMock(return_value={"test": "data"})

        # Test search_players
        result = await server._route_tool_call(
            "search_players",
            {"query": "Josh Allen"}
        )
        assert result == {"test": "data"}
        server.player_tools.search_players.assert_called_once_with(
            query="Josh Allen",
            position=None
        )

        # Test get_trending_players
        result = await server._route_tool_call(
            "get_trending_players",
            {"sport": "nfl", "add_drop": "add"}
        )
        assert result == {"test": "data"}
        server.player_tools.get_trending_players.assert_called_once_with(
            sport="nfl",
            add_drop="add"
        )

    @pytest.mark.asyncio
    async def test_route_tool_call_matchup_tools(self):
        """Test routing for matchup tools."""
        server = SleeperMCPServer()
        await server.initialize()

        # Mock the matchup tools
        server.matchup_tools.get_matchups = AsyncMock(return_value={"test": "data"})
        server.matchup_tools.get_matchup_scores = AsyncMock(return_value={"test": "data"})

        # Test get_matchups
        result = await server._route_tool_call(
            "get_matchups",
            {"league_id": "123", "week": 5}
        )
        assert result == {"test": "data"}
        server.matchup_tools.get_matchups.assert_called_once_with(
            league_id="123",
            week=5
        )

    @pytest.mark.asyncio
    async def test_route_tool_call_trade_tools(self):
        """Test routing for trade tools."""
        server = SleeperMCPServer()
        await server.initialize()

        # Mock the trade tools
        server.trade_tools.analyze_trade_targets = AsyncMock(return_value={"test": "data"})
        server.trade_tools.evaluate_roster_needs = AsyncMock(return_value={"test": "data"})

        # Test analyze_trade_targets
        result = await server._route_tool_call(
            "analyze_trade_targets",
            {"league_id": "123", "roster_id": 1, "position": "RB"}
        )
        assert result == {"test": "data"}
        server.trade_tools.analyze_trade_targets.assert_called_once_with(
            league_id="123",
            roster_id=1,
            position="RB"
        )

    @pytest.mark.asyncio
    async def test_route_tool_call_unknown_tool(self):
        """Test routing for unknown tool name."""
        server = SleeperMCPServer()
        await server.initialize()

        with pytest.raises(ValueError, match="Unknown tool"):
            await server._route_tool_call("unknown_tool", {})

    @pytest.mark.asyncio
    async def test_route_tool_call_default_arguments(self):
        """Test routing with default argument values."""
        server = SleeperMCPServer()
        await server.initialize()

        # Mock the tools
        server.league_tools.get_user_leagues = AsyncMock(return_value={"test": "data"})
        server.player_tools.search_players = AsyncMock(return_value={"test": "data"})

        # Test get_user_leagues without season (should default to 2024)
        result = await server._route_tool_call(
            "get_user_leagues",
            {"username": "testuser"}
        )
        server.league_tools.get_user_leagues.assert_called_once_with(
            username="testuser",
            season="2024"
        )

        # Test search_players without position (should default to None)
        result = await server._route_tool_call(
            "search_players",
            {"query": "Josh"}
        )
        server.player_tools.search_players.assert_called_once_with(
            query="Josh",
            position=None
        )


class TestSleeperMCPServerResponseFormatting:
    """Test suite for response formatting."""

    @pytest.mark.asyncio
    async def test_format_response_success(self):
        """Test formatting successful responses."""
        server = SleeperMCPServer()

        result = {"test": "data"}
        response = await server._format_response("test_tool", result)

        assert isinstance(response, list)
        assert len(response) > 0
        assert isinstance(response[0], TextContent)
        assert response[0].type == "text"

    @pytest.mark.asyncio
    async def test_format_response_error(self):
        """Test formatting error responses."""
        server = SleeperMCPServer()

        result = {
            "error": "Test error message",
            "suggestions": ["Try again", "Check parameters"]
        }
        response = await server._format_response("test_tool", result)

        assert isinstance(response, list)
        assert len(response) > 0
        assert isinstance(response[0], TextContent)
        text = response[0].text

        # Error response should contain error marker and message
        assert "❌" in text
        assert "Test error message" in text
        assert "Try again" in text
        assert "Check parameters" in text

    def test_format_error_response_basic(self):
        """Test basic error response formatting."""
        server = SleeperMCPServer()

        result = {"error": "Something went wrong"}
        formatted = server._format_error_response("test_tool", result)

        assert "❌" in formatted
        assert "test_tool Error" in formatted
        assert "Something went wrong" in formatted

    def test_format_error_response_with_suggestions(self):
        """Test error response with suggestions."""
        server = SleeperMCPServer()

        result = {
            "error": "API error",
            "suggestions": ["Check connection", "Verify API key"]
        }
        formatted = server._format_error_response("test_tool", result)

        assert "Check connection" in formatted
        assert "Verify API key" in formatted
        assert "Suggestions:" in formatted

    def test_format_error_response_with_retry_after(self):
        """Test error response with retry_after."""
        server = SleeperMCPServer()

        result = {
            "error": "Rate limited",
            "retry_after": 30
        }
        formatted = server._format_error_response("test_tool", result)

        assert "30 seconds" in formatted
        assert "⏱️" in formatted

    @pytest.mark.asyncio
    async def test_format_success_response_user_leagues(self):
        """Test formatting user leagues response."""
        server = SleeperMCPServer()

        result = {
            "username": "testuser",
            "season": "2024",
            "leagues": [
                {
                    "league_id": "123",
                    "name": "Test League",
                    "status": "in_season",
                    "total_rosters": 12,
                    "sport": "nfl"
                }
            ]
        }

        formatted = await server._format_success_response("get_user_leagues", result)

        assert "🏈" in formatted
        assert "testuser" in formatted
        assert "2024" in formatted
        assert "Test League" in formatted
        assert "123" in formatted

    @pytest.mark.asyncio
    async def test_format_success_response_league_info(self):
        """Test formatting league info response."""
        server = SleeperMCPServer()

        result = {
            "name": "My League",
            "league_id": "456",
            "status": "in_season",
            "season": "2024",
            "total_rosters": 10,
            "settings": {
                "playoff_teams": 6,
                "waiver_type": "faab"
            },
            "roster_positions": ["QB", "RB", "WR"]
        }

        formatted = await server._format_success_response("get_league_info", result)

        assert "🏆" in formatted
        assert "My League" in formatted
        assert "456" in formatted
        assert "Playoff Teams: 6" in formatted

    @pytest.mark.asyncio
    async def test_format_success_response_fallback(self):
        """Test fallback formatting for unknown tool."""
        server = SleeperMCPServer()

        result = {"data": "test"}
        formatted = await server._format_success_response("unknown_tool", result)

        # Should fall back to JSON representation
        assert "unknown_tool Result:" in formatted
        assert "```json" in formatted
        assert '"data"' in formatted

    @pytest.mark.asyncio
    async def test_format_league_rosters_with_draft_response_no_draft(self):
        """Test formatting rosters with draft info when no draft available."""
        server = SleeperMCPServer()

        result = {
            "league_id": "123",
            "rosters": [],
            "draft_available": False,
            "total_drafted_players": 0
        }

        formatted = server._format_league_rosters_with_draft_response(result, show_full=False)

        assert "🏈" in formatted
        assert "123" in formatted
        assert "No draft data available" in formatted

    @pytest.mark.asyncio
    async def test_format_league_rosters_with_draft_response_with_draft(self):
        """Test formatting rosters with draft info when draft available."""
        server = SleeperMCPServer()

        result = {
            "league_id": "123",
            "rosters": [
                {
                    "roster_id": 1,
                    "owner_id": "user123",
                    "owner_info": {
                        "display_name": "Test User",
                        "username": "testuser",
                        "is_owner": False
                    },
                    "players": [
                        {
                            "player_id": "4046",
                            "player_info": {
                                "full_name": "Josh Allen",
                                "position": "QB",
                                "team": "BUF",
                                "draft_info": {
                                    "round": 1,
                                    "pick_no": 5,
                                    "is_keeper": False,
                                    "drafted_by_name": "Test User"
                                },
                                "acquisition_type": "draft"
                            }
                        }
                    ],
                    "starters": [
                        {
                            "player_id": "4046",
                            "player_info": {
                                "full_name": "Josh Allen",
                                "position": "QB",
                                "team": "BUF",
                                "draft_info": {
                                    "round": 1,
                                    "pick_no": 5,
                                    "is_keeper": False,
                                    "drafted_by_name": "Test User"
                                },
                                "acquisition_type": "draft"
                            }
                        }
                    ],
                    "player_count": 1,
                    "starter_count": 1,
                    "drafted_players": 1,
                    "free_agent_pickups": 0
                }
            ],
            "draft_available": True,
            "total_drafted_players": 1
        }

        formatted = server._format_league_rosters_with_draft_response(result, show_full=False)

        assert "Josh Allen" in formatted
        assert "Round 1" in formatted
        assert "Pick 5" in formatted
        assert "Test User" in formatted
        assert "Drafted Players: 1" in formatted

    @pytest.mark.asyncio
    async def test_format_league_rosters_with_draft_response_free_agent(self):
        """Test formatting rosters with free agent acquisitions."""
        server = SleeperMCPServer()

        result = {
            "league_id": "123",
            "rosters": [
                {
                    "roster_id": 1,
                    "owner_id": "user123",
                    "owner_info": {
                        "display_name": "Test User",
                        "username": "testuser",
                        "is_owner": False
                    },
                    "players": [
                        {
                            "player_id": "7564",
                            "player_info": {
                                "full_name": "Justin Jefferson",
                                "position": "WR",
                                "team": "MIN",
                                "acquisition_type": "free_agent"
                            }
                        }
                    ],
                    "starters": [
                        {
                            "player_id": "7564",
                            "player_info": {
                                "full_name": "Justin Jefferson",
                                "position": "WR",
                                "team": "MIN",
                                "acquisition_type": "free_agent"
                            }
                        }
                    ],
                    "player_count": 1,
                    "starter_count": 1,
                    "drafted_players": 0,
                    "free_agent_pickups": 1
                }
            ],
            "draft_available": True,
            "total_drafted_players": 0
        }

        formatted = server._format_league_rosters_with_draft_response(result, show_full=False)

        assert "Justin Jefferson" in formatted
        assert "Free Agent" in formatted

    @pytest.mark.asyncio
    async def test_format_league_rosters_with_draft_response_truncation(self):
        """Test roster truncation when show_full is False."""
        server = SleeperMCPServer()

        # Create a roster with many players
        players = []
        starters = []
        for i in range(15):
            player = {
                "player_id": f"player_{i}",
                "player_info": {
                    "full_name": f"Player {i}",
                    "position": "RB",
                    "team": "BUF"
                }
            }
            players.append(player)
            if i < 12:
                starters.append(player)

        result = {
            "league_id": "123",
            "rosters": [
                {
                    "roster_id": 1,
                    "owner_id": "user123",
                    "owner_info": {
                        "display_name": "Test User",
                        "username": "testuser"
                    },
                    "players": players,
                    "starters": starters,
                    "player_count": 15,
                    "starter_count": 12,
                    "drafted_players": 15,
                    "free_agent_pickups": 0
                }
            ],
            "draft_available": True,
            "total_drafted_players": 15
        }

        formatted = server._format_league_rosters_with_draft_response(result, show_full=False)

        # Should show truncation message for starters
        assert "and 2 more" in formatted

        # With only 3 bench players, there should be no truncation message
        # (bench_to_show = bench_players[:5], so all 3 will be shown)
        assert "Key Bench Players:" in formatted

    def test_format_team_name_with_display_name(self):
        """Test formatting team name with display name."""
        server = SleeperMCPServer()

        user_info = {
            "display_name": "Cool Team",
            "username": "user123",
            "is_owner": False
        }

        formatted = server._format_team_name("1", user_info)

        assert "Cool Team" in formatted
        assert "@user123" in formatted
        assert "👑" not in formatted

    def test_format_team_name_league_owner(self):
        """Test formatting team name for league owner."""
        server = SleeperMCPServer()

        user_info = {
            "display_name": "Owner Team",
            "username": "owner",
            "is_owner": True
        }

        formatted = server._format_team_name("1", user_info)

        assert "👑" in formatted

    def test_format_team_name_no_display_name(self):
        """Test formatting team name without display name."""
        server = SleeperMCPServer()

        user_info = {
            "username": "user123",
            "is_owner": False
        }

        formatted = server._format_team_name("1", user_info)

        assert "@user123" in formatted

    def test_format_team_name_minimal_info(self):
        """Test formatting team name with minimal user info."""
        server = SleeperMCPServer()

        user_info = {}

        formatted = server._format_team_name("1", user_info)

        assert "Roster 1" in formatted


class TestSleeperMCPServerMCPProtocol:
    """Test suite for MCP protocol compliance."""

    @pytest.mark.asyncio
    async def test_format_response_returns_text_content_list(self):
        """Test that _format_response returns list of TextContent."""
        server = SleeperMCPServer()

        result = {"test": "data"}
        response = await server._format_response("test_tool", result)

        assert isinstance(response, list)
        assert all(isinstance(item, TextContent) for item in response)

    @pytest.mark.asyncio
    async def test_format_response_handles_formatting_errors(self):
        """Test that _format_response handles formatting errors gracefully."""
        server = SleeperMCPServer()

        # Mock _format_success_response to raise an error
        with patch.object(server, "_format_success_response", new_callable=AsyncMock) as mock_format:
            mock_format.side_effect = ValueError("Formatting error")

            result = {"test": "data"}
            response = await server._format_response("test_tool", result)

            # Should return error message
            assert isinstance(response, list)
            assert len(response) > 0
            assert "Error formatting response" in response[0].text

    @pytest.mark.asyncio
    async def test_call_tool_returns_content_list(self):
        """Test that _call_tool returns list of content items."""
        server = SleeperMCPServer()
        await server.initialize()

        # Mock a successful tool execution
        server.league_tools.get_league_info = AsyncMock(
            return_value={"name": "Test League", "league_id": "123"}
        )

        result = await server._call_tool("get_league_info", {"league_id": "123"})

        assert isinstance(result, list)
        assert len(result) > 0
        assert all(isinstance(item, TextContent) for item in result)


class TestSleeperMCPServerEdgeCases:
    """Test suite for edge cases and error conditions."""

    @pytest.mark.asyncio
    async def test_format_response_empty_result(self):
        """Test formatting with empty result."""
        server = SleeperMCPServer()

        result = {}
        response = await server._format_response("test_tool", result)

        assert isinstance(response, list)
        assert len(response) > 0

    @pytest.mark.asyncio
    async def test_format_success_response_missing_fields(self):
        """Test formatting success response with missing fields."""
        server = SleeperMCPServer()

        # User leagues with minimal data
        result = {
            "username": "testuser",
            "leagues": []
        }

        formatted = await server._format_success_response("get_user_leagues", result)

        assert "No leagues found" in formatted

    @pytest.mark.asyncio
    async def test_route_tool_call_with_optional_parameters(self):
        """Test routing with optional parameters."""
        server = SleeperMCPServer()
        await server.initialize()

        # Mock the player tools
        server.player_tools.search_players = AsyncMock(return_value={"test": "data"})

        # Call with optional position parameter
        result = await server._route_tool_call(
            "search_players",
            {"query": "Josh", "position": "QB"}
        )

        server.player_tools.search_players.assert_called_once_with(
            query="Josh",
            position="QB"
        )

    def test_format_matchups_response(self):
        """Test matchups response formatting."""
        server = SleeperMCPServer()

        result = {
            "league_id": "123456",
            "week": 5,
            "matchups": [
                {
                    "type": "regular",
                    "teams": [
                        {"roster_id": "1", "points": 125.5, "user_info": {"username": "user1"}},
                        {"roster_id": "2", "points": 110.3, "user_info": {"username": "user2"}}
                    ]
                },
                {
                    "type": "bye",
                    "teams": [
                        {"roster_id": "3", "points": 0, "user_info": {"username": "user3"}}
                    ]
                }
            ],
            "total_matchups": 2
        }

        formatted = server._format_matchups_response(result)

        assert "Week 5 Matchups" in formatted
        assert "League 123456" in formatted
        assert "125.5 pts" in formatted
        assert "110.3 pts" in formatted
        assert "BYE WEEK" in formatted

    def test_format_matchups_response_empty(self):
        """Test empty matchups response."""
        server = SleeperMCPServer()

        result = {
            "league_id": "123456",
            "week": 5,
            "matchups": [],
            "total_matchups": 0
        }

        formatted = server._format_matchups_response(result)

        assert "No matchups found" in formatted

    def test_format_trade_analysis_response(self):
        """Test trade analysis response formatting."""
        server = SleeperMCPServer()

        result = {
            "roster_id": "1",
            "target_position": "WR",
            "roster_analysis": {
                "positional_strength": {
                    "QB": 0.9,
                    "RB": 0.6,
                    "WR": 0.3
                }
            },
            "target_teams": ["2", "3", "4"],
            "suggested_trades": [
                {
                    "target_roster_id": "2",
                    "trade_rationale": "Improve WR depth by trading RB surplus",
                    "confidence": 0.85
                }
            ],
            "analysis_summary": "Need WR help, have RB depth to spare"
        }

        formatted = server._format_trade_analysis_response(result)

        assert "Trade Analysis for Roster 1" in formatted
        assert "Target Position:**" in formatted  # Note: has asterisks in output
        assert "Need WR help" in formatted
        assert "💪" in formatted  # High strength emoji for QB
        assert "🔴" in formatted  # Low strength emoji for WR
        assert "Target Roster IDs: 2, 3, 4" in formatted
        assert "Improve WR depth" in formatted
        assert "85%" in formatted  # Confidence

    def test_format_roster_evaluation_response(self):
        """Test roster evaluation response formatting."""
        server = SleeperMCPServer()

        result = {
            "roster_id": "1",
            "positional_strength": {
                "QB": 0.85,
                "RB": 0.7,
                "WR": 0.5
            },
            "overall_rating": 0.75,
            "recommendations": ["Trade for WR depth", "Consider RB handcuff"],
            "league_comparison": {
                "QB": 0.15,  # +15% vs league avg
                "RB": -0.05,  # -5% vs league avg
                "WR": 0.02  # ≈ league avg
            }
        }

        formatted = server._format_roster_evaluation_response(result)

        assert "Roster Evaluation" in formatted
        assert "Roster 1" in formatted
        assert "QB: 85%" in formatted
        assert "Trade for WR depth" in formatted
        assert "75%" in formatted  # Overall rating

    def test_format_search_players_response(self):
        """Test search players response formatting."""
        server = SleeperMCPServer()

        result = {
            "query": "Josh",
            "position_filter": "QB",
            "players": [
                {
                    "player_id": "4046",
                    "full_name": "Josh Allen",
                    "position": "QB",
                    "team": "BUF",
                    "status": "Active"
                }
            ],
            "total_results": 1
        }

        formatted = server._format_search_players_response(result)

        assert "Josh" in formatted
        assert "QB" in formatted
        assert "Josh Allen" in formatted
        assert "BUF" in formatted

    def test_format_trending_players_response(self):
        """Test trending players response formatting."""
        server = SleeperMCPServer()

        result = {
            "trending_type": "add",
            "period": "24h",
            "sport": "nfl",
            "players": [
                {
                    "player_id": "4046",
                    "full_name": "Josh Allen",
                    "position": "QB",
                    "team": "BUF",
                    "count": 150
                }
            ],
            "total_trending": 1
        }

        formatted = server._format_trending_players_response(result)

        assert "Trending" in formatted or "trending" in formatted
        assert "Josh Allen" in formatted
        assert "150" in formatted

    def test_format_player_stats_response(self):
        """Test player stats response formatting."""
        server = SleeperMCPServer()

        result = {
            "player_id": "4046",
            "player_name": "Josh Allen",
            "position": "QB",
            "team": "BUF",
            "season": "2024",
            "stats": {
                "pass_yd": 2500,
                "pass_td": 20,
                "rush_yd": 300,
                "rush_td": 3
            },
            "projections": {
                "pass_yd": 4500,
                "pass_td": 35
            }
        }

        formatted = server._format_player_stats_response(result)

        assert "Josh Allen" in formatted
        assert "2500" in formatted  # pass_yd
        assert "20" in formatted  # pass_td
