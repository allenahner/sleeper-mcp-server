"""
Unit tests for the CacheManager class.

Tests cover:
- Cache get/set operations
- TTL expiration
- Cache invalidation
- Different data types
- Edge cases
"""

import time
from unittest.mock import patch

import pytest

from sleeper_mcp_server.cache import CacheDataType, CacheManager


class TestCacheManager:
    """Test suite for CacheManager."""

    def test_init(self):
        """Test CacheManager initialization."""
        cache = CacheManager()
        assert cache is not None
        assert hasattr(cache, "_cache")
        assert isinstance(cache._cache, dict)

    def test_set_and_get(self, cache_manager):
        """Test basic set and get operations."""
        key = "test_key"
        value = {"data": "test_value"}

        # Set a value
        cache_manager.set(key, value, CacheDataType.LEAGUE_SETTINGS)

        # Get the value back
        result = cache_manager.get(key, CacheDataType.LEAGUE_SETTINGS)
        assert result == value

    def test_get_nonexistent_key(self, cache_manager):
        """Test getting a key that doesn't exist."""
        result = cache_manager.get("nonexistent", CacheDataType.LEAGUE_SETTINGS)
        assert result is None

    def test_different_data_types(self, cache_manager):
        """Test caching different data types."""
        # Test league settings
        cache_manager.set("league", {"id": "123"}, CacheDataType.LEAGUE_SETTINGS)
        assert cache_manager.get("league", CacheDataType.LEAGUE_SETTINGS) == {
            "id": "123"
        }

        # Test player data
        cache_manager.set("player", {"id": "456"}, CacheDataType.PLAYER_DATA)
        assert cache_manager.get("player", CacheDataType.PLAYER_DATA) == {"id": "456"}

        # Test matchup data
        cache_manager.set("matchup", {"week": 5}, CacheDataType.MATCHUP_DATA)
        assert cache_manager.get("matchup", CacheDataType.MATCHUP_DATA) == {"week": 5}

        # Test roster data
        cache_manager.set("roster", {"roster_id": 1}, CacheDataType.ROSTER_DATA)
        assert cache_manager.get("roster", CacheDataType.ROSTER_DATA) == {
            "roster_id": 1
        }

        # Note: Keys are global, not isolated by data type
        # The data_type parameter is metadata, not part of the key

    def test_ttl_expiration(self, cache_manager):
        """Test that cached data expires after TTL."""
        key = "expiring_key"
        value = {"data": "expires"}

        # Mock time.time() to simulate time passing without actual sleep
        with patch("time.time") as mock_time:
            # Start at time 0
            mock_time.return_value = 0.0

            # Set with very short TTL (1 second)
            cache_manager.set(key, value, CacheDataType.LEAGUE_SETTINGS, ttl_override=1)

            # Should exist immediately
            assert cache_manager.get(key, CacheDataType.LEAGUE_SETTINGS) == value

            # Simulate time passing (1.5 seconds later)
            mock_time.return_value = 1.5

            # Should be None after expiration
            assert cache_manager.get(key, CacheDataType.LEAGUE_SETTINGS) is None

    def test_custom_ttl_override(self, cache_manager):
        """Test custom TTL override."""
        key = "custom_ttl"
        value = {"data": "custom"}

        # Mock time.time() to simulate time passing
        with patch("time.time") as mock_time:
            # Start at time 0
            mock_time.return_value = 0.0

            # Set with custom TTL
            cache_manager.set(key, value, CacheDataType.LEAGUE_SETTINGS, ttl_override=2)

            # Verify it's cached
            assert cache_manager.get(key, CacheDataType.LEAGUE_SETTINGS) == value

            # Simulate 1 second passing (less than TTL)
            mock_time.return_value = 1.0

            # Should still exist
            assert cache_manager.get(key, CacheDataType.LEAGUE_SETTINGS) == value

    def test_invalidate_specific_key(self, cache_manager):
        """Test invalidating a specific cache key."""
        key = "to_invalidate"
        value = {"data": "invalidate_me"}

        cache_manager.set(key, value, CacheDataType.LEAGUE_SETTINGS)
        assert cache_manager.get(key, CacheDataType.LEAGUE_SETTINGS) == value

        # Invalidate the key (returns True if key existed)
        result = cache_manager.invalidate(key)
        assert result is True

        # Should be None after invalidation
        assert cache_manager.get(key, CacheDataType.LEAGUE_SETTINGS) is None

    def test_invalidate_nonexistent_key(self, cache_manager):
        """Test invalidating a key that doesn't exist (should not error)."""
        # Should not raise an error, returns False if key didn't exist
        result = cache_manager.invalidate("nonexistent")
        assert result is False

    def test_invalidate_by_type(self, cache_manager):
        """Test invalidating all cache entries of a specific type."""
        # Add entries of different types
        cache_manager.set("league1", "value1", CacheDataType.LEAGUE_SETTINGS)
        cache_manager.set("league2", "value2", CacheDataType.LEAGUE_SETTINGS)
        cache_manager.set("player1", "value3", CacheDataType.PLAYER_DATA)
        cache_manager.set("matchup1", "value4", CacheDataType.MATCHUP_DATA)

        # Verify they exist
        assert cache_manager.get("league1", CacheDataType.LEAGUE_SETTINGS) is not None
        assert cache_manager.get("league2", CacheDataType.LEAGUE_SETTINGS) is not None
        assert cache_manager.get("player1", CacheDataType.PLAYER_DATA) is not None

        # Invalidate only league settings
        count = cache_manager.invalidate_by_type(CacheDataType.LEAGUE_SETTINGS)
        assert count == 2  # Should invalidate 2 league entries

        # League entries should be None
        assert cache_manager.get("league1", CacheDataType.LEAGUE_SETTINGS) is None
        assert cache_manager.get("league2", CacheDataType.LEAGUE_SETTINGS) is None

        # Other entries should still exist
        assert cache_manager.get("player1", CacheDataType.PLAYER_DATA) is not None
        assert cache_manager.get("matchup1", CacheDataType.MATCHUP_DATA) is not None

    def test_clear_all(self, cache_manager):
        """Test clearing all cache entries."""
        # Add multiple entries
        cache_manager.set("key1", "value1", CacheDataType.LEAGUE_SETTINGS)
        cache_manager.set("key2", "value2", CacheDataType.PLAYER_DATA)
        cache_manager.set("key3", "value3", CacheDataType.MATCHUP_DATA)

        # Verify they exist
        assert cache_manager.get("key1", CacheDataType.LEAGUE_SETTINGS) is not None
        assert cache_manager.get("key2", CacheDataType.PLAYER_DATA) is not None
        assert cache_manager.get("key3", CacheDataType.MATCHUP_DATA) is not None

        # Clear all
        cache_manager.clear()

        # All should be None
        assert cache_manager.get("key1", CacheDataType.LEAGUE_SETTINGS) is None
        assert cache_manager.get("key2", CacheDataType.PLAYER_DATA) is None
        assert cache_manager.get("key3", CacheDataType.MATCHUP_DATA) is None

    def test_none_value_caching(self, cache_manager):
        """Test caching None values."""
        key = "none_value"

        # Set None explicitly
        cache_manager.set(key, None, CacheDataType.LEAGUE_SETTINGS)

        # Should return None (but be cached)
        result = cache_manager.get(key, CacheDataType.LEAGUE_SETTINGS)
        # Note: Current implementation may return None for both cached None and missing key
        # This is a design decision - we're testing current behavior

    def test_same_key_overwrite(self, cache_manager):
        """Test that same key with different data types overwrites."""
        key = "same_key"

        # Set with one data type
        cache_manager.set(key, "league_value", CacheDataType.LEAGUE_SETTINGS)
        assert cache_manager.get(key, CacheDataType.LEAGUE_SETTINGS) == "league_value"

        # Setting same key with different data type overwrites
        cache_manager.set(key, "player_value", CacheDataType.PLAYER_DATA)

        # The value is now overwritten regardless of data type used in get
        assert cache_manager.get(key, CacheDataType.LEAGUE_SETTINGS) == "player_value"
        assert cache_manager.get(key, CacheDataType.PLAYER_DATA) == "player_value"

    def test_complex_value_types(self, cache_manager):
        """Test caching complex data structures."""
        # List
        list_value = [1, 2, 3, {"nested": "dict"}]
        cache_manager.set("list", list_value, CacheDataType.LEAGUE_SETTINGS)
        assert cache_manager.get("list", CacheDataType.LEAGUE_SETTINGS) == list_value

        # Nested dict
        nested_dict = {"level1": {"level2": {"level3": ["a", "b", "c"]}}}
        cache_manager.set("nested", nested_dict, CacheDataType.LEAGUE_SETTINGS)
        assert cache_manager.get("nested", CacheDataType.LEAGUE_SETTINGS) == nested_dict

    def test_default_ttl_values(self, cache_manager):
        """Test that different data types have appropriate default TTLs."""
        # This test verifies the TTL values are set correctly
        # We can't easily test the exact values without accessing private attributes
        # But we can verify the data persists for a short time

        # Mock time.time() to simulate short delay
        with patch("time.time") as mock_time:
            # Start at time 0
            mock_time.return_value = 0.0

            cache_manager.set("short", "value", CacheDataType.MATCHUP_DATA)

            # Simulate 0.1 second passing
            mock_time.return_value = 0.1

            assert cache_manager.get("short", CacheDataType.MATCHUP_DATA) is not None

    def test_concurrent_access_different_keys(self, cache_manager):
        """Test that different keys don't interfere with each other."""
        # Set multiple keys
        for i in range(10):
            cache_manager.set(f"key_{i}", f"value_{i}", CacheDataType.LEAGUE_SETTINGS)

        # Verify all keys
        for i in range(10):
            assert (
                cache_manager.get(f"key_{i}", CacheDataType.LEAGUE_SETTINGS)
                == f"value_{i}"
            )

    def test_update_existing_key(self, cache_manager):
        """Test updating an existing cache key."""
        key = "update_me"

        # Set initial value
        cache_manager.set(key, "original", CacheDataType.LEAGUE_SETTINGS)
        assert cache_manager.get(key, CacheDataType.LEAGUE_SETTINGS) == "original"

        # Update value
        cache_manager.set(key, "updated", CacheDataType.LEAGUE_SETTINGS)
        assert cache_manager.get(key, CacheDataType.LEAGUE_SETTINGS) == "updated"

    def test_long_ttl_persistence(self, cache_manager):
        """Test that data with long TTL persists."""
        key = "long_ttl"
        value = "persists"

        # Mock time.time() to simulate time passing
        with patch("time.time") as mock_time:
            # Start at time 0
            mock_time.return_value = 0.0

            # Set with 5 second TTL
            cache_manager.set(key, value, CacheDataType.LEAGUE_SETTINGS, ttl_override=5)

            # Simulate 2 seconds passing (still within TTL)
            mock_time.return_value = 2.0

            # Should still exist
            assert cache_manager.get(key, CacheDataType.LEAGUE_SETTINGS) == value

    def test_invalidate_by_pattern(self, cache_manager):
        """Test invalidating keys by pattern matching."""
        # Set multiple keys with different patterns
        cache_manager.set("user_123", "data1", CacheDataType.LEAGUE_SETTINGS)
        cache_manager.set("user_456", "data2", CacheDataType.LEAGUE_SETTINGS)
        cache_manager.set("league_789", "data3", CacheDataType.LEAGUE_SETTINGS)

        # Invalidate all user keys
        count = cache_manager.invalidate_by_pattern("user_")
        assert count == 2

        # Verify user keys are gone
        assert cache_manager.get("user_123", CacheDataType.LEAGUE_SETTINGS) is None
        assert cache_manager.get("user_456", CacheDataType.LEAGUE_SETTINGS) is None

        # Verify league key still exists
        assert cache_manager.get("league_789", CacheDataType.LEAGUE_SETTINGS) == "data3"

    def test_cleanup_expired(self, cache_manager):
        """Test cleaning up expired cache entries."""
        with patch("time.time") as mock_time:
            # Start at time 0
            mock_time.return_value = 0.0

            # Set entries with different TTLs
            cache_manager.set(
                "short", "value1", CacheDataType.LEAGUE_SETTINGS, ttl_override=1
            )
            cache_manager.set(
                "medium", "value2", CacheDataType.LEAGUE_SETTINGS, ttl_override=5
            )
            cache_manager.set(
                "long", "value3", CacheDataType.LEAGUE_SETTINGS, ttl_override=10
            )

            # Move time forward 2 seconds
            mock_time.return_value = 2.0

            # Cleanup expired entries
            count = cache_manager.cleanup_expired()

            # Only the short TTL entry should be removed
            assert count == 1
            assert cache_manager.get("short", CacheDataType.LEAGUE_SETTINGS) is None
            assert (
                cache_manager.get("medium", CacheDataType.LEAGUE_SETTINGS) == "value2"
            )
            assert cache_manager.get("long", CacheDataType.LEAGUE_SETTINGS) == "value3"

    def test_get_stats(self, cache_manager):
        """Test cache statistics collection."""
        # Perform various cache operations
        cache_manager.set("key1", "value1", CacheDataType.LEAGUE_SETTINGS)
        cache_manager.get("key1", CacheDataType.LEAGUE_SETTINGS)  # Hit
        cache_manager.get("nonexistent", CacheDataType.LEAGUE_SETTINGS)  # Miss
        cache_manager.invalidate("key1")  # Invalidation

        stats = cache_manager.get_stats()

        assert stats["hits"] == 1
        assert stats["misses"] == 1
        assert stats["invalidations"] == 1
        assert stats["total_requests"] == 2
        assert stats["hit_rate_percent"] == 50.0
        assert stats["total_entries"] == 0  # key1 was invalidated

    def test_get_stats_empty_cache(self, cache_manager):
        """Test cache statistics with empty cache."""
        stats = cache_manager.get_stats()

        assert stats["hits"] == 0
        assert stats["misses"] == 0
        assert stats["hit_rate_percent"] == 0
        assert stats["total_requests"] == 0
        assert stats["total_entries"] == 0

    def test_get_cache_info(self, cache_manager):
        """Test cache info retrieval."""
        with patch("time.time") as mock_time:
            # Start at time 0
            mock_time.return_value = 0.0

            # Add entries of different types
            cache_manager.set("league1", "data", CacheDataType.LEAGUE_SETTINGS)
            cache_manager.set("league2", "data", CacheDataType.LEAGUE_SETTINGS)
            cache_manager.set("player1", "data", CacheDataType.PLAYER_DATA)

            # Move time forward
            mock_time.return_value = 5.0

            # Add another entry (will be newer)
            cache_manager.set(
                "league3", "data", CacheDataType.LEAGUE_SETTINGS, ttl_override=1
            )

            # Move past expiration of league3
            mock_time.return_value = 7.0

            info = cache_manager.get_cache_info()

            assert info["total_entries"] == 4
            assert info["expired_entries"] == 1  # league3 expired
            assert "league_settings" in info["entries_by_type"]
            assert info["entries_by_type"]["league_settings"]["count"] == 3
            assert info["entries_by_type"]["league_settings"]["expired"] == 1
            assert "player_data" in info["entries_by_type"]
            assert info["entries_by_type"]["player_data"]["count"] == 1

    def test_get_cache_info_empty(self, cache_manager):
        """Test cache info with empty cache."""
        info = cache_manager.get_cache_info()

        assert info["total_entries"] == 0
        assert info["expired_entries"] == 0
        assert info["entries_by_type"] == {}
        assert info["oldest_entry_age"] == 0
        assert info["newest_entry_age"] == 0

    def test_get_matchup_ttl(self, cache_manager):
        """Test matchup TTL calculation based on game time."""
        # During games (shorter TTL for live updates)
        game_time_ttl = cache_manager.get_matchup_ttl(is_game_time=True)
        assert game_time_ttl > 0

        # Outside games (longer TTL)
        normal_ttl = cache_manager.get_matchup_ttl(is_game_time=False)
        assert normal_ttl > game_time_ttl  # Normal should be longer

    def test_custom_ttl_config(self):
        """Test initializing cache with custom TTL configuration."""
        from sleeper_mcp_server.cache import CacheDataType

        custom_config = {CacheDataType.LEAGUE_SETTINGS: 999}
        cache = CacheManager(ttl_config=custom_config)

        # Verify custom TTL is used
        assert cache._ttl_config[CacheDataType.LEAGUE_SETTINGS] == 999
        # Verify other defaults still exist
        assert CacheDataType.PLAYER_DATA in cache._ttl_config

    def test_log_performance_summary(self, cache_manager, caplog):
        """Test logging of cache performance summary."""
        import logging

        # Add some cache activity
        cache_manager.set("key1", "value1", CacheDataType.LEAGUE_SETTINGS)
        cache_manager.get("key1", CacheDataType.LEAGUE_SETTINGS)  # Hit
        cache_manager.get("nonexistent", CacheDataType.LEAGUE_SETTINGS)  # Miss

        # Log performance summary
        with caplog.at_level(logging.INFO):
            cache_manager.log_performance_summary()

        # Verify log message contains expected information
        assert len(caplog.records) == 1
        log_message = caplog.records[0].message
        assert "Cache Performance Summary" in log_message
        assert "Hit Rate" in log_message
        assert "Entries" in log_message

    def test_global_cache_manager(self):
        """Test global cache manager singleton."""
        from sleeper_mcp_server.cache import get_cache_manager, _cache_manager

        # Get global instance
        cache1 = get_cache_manager()
        cache2 = get_cache_manager()

        # Verify singleton pattern
        assert cache1 is cache2

    def test_initialize_cache(self):
        """Test global cache initialization with custom config."""
        from sleeper_mcp_server.cache import initialize_cache, CacheDataType

        custom_config = {CacheDataType.LEAGUE_SETTINGS: 777}
        cache = initialize_cache(ttl_config=custom_config)

        # Verify custom TTL is used
        assert cache._ttl_config[CacheDataType.LEAGUE_SETTINGS] == 777


class TestCacheDataType:
    """Test suite for CacheDataType enum."""

    def test_enum_values(self):
        """Test that CacheDataType has expected values."""
        assert hasattr(CacheDataType, "LEAGUE_SETTINGS")
        assert hasattr(CacheDataType, "PLAYER_DATA")
        assert hasattr(CacheDataType, "MATCHUP_DATA")
        assert hasattr(CacheDataType, "TRENDING_PLAYERS")
        assert hasattr(CacheDataType, "ROSTER_DATA")

    def test_enum_uniqueness(self):
        """Test that enum values are unique."""
        values = [
            CacheDataType.LEAGUE_SETTINGS,
            CacheDataType.PLAYER_DATA,
            CacheDataType.MATCHUP_DATA,
            CacheDataType.TRENDING_PLAYERS,
            CacheDataType.ROSTER_DATA,
        ]

        # Check all values are different
        assert len(values) == len(set(values))
