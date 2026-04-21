"""
tests/test_rate_limiter.py — Unit Tests for Rate Limiter
"""

import time
import pytest
from unittest.mock import patch

from app.rate_limiter import InMemoryRateLimiter, RateLimiter

class TestInMemoryRateLimiter:
    def test_within_limits(self):
        limiter = InMemoryRateLimiter()
        client_id = "test_user_1"
        limit = 10
        window = 60
        
        # 10 requests should succeed
        for _ in range(10):
            assert limiter.check(client_id, limit, window) is True

    def test_exceeds_limits(self):
        limiter = InMemoryRateLimiter()
        client_id = "test_user_2"
        limit = 10
        window = 60
        
        # 10 requests should succeed
        for _ in range(10):
            assert limiter.check(client_id, limit, window) is True
            
        # 11th request should fail
        assert limiter.check(client_id, limit, window) is False

    @patch("time.time")
    def test_sliding_window_reset(self, mock_time):
        limiter = InMemoryRateLimiter()
        client_id = "test_user_3"
        limit = 2
        window = 60
        
        # Time 0: Request 1
        mock_time.return_value = 0.0
        assert limiter.check(client_id, limit, window) is True
        
        # Time 30: Request 2 -> hits limit
        mock_time.return_value = 30.0
        assert limiter.check(client_id, limit, window) is True
        
        # Time 40: Request 3 -> blocked
        mock_time.return_value = 40.0
        assert limiter.check(client_id, limit, window) is False
        
        # Time 61: Request 4 -> First request fell out of window, so this succeeds
        mock_time.return_value = 61.0
        assert limiter.check(client_id, limit, window) is True

class TestRateLimiterManager:
    @patch("app.config.get_settings")
    def test_manager_defaults_to_memory(self, mock_settings):
        # Mock settings to disable Redis
        mock_settings.return_value.use_redis = False
        limiter = RateLimiter()
        assert limiter.is_redis is False
        assert isinstance(limiter.backend, InMemoryRateLimiter)
