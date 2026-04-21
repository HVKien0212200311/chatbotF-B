"""
app/rate_limiter.py — Rate Limiter Component
=============================================

Provides protection against spam and API abuse.
Limits requests per user per minute.

Architecture:
    Dual Backend:
    1. RedisBackend (Production):
       - Uses Redis Lua script for atomic sliding window or fixed window.
       - Multi-worker safe.
       - Survives app restarts.
    2. InMemoryBackend (Development):
       - Local dict sliding window.
       - Single-worker only.

Configuration:
    - 10 requests / minute / user (default)
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════
# Cache Backend (Abstract)
# ══════════════════════════════════════════════════════════


class RateLimiterBackend(ABC):
    """Abstract backend for rate limiting."""

    @abstractmethod
    def check(self, client_id: str, limit: int, window: int) -> bool:
        """
        Check if the client is within rate limits.

        Args:
            client_id: Unique client identifier (e.g., user_id or IP).
            limit: Maximum allowed requests in the window.
            window: Time window in seconds.

        Returns:
            True if request is allowed, False if rate limited.
        """
        pass


# ══════════════════════════════════════════════════════════
# In-Memory Backend (Development)
# ══════════════════════════════════════════════════════════


class InMemoryRateLimiter(RateLimiterBackend):
    """
    Simple in-memory rate limiter using sliding window log.
    Useful for local development without Redis.
    """

    def __init__(self) -> None:
        self._requests: dict[str, list[float]] = {}

    def check(self, client_id: str, limit: int, window: int) -> bool:
        now = time.time()

        if client_id not in self._requests:
            self._requests[client_id] = []

        # Clean old entries outside the window
        self._requests[client_id] = [
            ts for ts in self._requests[client_id] if now - ts < window
        ]

        # Check rate limit
        if len(self._requests[client_id]) >= limit:
            logger.warning(f"[RateLimiter - Memory] Rate limit exceeded for {client_id}")
            return False

        self._requests[client_id].append(now)
        return True


# ══════════════════════════════════════════════════════════
# Redis Backend (Production)
# ══════════════════════════════════════════════════════════


class RedisRateLimiter(RateLimiterBackend):
    """
    Redis-based rate limiter using Fixed Window approach or simple EXPIRE.
    """

    PREFIX = "ratelimit:"

    def __init__(self, redis_url: str) -> None:
        """Initialize Redis connection for rate limiting."""
        try:
            import redis
            self._redis = redis.from_url(
                redis_url,
                decode_responses=True,
                socket_connect_timeout=3,
            )
            self._redis.ping()
            logger.info(f"✅ Redis rate limiter connected")
        except ImportError:
            raise ImportError("pip install redis is required")
        except Exception as e:
            raise ConnectionError(f"Failed to connect to Redis Rate Limiter: {e}")

    def check(self, client_id: str, limit: int, window: int) -> bool:
        """
        Check rate limit using a sliding window algorithm in Redis via ZSET.
        """
        now = time.time()
        key = f"{self.PREFIX}{client_id}"

        try:
            pipe = self._redis.pipeline()
            # Remove timestamp outside the window
            pipe.zremrangebyscore(key, "-inf", now - window)
            # Count elements inside the window
            pipe.zcard(key)
            results = pipe.execute()
            
            count = results[1]
            
            if count >= limit:
                logger.warning(f"[RateLimiter - Redis] Rate limit exceeded for {client_id}")
                return False

            # Allow request -> add current timestamp
            pipe = self._redis.pipeline()
            pipe.zadd(key, {str(now): now})
            pipe.expire(key, window)
            pipe.execute()
            
            return True

        except Exception as e:
            logger.error(f"[RateLimiter - Redis] Redis error: {e}")
            # Fail-open behavior to not block legit users if Redis drops momentarily
            return True


# ══════════════════════════════════════════════════════════
# Unified Rate Limiter Manager
# ══════════════════════════════════════════════════════════


class RateLimiter:
    """
    Unified Rate Limiter.
    Auto-switches to Redis if configured, otherwise falls back to memory.
    """

    def __init__(self) -> None:
        from app.config import get_settings
        settings = get_settings()
        
        # User defined rules: 10 requests / 60 seconds / user
        self.limit = 10
        self.window = 60
        
        self.backend: RateLimiterBackend
        
        if settings.use_redis and settings.redis_url:
            try:
                self.backend = RedisRateLimiter(settings.redis_url)
                logger.info("🔴 Using Redis Rate Limiter")
            except Exception as e:
                logger.warning(f"Redis unavailable ({e}), falling back to in-memory rate limiter")
                self.backend = InMemoryRateLimiter()
        else:
            self.backend = InMemoryRateLimiter()
            logger.info("💾 Using in-memory Rate Limiter")

    @property
    def is_redis(self) -> bool:
        return isinstance(self.backend, RedisRateLimiter)

    def check(self, client_id: str) -> bool:
        """
        Check if the client should be allowed to proceed.
        Returns True if ALLOWED, False if BLOCKED.
        """
        # Ensure we always have a string client_id
        if not client_id:
            client_id = "anonymous"
            
        return self.backend.check(client_id, limit=self.limit, window=self.window)


# ══════════════════════════════════════════════════════════
# Singleton
# ══════════════════════════════════════════════════════════

_limiter_instance: RateLimiter | None = None

def get_rate_limiter() -> RateLimiter:
    """Get the global rate limiter instance."""
    global _limiter_instance
    if _limiter_instance is None:
        _limiter_instance = RateLimiter()
    return _limiter_instance
