"""
rag/semantic_cache.py — Semantic Cache (Dual Backend)
======================================================

Caches responses based on semantic similarity of queries.
If a new query is semantically similar to a cached query,
returns the cached response instead of re-running the pipeline.

Architecture:
    ┌──────────────┐
    │ SemanticCache │  ← Unified API (get / put / clear)
    └──────┬───────┘
           │ delegates to
    ┌──────┴───────────────┐
    │  CacheBackend (ABC)  │
    ├──────────────────────┤
    │ InMemoryCacheBackend │  ← Development / testing
    │ RedisCacheBackend    │  ← Production (distributed, persistent)
    └──────────────────────┘

Benefits:
    - Reduces latency: ~50ms (cache hit) vs ~2-3s (full pipeline)
    - Saves LLM API costs: 0 tokens on cache hit
    - Improves answer consistency
    - Redis backend: multi-worker safe, survives restarts

Strategy:
    1. Embed incoming query
    2. Compare cosine similarity with cached embeddings
    3. If similarity >= threshold → return cached response
    4. Otherwise → run pipeline, then cache the result
"""

from __future__ import annotations

import json
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════
# Cache Entry
# ══════════════════════════════════════════════════════════


@dataclass
class CacheEntry:
    """A single cached query-response pair."""

    query: str
    response: str
    embedding: np.ndarray
    timestamp: float = field(default_factory=time.time)
    hit_count: int = 0
    intent: Optional[str] = None
    sources: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dict (for Redis storage)."""
        return {
            "query": self.query,
            "response": self.response,
            "embedding": self.embedding.tolist(),
            "timestamp": self.timestamp,
            "hit_count": self.hit_count,
            "intent": self.intent,
            "sources": self.sources,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CacheEntry:
        """Deserialize from dict (from Redis storage)."""
        return cls(
            query=data["query"],
            response=data["response"],
            embedding=np.array(data["embedding"], dtype=np.float32),
            timestamp=data.get("timestamp", time.time()),
            hit_count=data.get("hit_count", 0),
            intent=data.get("intent"),
            sources=data.get("sources", []),
        )


# ══════════════════════════════════════════════════════════
# Cache Backend (Abstract)
# ══════════════════════════════════════════════════════════


class CacheBackend(ABC):
    """Abstract backend for cache storage."""

    @abstractmethod
    def get_all_entries(self) -> list[CacheEntry]:
        """Return all active cache entries."""
        ...

    @abstractmethod
    def put_entry(self, entry: CacheEntry) -> None:
        """Store a cache entry."""
        ...

    @abstractmethod
    def update_hit_count(self, query: str, hit_count: int) -> None:
        """Update hit count for a cached query."""
        ...

    @abstractmethod
    def clear(self) -> None:
        """Remove all entries."""
        ...

    @abstractmethod
    def size(self) -> int:
        """Return current number of entries."""
        ...

    @abstractmethod
    def evict_expired(self, ttl_seconds: int) -> int:
        """Remove entries older than TTL. Returns count evicted."""
        ...

    @abstractmethod
    def evict_lru(self) -> None:
        """Remove the least recently used entry."""
        ...


# ══════════════════════════════════════════════════════════
# In-Memory Backend (Development)
# ══════════════════════════════════════════════════════════


class InMemoryCacheBackend(CacheBackend):
    """
    In-memory cache backend using a Python list.

    Pros: Zero dependencies, instant, great for testing.
    Cons: Lost on restart, not shared across workers.
    """

    def __init__(self) -> None:
        self._entries: list[CacheEntry] = []

    def get_all_entries(self) -> list[CacheEntry]:
        return list(self._entries)

    def put_entry(self, entry: CacheEntry) -> None:
        self._entries.append(entry)

    def update_hit_count(self, query: str, hit_count: int) -> None:
        for e in self._entries:
            if e.query == query:
                e.hit_count = hit_count
                break

    def clear(self) -> None:
        self._entries.clear()

    def size(self) -> int:
        return len(self._entries)

    def evict_expired(self, ttl_seconds: int) -> int:
        now = time.time()
        before = len(self._entries)
        self._entries = [
            e for e in self._entries if now - e.timestamp < ttl_seconds
        ]
        evicted = before - len(self._entries)
        return evicted

    def evict_lru(self) -> None:
        if not self._entries:
            return
        self._entries.sort(key=lambda e: (e.hit_count, e.timestamp))
        evicted = self._entries.pop(0)
        logger.debug(f"Evicted LRU entry: '{evicted.query[:50]}'")


# ══════════════════════════════════════════════════════════
# Redis Backend (Production)
# ══════════════════════════════════════════════════════════


class RedisCacheBackend(CacheBackend):
    """
    Redis-based cache backend for production.

    Storage strategy:
        - Each entry stored as Redis Hash at key: `fnb_cache:{hash(query)}`
        - Embedding stored as JSON-encoded list of floats
        - TTL set natively via Redis EXPIRE
        - A Redis Set `fnb_cache:keys` tracks all active cache keys

    Pros: Distributed, persistent, multi-worker safe, native TTL.
    Cons: Requires Redis server, network latency.

    Requires: pip install redis
    """

    CACHE_PREFIX = "fnb_cache:"
    KEYS_SET = "fnb_cache:keys"

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379/0",
        ttl_seconds: int = 3600,
    ) -> None:
        """
        Initialize Redis backend.

        Args:
            redis_url: Redis connection URL.
            ttl_seconds: Default TTL for cache entries.
        """
        self._ttl = ttl_seconds

        try:
            import redis
            self._redis = redis.from_url(
                redis_url,
                decode_responses=True,
                socket_connect_timeout=3,
            )
            # Test connection
            self._redis.ping()
            logger.info(f"✅ Redis cache backend connected: {redis_url}")
        except ImportError:
            raise ImportError(
                "Redis package not installed. "
                "Install with: pip install redis"
            )
        except Exception as e:
            raise ConnectionError(
                f"Failed to connect to Redis at {redis_url}: {e}"
            )

    def _key(self, query: str) -> str:
        """Generate Redis key for a query."""
        import hashlib
        query_hash = hashlib.sha256(query.encode()).hexdigest()[:16]
        return f"{self.CACHE_PREFIX}{query_hash}"

    def get_all_entries(self) -> list[CacheEntry]:
        """Load all entries from Redis."""
        entries: list[CacheEntry] = []
        try:
            keys = self._redis.smembers(self.KEYS_SET)
            pipe = self._redis.pipeline()
            for key in keys:
                pipe.hgetall(key)
            results = pipe.execute()

            for key, data in zip(keys, results):
                if not data:
                    # Key expired, clean up from set
                    self._redis.srem(self.KEYS_SET, key)
                    continue
                try:
                    entry = CacheEntry(
                        query=data["query"],
                        response=data["response"],
                        embedding=np.array(
                            json.loads(data["embedding"]), dtype=np.float32
                        ),
                        timestamp=float(data.get("timestamp", 0)),
                        hit_count=int(data.get("hit_count", 0)),
                        intent=data.get("intent") or None,
                        sources=json.loads(data.get("sources", "[]")),
                    )
                    entries.append(entry)
                except (KeyError, json.JSONDecodeError) as e:
                    logger.warning(f"Corrupt cache entry {key}: {e}")
                    self._redis.delete(key)
                    self._redis.srem(self.KEYS_SET, key)
        except Exception as e:
            logger.error(f"Redis get_all_entries failed: {e}")

        return entries

    def put_entry(self, entry: CacheEntry) -> None:
        """Store entry in Redis with TTL."""
        key = self._key(entry.query)
        try:
            data = {
                "query": entry.query,
                "response": entry.response,
                "embedding": json.dumps(entry.embedding.tolist()),
                "timestamp": str(entry.timestamp),
                "hit_count": str(entry.hit_count),
                "intent": entry.intent or "",
                "sources": json.dumps(entry.sources),
            }
            pipe = self._redis.pipeline()
            pipe.hset(key, mapping=data)
            pipe.expire(key, self._ttl)
            pipe.sadd(self.KEYS_SET, key)
            pipe.execute()
            logger.debug(f"Redis PUT: {key}")
        except Exception as e:
            logger.error(f"Redis put_entry failed: {e}")

    def update_hit_count(self, query: str, hit_count: int) -> None:
        """Increment hit count in Redis."""
        key = self._key(query)
        try:
            self._redis.hset(key, "hit_count", str(hit_count))
        except Exception as e:
            logger.warning(f"Redis update_hit_count failed: {e}")

    def clear(self) -> None:
        """Remove all cache entries from Redis."""
        try:
            keys = self._redis.smembers(self.KEYS_SET)
            if keys:
                pipe = self._redis.pipeline()
                for key in keys:
                    pipe.delete(key)
                pipe.delete(self.KEYS_SET)
                pipe.execute()
            logger.info("Redis cache cleared")
        except Exception as e:
            logger.error(f"Redis clear failed: {e}")

    def size(self) -> int:
        """Count active entries."""
        try:
            return self._redis.scard(self.KEYS_SET)
        except Exception:
            return 0

    def evict_expired(self, ttl_seconds: int) -> int:
        """Redis handles TTL natively — clean up orphaned keys."""
        evicted = 0
        try:
            keys = self._redis.smembers(self.KEYS_SET)
            for key in keys:
                if not self._redis.exists(key):
                    self._redis.srem(self.KEYS_SET, key)
                    evicted += 1
        except Exception as e:
            logger.warning(f"Redis evict_expired cleanup failed: {e}")
        return evicted

    def evict_lru(self) -> None:
        """Remove the least-used entry from Redis."""
        entries = self.get_all_entries()
        if not entries:
            return
        entries.sort(key=lambda e: (e.hit_count, e.timestamp))
        lru = entries[0]
        key = self._key(lru.query)
        try:
            self._redis.delete(key)
            self._redis.srem(self.KEYS_SET, key)
            logger.debug(f"Redis evicted LRU: '{lru.query[:50]}'")
        except Exception as e:
            logger.warning(f"Redis evict_lru failed: {e}")


# ══════════════════════════════════════════════════════════
# Semantic Cache (Unified API)
# ══════════════════════════════════════════════════════════


class SemanticCache:
    """
    Semantic cache with pluggable backend.

    Automatically selects backend:
        - InMemoryCacheBackend (default, development)
        - RedisCacheBackend   (when redis_url is provided)

    Example:
        cache = SemanticCache(embedding_manager=emb, threshold=0.92)
        cached = cache.get("phở bò giá bao nhiêu?")
        if cached:
            return cached.response
        else:
            response = run_pipeline(query)
            cache.put(query, response)

    Production example (Redis):
        cache = SemanticCache(
            embedding_manager=emb,
            backend=RedisCacheBackend(redis_url="redis://localhost:6379/0"),
        )
    """

    def __init__(
        self,
        embedding_manager: Any = None,
        similarity_threshold: float = 0.92,
        max_size: int = 1000,
        ttl_seconds: int = 3600,
        backend: Optional[CacheBackend] = None,
    ) -> None:
        """
        Initialize semantic cache.

        Args:
            embedding_manager: EmbeddingManager for query vectorization.
            similarity_threshold: Minimum cosine similarity for cache hit.
            max_size: Maximum number of entries in cache.
            ttl_seconds: Time-to-live for cache entries.
            backend: Cache storage backend. Defaults to InMemoryCacheBackend.
        """
        self.embedding_manager = embedding_manager
        self.similarity_threshold = similarity_threshold
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._backend = backend or InMemoryCacheBackend()

        backend_name = type(self._backend).__name__
        logger.info(
            f"SemanticCache initialized — backend={backend_name}, "
            f"threshold={similarity_threshold}, max_size={max_size}, "
            f"ttl={ttl_seconds}s"
        )

    @property
    def size(self) -> int:
        """Current number of entries in cache."""
        return self._backend.size()

    @property
    def backend_type(self) -> str:
        """Return the type of backend being used."""
        return type(self._backend).__name__

    def get(self, query: str) -> Optional[CacheEntry]:
        """
        Look up a query in the semantic cache.

        Flow:
            1. Check if embedding manager is available
            2. Embed the incoming query
            3. Clean expired entries
            4. Compare cosine similarity with all cached entries
            5. Return best match if >= threshold

        Args:
            query: The incoming query to look up.

        Returns:
            CacheEntry if a semantically similar query is found, None otherwise.
        """
        if self.embedding_manager is None:
            return None

        entries = self._backend.get_all_entries()
        if not entries:
            return None

        # ── Embed the query ──
        try:
            query_embedding = self.embedding_manager.embed_query(query)
        except Exception as e:
            logger.warning(f"[SemanticCache] Embedding failed: {e}")
            return None

        # ── Clean expired entries ──
        evicted = self._backend.evict_expired(self.ttl_seconds)
        if evicted > 0:
            logger.info(f"[SemanticCache] Evicted {evicted} expired entries")
            entries = self._backend.get_all_entries()

        # ── Find the most similar cached query ──
        best_match: Optional[CacheEntry] = None
        best_similarity: float = 0.0

        for entry in entries:
            similarity = _cosine_similarity(query_embedding, entry.embedding)
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = entry

        # ── Check threshold ──
        if best_match and best_similarity >= self.similarity_threshold:
            best_match.hit_count += 1
            self._backend.update_hit_count(
                best_match.query, best_match.hit_count
            )
            logger.info(
                f"Cache HIT (sim={best_similarity:.4f}): "
                f"'{query[:50]}' → '{best_match.query[:50]}'"
            )
            return best_match

        logger.debug(
            f"Cache MISS (best_sim={best_similarity:.4f}): '{query[:50]}'"
        )
        return None

    def put(
        self,
        query: str,
        response: str,
        intent: Optional[str] = None,
        sources: Optional[list[str]] = None,
    ) -> None:
        """
        Add a query-response pair to the cache.

        Flow:
            1. Check for embedding manager
            2. Evict if at capacity (LRU)
            3. Embed the query
            4. Store via backend

        Args:
            query: The query string.
            response: The response to cache.
            intent: Classified intent for the query.
            sources: Source documents used to generate response.
        """
        if self.embedding_manager is None:
            logger.warning("No embedding manager, skipping cache put")
            return

        # ── Evict if at capacity ──
        if self.size >= self.max_size:
            self._backend.evict_lru()

        # ── Embed and store ──
        try:
            embedding = self.embedding_manager.embed_query(query)
        except Exception as e:
            logger.warning(f"[SemanticCache] Embedding failed on put: {e}")
            return

        entry = CacheEntry(
            query=query,
            response=response,
            embedding=embedding,
            intent=intent,
            sources=sources or [],
        )

        self._backend.put_entry(entry)
        logger.info(
            f"Cache PUT: '{query[:50]}...' "
            f"(size: {self.size}, backend: {self.backend_type})"
        )

    def clear(self) -> None:
        """Clear all cache entries."""
        self._backend.clear()
        logger.info(f"Cache cleared (backend: {self.backend_type})")

    def stats(self) -> dict[str, Any]:
        """
        Return cache statistics.

        Returns:
            Dict with size, backend, threshold, and entry details.
        """
        entries = self._backend.get_all_entries()
        total_hits = sum(e.hit_count for e in entries)
        return {
            "backend": self.backend_type,
            "size": self.size,
            "max_size": self.max_size,
            "similarity_threshold": self.similarity_threshold,
            "ttl_seconds": self.ttl_seconds,
            "total_hits": total_hits,
            "avg_hits_per_entry": (
                total_hits / len(entries) if entries else 0
            ),
            "oldest_entry_age_s": (
                time.time() - min(e.timestamp for e in entries)
                if entries else 0
            ),
        }


# ══════════════════════════════════════════════════════════
# Utility
# ══════════════════════════════════════════════════════════


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (norm_a * norm_b))


# ══════════════════════════════════════════════════════════
# Singleton Factory
# ══════════════════════════════════════════════════════════

_cache_instance: SemanticCache | None = None


def get_semantic_cache(
    embedding_manager: Any = None,
) -> SemanticCache:
    """
    Get the global SemanticCache singleton.

    Auto-selects backend:
        - redis_url configured → RedisCacheBackend
        - otherwise            → InMemoryCacheBackend

    Args:
        embedding_manager: Optional override for the embedding manager.

    Returns:
        SemanticCache instance.
    """
    global _cache_instance
    if _cache_instance is not None:
        # If called with a new embedding_manager, attach it
        if (
            embedding_manager is not None
            and _cache_instance.embedding_manager is None
        ):
            _cache_instance.embedding_manager = embedding_manager
            logger.info("[SemanticCache] Attached embedding manager")
        return _cache_instance

    try:
        from app.config import get_settings
        settings = get_settings()
    except Exception:
        # Fallback settings
        _cache_instance = SemanticCache(
            embedding_manager=embedding_manager,
            backend=InMemoryCacheBackend(),
        )
        return _cache_instance

    # ── Select backend ──
    backend: CacheBackend
    if settings.use_redis and settings.redis_url:
        try:
            backend = RedisCacheBackend(
                redis_url=settings.redis_url,
                ttl_seconds=settings.cache_ttl_seconds,
            )
            logger.info("🔴 Using Redis cache backend")
        except (ImportError, ConnectionError) as e:
            logger.warning(
                f"Redis unavailable ({e}), falling back to in-memory"
            )
            backend = InMemoryCacheBackend()
    else:
        backend = InMemoryCacheBackend()
        logger.info("💾 Using in-memory cache backend")

    _cache_instance = SemanticCache(
        embedding_manager=embedding_manager,
        similarity_threshold=settings.cache_similarity_threshold,
        max_size=settings.cache_max_size,
        ttl_seconds=settings.cache_ttl_seconds,
        backend=backend,
    )
    return _cache_instance


def reset_semantic_cache() -> None:
    """Reset the global cache (useful for testing)."""
    global _cache_instance
    if _cache_instance is not None:
        _cache_instance.clear()
    _cache_instance = None
