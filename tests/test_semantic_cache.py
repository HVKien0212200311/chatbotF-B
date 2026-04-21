"""
tests/test_semantic_cache.py — Unit Tests for Semantic Cache
"""

import numpy as np
import pytest

from rag.semantic_cache import (
    CacheEntry,
    InMemoryCacheBackend,
    SemanticCache,
    _cosine_similarity
)

class MockEmbeddingManager:
    """Mock for testing embedding vectors."""
    def embed_query(self, query: str) -> np.ndarray:
        # Generate stable dummy embeddings
        if "phở 1" in query.lower():
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if "phở 2" in query.lower():
            return np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if "phở 3" in query.lower():
            return np.array([0.0, 0.0, 1.0], dtype=np.float32)
        if "phở" in query.lower():
            return np.array([0.5, 0.5, 0.0], dtype=np.float32)
        if "cơm" in query.lower():
            return np.array([-1.0, -1.0, -1.0], dtype=np.float32)
        return np.array([0.0, 0.0, 0.0], dtype=np.float32)

@pytest.fixture
def mock_embedding_manager():
    return MockEmbeddingManager()

@pytest.fixture
def memory_cache(mock_embedding_manager):
    return SemanticCache(
        embedding_manager=mock_embedding_manager,
        similarity_threshold=0.9,
        max_size=3,
        backend=InMemoryCacheBackend()
    )

class TestCosineSimilarity:
    def test_identical_vectors(self):
        a = np.array([1.0, 2.0, 3.0])
        assert _cosine_similarity(a, a) == pytest.approx(1.0)

    def test_orthogonal_vectors(self):
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 1.0])
        assert _cosine_similarity(a, b) == pytest.approx(0.0)

    def test_zero_vector(self):
        a = np.array([0.0, 0.0])
        b = np.array([1.0, 1.0])
        assert _cosine_similarity(a, b) == 0.0

class TestInMemoryCacheBackend:
    def test_put_and_get(self):
        backend = InMemoryCacheBackend()
        entry = CacheEntry("q1", "r1", np.array([1.0]))
        backend.put_entry(entry)
        
        entries = backend.get_all_entries()
        assert len(entries) == 1
        assert entries[0].query == "q1"
    
    def test_update_hit_count(self):
        backend = InMemoryCacheBackend()
        entry = CacheEntry("q1", "r1", np.array([1.0]))
        backend.put_entry(entry)
        
        backend.update_hit_count("q1", 5)
        entries = backend.get_all_entries()
        assert entries[0].hit_count == 5

    def test_clear_and_size(self):
        backend = InMemoryCacheBackend()
        backend.put_entry(CacheEntry("q1", "r1", np.array([1.0])))
        assert backend.size() == 1
        backend.clear()
        assert backend.size() == 0

class TestSemanticCache:
    def test_put_and_get_exact_match(self, memory_cache):
        # Cache Miss initially
        assert memory_cache.get("phở bò") is None
        
        # Put into cache
        memory_cache.put("phở bò", "75k")
        assert memory_cache.size == 1

        # Cache Hit exact
        hit = memory_cache.get("phở bò")
        assert hit is not None
        assert hit.response == "75k"
        assert hit.hit_count == 1
        
    def test_semantic_match(self, memory_cache):
        memory_cache.put("phở bò 1 tô", "75k")
        
        # Another query with 'phở' returns the same mocked embedding [1, 0, 0]
        hit = memory_cache.get("thêm phở bò")
        assert hit is not None
        assert hit.response == "75k"

    def test_semantic_miss(self, memory_cache):
        memory_cache.put("phở bò", "75k")
        
        # Query with 'cơm' gives different embedding -> similarity 0.0
        miss = memory_cache.get("cơm chiên")
        assert miss is None

    def test_max_size_lru_eviction(self, memory_cache):
        """Cache should evict least recently used when size exceeds max_size (3)"""
        memory_cache.put("phở 1", "R1")
        memory_cache.put("phở 2", "R2")
        memory_cache.put("phở 3", "R3")
        assert memory_cache.size == 3
        
        # Simulate hit on phở 1 and phở 2 so they're not LRU
        memory_cache.get("phở 1")
        memory_cache.get("phở 2")
        
        # Now put 4th item -> phở 3 should be evicted
        memory_cache.put("cơm 4", "R4")
        assert memory_cache.size == 3
        
        entries = [e.query for e in memory_cache._backend.get_all_entries()]
        assert "cơm 4" in entries
        assert "phở 3" not in entries

    def test_clear(self, memory_cache):
        memory_cache.put("phở", "R")
        assert memory_cache.size == 1
        memory_cache.clear()
        assert memory_cache.size == 0
