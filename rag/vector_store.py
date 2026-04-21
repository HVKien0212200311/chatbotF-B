"""
rag/vector_store.py — Qdrant Hybrid Search Manager
=====================================================

Handles ALL vector search through Qdrant's native query_points API.
Supports dense-only search and hybrid search (dense + sparse + RRF).

NO documents are loaded into Python RAM.
All search computation happens server-side inside Qdrant.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from typing import Any, Optional

from langchain_core.documents import Document
from qdrant_client import QdrantClient, models

logger = logging.getLogger(__name__)

# Named vector constants (must match ingestion schema)
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"


class SparseQueryEncoder:
    """
    Encodes a query string into a sparse vector for Qdrant hybrid search.
    Must use the SAME tokenization logic as ingestion/embedding/embed_menu.py.
    """

    @staticmethod
    def encode(text: str) -> models.SparseVector:
        tokens = text.lower().split()
        if not tokens:
            return models.SparseVector(indices=[], values=[])

        token_counts = Counter(tokens)
        indices: list[int] = []
        values: list[float] = []

        for token, count in token_counts.items():
            idx = abs(hash(token)) % 100_000
            val = math.log1p(count)
            indices.append(idx)
            values.append(val)

        return models.SparseVector(indices=indices, values=values)


class QdrantStoreManager:
    """
    Manages all Qdrant interactions for the RAG pipeline.

    Key methods:
        - load(): connect to the persistent Qdrant collection
        - hybrid_search(): dense + sparse + RRF fusion (server-side)
        - similarity_search_with_scores(): dense-only fallback

    Example:
        store = QdrantStoreManager(path="data/qdrant_db")
        store.load(embedding_fn)
        results = store.hybrid_search("phở bò giá bao nhiêu?", top_k=5)
    """

    def __init__(
        self,
        path: str = "data/qdrant_db",
        collection_name: str = "menu_index",
    ) -> None:
        self.path = path
        self.collection_name = collection_name
        self._client: Optional[QdrantClient] = None
        self._embed_fn: Any = None  # LangChain embeddings instance
        self._sparse_encoder = SparseQueryEncoder()
        self.is_loaded = False

    def load(self, embeddings: Any) -> None:
        """
        Connect to the persistent Qdrant collection.
        
        Args:
            embeddings: LangChain Embeddings instance for generating dense query vectors.
        """
        self._client = QdrantClient(path=self.path)
        self._embed_fn = embeddings
        self.is_loaded = True
        logger.info(f"Connected to Qdrant collection '{self.collection_name}' at {self.path}")

    def hybrid_search(
        self,
        query: str,
        top_k: int = 5,
        prefetch_limit: int = 20,
    ) -> list[tuple[Document, float]]:
        """
        Perform HYBRID SEARCH using Qdrant-native RRF fusion.

        Flow (all server-side):
            1. Dense prefetch: embed query → search 'dense' index → top N
            2. Sparse prefetch: tokenize query → search 'sparse' index → top N
            3. Qdrant fuses both result sets using Reciprocal Rank Fusion
            4. Returns top_k merged results

        Args:
            query: Search query text.
            top_k: Final number of results.
            prefetch_limit: How many candidates each branch retrieves before fusion.

        Returns:
            List of (Document, rrf_score) tuples, sorted by score descending.
        """
        if self._client is None or self._embed_fn is None:
            raise RuntimeError("QdrantStoreManager not loaded. Call load() first.")

        # 1. Generate dense query vector
        dense_vector = self._embed_fn.embed_query(query)

        # 2. Generate sparse query vector
        sparse_vector = self._sparse_encoder.encode(query)

        # 3. Call Qdrant's query_points with prefetch + RRF fusion
        try:
            response = self._client.query_points(
                collection_name=self.collection_name,
                prefetch=[
                    models.Prefetch(
                        query=dense_vector,
                        using=DENSE_VECTOR_NAME,
                        limit=prefetch_limit,
                    ),
                    models.Prefetch(
                        query=sparse_vector,
                        using=SPARSE_VECTOR_NAME,
                        limit=prefetch_limit,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=top_k,
                with_payload=True,
            )
        except Exception as e:
            logger.error(f"Qdrant hybrid search failed: {e}")
            # Fallback to dense-only search
            logger.info("Falling back to dense-only search...")
            return self.similarity_search_with_scores(query, k=top_k)

        # 4. Convert Qdrant response to LangChain Documents
        results: list[tuple[Document, float]] = []
        for point in response.points:
            payload = point.payload or {}
            text = payload.get("page_content", "")
            metadata = payload.get("metadata", {})
            doc = Document(page_content=text, metadata=metadata)
            results.append((doc, float(point.score)))

        logger.info(f"Qdrant hybrid search: query='{query[:50]}...', results={len(results)}")
        return results

    def similarity_search_with_scores(
        self,
        query: str,
        k: int = 5,
    ) -> list[tuple[Document, float]]:
        """
        Dense-only search fallback.

        Args:
            query: Search query text.
            k: Number of results.

        Returns:
            List of (Document, score) tuples.
        """
        if self._client is None or self._embed_fn is None:
            raise RuntimeError("QdrantStoreManager not loaded.")

        dense_vector = self._embed_fn.embed_query(query)

        results_raw = self._client.query_points(
            collection_name=self.collection_name,
            query=dense_vector,
            using=DENSE_VECTOR_NAME,
            limit=k,
            with_payload=True,
        )

        results: list[tuple[Document, float]] = []
        for point in results_raw.points:
            payload = point.payload or {}
            text = payload.get("page_content", "")
            metadata = payload.get("metadata", {})
            doc = Document(page_content=text, metadata=metadata)
            results.append((doc, float(point.score)))

        logger.info(f"Qdrant dense search: query='{query[:50]}...', results={len(results)}")
        return results
