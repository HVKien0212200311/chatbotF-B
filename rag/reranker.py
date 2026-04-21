"""
rag/reranker.py — Cross-Encoder Reranker
==========================================

Re-ranks retrieved documents using a cross-encoder model.
This significantly improves retrieval quality by computing
true relevance scores between query-document pairs.

Pipeline position:
    Vector Search (top-k=10) → Reranker → top-k=3 most relevant

Model:
    Default: cross-encoder/ms-marco-MiniLM-L-6-v2 (fast, accurate)
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════
# Reranker
# ══════════════════════════════════════════════════════════


class CrossEncoderReranker:
    """
    Re-ranks documents using a cross-encoder model.

    Cross-encoders process (query, document) pairs jointly,
    producing more accurate relevance scores than bi-encoder similarity.

    Example:
        reranker = CrossEncoderReranker()
        reranker.initialize()
        reranked = reranker.rerank(query="phở bò", documents=docs, top_k=3)
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ) -> None:
        """
        Initialize reranker.

        Args:
            model_name: Cross-encoder model name from HuggingFace.
        """
        self.model_name = model_name
        self._model: Any = None

    def initialize(self) -> None:
        """Load the cross-encoder model into memory."""
        logger.info(f"Loading reranker model: {self.model_name}...")

        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
            logger.info("✅ Reranker model loaded")
        except ImportError:
            logger.error("sentence-transformers not installed")
            raise

    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._model is not None

    def rerank(
        self,
        query: str,
        documents: list[Document],
        top_k: int = 3,
    ) -> list[tuple[Document, float]]:
        """
        Re-rank documents by relevance to the query.

        Args:
            query: The search query.
            documents: List of candidate documents to re-rank.
            top_k: Number of top results to return.

        Returns:
            List of (Document, relevance_score) tuples, sorted by score descending.
        """
        if not documents:
            return []

        if self._model is None:
            logger.warning("Reranker not initialized, returning documents as-is")
            return [(doc, 0.0) for doc in documents[:top_k]]

        # ── Create query-document pairs ──
        pairs = [(query, doc.page_content) for doc in documents]

        # ── Score all pairs ──
        scores = self._model.predict(pairs)

        # ── Sort by score (descending) ──
        scored_docs = list(zip(documents, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        # ── Return top-k ──
        result = scored_docs[:top_k]
        logger.info(
            f"Reranked {len(documents)} → {len(result)} docs. "
            f"Top score: {result[0][1]:.4f}" if result else "No results"
        )

        return result
