"""
rag/retriever.py — Document Retriever
========================================

Retrieval layer that sits between the vector store and the RAG pipeline.

Supports:
    - Basic similarity search
    - MMR (Maximum Marginal Relevance) for diversity
    - Metadata filtering
    - Score thresholding
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════
# Retrieval Result
# ══════════════════════════════════════════════════════════


@dataclass
class RetrievalResult:
    """Result from a retrieval operation."""

    documents: list[Document] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    query: str = ""
    rewritten_query: Optional[str] = None

    @property
    def is_empty(self) -> bool:
        """Check if no documents were retrieved."""
        return len(self.documents) == 0

    def get_context_string(self, max_docs: int = 5) -> str:
        """
        Format retrieved documents as a context string.

        Args:
            max_docs: Maximum number of documents to include.

        Returns:
            Formatted context string.
        """
        if self.is_empty:
            return "Không tìm thấy thông tin phù hợp."

        parts: list[str] = []
        for i, doc in enumerate(self.documents[:max_docs]):
            parts.append(f"[Kết quả {i + 1}]\n{doc.page_content}")
        return "\n\n".join(parts)


# ══════════════════════════════════════════════════════════
# Document Retriever
# ══════════════════════════════════════════════════════════


class DocumentRetriever:
    """
    Retrieval layer with configurable search strategies.

    Supports:
        - Similarity search (default)
        - MMR search (diversity-aware)
        - Score-thresholded search
        - Metadata filtering

    Example:
        retriever = DocumentRetriever(vector_store)
        result = retriever.retrieve("phở bò giá bao nhiêu?", top_k=5)
        context = result.get_context_string()
    """

    def __init__(
        self,
        vector_store: Any,
        default_top_k: int = 10,
        score_threshold: Optional[float] = None,
    ) -> None:
        """
        Initialize retriever.

        Args:
            vector_store: QdrantStoreManager instance.
            default_top_k: Default number of results to retrieve.
            score_threshold: Minimum similarity score threshold.
        """
        self.vector_store = vector_store
        self.default_top_k = default_top_k
        self.score_threshold = score_threshold

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter_metadata: Optional[dict[str, Any]] = None,
    ) -> RetrievalResult:
        """
        Retrieve relevant documents for a query.

        Args:
            query: Search query text.
            top_k: Number of documents to retrieve (overrides default).
            filter_metadata: Metadata filters to apply.

        Returns:
            RetrievalResult with documents and scores.
        """
        k = top_k or self.default_top_k

        logger.info(f"Retrieving top-{k} documents for: '{query[:80]}...'")

        # ── Search with scores ──
        results_with_scores = self.vector_store.similarity_search_with_scores(
            query=query,
            k=k,
        )

        # ── Apply score threshold ──
        if self.score_threshold is not None:
            results_with_scores = [
                (doc, score) for doc, score in results_with_scores
                if score >= self.score_threshold  # Higher score = more similar for Cosine
            ]

        # ── Apply metadata filters ──
        if filter_metadata:
            results_with_scores = self._apply_metadata_filter(
                results_with_scores, filter_metadata
            )

        # ── Unpack results ──
        documents = [doc for doc, _ in results_with_scores]
        scores = [score for _, score in results_with_scores]

        logger.info(f"Retrieved {len(documents)} documents (scores: {scores[:3]}...)")

        return RetrievalResult(
            documents=documents,
            scores=scores,
            query=query,
        )

    def _apply_metadata_filter(
        self,
        results: list[tuple[Document, float]],
        filters: dict[str, Any],
    ) -> list[tuple[Document, float]]:
        """
        Apply metadata-based filtering to search results.

        Args:
            results: List of (Document, score) tuples.
            filters: Key-value filters to match against document metadata.

        Returns:
            Filtered list of (Document, score) tuples.
        """
        filtered: list[tuple[Document, float]] = []
        for doc, score in results:
            match = True
            for key, value in filters.items():
                if key not in doc.metadata:
                    match = False
                    break
                if isinstance(value, list):
                    # For list fields (e.g., allergens), check intersection
                    if not set(value).issubset(set(doc.metadata[key])):
                        match = False
                        break
                elif doc.metadata[key] != value:
                    match = False
                    break
            if match:
                filtered.append((doc, score))
        return filtered
