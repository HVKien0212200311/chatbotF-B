"""
ingestion/embedding/embed_menu.py
================================================
Generates BOTH dense and sparse embeddings for menu chunks.

Dense: via the global EmbeddingManager (OpenAI or SentenceTransformers).
Sparse: via a simple token-frequency bag-of-words approach,
        functionally equivalent to BM25 term matching.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from typing import Any

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════
# Sparse Vector Generator (Token Frequency)
# ══════════════════════════════════════════════════════════


class SparseEncoder:
    """
    Builds sparse vectors from text using term-frequency (TF).

    Each unique token gets mapped to a stable integer index (hash-based),
    and its value is log(1 + count). This produces a bag-of-words
    representation that Qdrant can use for keyword matching.
    """

    @staticmethod
    def encode(text: str) -> tuple[list[int], list[float]]:
        """
        Encode text into sparse vector (indices, values).

        Args:
            text: Input text string.

        Returns:
            Tuple of (indices, values) for Qdrant SparseVector.
        """
        tokens = text.lower().split()
        if not tokens:
            return [], []

        token_counts = Counter(tokens)

        indices: list[int] = []
        values: list[float] = []

        for token, count in token_counts.items():
            # Use hash to get a stable, deterministic integer index
            # Constrain to a reasonable vocabulary space
            idx = abs(hash(token)) % 100_000
            val = math.log1p(count)  # log(1 + tf) — standard TF weighting
            indices.append(idx)
            values.append(val)

        return indices, values


# ══════════════════════════════════════════════════════════
# Embedding Service (Dense + Sparse)
# ══════════════════════════════════════════════════════════


class EmbeddingService:
    def __init__(self):
        from rag.embeddings import get_embedding_manager

        self.manager = get_embedding_manager()
        if self.manager._model is None:
            logger.info("Khởi tạo Embedding Model cho Ingestion Job...")
            self.manager.initialize()

        self.sparse_encoder = SparseEncoder()

    def embed(
        self, documents: list[Document]
    ) -> list[tuple[Document, list[float], tuple[list[int], list[float]]]]:
        """
        Embeds a list of LangChain documents with BOTH dense and sparse vectors.

        Returns:
            List of (Document, dense_vector, (sparse_indices, sparse_values)) tuples.
        """
        logger.info(f"Embedding {len(documents)} Documents (dense + sparse)...")

        texts = [doc.page_content for doc in documents]

        # Dense embeddings
        dense_vectors = self.manager.embed_documents(texts)

        # Sparse embeddings
        results = []
        for doc, dense_vec in zip(documents, dense_vectors):
            sparse_indices, sparse_values = self.sparse_encoder.encode(doc.page_content)
            results.append((doc, dense_vec.tolist(), (sparse_indices, sparse_values)))

        logger.info(
            f"✅ Hoàn tất Embedding. Dense dim: {self.manager.dimension}, "
            f"Sparse tokens/doc (avg): {sum(len(r[2][0]) for r in results) // max(len(results), 1)}"
        )
        return results
