"""
rag/embeddings.py — Embedding Model Manager
==============================================

Manages embedding models for vectorization.

Supports:
    - Sentence Transformers (local, free)
    - OpenAI Embeddings (API-based)

Design:
    - Singleton pattern for model reuse
    - Lazy loading to avoid startup delay
    - Configurable via app settings
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════
# Embedding Manager
# ══════════════════════════════════════════════════════════


class EmbeddingManager:
    """
    Manages embedding model lifecycle and operations.

    Supports switching between local (Sentence Transformers)
    and API-based (OpenAI) embedding models.

    Example:
        manager = EmbeddingManager(model_name="sentence-transformers/all-MiniLM-L6-v2")
        manager.initialize()
        vector = manager.embed_query("phở bò giá bao nhiêu?")
        vectors = manager.embed_documents(["Phở Bò: 75,000 VND", "Bún Chả: 65,000 VND"])
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        use_openai: bool = False,
    ) -> None:
        """
        Initialize embedding manager.

        Args:
            model_name: Model name/path for embeddings.
            use_openai: If True, use OpenAI embeddings instead of local model.
        """
        self.model_name = model_name
        self.use_openai = use_openai
        self._model: Any = None
        self._dimension: Optional[int] = None

    def initialize(self) -> None:
        """
        Load the embedding model into memory.

        Call this during application startup.
        """
        logger.info(f"Loading embedding model: {self.model_name}...")

        if self.use_openai:
            self._init_openai_embeddings()
        else:
            self._init_sentence_transformers()

        logger.info(
            f"✅ Embedding model loaded — dimension: {self._dimension}"
        )

    def _init_sentence_transformers(self) -> None:
        """Initialize Sentence Transformers model."""
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
            # Get embedding dimension
            test_embedding = self._model.encode(["test"])
            self._dimension = test_embedding.shape[1]
        except ImportError:
            logger.error("sentence-transformers not installed")
            raise

    def _init_openai_embeddings(self) -> None:
        """Initialize OpenAI embedding model."""
        try:
            from langchain_openai import OpenAIEmbeddings
            from app.config import get_settings

            settings = get_settings()
            self._model = OpenAIEmbeddings(
                model=settings.openai_embedding_model,
                api_key=settings.openai_api_key,
            )
            # OpenAI text-embedding-3-small has 1536 dimensions
            self._dimension = 1536
        except ImportError:
            logger.error("langchain-openai not installed")
            raise

    @property
    def dimension(self) -> int:
        """Get embedding vector dimension."""
        if self._dimension is None:
            raise RuntimeError("EmbeddingManager not initialized. Call initialize() first.")
        return self._dimension

    def embed_query(self, text: str) -> np.ndarray:
        """
        Embed a single query text.

        Args:
            text: The query string to embed.

        Returns:
            Numpy array of the embedding vector.
        """
        if self._model is None:
            raise RuntimeError("EmbeddingManager not initialized. Call initialize() first.")

        if self.use_openai:
            vector = self._model.embed_query(text)
            return np.array(vector, dtype=np.float32)
        else:
            vector = self._model.encode([text])
            return vector[0].astype(np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """
        Embed multiple documents.

        Args:
            texts: List of text strings to embed.

        Returns:
            Numpy array of shape (n_texts, dimension).
        """
        if self._model is None:
            raise RuntimeError("EmbeddingManager not initialized. Call initialize() first.")

        if self.use_openai:
            vectors = self._model.embed_documents(texts)
            return np.array(vectors, dtype=np.float32)
        else:
            vectors = self._model.encode(texts)
            return vectors.astype(np.float32)

    def get_langchain_embeddings(self) -> Any:
        """
        Get a LangChain-compatible embeddings object.

        Used for integration with LangChain vector stores.

        Returns:
            LangChain Embeddings instance.
        """
        if self.use_openai:
            return self._model

        # Wrap SentenceTransformer for LangChain compatibility
        from langchain_community.embeddings import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(model_name=self.model_name)


# ══════════════════════════════════════════════════════════
# Singleton Access
# ══════════════════════════════════════════════════════════

_manager: EmbeddingManager | None = None


def get_embedding_manager() -> EmbeddingManager:
    """
    Get the global embedding manager (singleton).

    Returns:
        EmbeddingManager: Initialized embedding manager.
    """
    global _manager
    if _manager is None:
        from app.config import get_settings

        settings = get_settings()
        use_openai = bool(settings.openai_api_key)
        model = settings.openai_embedding_model if use_openai else settings.embedding_model
        _manager = EmbeddingManager(model_name=model, use_openai=use_openai)
        _manager.initialize()
    return _manager
