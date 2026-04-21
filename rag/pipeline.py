"""
rag/pipeline.py — End-to-End RAG Pipeline (ACTIVATED)
=======================================================

Orchestrates the full RAG pipeline:
    Query → Query Rewrite → Hybrid Search → Reranker → Context Builder

This is the main entry point for RAG operations.
The menu_rag_tool calls this pipeline via get_rag_pipeline().

Pipeline flow:
    ┌─────────────┐
    │  User Query  │
    └──────┬──────┘
           ▼
    ┌─────────────┐
    │Query Rewrite │  (rule-based or LLM)
    └──────┬──────┘
           ▼
    ┌─────────────┐
    │Hybrid Search │  Qdrant Native (dense + sparse + RRF)
    │  + RRF Fusion│
    └──────┬──────┘
           ▼
    ┌─────────────┐
    │  Reranker    │  Cross-encoder scoring
    └──────┬──────┘
           ▼
    ┌──────────────┐
    │Context Builder│  Structured MenuItems + allergy warnings
    └──────┬───────┘
           ▼
    ┌─────────────┐
    │  RAGResult   │
    └──────┬──────┘

Design:
    - Lazy initialization of all components
    - Graceful degradation: works without reranker
    - Integrated with semantic cache
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════
# RAG Result
# ══════════════════════════════════════════════════════════


@dataclass
class RAGResult:
    """Result from the RAG pipeline."""

    answer: str = ""
    context: str = ""
    source_documents: list[Document] = field(default_factory=list)
    reranked_scores: list[float] = field(default_factory=list)
    query_original: str = ""
    query_rewritten: Optional[str] = None
    cache_hit: bool = False
    sources: list[str] = field(default_factory=list)
    allergen_warnings: list[str] = field(default_factory=list)

    @property
    def formatted_context(self) -> str:
        """Format context for display/tool output."""
        if not self.source_documents:
            return "Không tìm thấy thông tin phù hợp trong menu."

        parts: list[str] = []
        for i, doc in enumerate(self.source_documents):
            score_info = (
                f" (relevance: {self.reranked_scores[i]:.2f})"
                if i < len(self.reranked_scores)
                else ""
            )
            parts.append(f"[{i + 1}]{score_info}\n{doc.page_content}")
        return "\n\n---\n\n".join(parts)


# ══════════════════════════════════════════════════════════
# RAG Pipeline
# ══════════════════════════════════════════════════════════


class RAGPipeline:
    """
    End-to-end RAG pipeline for menu search.

    Pipeline stages:
        1. Query Rewrite (optional, LLM or rule-based)
        2. Hybrid Search (Dense + Sparse + RRF — server-side in Qdrant)
        3. Reranker (Cross-encoder)
        4. Context Builder (structured output)

    Graceful degradation:
        - No reranker → skip reranking step
        - No Qdrant → raises RuntimeError
        - No embedding model → raises RuntimeError

    Example:
        pipeline = get_rag_pipeline()
        result = pipeline.query("phở bò giá bao nhiêu?")
        print(result.context)
    """

    def __init__(self) -> None:
        """Initialize RAG pipeline (components loaded lazily)."""
        self._embedding_manager: Any = None
        self._vector_store: Any = None
        self._documents: list[Any] = []  # kept for context_builder compatibility
        self._reranker: Any = None
        self._semantic_cache: Any = None
        self._query_rewriter: Any = None
        self._context_builder: Any = None
        self._documents: list[Document] = []
        self._initialized: bool = False

    @property
    def is_initialized(self) -> bool:
        """Check if pipeline is ready."""
        return self._initialized

    def initialize(
        self,
        menu_file: str = "data/menu.json",
        force_rebuild: bool = False,
    ) -> None:
        if self._initialized and not force_rebuild:
            logger.info("RAG pipeline already initialized, skipping.")
            return

        logger.info("🔧 Initializing RAG pipeline...")

        # ── 1. Embeddings ──
        from rag.embeddings import EmbeddingManager
        from app.config import get_settings

        settings = get_settings()
        use_openai = bool(settings.openai_api_key)
        model_name = (
            settings.openai_embedding_model
            if use_openai
            else settings.embedding_model
        )

        self._embedding_manager = EmbeddingManager(
            model_name=model_name, use_openai=use_openai
        )
        self._embedding_manager.initialize()
        logger.info(f"  ✅ Embeddings: {model_name}")

        # ── 2. Vector Store ──
        from rag.vector_store import QdrantStoreManager

        embeddings = self._embedding_manager.get_langchain_embeddings()

        self._vector_store = QdrantStoreManager(
            path=settings.qdrant_path,
            collection_name="menu_index"
        )
        
        try:
            self._vector_store.load(embeddings)
            logger.info(f"  ✅ Qdrant Hybrid Search ready at {settings.qdrant_path}")
        except Exception as e:
            logger.error(f"  ❌ Failed to load Qdrant: {e}")

        # ── 4. Reranker (graceful — heavy model) ──
        try:
            from rag.reranker import CrossEncoderReranker

            self._reranker = CrossEncoderReranker(
                model_name=settings.reranker_model
            )
            self._reranker.initialize()
            logger.info(f"  ✅ Reranker: {settings.reranker_model}")
        except Exception as e:
            logger.warning(f"  ⚠️ Reranker disabled: {e}")
            self._reranker = None

        # ── 5. Semantic Cache ──
        from rag.semantic_cache import SemanticCache

        self._semantic_cache = SemanticCache(
            embedding_manager=self._embedding_manager,
            similarity_threshold=settings.cache_similarity_threshold,
            max_size=settings.cache_max_size,
        )
        logger.info("  ✅ Semantic Cache")

        # ── 6. Query Rewriter ──
        from rag.query_rewrite import QueryRewriter

        rewriter_llm = None
        try:
            if settings.openai_api_key:
                from langchain_openai import ChatOpenAI

                rewriter_llm = ChatOpenAI(
                    model=settings.openai_model,
                    temperature=0,
                    api_key=settings.openai_api_key,
                )
        except ImportError:
            pass
        self._query_rewriter = QueryRewriter(llm=rewriter_llm)
        logger.info("  ✅ Query Rewriter")

        # ── 7. Context Builder ──
        from rag.context_builder import ContextBuilder

        self._context_builder = ContextBuilder()
        logger.info("  ✅ Context Builder")

        self._initialized = True
        logger.info("✅ RAG pipeline fully initialized")

    def query(
        self,
        query: str,
        top_k: int = 3,
        use_reranker: bool = True,
        use_cache: bool = True,
        use_query_rewrite: bool = True,
        user_allergies: Optional[list[str]] = None,
        history: Optional[list[str]] = None,
    ) -> RAGResult:
        """
        Execute the full RAG pipeline.

        Args:
            query: User's search query.
            top_k: Number of final results.
            use_reranker: Whether to apply cross-encoder reranking.
            use_cache: Whether to check semantic cache.
            use_query_rewrite: Whether to rewrite query.
            user_allergies: User's known allergies for warning.
            history: Conversation history for reference resolution.

        Returns:
            RAGResult with context, source docs, and allergen warnings.
        """
        if not self._initialized:
            raise RuntimeError(
                "RAG pipeline not initialized. Call initialize() first."
            )

        logger.info(f"━━━ RAG query: '{query[:80]}' ━━━")

        # ── Step 0: Check Cache ──
        if use_cache and self._semantic_cache:
            cached = self._semantic_cache.get(query)
            if cached:
                logger.info("  ⚡ Cache HIT")
                return RAGResult(
                    answer=cached.response,
                    context=cached.response,
                    query_original=query,
                    cache_hit=True,
                    sources=cached.sources,
                )

        # ── Step 1: Query Rewrite ──
        rewritten_query = query
        if use_query_rewrite and self._query_rewriter:
            rewritten_query = self._query_rewriter.rewrite(query, history)

        # ── Step 2: Hybrid Search (Qdrant-native Dense + Sparse + RRF) ──
        search_results: list[tuple[Document, float]] = []

        if self._vector_store and self._vector_store.is_loaded:
            search_results = self._vector_store.hybrid_search(
                query=rewritten_query, top_k=top_k * 3
            )
            logger.info(f"  🔍 Qdrant Hybrid Search: {len(search_results)} results")
        else:
            logger.warning("  ⚠️ No search backend available")
            return RAGResult(
                answer="Hệ thống tìm kiếm chưa sẵn sàng.",
                context="Hệ thống tìm kiếm chưa sẵn sàng.",
                query_original=query,
                query_rewritten=rewritten_query if rewritten_query != query else None,
            )

        if not search_results:
            return RAGResult(
                answer="Không tìm thấy thông tin phù hợp trong menu.",
                context="Không tìm thấy thông tin phù hợp trong menu.",
                query_original=query,
                query_rewritten=rewritten_query if rewritten_query != query else None,
            )

        # ── Step 3: Rerank ──
        if use_reranker and self._reranker and self._reranker.is_loaded:
            docs_for_rerank = [doc for doc, _ in search_results]
            reranked = self._reranker.rerank(
                query=rewritten_query,
                documents=docs_for_rerank,
                top_k=top_k,
            )
            final_docs = [doc for doc, _ in reranked]
            final_scores = [float(score) for _, score in reranked]
            logger.info(f"  ⚙️ Reranked → top {len(final_docs)}")
        else:
            final_docs = [doc for doc, _ in search_results[:top_k]]
            final_scores = [float(score) for _, score in search_results[:top_k]]
            logger.info(f"  📋 Top-k (no reranker) → {len(final_docs)}")

        # ── Step 4: Build Context ──
        if self._context_builder:
            built = self._context_builder.build(
                documents=final_docs,
                scores=final_scores,
                user_allergies=user_allergies,
                max_results=top_k,
            )
            context_text = built.formatted_text
            sources = built.sources
            allergen_warnings = built.allergen_warnings
        else:
            # Fallback: plain formatting
            context_text = "\n\n---\n\n".join(
                doc.page_content for doc in final_docs
            )
            sources = []
            allergen_warnings = []

        # ── Step 5: Build Result ──
        result = RAGResult(
            answer=context_text,
            context=context_text,
            source_documents=final_docs,
            reranked_scores=final_scores,
            query_original=query,
            query_rewritten=rewritten_query if rewritten_query != query else None,
            sources=sources,
            allergen_warnings=allergen_warnings,
        )

        # ── Step 6: Cache the result ──
        if use_cache and self._semantic_cache and not result.cache_hit:
            try:
                self._semantic_cache.put(
                    query=query,
                    response=context_text,
                    sources=sources,
                )
            except Exception as e:
                logger.warning(f"  ⚠️ Cache write failed: {e}")

        logger.info(
            f"  ✅ RAG complete: {len(final_docs)} docs, "
            f"{len(allergen_warnings)} warnings"
        )
        return result


# ══════════════════════════════════════════════════════════
# Singleton Access
# ══════════════════════════════════════════════════════════

_pipeline: RAGPipeline | None = None


def get_rag_pipeline(auto_init: bool = True) -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        logger.info("Creating new RAGPipeline singleton instance")
        _pipeline = RAGPipeline()
    
    if auto_init and not _pipeline.is_initialized:
        try:
            _pipeline.initialize()
        except Exception as e:
            logger.error(f"Failed to auto-initialize RAG pipeline: {e}")
            
    return _pipeline


def reset_rag_pipeline() -> None:
    """Reset the global pipeline (useful for testing)."""
    global _pipeline
    _pipeline = None
