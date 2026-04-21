"""
rag/query_rewrite.py — Query Rewriting Module
===============================================

Rewrites user queries to optimize them for vector/BM25 retrieval.

Strategies:
    1. LLM-based rewrite  (when OPENAI_API_KEY is set)
    2. Rule-based rewrite (fallback — regex + heuristics)

Why rewrite?
    User says: "món đó bao nhiêu tiền?"
    →  Rewritten: "giá phở bò"  (resolved reference + added keywords)

    User says: "cho mình combo trưa 2 người không hải sản"
    →  Rewritten: "combo trưa 2 người không chứa hải sản shellfish"
"""

from __future__ import annotations

import logging
import re
from typing import Any, Optional

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════
# Query Rewriter
# ══════════════════════════════════════════════════════════


class QueryRewriter:
    """
    Rewrites user queries for better RAG retrieval.

    Dual-mode:
        - LLM mode:  Uses ChatOpenAI to rewrite (higher quality)
        - Rule mode:  Regex-based expansion (zero-cost, instant)

    Example:
        rewriter = QueryRewriter()
        better_query = rewriter.rewrite("món đó bao nhiêu?", history=[...])
    """

    def __init__(self, llm: Any = None) -> None:
        """
        Initialize query rewriter.

        Args:
            llm: Optional LLM instance for LLM-based rewriting.
        """
        self._llm = llm
        self._llm_available = llm is not None
        logger.info(
            f"QueryRewriter initialized — "
            f"mode={'LLM' if self._llm_available else 'Rule-based'}"
        )

    def rewrite(
        self,
        query: str,
        history: Optional[list[str]] = None,
    ) -> str:
        """
        Rewrite the query for better retrieval.

        Args:
            query: Original user query.
            history: Previous conversation messages for reference resolution.

        Returns:
            Rewritten query string optimized for search.
        """
        if self._llm_available:
            return self._llm_rewrite(query, history)
        return self._rule_rewrite(query, history)

    # ──────────────────────────────────────────────────────
    # LLM-based Rewrite
    # ──────────────────────────────────────────────────────

    def _llm_rewrite(
        self, query: str, history: Optional[list[str]] = None
    ) -> str:
        """Rewrite using LLM for high-quality expansion."""
        from agents.prompts import QUERY_REWRITE_PROMPT

        history_str = "\n".join(history[-4:]) if history else "Không có"
        prompt = QUERY_REWRITE_PROMPT.format(query=query, history=history_str)

        try:
            response = self._llm.invoke(prompt)
            rewritten = response.content.strip()
            if rewritten and len(rewritten) > 3:
                logger.info(
                    f"[QueryRewrite] LLM: '{query[:40]}' → '{rewritten[:40]}'"
                )
                return rewritten
        except Exception as e:
            logger.warning(f"[QueryRewrite] LLM failed: {e}")

        return self._rule_rewrite(query, history)

    # ──────────────────────────────────────────────────────
    # Rule-based Rewrite
    # ──────────────────────────────────────────────────────

    def _rule_rewrite(
        self, query: str, history: Optional[list[str]] = None
    ) -> str:
        """
        Rule-based query rewriting.

        Steps:
            1. Normalize whitespace
            2. Expand abbreviations
            3. Add Vietnamese food synonyms
            4. Resolve "món đó/cái đó" references from history
        """
        rewritten = query.strip()

        # Step 1: Normalize
        rewritten = re.sub(r"\s+", " ", rewritten)

        # Step 2: Expand common abbreviations
        abbreviations = {
            "ko": "không",
            "k ": "không ",
            "dc": "được",
            "đc": "được",
            "nc": "nước",
            "bn": "bao nhiêu",
            "bnhiu": "bao nhiêu",
        }
        lower = rewritten.lower()
        for abbr, full in abbreviations.items():
            if abbr in lower:
                rewritten = re.sub(
                    re.escape(abbr), full, rewritten, flags=re.IGNORECASE
                )

        # Step 3: Expand allergen keywords in Vietnamese → English
        allergen_map = {
            "hải sản": "hải sản shellfish",
            "đậu phộng": "đậu phộng peanuts",
            "gluten": "gluten bột mì",
            "sữa": "sữa dairy",
            "trứng": "trứng egg",
            "đậu nành": "đậu nành soy",
        }
        for vn_term, expanded in allergen_map.items():
            if vn_term in rewritten.lower() and expanded not in rewritten.lower():
                rewritten = rewritten.replace(vn_term, expanded)

        # Step 4: Resolve references ("món đó", "cái đó", "nó")
        reference_patterns = [
            r"\bmón đó\b", r"\bcái đó\b", r"\bnó\b",
            r"\bmón này\b", r"\bcái này\b",
        ]
        has_reference = any(
            re.search(p, rewritten, re.IGNORECASE)
            for p in reference_patterns
        )

        if has_reference and history:
            # Try to find a dish name from recent history
            resolved_name = self._resolve_reference(history)
            if resolved_name:
                for pattern in reference_patterns:
                    rewritten = re.sub(
                        pattern, resolved_name, rewritten, flags=re.IGNORECASE
                    )
                logger.info(
                    f"[QueryRewrite] Resolved reference → '{resolved_name}'"
                )

        # Step 5: Add "giá" if asking about price implicitly
        price_indicators = ["bao nhiêu", "giá", "nhiêu tiền", "mấy đồng"]
        has_price_intent = any(p in rewritten.lower() for p in price_indicators)
        if has_price_intent and "giá" not in rewritten.lower():
            rewritten = f"giá {rewritten}"

        if rewritten != query:
            logger.info(
                f"[QueryRewrite] Rule: '{query[:40]}' → '{rewritten[:40]}'"
            )

        return rewritten

    def _resolve_reference(self, history: list[str]) -> Optional[str]:
        """
        Try to find a dish name from conversation history.

        Scans history backwards for known menu-related nouns.
        """
        # Common Vietnamese dish patterns
        dish_pattern = re.compile(
            r"(phở|bún|cơm|bánh mì|gỏi cuốn|nem|chả|lẩu|bò lúc lắc|"
            r"rau muống|chè|cà phê|trà đá|nước chanh)"
            r"(?:\s+\w+)*",
            re.IGNORECASE,
        )

        for msg in reversed(history[-6:]):
            match = dish_pattern.search(msg)
            if match:
                return match.group(0).strip()

        return None


# ══════════════════════════════════════════════════════════
# Singleton
# ══════════════════════════════════════════════════════════

_rewriter: QueryRewriter | None = None


def get_query_rewriter() -> QueryRewriter:
    """Get the global QueryRewriter singleton."""
    global _rewriter
    if _rewriter is None:
        # Try to create with LLM
        llm = None
        try:
            from app.config import get_settings
            settings = get_settings()
            if settings.openai_api_key:
                from langchain_openai import ChatOpenAI
                llm = ChatOpenAI(
                    model=settings.openai_model,
                    temperature=0,
                    api_key=settings.openai_api_key,
                )
        except Exception:
            pass
        _rewriter = QueryRewriter(llm=llm)
    return _rewriter
