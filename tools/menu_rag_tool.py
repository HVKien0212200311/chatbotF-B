"""
tools/menu_rag_tool.py — Menu RAG Search Tool (CONNECTED)
==========================================================

LangChain tool that searches the restaurant menu using the RAG pipeline.
Used by the F&B agent to find menu items, prices, ingredients, and allergens.

Connected to:
    rag.pipeline.RAGPipeline
    → Query Rewrite → Qdrant Hybrid Search (Dense + Sparse + RRF) → Reranker → Context Builder

Output format:
    Structured menu cards with:
    - dish_name, description, price, source
    - Allergen warnings (if user_allergies provided)
"""

from __future__ import annotations

import logging
import re
from typing import Any, Optional

from langchain_core.tools import tool

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════
# Menu RAG Tool
# ══════════════════════════════════════════════════════════


@tool
def menu_rag_tool(query: str) -> str:
    """
    Tìm kiếm thông tin menu nhà hàng.

    Sử dụng tool này khi khách hỏi về:
    - Tên món ăn, đồ uống
    - Giá cả
    - Thành phần, nguyên liệu
    - Thông tin dị ứng (allergens)
    - Món chay, món đặc biệt
    - Gợi ý món ăn

    Args:
        query: Câu hỏi tìm kiếm về menu (tiếng Việt).

    Returns:
        Thông tin menu phù hợp với câu hỏi.
    """
    logger.info(f"[Tool] menu_rag_tool — Query: '{query}'")

    # Extract user allergies if embedded in query by the agent
    user_allergies = _extract_allergy_from_query(query)

    try:
        from rag.pipeline import get_rag_pipeline

        pipeline = get_rag_pipeline(auto_init=True)

        if not pipeline.is_initialized:
            logger.warning(
                "[menu_rag_tool] Pipeline not initialized — "
                "returning fallback response"
            )
            return _fallback_search(query)

        result = pipeline.query(
            query=query,
            top_k=5,
            use_reranker=True,
            use_cache=True,
            use_query_rewrite=True,
            user_allergies=user_allergies,
        )

        if result.cache_hit:
            logger.info("[menu_rag_tool] ⚡ Served from cache")

        if not result.context or result.context == "Không tìm thấy thông tin phù hợp trong menu.":
            return (
                "Không tìm thấy thông tin phù hợp trong menu. "
                "Vui lòng hỏi cụ thể hơn về tên món, giá cả, "
                "hoặc liên hệ nhân viên nhà hàng."
            )

        return result.context

    except RuntimeError as e:
        logger.warning(f"[menu_rag_tool] Pipeline error: {e}")
        return _fallback_search(query)
    except Exception as e:
        logger.error(f"[menu_rag_tool] Unexpected error: {e}")
        return _fallback_search(query)


# ══════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════


def _extract_allergy_from_query(query: str) -> list[str]:
    """
    Extract allergen mentions from the enriched query.

    The agent enriches queries like:
        "phở bò (Lưu ý dị ứng: shellfish, peanuts)"

    Returns:
        List of allergen names found.
    """
    allergy_match = re.search(r"dị ứng:\s*([^)]+)", query, re.IGNORECASE)
    if allergy_match:
        return [a.strip() for a in allergy_match.group(1).split(",")]
    return []


def _fallback_search(query: str) -> str:
    """
    Fallback when RAG pipeline is unavailable.

    Performs direct JSON menu search for basic functionality.
    """
    logger.info("[menu_rag_tool] Using JSON fallback search")

    try:
        import json
        from pathlib import Path

        menu_path = Path("data/menu.json")
        if not menu_path.exists():
            return "Menu data chưa được tải. Vui lòng liên hệ nhân viên."

        with open(menu_path, "r", encoding="utf-8") as f:
            menu_data = json.load(f)

        query_lower = query.lower()
        matches: list[dict[str, Any]] = []

        for item in menu_data:
            name_lower = item["name"].lower()
            desc_lower = item.get("description", "").lower()
            ingredients = " ".join(item.get("ingredients", [])).lower()

            # Score by keyword overlap
            score = 0
            for word in query_lower.split():
                if len(word) < 2:
                    continue
                if word in name_lower:
                    score += 3
                if word in desc_lower:
                    score += 1
                if word in ingredients:
                    score += 2

            if score > 0:
                matches.append({"item": item, "score": score})

        # Sort and take top 5
        matches.sort(key=lambda x: x["score"], reverse=True)
        top_matches = matches[:5]

        if not top_matches:
            return (
                "Không tìm thấy món phù hợp trong menu. "
                "Vui lòng thử từ khóa khác."
            )

        # Format results
        parts: list[str] = []
        for i, match in enumerate(top_matches):
            item = match["item"]
            allergens = ", ".join(item.get("allergens", [])) or "Không có"
            parts.append(
                f"🍽️ [{i + 1}] {item['name']}\n"
                f"   📂 Danh mục: {item.get('category', 'N/A')}\n"
                f"   💰 Giá: {item.get('price', 0):,} VND\n"
                f"   📝 {item.get('description', '')}\n"
                f"   ⚠️ Dị ứng: {allergens}"
            )

        return "\n\n".join(parts)

    except Exception as e:
        logger.error(f"[menu_rag_tool] Fallback search failed: {e}")
        return "Đã có lỗi khi tìm kiếm menu. Vui lòng liên hệ nhân viên."


# ══════════════════════════════════════════════════════════
# Menu RAG Tool — Advanced Version (with filters)
# ══════════════════════════════════════════════════════════


class MenuRAGToolAdvanced:
    """
    Advanced menu search tool with filtering capabilities.

    Supports:
        - Semantic search via RAG pipeline
        - Category filtering
        - Allergen filtering (exclusion)
        - Price range filtering
        - Dietary preference filtering
    """

    def __init__(self, rag_pipeline: Any = None) -> None:
        """
        Initialize with RAG pipeline.

        Args:
            rag_pipeline: RAGPipeline instance for search.
        """
        self.rag_pipeline = rag_pipeline

    def search(
        self,
        query: str,
        category: Optional[str] = None,
        exclude_allergens: Optional[list[str]] = None,
        max_price: Optional[int] = None,
        is_vegetarian: Optional[bool] = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """
        Search menu with optional filters.

        Args:
            query: Search query text.
            category: Filter by category (e.g., "Món chính", "Đồ uống").
            exclude_allergens: Allergens to exclude.
            max_price: Maximum price in VND.
            is_vegetarian: Filter for vegetarian dishes only.
            top_k: Number of results to return.

        Returns:
            List of matching menu items as dicts.
        """
        if self.rag_pipeline is None:
            return []

        result = self.rag_pipeline.query(
            query=query,
            top_k=top_k * 2,
            user_allergies=exclude_allergens,
        )

        # Apply post-retrieval filters on source documents
        filtered: list[dict[str, Any]] = []

        for doc in result.source_documents:
            meta = doc.metadata

            # Category filter
            if category and meta.get("category") != category:
                continue

            # Allergen exclusion
            if exclude_allergens:
                doc_allergens = meta.get("allergens", [])
                if any(a in doc_allergens for a in exclude_allergens):
                    continue

            # Price filter
            if max_price and meta.get("price", 0) > max_price:
                continue

            # Vegetarian filter
            if is_vegetarian is not None:
                if meta.get("is_vegetarian") != is_vegetarian:
                    continue

            filtered.append({
                "name": meta.get("name"),
                "category": meta.get("category"),
                "price": meta.get("price"),
                "allergens": meta.get("allergens", []),
                "is_vegetarian": meta.get("is_vegetarian", False),
                "description": doc.page_content,
            })

        return filtered[:top_k]
