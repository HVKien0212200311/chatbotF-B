"""
rag/context_builder.py — Context Builder
==========================================

Transforms raw retrieval results into structured, readable context
for the LLM response generator and for the menu_rag_tool output.

Responsibilities:
    - Format documents into structured menu cards
    - Highlight allergen warnings
    - Compute price totals for combo suggestions
    - Build source citations
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════
# Menu Item (structured output)
# ══════════════════════════════════════════════════════════


@dataclass
class MenuItem:
    """Structured representation of a single menu item."""

    name: str = ""
    category: str = ""
    price: int = 0
    description: str = ""
    ingredients: list[str] = field(default_factory=list)
    allergens: list[str] = field(default_factory=list)
    is_vegetarian: bool = False
    is_available: bool = True
    relevance_score: float = 0.0
    source_id: str = ""

    @property
    def price_formatted(self) -> str:
        """Format price with VND and thousand separators."""
        return f"{self.price:,} VND"

    def has_allergen(self, allergen: str) -> bool:
        """Check if this item contains a specific allergen."""
        return allergen.lower() in [a.lower() for a in self.allergens]

    def to_card(self, index: int = 1, user_allergies: Optional[list[str]] = None) -> str:
        """
        Format as a display card with optional allergy warnings.

        Args:
            index: Result number for display.
            user_allergies: User's known allergies for warning.

        Returns:
            Formatted string card.
        """
        lines = [
            f"🍽️ [{index}] {self.name}",
            f"   📂 Danh mục: {self.category}",
            f"   💰 Giá: {self.price_formatted}",
            f"   📝 {self.description}",
        ]

        if self.ingredients:
            lines.append(f"   🥘 Nguyên liệu: {', '.join(self.ingredients)}")

        if self.allergens:
            lines.append(f"   ⚠️ Dị ứng: {', '.join(self.allergens)}")

        # Cross-check with user allergies
        if user_allergies:
            matched = [
                a for a in user_allergies
                if self.has_allergen(a)
            ]
            if matched:
                lines.append(
                    f"   🚨 CẢNH BÁO: Món này chứa {', '.join(matched)} "
                    f"— bạn có dị ứng với thành phần này!"
                )

        if self.is_vegetarian:
            lines.append("   🌿 Món chay")

        if not self.is_available:
            lines.append("   ❌ Tạm hết")

        if self.relevance_score > 0:
            lines.append(f"   📊 Độ phù hợp: {self.relevance_score:.2f}")

        return "\n".join(lines)


# ══════════════════════════════════════════════════════════
# Context Builder
# ══════════════════════════════════════════════════════════


class ContextBuilder:
    """
    Builds structured context from retrieval results.

    Transforms raw Documents into MenuItem objects,
    formats them as display cards, and generates source citations.

    Example:
        builder = ContextBuilder()
        context = builder.build(documents, scores, user_allergies=["shellfish"])
        print(context.formatted_text)
        print(context.items)  # List[MenuItem]
    """

    @dataclass
    class BuiltContext:
        """Result of context building."""

        items: list[MenuItem] = field(default_factory=list)
        formatted_text: str = ""
        sources: list[str] = field(default_factory=list)
        allergen_warnings: list[str] = field(default_factory=list)
        total_results: int = 0

    def build(
        self,
        documents: list[Document],
        scores: Optional[list[float]] = None,
        user_allergies: Optional[list[str]] = None,
        max_results: int = 5,
    ) -> BuiltContext:
        """
        Build structured context from retrieval results.

        Args:
            documents: Retrieved LangChain Documents.
            scores: Relevance scores (aligned with documents).
            user_allergies: User's known allergies.
            max_results: Maximum items to include.

        Returns:
            BuiltContext with items, formatted text, and warnings.
        """
        if not documents:
            return self.BuiltContext(
                formatted_text="Không tìm thấy thông tin phù hợp trong menu.",
                total_results=0,
            )

        items: list[MenuItem] = []
        for i, doc in enumerate(documents[:max_results]):
            score = scores[i] if scores and i < len(scores) else 0.0
            item = self._document_to_item(doc, score)
            items.append(item)

        # Build formatted text
        cards: list[str] = []
        warnings: list[str] = []
        sources: list[str] = []

        for i, item in enumerate(items):
            cards.append(item.to_card(i + 1, user_allergies))
            sources.append(f"{item.name} ({item.source_id})")

            # Collect allergen warnings
            if user_allergies:
                matched = [
                    a for a in user_allergies if item.has_allergen(a)
                ]
                if matched:
                    warnings.append(
                        f"⚠️ {item.name} chứa {', '.join(matched)}"
                    )

        formatted = "\n\n".join(cards)

        if warnings:
            warning_block = (
                "\n\n🚨 === CẢNH BÁO DỊ ỨNG ===\n"
                + "\n".join(warnings)
                + "\nVui lòng kiểm tra kỹ với nhân viên nhà hàng."
            )
            formatted += warning_block

        context = self.BuiltContext(
            items=items,
            formatted_text=formatted,
            sources=sources,
            allergen_warnings=warnings,
            total_results=len(items),
        )

        logger.info(
            f"[ContextBuilder] Built context: {len(items)} items, "
            f"{len(warnings)} allergen warnings"
        )
        return context

    def _document_to_item(self, doc: Document, score: float = 0.0) -> MenuItem:
        """Convert a LangChain Document to a MenuItem."""
        meta = doc.metadata or {}

        # Parse ingredients from metadata or page_content
        ingredients = meta.get("ingredients", [])
        if isinstance(ingredients, str):
            ingredients = [i.strip() for i in ingredients.split(",")]

        allergens = meta.get("allergens", [])
        if isinstance(allergens, str):
            allergens = [a.strip() for a in allergens.split(",")]

        return MenuItem(
            name=meta.get("name", "Unknown"),
            category=meta.get("category", ""),
            price=meta.get("price", 0),
            description=self._extract_description(doc.page_content),
            ingredients=ingredients,
            allergens=allergens,
            is_vegetarian=meta.get("is_vegetarian", False),
            is_available=meta.get("is_available", True),
            relevance_score=score,
            source_id=meta.get("id", ""),
        )

    def _extract_description(self, page_content: str) -> str:
        """Extract description line from page_content."""
        for line in page_content.split("\n"):
            if line.startswith("Mô tả:"):
                return line.replace("Mô tả:", "").strip()
        return page_content[:120]


# ══════════════════════════════════════════════════════════
# Singleton
# ══════════════════════════════════════════════════════════

_builder: ContextBuilder | None = None


def get_context_builder() -> ContextBuilder:
    """Get the global ContextBuilder singleton."""
    global _builder
    if _builder is None:
        _builder = ContextBuilder()
    return _builder
