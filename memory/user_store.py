"""
memory/user_store.py — Long-Term User Memory Store
=====================================================

Stores persistent user preferences across conversations.

Data stored:
    - Allergies and dietary restrictions
    - Favorite dishes
    - Order history
    - Dietary preferences (vegetarian, halal, etc.)

Storage backends:
    - In-memory dict (development)
    - PostgreSQL / Redis (production)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════
# User Preferences Model
# ══════════════════════════════════════════════════════════


@dataclass
class UserPreferences:
    """Persistent user preference data."""

    user_id: str
    allergies: list[str] = field(default_factory=list)
    favorite_dishes: list[str] = field(default_factory=list)
    dietary_preferences: list[str] = field(default_factory=list)
    spice_level: Optional[str] = None
    previous_orders: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "user_id": self.user_id,
            "allergies": self.allergies,
            "favorite_dishes": self.favorite_dishes,
            "dietary_preferences": self.dietary_preferences,
            "spice_level": self.spice_level,
            "previous_orders": self.previous_orders,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UserPreferences:
        """Create from dictionary."""
        return cls(
            user_id=data.get("user_id", "anonymous"),
            allergies=data.get("allergies", []),
            favorite_dishes=data.get("favorite_dishes", []),
            dietary_preferences=data.get("dietary_preferences", []),
            spice_level=data.get("spice_level"),
            previous_orders=data.get("previous_orders", []),
        )


# ══════════════════════════════════════════════════════════
# User Store
# ══════════════════════════════════════════════════════════


class UserStore:
    """
    Manages long-term user preferences.

    In development: uses in-memory dictionary.
    In production: should be backed by PostgreSQL or Redis.

    Example:
        store = UserStore()
        prefs = store.get_preferences("user-123")
        store.add_allergy("user-123", "shellfish")
        store.add_favorite("user-123", "Phở Bò")
    """

    def __init__(self) -> None:
        """Initialize the in-memory user store."""
        self._store: dict[str, UserPreferences] = {}
        logger.info("UserStore initialized (in-memory)")

    def get_preferences(self, user_id: str) -> UserPreferences:
        """
        Get user preferences.

        Args:
            user_id: Unique user identifier.

        Returns:
            UserPreferences for the user (creates new if not exists).
        """
        if user_id not in self._store:
            self._store[user_id] = UserPreferences(user_id=user_id)
        return self._store[user_id]

    def add_allergy(self, user_id: str, allergy: str) -> None:
        """
        Record a user allergy.

        Args:
            user_id: User identifier.
            allergy: Allergy to add (e.g., "shellfish", "gluten").
        """
        prefs = self.get_preferences(user_id)
        if allergy.lower() not in [a.lower() for a in prefs.allergies]:
            prefs.allergies.append(allergy)
            logger.info(f"Added allergy '{allergy}' for user {user_id}")

    def add_favorite(self, user_id: str, dish_name: str) -> None:
        """
        Record a favorite dish.

        Args:
            user_id: User identifier.
            dish_name: Name of the favorite dish.
        """
        prefs = self.get_preferences(user_id)
        if dish_name not in prefs.favorite_dishes:
            prefs.favorite_dishes.append(dish_name)
            logger.info(f"Added favorite '{dish_name}' for user {user_id}")

    def add_order(self, user_id: str, order: dict[str, Any]) -> None:
        """
        Record an order in user history.

        Args:
            user_id: User identifier.
            order: Order details dict.
        """
        prefs = self.get_preferences(user_id)
        prefs.previous_orders.append(order)
        # Keep only last 50 orders
        prefs.previous_orders = prefs.previous_orders[-50:]
        logger.info(f"Added order for user {user_id}")

    def update_from_conversation(
        self,
        user_id: str,
        messages: list[Any],
    ) -> None:
        """
        Extract and update user info from conversation messages.

        Analyzes conversation to identify:
            - Mentioned allergies
            - Dish preferences
            - Dietary mentions

        Args:
            user_id: User identifier.
            messages: Conversation message list.
        """
        # TODO: Implement conversation analysis
        # Use LLM to extract structured info from conversation:
        # - "Tôi bị dị ứng hải sản" → add allergy("shellfish")
        # - "Tôi thích phở bò" → add_favorite("Phở Bò")
        # - "Tôi ăn chay" → add dietary_preference("vegetarian")
        pass


# ══════════════════════════════════════════════════════════
# Singleton Access
# ══════════════════════════════════════════════════════════

_store: UserStore | None = None


def get_user_store() -> UserStore:
    """Get the global user store (singleton)."""
    global _store
    if _store is None:
        _store = UserStore()
    return _store
