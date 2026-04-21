"""
memory/user_memory.py — LLM-Powered User Memory Store
======================================================

Stores persistent user preferences (Long-Term Memory).

Capabilities:
    - PostgreSQL backed storage (JSONB)
    - LLM-powered extraction of user preferences from chat history
    - Graceful fallback to InMemory dict if Postgres is down

Data stored:
    - Allergies (Dị ứng: "hải sản", "đậu phộng")
    - Favorites (Sở thích: "phở bò", "ít đá")
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Optional

from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════
# Domain Models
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
        return cls(
            user_id=data.get("user_id", "anonymous"),
            allergies=data.get("allergies", []),
            favorite_dishes=data.get("favorite_dishes", []),
            dietary_preferences=data.get("dietary_preferences", []),
            spice_level=data.get("spice_level"),
            previous_orders=data.get("previous_orders", []),
        )


# LLM Extraction Model
class PreferenceExtraction(BaseModel):
    """Structured output for LLM to extract user preferences from chat."""
    
    new_allergies: list[str] = Field(
        default_factory=list,
        description="Bất kỳ cảnh báo dị ứng hoặc mẫn cảm nào mà khách nói (e.g. ['hải sản', 'đậu phộng'])"
    )
    new_favorites: list[str] = Field(
        default_factory=list,
        description="Các món ăn hoặc cách chế biến mà khách đặc biệt thích (e.g. ['phở bò viên', 'thích ăn ngọt'])"
    )
    dietary_preferences: list[str] = Field(
        default_factory=list,
        description="Sở thích ăn uống đặc biệt: 'chay' (vegetarian), 'halal', 'ít đường' (less sugar)..."
    )


# ══════════════════════════════════════════════════════════
# Store Interface & Implementations
# ══════════════════════════════════════════════════════════


class BaseUserStore:
    def get_preferences(self, user_id: str) -> UserPreferences:
        raise NotImplementedError

    def save_preferences(self, prefs: UserPreferences) -> None:
        raise NotImplementedError

    def update_from_conversation(
        self, user_id: str, messages: list[Any], llm: Any = None
    ) -> None:
        """
        Use LLM to extract implicit preferences from conversation
        and update the long-term memory.
        """
        if llm is None:
            logger.debug("No LLM provided — skipping preference extraction.")
            return

        # We only really need to analyze the last human message(s)
        recent_human_messages = [
            msg.content for msg in messages if isinstance(msg, HumanMessage)
        ][-2:]

        if not recent_human_messages:
            return

        conversation_str = "\n".join(recent_human_messages)

        # Skip LLM call if nothing hints at preferences (fast heuristic)
        trigger_keywords = ["thích", "dị ứng", "không ăn", "chay", "kiêng", "bị"]
        if not any(k in conversation_str.lower() for k in trigger_keywords):
            return

        logger.info(f"Extracting memory for {user_id} using LLM...")

        try:
            # Bind the extraction schema
            extractor = llm.with_structured_output(PreferenceExtraction)
            
            prompt = (
                "Bạn là trợ lý nhà hàng. Trích xuất thông tin người dùng từ tin nhắn sau.\n"
                "Chỉ trích xuất những thông tin rõ ràng. Nếu không có thông tin mới, trả về mảng rỗng.\n"
                "Tin nhắn khách:\n"
                f'"{conversation_str}"'
            )

            result: PreferenceExtraction = extractor.invoke(prompt)

            should_save = False
            prefs = self.get_preferences(user_id)

            if result.new_allergies:
                for a in result.new_allergies:
                    if a.lower() not in [x.lower() for x in prefs.allergies]:
                        prefs.allergies.append(a.lower())
                        should_save = True
                        logger.info(f"🧠 Learned DB allergy: {a} ({user_id})")

            if result.new_favorites:
                for f in result.new_favorites:
                    if f.lower() not in [x.lower() for x in prefs.favorite_dishes]:
                        prefs.favorite_dishes.append(f.lower())
                        should_save = True
                        logger.info(f"🧠 Learned DB favorite: {f} ({user_id})")

            if result.dietary_preferences:
                for d in result.dietary_preferences:
                    if d.lower() not in [x.lower() for x in prefs.dietary_preferences]:
                        prefs.dietary_preferences.append(d.lower())
                        should_save = True

            if should_save:
                self.save_preferences(prefs)

        except Exception as e:
            logger.warning(f"Memory extraction failed: {e}")


# ──────────────────────────────────────────────────────────
# Postgres Implementation
# ──────────────────────────────────────────────────────────


class PostgresUserStore(BaseUserStore):
    """Production store backed by PostgreSQL."""

    def __init__(self, database_url: str):
        from psycopg_pool import ConnectionPool
        self.pool = ConnectionPool(database_url, max_size=5)
        self._setup_table()

    def _setup_table(self) -> None:
        """Create the users_preferences table if missing."""
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS users_preferences (
                        user_id VARCHAR(255) PRIMARY KEY,
                        preferences JSONB NOT NULL,
                        updated_at TIMESTAMP NO TIME ZONE DEFAULT CURRENT_TIMESTAMP
                    );
                """)
            conn.commit()

    def get_preferences(self, user_id: str) -> UserPreferences:
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT preferences FROM users_preferences WHERE user_id = %s",
                    (user_id,)
                )
                row = cur.fetchone()
                if row:
                    return UserPreferences.from_dict(row[0])
                return UserPreferences(user_id=user_id)

    def save_preferences(self, prefs: UserPreferences) -> None:
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO users_preferences (user_id, preferences, updated_at)
                    VALUES (%s, %s, CURRENT_TIMESTAMP)
                    ON CONFLICT (user_id) 
                    DO UPDATE SET 
                        preferences = EXCLUDED.preferences,
                        updated_at = EXCLUDED.updated_at;
                """, (prefs.user_id, json.dumps(prefs.to_dict())))
            conn.commit()


# ──────────────────────────────────────────────────────────
# InMemory Implementation (Fallback)
# ──────────────────────────────────────────────────────────


class InMemoryUserStore(BaseUserStore):
    """Development store using a dictionary."""

    def __init__(self):
        self._store: dict[str, UserPreferences] = {}
        logger.info("UserStore initialized (in-memory)")

    def get_preferences(self, user_id: str) -> UserPreferences:
        if user_id not in self._store:
            self._store[user_id] = UserPreferences(user_id=user_id)
        return self._store[user_id]

    def save_preferences(self, prefs: UserPreferences) -> None:
        self._store[prefs.user_id] = prefs


# ══════════════════════════════════════════════════════════
# Singleton Access
# ══════════════════════════════════════════════════════════

_store_instance: BaseUserStore | None = None


def get_user_store() -> BaseUserStore:
    """
    Get the global user store.
    Auto-switches to Postgres if database_url is configured.
    """
    global _store_instance
    if _store_instance is not None:
        return _store_instance

    try:
        from app.config import get_settings
        settings = get_settings()

        if settings.database_url:
            _store_instance = PostgresUserStore(settings.database_url)
            logger.info("✅ PostgresUserStore connected for long-term memory")
        else:
            _store_instance = InMemoryUserStore()
    except Exception as e:
        logger.warning(f"Failed to connect Postgres store: {e}. Falling back to memory.")
        _store_instance = InMemoryUserStore()

    return _store_instance
