"""
memory/checkpointer.py — LangGraph Checkpointer Setup
=========================================================

Manages the LangGraph checkpointer for conversation persistence.

Supports:
    - MemorySaver: In-memory (development)
    - PostgresSaver: PostgreSQL (production)

The checkpointer automatically stores graph state at each step,
enabling conversation history and state recovery.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════
# Checkpointer Factory
# ══════════════════════════════════════════════════════════


def get_checkpointer(database_url: str | None = None) -> Any:
    """
    Create the appropriate checkpointer based on configuration.

    Args:
        database_url: PostgreSQL connection string.
                      If None, uses in-memory checkpointer.

    Returns:
        LangGraph checkpointer instance.
    """
    if database_url:
        return _create_postgres_checkpointer(database_url)
    return _create_memory_checkpointer()


def _create_memory_checkpointer() -> Any:
    """
    Create an in-memory checkpointer for development.

    Note: Data is lost when the process stops.

    Returns:
        MemorySaver instance.
    """
    from langgraph.checkpoint.memory import MemorySaver

    logger.info("Using MemorySaver (in-memory) checkpointer")
    return MemorySaver()


def _create_postgres_checkpointer(database_url: str) -> Any:
    """
    Create a PostgreSQL checkpointer for production.

    Requires:
        - PostgreSQL database accessible via database_url
        - psycopg and langgraph-checkpoint-postgres packages

    Args:
        database_url: PostgreSQL connection string.

    Returns:
        PostgresSaver instance.
    """
    logger.info("Connecting to PostgreSQL for checkpointing...")

    try:
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg_pool import ConnectionPool
        import psycopg

        # Create connection pool
        pool = ConnectionPool(
            conninfo=database_url,
            max_size=10,
            kwargs={
                "autocommit": True,
                "prepare_threshold": 0,
            }
        )
        
        # Test connection
        with pool.connection() as conn:
            pass

        checkpointer = PostgresSaver(pool)
        
        # Create tables if they don't exist
        checkpointer.setup()

        logger.info("✅ PostgresSaver connected and tables setup")
        return checkpointer

    except ImportError as e:
        logger.error(f"Missing dependency for PostgresSaver: {e}. Try: pip install langgraph-checkpoint-postgres psycopg[binary,pool]")
    except Exception as e:
        logger.error(f"Failed to initialize PostgresSaver: {e}")

    # Fallback
    logger.warning("Falling back to MemorySaver due to errors")
    return _create_memory_checkpointer()


# ══════════════════════════════════════════════════════════
# Thread ID Configuration
# ══════════════════════════════════════════════════════════


def make_thread_config(session_id: str) -> dict[str, Any]:
    """
    Create a LangGraph config dict with thread_id.

    The thread_id links a conversation to its persisted state.
    Using the same thread_id across invocations enables memory.

    Args:
        session_id: Unique session/conversation identifier.

    Returns:
        Config dict suitable for graph.invoke(state, config=...).
    """
    return {
        "configurable": {
            "thread_id": session_id,
        }
    }
