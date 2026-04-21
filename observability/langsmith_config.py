"""
observability/langsmith_config.py — LangSmith Observability Setup
===================================================================

Configures LangSmith for tracing, monitoring, and debugging.

Features:
    - Auto-tracing of all LangChain/LangGraph calls
    - Custom span creation with @traceable decorator
    - Token usage tracking
    - Latency monitoring
    - Tool call debugging

Setup:
    Call setup_langsmith() during application startup.
    All subsequent LangChain calls will be automatically traced.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════
# LangSmith Setup
# ══════════════════════════════════════════════════════════


def setup_langsmith(
    api_key: Optional[str] = None,
    project_name: Optional[str] = None,
    tracing_enabled: bool = True,
) -> bool:
    """
    Configure LangSmith observability.

    Sets environment variables that LangChain/LangGraph
    automatically read to enable tracing.

    Args:
        api_key: LangSmith API key (falls back to env var).
        project_name: LangSmith project name.
        tracing_enabled: Whether to enable tracing.

    Returns:
        True if LangSmith was successfully configured.
    """
    from app.config import get_settings

    settings = get_settings()

    # Resolve config values
    _api_key = api_key or settings.langsmith_api_key
    _project = project_name or settings.langsmith_project
    _enabled = tracing_enabled and settings.langsmith_tracing

    if not _enabled:
        logger.info("LangSmith tracing is DISABLED")
        os.environ["LANGSMITH_TRACING"] = "false"
        return False

    if not _api_key:
        logger.warning(
            "LangSmith API key not configured. "
            "Set LANGSMITH_API_KEY in .env to enable tracing."
        )
        return False

    # Set environment variables for LangChain auto-tracing
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = _api_key
    os.environ["LANGSMITH_PROJECT"] = _project

    logger.info(
        f"✅ LangSmith configured — Project: {_project}, "
        f"Dashboard: https://smith.langchain.com"
    )
    return True


# ══════════════════════════════════════════════════════════
# Custom Tracing Decorators
# ══════════════════════════════════════════════════════════


def get_traceable():
    """
    Get the @traceable decorator from LangSmith.

    Falls back to a no-op decorator if LangSmith is not installed.

    Returns:
        The @traceable decorator function.

    Usage:
        traceable = get_traceable()

        @traceable(name="my_function")
        def my_function():
            ...
    """
    try:
        from langsmith import traceable

        return traceable
    except ImportError:
        logger.warning("langsmith not installed, @traceable is a no-op")

        def noop_traceable(*args: Any, **kwargs: Any):
            """No-op decorator when LangSmith is not available."""
            def decorator(func):
                return func
            if args and callable(args[0]):
                return args[0]
            return decorator

        return noop_traceable


# ══════════════════════════════════════════════════════════
# Metrics Helpers
# ══════════════════════════════════════════════════════════


def log_custom_metric(
    name: str,
    value: float,
    metadata: Optional[dict[str, Any]] = None,
) -> None:
    """
    Log a custom metric to LangSmith.

    Args:
        name: Metric name (e.g., "rag_latency_ms", "cache_hit_rate").
        value: Metric value.
        metadata: Additional context for the metric.
    """
    # TODO: Implement custom metric logging
    # LangSmith supports custom feedback/metrics via the SDK:
    #
    # from langsmith import Client
    # client = Client()
    # client.create_feedback(
    #     run_id=...,
    #     key=name,
    #     score=value,
    #     comment=str(metadata) if metadata else None,
    # )

    logger.debug(f"Metric: {name}={value} {metadata or ''}")


def get_langsmith_client() -> Any:
    """
    Get a LangSmith client instance.

    Returns:
        LangSmith Client or None if not configured.
    """
    try:
        from langsmith import Client

        return Client()
    except Exception as e:
        logger.warning(f"Failed to create LangSmith client: {e}")
        return None
