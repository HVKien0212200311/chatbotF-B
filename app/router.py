"""
app/router.py — API Routes
============================

Defines all FastAPI endpoints for the chatbot.

Endpoints:
    POST /api/chat        — Main chat endpoint
    GET  /api/health      — Health check
    GET  /api/history/{session_id} — Get chat history (future)

Responsibilities:
    - Accept incoming requests
    - Invoke the LangGraph workflow
    - Return structured responses
    - Rate limiting middleware
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from app.config import get_settings
from app.schemas import ChatRequest, ChatResponse, ErrorResponse, HealthResponse

logger = logging.getLogger(__name__)

# ── Router Instance ──
router = APIRouter(prefix="/api", tags=["chatbot"])


# ══════════════════════════════════════════════════════════
# Rate Limiter
# ══════════════════════════════════════════════════════════

from app.rate_limiter import get_rate_limiter

# Global rate limiter instance
rate_limiter = get_rate_limiter()


# ══════════════════════════════════════════════════════════
# Endpoints
# ══════════════════════════════════════════════════════════


@router.post(
    "/chat",
    response_model=ChatResponse,
    responses={429: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    summary="Send a message to the F&B chatbot",
    description="Main chat endpoint. Accepts a user message, processes through "
                "the Agentic RAG pipeline, and returns a structured response.",
)
async def chat(request: ChatRequest) -> ChatResponse:
    """
    Main chat endpoint.

    Flow:
        1. Rate limit check
        2. Generate session_id if needed
        3. Invoke LangGraph workflow
        4. Return structured response

    Args:
        request: The incoming chat request.

    Returns:
        ChatResponse with the bot's reply, intent, sources, and metadata.
    """
    start_time = time.time()

    # ── Rate Limit Check ──
    if not rate_limiter.check(request.user_id):
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please try again later.",
        )

    # ── Generate Session ID ──
    session_id = request.session_id or str(uuid.uuid4())

    try:
        # ── Invoke LangGraph Workflow ──
        from workflows.graph import arun_chat

        result = await arun_chat(
            message=request.message,
            user_id=request.user_id,
            session_id=session_id,
        )

        latency = time.time() - start_time
        return ChatResponse(
            response=result.get("response", ""),
            session_id=result.get("session_id", session_id),
            intent=result.get("intent"),
            sources=[],
            metadata={
                **result.get("metadata", {}),
                "latency_seconds": round(latency, 3),
                "cache_hit": result.get("cache_hit", False),
            },
        )

    except Exception as e:
        logger.exception("Error processing chat request")
        raise HTTPException(
            status_code=500,
            detail=f"Internal error: {str(e)}",
        )


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Returns the health status of the application and its components.",
)
async def health_check() -> HealthResponse:
    """
    Health check endpoint.

    Returns status of:
        - Application
        - RAG pipeline (Qdrant index loaded?)
        - Memory (DB connected?)
        - LLM (API key configured?)
    """
    settings = get_settings()

    components: dict[str, str] = {
        "app": "healthy",
        "llm": "configured" if settings.openai_api_key else "not_configured",
        "langsmith": "configured" if settings.langsmith_api_key else "not_configured",
        "database": "configured" if settings.use_postgres else "in_memory",
    }

    # TODO: Add actual component health checks
    # - Check if Qdrant index is loaded
    # - Check DB connection
    # - Check LLM API connectivity

    return HealthResponse(
        status="healthy",
        environment=settings.app_env.value,
        components=components,
    )


@router.get(
    "/history/{session_id}",
    summary="Get chat history",
    description="Retrieve conversation history for a given session.",
)
async def get_history(session_id: str) -> dict[str, Any]:
    """
    Retrieve conversation history.

    Args:
        session_id: The session ID to look up.

    Returns:
        Conversation history for the session.
    """
    # TODO: Implement conversation history retrieval from memory
    return {
        "session_id": session_id,
        "messages": [],
        "message": "[SKELETON] History retrieval not yet implemented",
    }
