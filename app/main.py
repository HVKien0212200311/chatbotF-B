"""
app/main.py — FastAPI Application Entry Point
===============================================

Creates and configures the FastAPI application instance.

Responsibilities:
    - Initialize FastAPI app with metadata
    - Register routers
    - Configure CORS middleware
    - Setup lifespan events (startup / shutdown)
    - Initialize shared resources (RAG pipeline, memory, etc.)

Usage:
    uvicorn app.main:app --reload
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.router import router

# ── Logging Setup ──
settings = get_settings()
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper()),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════
# Lifespan — Startup / Shutdown
# ══════════════════════════════════════════════════════════


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Application lifespan manager.

    Startup:
        - Initialize LangSmith observability
        - Connect to Qdrant vector store
        - Initialize memory checkpointer
        - Warm up embedding model

    Shutdown:
        - Clean up resources
        - Close DB connections
    """
    logger.info("🚀 Starting Chatbot F&B...")
    logger.info(f"   Environment: {settings.app_env.value}")
    logger.info(f"   LLM Model:   {settings.openai_model}")
    logger.info(f"   LangSmith:   {'enabled' if settings.langsmith_tracing else 'disabled'}")

    # ── Startup ──
    # TODO: Initialize components
    # 1. Setup LangSmith observability
    from observability.langsmith_config import setup_langsmith
    setup_langsmith()

    # 2. Initialize RAG pipeline (connect to Qdrant)
    from rag.pipeline import get_rag_pipeline
    app.state.rag_pipeline = get_rag_pipeline(auto_init=True)

    # 3. Initialize memory checkpointer
    from memory.checkpointer import get_checkpointer
    app.state.checkpointer = get_checkpointer()

    # 4. Compile LangGraph workflow
    from workflows.graph import compile_workflow
    app.state.workflow = compile_workflow(app.state.checkpointer)

    logger.info("✅ Chatbot F&B started successfully!")

    yield  # ── Application is running ──

    # ── Shutdown ──
    logger.info("🛑 Shutting down Chatbot F&B...")
    # TODO: Cleanup resources
    # - Close DB connections
    # - Flush LangSmith traces
    logger.info("👋 Chatbot F&B stopped.")


# ══════════════════════════════════════════════════════════
# FastAPI Application
# ══════════════════════════════════════════════════════════

app = FastAPI(
    title="Chatbot F&B",
    description=(
        "🍜 Chatbot F&B thông minh sử dụng kiến trúc Agentic RAG.\n\n"
        "Hỗ trợ:\n"
        "- Tìm kiếm menu, giá cả, thành phần\n"
        "- Tra cứu thông tin dị ứng\n"
        "- Đặt bàn nhà hàng\n"
        "- Gợi ý món ăn"
    ),
    version="0.1.0",
    lifespan=lifespan,
)

# ── CORS Middleware ──
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # TODO: Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Register Routes ──
app.include_router(router)


# ── Root Endpoint ──
@app.get("/", tags=["root"])
async def root() -> dict[str, str]:
    """Root endpoint — redirects to docs."""
    return {
        "message": "🍜 Chatbot F&B API",
        "docs": "/docs",
        "health": "/api/health",
    }
