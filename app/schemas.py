"""
app/schemas.py — Pydantic Request/Response Models
===================================================

Defines the API contract for the chatbot endpoints.
All request and response payloads are validated through these schemas.

Responsibilities:
    - Define ChatRequest / ChatResponse models
    - Define HealthCheck, BookingRequest schemas
    - Ensure type safety at API boundaries
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field


# ══════════════════════════════════════════════════════════
# Chat Schemas
# ══════════════════════════════════════════════════════════


class ChatRequest(BaseModel):
    """Incoming chat message from the user."""

    message: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The user's chat message",
        examples=["Phở bò giá bao nhiêu?"],
    )
    user_id: str = Field(
        default="anonymous",
        description="Unique user identifier",
    )
    session_id: Optional[str] = Field(
        default=None,
        description="Session ID for conversation continuity. Auto-generated if not provided.",
    )


class ChatResponse(BaseModel):
    """Response from the chatbot."""

    response: str = Field(
        ...,
        description="The chatbot's response message",
    )
    session_id: str = Field(
        ...,
        description="Session ID for this conversation",
    )
    intent: Optional[str] = Field(
        default=None,
        description="Detected intent (menu_query, booking_query, general_fnb, out_of_scope)",
    )
    sources: list[str] = Field(
        default_factory=list,
        description="Source documents used to generate the response",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata (latency, tokens, cache_hit, etc.)",
    )


# ══════════════════════════════════════════════════════════
# Booking Schemas
# ══════════════════════════════════════════════════════════


class BookingRequest(BaseModel):
    """Table booking request extracted by the agent."""

    customer_name: str = Field(..., description="Customer name")
    phone: str = Field(..., description="Phone number")
    date: str = Field(..., description="Booking date (YYYY-MM-DD)")
    time: str = Field(..., description="Booking time (HH:MM)")
    guest_count: int = Field(..., ge=1, le=20, description="Number of guests")
    special_requests: Optional[str] = Field(
        default=None,
        description="Special requests (allergies, preferences, etc.)",
    )


class BookingResponse(BaseModel):
    """Booking confirmation response."""

    booking_id: str = Field(..., description="Unique booking ID")
    status: str = Field(..., description="Booking status (confirmed / pending / failed)")
    message: str = Field(..., description="Confirmation message")
    details: BookingRequest = Field(..., description="Booking details")


# ══════════════════════════════════════════════════════════
# Health Check
# ══════════════════════════════════════════════════════════


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(default="healthy")
    environment: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    components: dict[str, str] = Field(
        default_factory=dict,
        description="Status of each component (rag, memory, llm, etc.)",
    )


# ══════════════════════════════════════════════════════════
# Error Schema
# ══════════════════════════════════════════════════════════


class ErrorResponse(BaseModel):
    """Standard error response."""

    error: str
    detail: Optional[str] = None
    code: str = "INTERNAL_ERROR"
