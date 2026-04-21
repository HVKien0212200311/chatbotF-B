"""
workflows/state.py — LangGraph State Schema
=============================================

Defines the TypedDict state that flows through the LangGraph workflow.
Every node reads from and writes to this shared state.

Design:
    - Uses `add_messages` reducer for automatic message history management
    - All fields are Optional (progressive enrichment through the pipeline)
    - Immutable pattern: nodes return partial state updates

Key concept — Reducers:
    The `messages` field uses `add_messages` reducer which means:
    - When a node returns {"messages": [new_msg]}, the new_msg is APPENDED
    - Previous messages are NOT overwritten, they accumulate
    - This is critical for multi-turn conversation history

    All other fields use default "overwrite" reducer:
    - When a node returns {"intent": "menu_query"}, it replaces the old value
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Optional, Sequence

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


# ══════════════════════════════════════════════════════════
# Agent State Schema
# ══════════════════════════════════════════════════════════


class AgentState(TypedDict, total=False):
    """
    State schema for the LangGraph workflow.

    This state flows through all nodes in the graph.
    Each node receives the full state and returns a partial update.

    Fields (grouped by concern):

    Messages:
        messages — Conversation history. Uses add_messages reducer
                   so new messages are appended, never overwritten.

    User Context:
        user_id    — Unique user identifier.
        session_id — Conversation session identifier.

    Routing:
        intent — Router classification result.

    Guardrails:
        input_safe            — Whether input passed safety checks.
        output_safe           — Whether output passed safety checks.
        guardrail_block_reason — Explanation when blocked.

    RAG:
        retrieved_context — Assembled context from retrieval.
        retrieved_sources — Source document names for citation.

    Memory:
        user_preferences — Long-term user data (allergies, favorites).

    Tools:
        tool_calls   — Pending tool calls from the agent.
        tool_outputs — Results from executed tools.

    Response:
        final_response — The final text sent back to user.

    Cache:
        cache_hit — Whether response came from semantic cache.

    Observability:
        metadata — Latency, token count, debug info.
    """

    # ── Core Message History (REDUCER: append) ──
    messages: Annotated[Sequence[BaseMessage], add_messages]

    # ── User Context ──
    user_id: str
    session_id: str

    # ── Routing ──
    intent: Optional[
        Literal["menu_query", "booking_query", "general_fnb", "out_of_scope"]
    ]

    # ── Guardrails ──
    input_safe: Optional[bool]
    output_safe: Optional[bool]
    guardrail_block_reason: Optional[str]

    # ── RAG ──
    retrieved_context: Optional[str]
    retrieved_sources: Optional[list[str]]

    # ── User Memory ──
    user_preferences: Optional[dict[str, Any]]

    # ── Tools ──
    tool_calls: Optional[list[dict[str, Any]]]
    tool_outputs: Optional[list[dict[str, Any]]]

    # ── Response ──
    final_response: Optional[str]

    # ── Cache ──
    cache_hit: Optional[bool]

    # ── Observability ──
    metadata: Optional[dict[str, Any]]


# ══════════════════════════════════════════════════════════
# Constants
# ══════════════════════════════════════════════════════════

VALID_INTENTS = {"menu_query", "booking_query", "general_fnb", "out_of_scope"}

# Node name constants (avoids magic strings)
NODE_INPUT_GUARD = "input_guard"
NODE_LOAD_MEMORY = "load_memory"
NODE_CHECK_CACHE = "check_cache"
NODE_SEMANTIC_ROUTER = "semantic_router"
NODE_CORE_AGENT = "core_agent"
NODE_TOOL_EXECUTOR = "tool_executor"
NODE_GENERATE_RESPONSE = "generate_response"
NODE_OUTPUT_GUARD = "output_guard"
NODE_SAVE_MEMORY = "save_memory"
NODE_BLOCKED_RESPONSE = "blocked_response"
NODE_POLITE_REFUSAL = "polite_refusal"
NODE_SAFE_FALLBACK = "safe_fallback"
