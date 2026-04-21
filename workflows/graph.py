"""
workflows/graph.py — LangGraph Workflow Orchestration (IMPLEMENTED)
=====================================================================

The central orchestrator of the Chatbot F&B system.
Defines and compiles the StateGraph that routes every user query
through the complete Agentic RAG pipeline.

═══════════════════════════════════════════════════════════════
FLOW DIAGRAM
═══════════════════════════════════════════════════════════════

    START
      │
      ▼
    ┌─────────────┐
    │ input_guard  │──── unsafe ────▶ blocked_response ──▶ END
    └──────┬──────┘
           │ safe
           ▼
    ┌─────────────┐
    │ load_memory  │
    └──────┬──────┘
           │
           ▼
    ┌─────────────┐
    │ check_cache  │──── hit ──────▶ save_memory ────────▶ END
    └──────┬──────┘
           │ miss
           ▼
    ┌──────────────────┐
    │ semantic_router   │──── out_of_scope ──▶ polite_refusal ──▶ END
    └──────┬───────────┘
           │ menu_query / booking_query / general_fnb
           ▼
    ┌─────────────┐
    │ core_agent   │  (decides which tools to call)
    └──────┬──────┘
           │
           ▼
    ┌──────────────┐
    │ tool_executor │  (executes tools, stores results)
    └──────┬───────┘
           │
           ▼
    ┌──────────────────┐
    │ generate_response │  (synthesizes final answer)
    └──────┬───────────┘
           │
           ▼
    ┌──────────────┐
    │ output_guard  │──── unsafe ──▶ safe_fallback ──▶ END
    └──────┬───────┘
           │ safe
           ▼
    ┌─────────────┐
    │ save_memory  │
    └──────┬──────┘
           │
           ▼
          END

═══════════════════════════════════════════════════════════════
CONDITIONAL EDGE LOGIC
═══════════════════════════════════════════════════════════════

    route_input_guard:
        state.input_safe == True  → load_memory
        state.input_safe == False → blocked_response

    route_cache_check:
        state.cache_hit == True   → save_memory (fast-path)
        state.cache_hit == False  → semantic_router

    route_intent:
        state.intent == "out_of_scope" → polite_refusal
        state.intent in {menu, booking, general} → core_agent

    route_output_guard:
        state.output_safe == True  → save_memory
        state.output_safe == False → safe_fallback

═══════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any, Optional

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from workflows.nodes import (
    blocked_response_node,
    check_cache_node,
    core_agent_node,
    generate_response_node,
    input_guard_node,
    load_memory_node,
    output_guard_node,
    polite_refusal_node,
    safe_fallback_node,
    save_memory_node,
    semantic_router_node,
    tool_executor_node,
)
from workflows.state import (
    NODE_BLOCKED_RESPONSE,
    NODE_CHECK_CACHE,
    NODE_CORE_AGENT,
    NODE_GENERATE_RESPONSE,
    NODE_INPUT_GUARD,
    NODE_LOAD_MEMORY,
    NODE_OUTPUT_GUARD,
    NODE_POLITE_REFUSAL,
    NODE_SAFE_FALLBACK,
    NODE_SAVE_MEMORY,
    NODE_SEMANTIC_ROUTER,
    NODE_TOOL_EXECUTOR,
    AgentState,
)

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════
# Conditional Edge Functions
# ══════════════════════════════════════════════════════════


def route_input_guard(state: AgentState) -> str:
    """
    Route after input_guard node.

    Decision: Is the user input safe to process?

    Reads: state["input_safe"]
    Returns:
        "load_memory"       — proceed to load user preferences
        "blocked_response"  — reject this input
    """
    if state.get("input_safe", False):
        return NODE_LOAD_MEMORY
    return NODE_BLOCKED_RESPONSE


def route_cache_check(state: AgentState) -> str:
    """
    Route after check_cache node.

    Decision: Was there a semantic cache hit?

    Reads: state["cache_hit"]
    Returns:
        "save_memory"       — cache hit → skip pipeline, save & return
        "semantic_router"   — cache miss → continue with intent classification
    """
    if state.get("cache_hit", False):
        return NODE_SAVE_MEMORY
    return NODE_SEMANTIC_ROUTER


def route_intent(state: AgentState) -> str:
    """
    Route after semantic_router node.

    Decision: What is the user's intent?

    Reads: state["intent"]
    Returns:
        "polite_refusal" — query is outside F&B domain
        "core_agent"     — F&B-related query → process with agent
    """
    intent = state.get("intent", "out_of_scope")
    if intent == "out_of_scope":
        return NODE_POLITE_REFUSAL
    return NODE_CORE_AGENT


def route_output_guard(state: AgentState) -> str:
    """
    Route after output_guard node.

    Decision: Is the generated response safe to return?

    Reads: state["output_safe"]
    Returns:
        "save_memory"    — output is safe → persist & return
        "safe_fallback"  — output is unsafe → return generic fallback
    """
    if state.get("output_safe", False):
        return NODE_SAVE_MEMORY
    return NODE_SAFE_FALLBACK


# ══════════════════════════════════════════════════════════
# Graph Builder
# ══════════════════════════════════════════════════════════


def build_workflow() -> StateGraph:
    """
    Build the LangGraph StateGraph with all nodes and edges.

    This function creates the graph structure but does NOT compile it.
    Call compile_workflow() to get a runnable compiled graph.

    Architecture:
        12 nodes total:
            9 processing nodes in the main pipeline
            3 terminal nodes for error/edge cases

        5 edge types:
            1 entry edge:       START → input_guard
            4 conditional edges: input_guard, check_cache, semantic_router, output_guard
            4 fixed edges:      load_memory→check_cache, core_agent→tool_executor, etc.
            4 terminal edges:   save_memory→END, blocked→END, refusal→END, fallback→END

    Returns:
        StateGraph ready for compilation.
    """
    logger.info("Building LangGraph workflow...")

    # ── 1. Create the graph with our state schema ──
    workflow = StateGraph(AgentState)

    # ── 2. Register all nodes ──
    #    Processing pipeline (order = logical flow)
    workflow.add_node(NODE_INPUT_GUARD, input_guard_node)
    workflow.add_node(NODE_LOAD_MEMORY, load_memory_node)
    workflow.add_node(NODE_CHECK_CACHE, check_cache_node)
    workflow.add_node(NODE_SEMANTIC_ROUTER, semantic_router_node)
    workflow.add_node(NODE_CORE_AGENT, core_agent_node)
    workflow.add_node(NODE_TOOL_EXECUTOR, tool_executor_node)
    workflow.add_node(NODE_GENERATE_RESPONSE, generate_response_node)
    workflow.add_node(NODE_OUTPUT_GUARD, output_guard_node)
    workflow.add_node(NODE_SAVE_MEMORY, save_memory_node)

    #    Terminal / branch nodes
    workflow.add_node(NODE_BLOCKED_RESPONSE, blocked_response_node)
    workflow.add_node(NODE_POLITE_REFUSAL, polite_refusal_node)
    workflow.add_node(NODE_SAFE_FALLBACK, safe_fallback_node)

    # ── 3. Wire the edges ──

    # Entry: START → input_guard
    workflow.add_edge(START, NODE_INPUT_GUARD)

    # Conditional: input_guard → load_memory | blocked_response
    workflow.add_conditional_edges(
        NODE_INPUT_GUARD,
        route_input_guard,
        {
            NODE_LOAD_MEMORY: NODE_LOAD_MEMORY,
            NODE_BLOCKED_RESPONSE: NODE_BLOCKED_RESPONSE,
        },
    )

    # Fixed: load_memory → check_cache
    workflow.add_edge(NODE_LOAD_MEMORY, NODE_CHECK_CACHE)

    # Conditional: check_cache → save_memory (fast-path) | semantic_router
    workflow.add_conditional_edges(
        NODE_CHECK_CACHE,
        route_cache_check,
        {
            NODE_SAVE_MEMORY: NODE_SAVE_MEMORY,
            NODE_SEMANTIC_ROUTER: NODE_SEMANTIC_ROUTER,
        },
    )

    # Conditional: semantic_router → polite_refusal | core_agent
    workflow.add_conditional_edges(
        NODE_SEMANTIC_ROUTER,
        route_intent,
        {
            NODE_POLITE_REFUSAL: NODE_POLITE_REFUSAL,
            NODE_CORE_AGENT: NODE_CORE_AGENT,
        },
    )

    # Fixed: core_agent → tool_executor → generate_response → output_guard
    workflow.add_edge(NODE_CORE_AGENT, NODE_TOOL_EXECUTOR)
    workflow.add_edge(NODE_TOOL_EXECUTOR, NODE_GENERATE_RESPONSE)
    workflow.add_edge(NODE_GENERATE_RESPONSE, NODE_OUTPUT_GUARD)

    # Conditional: output_guard → save_memory | safe_fallback
    workflow.add_conditional_edges(
        NODE_OUTPUT_GUARD,
        route_output_guard,
        {
            NODE_SAVE_MEMORY: NODE_SAVE_MEMORY,
            NODE_SAFE_FALLBACK: NODE_SAFE_FALLBACK,
        },
    )

    # Terminal: all exit points → END
    workflow.add_edge(NODE_SAVE_MEMORY, END)
    workflow.add_edge(NODE_BLOCKED_RESPONSE, END)
    workflow.add_edge(NODE_POLITE_REFUSAL, END)
    workflow.add_edge(NODE_SAFE_FALLBACK, END)

    logger.info("✅ Workflow graph built (12 nodes, 13 edges)")
    return workflow


# ══════════════════════════════════════════════════════════
# Compile & Run
# ══════════════════════════════════════════════════════════


def compile_workflow(
    checkpointer: Any = None,
) -> CompiledStateGraph:
    """
    Compile the workflow into a runnable graph.

    Args:
        checkpointer: LangGraph checkpointer for state persistence.
            - MemorySaver:    in-memory (development)
            - PostgresSaver:  PostgreSQL (production)
            - None:           no persistence (stateless)

    Returns:
        CompiledStateGraph: Ready to invoke.
    """
    graph = build_workflow()

    compile_kwargs: dict[str, Any] = {}
    if checkpointer is not None:
        compile_kwargs["checkpointer"] = checkpointer

    compiled = graph.compile(**compile_kwargs)
    logger.info(
        f"✅ Workflow compiled "
        f"(checkpointer={'yes' if checkpointer else 'none'})"
    )
    return compiled


def get_workflow() -> CompiledStateGraph:
    """
    Get a compiled workflow with MemorySaver (development convenience).

    Creates a new MemorySaver checkpointer each time.
    For production, use compile_workflow(PostgresSaver) instead.

    Returns:
        CompiledStateGraph with in-memory checkpointing.
    """
    from langgraph.checkpoint.memory import MemorySaver

    checkpointer = MemorySaver()
    return compile_workflow(checkpointer=checkpointer)


# ══════════════════════════════════════════════════════════
# High-Level API: run_chat()
# ══════════════════════════════════════════════════════════

# Module-level workflow singleton (lazy initialized)
_workflow_instance: CompiledStateGraph | None = None

# Langsmith setup
from observability.langsmith_config import get_traceable, log_custom_metric
traceable = get_traceable()

def _get_workflow_singleton() -> CompiledStateGraph:
    """Get or create the module-level workflow singleton."""
    global _workflow_instance
    if _workflow_instance is None:
        _workflow_instance = get_workflow()
    return _workflow_instance


@traceable(run_type="chain", name="F&B_Workflow_Sync")
def run_chat(
    message: str,
    user_id: str = "anonymous",
    session_id: str | None = None,
    workflow: CompiledStateGraph | None = None,
) -> dict[str, Any]:
    """
    High-level API: Run a single chat turn through the workflow.

    This is the main entry point for the API layer. It:
        1. Wraps the message in a HumanMessage
        2. Invokes the LangGraph workflow
        3. Returns a structured result dict

    Args:
        message: User message text.
        user_id: User identifier (for memory).
        session_id: Session ID (for checkpointer). Auto-generated if None.
        workflow: Compiled workflow to use. Uses singleton if None.

    Returns:
        dict with keys:
            response:     str — The bot's response text.
            session_id:   str — Session ID used.
            intent:       str | None — Classified intent.
            cache_hit:    bool — Whether served from cache.
            metadata:     dict — Latency, debug info, etc.

    Example:
        result = run_chat("Phở bò giá bao nhiêu?")
        print(result["response"])
    """
    start_time = time.time()
    session_id = session_id or str(uuid.uuid4())

    # ── Get workflow ──
    wf = workflow or _get_workflow_singleton()

    # ── Prepare input state ──
    input_state: dict[str, Any] = {
        "messages": [HumanMessage(content=message)],
        "user_id": user_id,
        "session_id": session_id,
    }

    # ── LangGraph config (thread_id enables checkpointing) ──
    config = {
        "configurable": {
            "thread_id": session_id,
        },
        "tags": ["fnb-chatbot"],
        "metadata": {
            "user_id": user_id,
            "session_id": session_id,
        }
    }

    # ── Invoke ──
    logger.info(
        f"╔══ run_chat ══╗  user={user_id}, session={session_id[:8]}..., "
        f"message='{message[:60]}'"
    )

    result = wf.invoke(input_state, config=config)

    latency = time.time() - start_time

    logger.info(
        f"╚══ run_chat ══╝  intent={result.get('intent')}, "
        f"cache={result.get('cache_hit', False)}, latency={latency:.2f}s"
    )
    
    # ── Log Metrics to LangSmith ──
    log_custom_metric("workflow_latency_s", latency, {"user_id": user_id})
    if result.get("cache_hit"):
        log_custom_metric("cache_hit", 1.0, {"user_id": user_id})

    # ── Extract & return structured response ──
    return {
        "response": result.get("final_response", ""),
        "session_id": session_id,
        "intent": result.get("intent"),
        "cache_hit": result.get("cache_hit", False),
        "metadata": {
            **(result.get("metadata") or {}),
            "latency_seconds": round(latency, 3),
        },
    }


@traceable(run_type="chain", name="F&B_Workflow_Async")
async def arun_chat(
    message: str,
    user_id: str = "anonymous",
    session_id: str | None = None,
    workflow: CompiledStateGraph | None = None,
) -> dict[str, Any]:
    """
    Async version of run_chat for FastAPI integration.

    Same interface as run_chat() but uses ainvoke().
    """
    start_time = time.time()
    session_id = session_id or str(uuid.uuid4())

    wf = workflow or _get_workflow_singleton()

    input_state: dict[str, Any] = {
        "messages": [HumanMessage(content=message)],
        "user_id": user_id,
        "session_id": session_id,
    }

    config = {
        "configurable": {"thread_id": session_id},
        "tags": ["fnb-chatbot"],
        "metadata": {"user_id": user_id, "session_id": session_id}
    }

    logger.info(
        f"╔══ arun_chat ══╗  user={user_id}, session={session_id[:8]}..., "
        f"message='{message[:60]}'"
    )

    result = await wf.ainvoke(input_state, config=config)

    latency = time.time() - start_time
    logger.info(
        f"╚══ arun_chat ══╝  intent={result.get('intent')}, "
        f"cache={result.get('cache_hit', False)}, latency={latency:.2f}s"
    )

    # ── Log Metrics to LangSmith ──
    log_custom_metric("workflow_latency_s", latency, {"user_id": user_id})
    if result.get("cache_hit"):
        log_custom_metric("cache_hit", 1.0, {"user_id": user_id})

    return {
        "response": result.get("final_response", ""),
        "session_id": session_id,
        "intent": result.get("intent"),
        "cache_hit": result.get("cache_hit", False),
        "metadata": {
            **(result.get("metadata") or {}),
            "latency_seconds": round(latency, 3),
        },
    }
