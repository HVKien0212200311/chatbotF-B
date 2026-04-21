"""
workflows/nodes.py — LangGraph Node Functions (IMPLEMENTED)
=============================================================

Each function is a "node" in the LangGraph workflow.
Nodes receive the current AgentState and return a partial state update.

Integration status:
    ✅ input_guard      — Integrated with guardrails.input_guard.InputGuard
    ✅ load_memory      — Integrated with memory.user_memory.get_user_store()
    ✅ check_cache      — Integrated with rag.semantic_cache.SemanticCache
    ✅ semantic_router  — Keyword-based router (LLM upgrade path documented)
    ✅ core_agent       — Tool selection based on intent + query analysis
    ✅ tool_executor    — Integrated with tools.registry.ToolRegistry
    ✅ generate_response — LLM synthesis (with fallback template engine)
    ✅ output_guard     — Integrated with guardrails.output_guard.OutputGuard
    ✅ save_memory      — Integrated with memory + semantic cache write-back
"""

from __future__ import annotations

import logging
import time
import json
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage, SystemMessage
from langchain_openai import ChatOpenAI

from app.config import get_settings
from workflows.state import AgentState
from agents.prompts import RESPONSE_GENERATION_PROMPT
from agents.fnb_agent import get_fnb_agent

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════


def _get_last_user_message(state: AgentState) -> str:
    """Extract the text of the most recent user message."""
    messages = state.get("messages", [])
    if not messages:
        return ""
    last = messages[-1]
    return last.content if hasattr(last, "content") else str(last)


# ══════════════════════════════════════════════════════════
# Node 1: Input Guard
# ══════════════════════════════════════════════════════════


def input_guard_node(state: AgentState) -> dict[str, Any]:
    """
    Validate input safety before processing.

    Integration:
        Uses guardrails.input_guard.InputGuard which runs:
        1. Sanitize input (strip zero-width chars, control chars)
        2. Check length (max 2000 chars)
        3. Detect prompt injection (regex patterns)
        4. Detect toxic content

    Returns:
        {"input_safe": bool, "guardrail_block_reason": str | None}
    """
    logger.info("━━━ [Node] input_guard ━━━")

    user_input = _get_last_user_message(state)
    if not user_input:
        return {
            "input_safe": False,
            "guardrail_block_reason": "Empty message — no content to process",
        }

    # ── Run the InputGuard pipeline ──
    from guardrails.input_guard import InputGuard

    guard = InputGuard(max_length=2000)
    result = guard.check(user_input)

    if not result.is_safe:
        logger.warning(f"[input_guard] ❌ BLOCKED — {result.reason}")
        return {
            "input_safe": False,
            "guardrail_block_reason": result.reason,
        }

    logger.info("[input_guard] ✅ Input is safe")
    return {"input_safe": True}


# ══════════════════════════════════════════════════════════
# Node 2: Load Memory
# ══════════════════════════════════════════════════════════


def load_memory_node(state: AgentState) -> dict[str, Any]:
    """
    Load long-term user preferences from the UserStore.

    Loads:
        - Known allergies
        - Favorite dishes
        - Dietary preferences (vegetarian, halal, etc.)
        - Spice level preference

    The LangGraph checkpointer handles short-term conversation
    memory automatically via thread_id. This node only loads
    the LONG-TERM cross-session preferences.

    Returns:
        {"user_preferences": dict}
    """
    logger.info("━━━ [Node] load_memory ━━━")

    user_id = state.get("user_id", "anonymous")

    from memory.user_memory import get_user_store

    store = get_user_store()
    prefs = store.get_preferences(user_id)

    preferences_dict = prefs.to_dict()
    logger.info(
        f"[load_memory] Loaded for user={user_id}: "
        f"allergies={prefs.allergies}, favorites={prefs.favorite_dishes}"
    )
    return {"user_preferences": preferences_dict}


# ══════════════════════════════════════════════════════════
# Node 3: Semantic Cache Check
# ══════════════════════════════════════════════════════════


def check_cache_node(state: AgentState) -> dict[str, Any]:
    """
    Check semantic cache for a similar previously-answered query.

    How it works:
        1. Embed the incoming query
        2. Compare cosine similarity against cached query embeddings
        3. If similarity >= threshold (default 0.92), return cached response

    Cache hits skip the entire agent+RAG pipeline, reducing:
        - Latency:  ~50ms vs ~2-3s
        - Cost:     0 LLM tokens

    Returns:
        If hit:  {"cache_hit": True, "final_response": str, "messages": [AIMessage]}
        If miss: {"cache_hit": False}
    """
    logger.info("━━━ [Node] check_cache ━━━")

    query = _get_last_user_message(state)
    if not query:
        return {"cache_hit": False}

    try:
        # Lazy singleton for semantic cache — delegates to rag.semantic_cache
        from rag.semantic_cache import get_semantic_cache
        cache = get_semantic_cache()
        if cache is None:
            logger.debug("[check_cache] Cache not initialized, skipping")
            return {"cache_hit": False}

        cached = cache.get(query)
        if cached is not None:
            logger.info(
                f"[check_cache] ✅ CACHE HIT — "
                f"returning cached response for: '{query[:60]}...'"
            )
            return {
                "cache_hit": True,
                "final_response": cached.response,
                "intent": cached.intent,
                "messages": [AIMessage(content=cached.response)],
                "metadata": {"cache_hit": True, "latency_source": "semantic_cache"},
            }
    except Exception as e:
        logger.warning(f"[check_cache] Cache lookup failed: {e}")

    logger.info("[check_cache] Cache miss → continuing pipeline")
    return {"cache_hit": False}


# Lazy singleton for semantic cache
_semantic_cache_instance = None


def _get_or_create_cache():
    """Get or create the global SemanticCache (auto-selects backend from config)."""
    global _semantic_cache_instance
    if _semantic_cache_instance is not None:
        return _semantic_cache_instance

    try:
        from rag.semantic_cache import SemanticCache
        from app.config import get_settings

        settings = get_settings()

        # Create cache with backend auto-selection:
        #   - REDIS_URL set → RedisBackend (production)
        #   - REDIS_URL unset → InMemoryBackend (dev)
        _semantic_cache_instance = SemanticCache(
            embedding_manager=None,  # Will be set when RAG pipeline initializes
            similarity_threshold=settings.cache_similarity_threshold,
            max_size=settings.cache_max_size,
            ttl_seconds=settings.cache_ttl_seconds,
            redis_url=settings.redis_url,
        )
        return _semantic_cache_instance
    except Exception:
        return None


# ══════════════════════════════════════════════════════════
# Node 4: Semantic Router
# ══════════════════════════════════════════════════════════


# Keyword lists for intent classification
_BOOKING_KEYWORDS = frozenset([
    "đặt bàn", "đặt chỗ", "booking", "reservation", "reserve",
    "đặt trước", "hủy đặt", "đổi lịch", "bàn trống",
    "mấy giờ còn bàn", "còn chỗ", "book",
])

_MENU_KEYWORDS = frozenset([
    "menu", "giá", "bao nhiêu", "món", "phở", "bún", "cơm", "bánh",
    "ăn", "uống", "nước", "đồ uống", "khai vị", "tráng miệng",
    "dị ứng", "allergy", "allergen", "chay", "vegetarian",
    "nguyên liệu", "thành phần", "ingredient",
    "gợi ý", "recommend", "đặc biệt", "ngon",
    "rẻ", "đắt", "combo", "set", "phần",
    "cà phê", "trà", "bia", "rượu",
    "chả", "nem", "gỏi", "lẩu", "nướng",
    "bò", "gà", "heo", "tôm", "cá", "hải sản",
    "cay", "mặn", "ngọt", "chua",
])

_GENERAL_FNB_KEYWORDS = frozenset([
    "giờ mở cửa", "mở cửa", "đóng cửa", "giờ hoạt động",
    "địa chỉ", "ở đâu", "location", "parking", "đậu xe",
    "wifi", "nhà hàng", "restaurant",
    "khuyến mãi", "promotion", "giảm giá",
    "ship", "giao hàng", "delivery", "mang về", "takeaway",
    "thanh toán", "payment", "thẻ", "tiền mặt",
    "chào", "hi", "hello", "alo", "hey", "tư vấn", "cho hỏi",
])


def semantic_router_node(state: AgentState) -> dict[str, Any]:
    """
    Classify user intent to route to the correct handler.

    Strategy:
        Uses keyword matching with priority ordering:
        1. Booking keywords (highest priority — actionable intent)
        2. Menu keywords
        3. General F&B keywords
        4. Fallback: out_of_scope

    LLM upgrade path:
        Replace keyword matching with structured output:
        llm.with_structured_output(IntentClassification).invoke(query)
        (See commented code below)

    Returns:
        {"intent": str}
    """
    logger.info("━━━ [Node] semantic_router ━━━")

    query = _get_last_user_message(state)
    if not query:
        return {"intent": "out_of_scope"}

    query_lower = query.lower()
    tokens = set(query_lower.split())

    # ── Priority 1: Booking ──
    for kw in _BOOKING_KEYWORDS:
        if kw in query_lower:
            logger.info(f"[semantic_router] Intent: booking_query (matched: '{kw}')")
            return {"intent": "booking_query"}

    # ── Priority 2: Menu ──
    for kw in _MENU_KEYWORDS:
        if kw in query_lower:
            logger.info(f"[semantic_router] Intent: menu_query (matched: '{kw}')")
            return {"intent": "menu_query"}

    # ── Priority 3: General F&B ──
    for kw in _GENERAL_FNB_KEYWORDS:
        if kw in query_lower:
            logger.info(f"[semantic_router] Intent: general_fnb (matched: '{kw}')")
            return {"intent": "general_fnb"}

    # ── Fallback: Out of scope ──
    logger.info("[semantic_router] Intent: out_of_scope (no keyword match)")
    return {"intent": "out_of_scope"}

    # ────────────────────────────────────────────────────────
    # LLM UPGRADE PATH (uncomment when OpenAI key is ready):
    # ────────────────────────────────────────────────────────
    # from langchain_openai import ChatOpenAI
    # from pydantic import BaseModel, Field
    # from typing import Literal
    #
    # class IntentClassification(BaseModel):
    #     """Structured intent output."""
    #     intent: Literal["menu_query", "booking_query", "general_fnb", "out_of_scope"]
    #     confidence: float = Field(ge=0.0, le=1.0)
    #     reasoning: str = Field(description="Brief explanation")
    #
    # llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    # classifier = llm.with_structured_output(IntentClassification)
    # result = classifier.invoke(
    #     f"Classify intent of this Vietnamese F&B query:\n\n'{query}'\n\n"
    #     "Categories: menu_query, booking_query, general_fnb, out_of_scope"
    # )
    # return {"intent": result.intent}


# ══════════════════════════════════════════════════════════
# Node 5: Core Agent (ReAct)
# ══════════════════════════════════════════════════════════


def core_agent_node(state: AgentState) -> dict[str, Any]:
    """
    Core F&B reasoning agent — delegates to FnBAgent.

    The FnBAgent operates in dual mode:
        - LLM mode (OPENAI_API_KEY set): Full ReAct reasoning via tool-calling
        - Fallback mode: Smart rule-based routing with regex param extraction

    Based on the classified intent, decides which tools to call:
        - menu_query    → calls menu_rag_tool (enriched with allergy info)
        - booking_query → extracts params from text, calls booking/availability tool
        - general_fnb   → no tool needed (direct response from knowledge)

    The agent doesn't call tools directly — it produces `tool_calls`
    which the next node (tool_executor) will execute.

    Returns:
        {"tool_calls": list[dict], "retrieved_context": str | None}
    """
    logger.info("━━━ [Node] core_agent ━━━")

    query = _get_last_user_message(state)
    intent = state.get("intent", "general_fnb")

    logger.info(f"[core_agent] Intent={intent}, Query='{query[:80]}'")

    agent = get_fnb_agent()
    result = agent.invoke(state)

    logger.info(
        f"[core_agent] Agent returned — "
        f"tool_calls={len(result.get('tool_calls', []))}, "
        f"has_context={bool(result.get('retrieved_context'))}"
    )
    return result


# ══════════════════════════════════════════════════════════
# Node 6: Tool Executor
# ══════════════════════════════════════════════════════════


def tool_executor_node(state: AgentState) -> dict[str, Any]:
    """
    Execute tools based on the last AIMessage in history (Requirement 2).
    """
    logger.info("━━━ [Node] tool_executor ━━━")
    
    messages = state.get("messages", [])
    if not messages:
        logger.error("[tool_executor] No messages found in state.")
        return {"messages": []}
    
    last_msg = messages[-1]
    if not hasattr(last_msg, "tool_calls") or not last_msg.tool_calls:
        logger.warning("[tool_executor] Last message has no tool_calls. Skipping.")
        return {"messages": []}
    
    from tools.registry import get_tool_registry
    registry = get_tool_registry()
    
    tool_messages = []
    outputs = []
    context_parts = []
    
    for tool_call in last_msg.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        tool_call_id = tool_call["id"]  # <--- BẮT BUỘC KHỚP ID TỪ AIMESSAGE
        
        logger.info(f"[tool_executor] Executing '{tool_name}' with ID '{tool_call_id}'")
        
        try:
            tool = registry.get_tool(tool_name)
            if not tool:
                 raise ValueError(f"Tool '{tool_name}' not found.")
            
            # Execute tool
            result = tool.invoke(tool_args)
            result_str = str(result)
            
            # Create ToolMessage (Requirement 2)
            t_msg = ToolMessage(
                content=result_str,
                name=tool_name,
                tool_call_id=tool_call_id
            )
            tool_messages.append(t_msg)
            
            outputs.append({
                "tool": tool_name,
                "result": result_str,
                "success": True,
            })
            context_parts.append(result_str)
            logger.info(f"[tool_executor] ✅ {tool_name} returned {len(result_str)} chars")
            
        except Exception as e:
            error_msg = f"Error executing {tool_name}: {e}"
            logger.error(f"[tool_executor] {error_msg}")
            
            tool_messages.append(ToolMessage(
                content=error_msg,
                name=tool_name,
                tool_call_id=tool_call_id
            ))
            outputs.append({
                "tool": tool_name,
                "result": error_msg,
                "success": False,
            })
    
    combined_context = "\n\n".join(context_parts)

    return {
        "messages": tool_messages,  # reducer add_messages will append these
        "tool_outputs": outputs,
        "retrieved_context": combined_context,
    }


# ══════════════════════════════════════════════════════════
# Node 7: Generate Response
# ══════════════════════════════════════════════════════════


def generate_response_node(state: AgentState) -> dict[str, Any]:
    """
    Generate the final natural-language response in Vietnamese.

    Strategy:
        1. If context exists → synthesize answer from context
        2. If tool outputs exist → format tool results
        3. Inject user preference warnings (allergies)
        4. Fallback → template-based response

    LLM upgrade path:
        Replace template engine with ChatOpenAI call
        using RESPONSE_GENERATION_PROMPT from agents.prompts

    Returns:
        {"final_response": str, "messages": [AIMessage]}
    """
    logger.info("━━━ [Node] generate_response ━━━")

    query = _get_last_user_message(state)
    intent = state.get("intent", "general_fnb")
    context = state.get("retrieved_context", "")
    tool_outputs = state.get("tool_outputs", [])
    preferences = state.get("user_preferences", {})

    # ── DEBUG LOGGING (Requirement 4) ──
    print("\n" + "="*40)
    print("===== MESSAGE HISTORY DEBUG =====")
    for i, m in enumerate(state.get("messages", [])):
         print(f"[{i}] {type(m).__name__}: {str(m.content)[:100]}...")
    print("="*40 + "\n")

    # ── Build response (Truyền toàn bộ messages) ──
    response_text = _synthesize_response(
        messages=state.get("messages", []),
        query=query,
        intent=intent,
        context=context,
        tool_outputs=tool_outputs,
        preferences=preferences,
    )

    logger.info(f"[generate_response] ✅ Generated {len(response_text)} chars")
    return {
        "final_response": response_text,
        "messages": [AIMessage(content=response_text)],
    }


def _synthesize_response(
    messages: list[BaseMessage],
    query: str,
    intent: str,
    context: str,
    tool_outputs: list[dict],
    preferences: dict,
) -> str:
    """
    Synthesize a response using full message history (Requirement 2).
    """
    settings = get_settings()

    # ── LLM Synthesis Mode ──
    if settings.openai_api_key:
        try:
            logger.info("[generate_response] Using LLM synthesis mode")

            llm = ChatOpenAI(
                model=settings.openai_model, 
                temperature=0.2, # Lower temperature for better grounding
                api_key=settings.openai_api_key
            )
            
            # Create a localized system prompt for synthesis
            system_instruction = RESPONSE_GENERATION_PROMPT.format(
                query=query,
                context=context or "Không có context",
                allergies=", ".join(preferences.get("allergies", [])) or "Không có",
                preferences=", ".join(preferences.get("favorite_dishes", [])) or "Không có",
            )
            
            # Combine ALL messages (Requirement 2)
            # Replace original system prompt with the one enriched with context
            final_messages = [SystemMessage(content=system_instruction)] + [
                m for m in messages if not isinstance(m, SystemMessage)
            ]
            
            response = llm.invoke(final_messages)
            result_content = response.content if hasattr(response, "content") else str(response)
            
            logger.info(f"[LLM_RESPONSE] Output generated: {result_content[:150]}...")
            return result_content
        except Exception as e:
            logger.error(f"[generate_response] LLM Synthesis failed: {e}. Falling back to template mode.")

    # ── Fallback: Template Concat Mode ──
    logger.info("[generate_response] Using Fallback template string concatenation")
    parts: list[str] = []

    successful_outputs = [o for o in tool_outputs if o.get("success")]
    if successful_outputs:
        for output in successful_outputs:
            logger.info(f"[TOOL_OUTPUT_RAW] Extracting raw result from tool {output.get('tool')}")
            parts.append(output.get("result", ""))
    elif context:
        logger.info("[CONTEXT_RAW] Using raw context")
        parts.append(context)
    else:
        parts.append(
            f"Cảm ơn bạn đã hỏi. "
            f"Tôi đang tìm thông tin về: '{query}'. "
            f"Hiện tại hệ thống RAG chưa được kết nối, "
            f"vui lòng liên hệ nhân viên nhà hàng để được hỗ trợ."
        )

    # ── Add allergy warning if applicable ──
    allergies = preferences.get("allergies", [])
    if allergies and intent == "menu_query":
        allergy_str = ", ".join(allergies)
        parts.append(
            f"\n⚠️ Lưu ý: Bạn có dị ứng với {allergy_str}. "
            f"Vui lòng kiểm tra kỹ thành phần với nhân viên nhà hàng."
        )

    formatted_result = "\n".join(parts)
    logger.info(f"[FALLBACK_FINAL_RESPONSE] {formatted_result[:150]}...")
    return formatted_result


# ══════════════════════════════════════════════════════════
# Node 8: Output Guard
# ══════════════════════════════════════════════════════════


def output_guard_node(state: AgentState) -> dict[str, Any]:
    """
    Validate generated response before sending to user.

    Integration:
        Uses guardrails.output_guard.OutputGuard which checks:
        1. Response quality (length, non-empty)
        2. PII leakage (masks if detected)
        3. Hallucination check (LLM-based, when configured)

    If PII detected: masks it rather than blocking.
    If quality fails: blocks and triggers safe_fallback.

    Returns:
        {"output_safe": bool, "final_response": str (possibly PII-masked)}
    """
    logger.info("━━━ [Node] output_guard ━━━")

    response = state.get("final_response", "")
    context = state.get("retrieved_context", "")

    from guardrails.output_guard import OutputGuard

    guard = OutputGuard(
        enable_hallucination_check=False,  # Needs LLM — enable when API key is set
        enable_pii_check=True,
    )

    result = guard.check(response=response, context=context)

    if not result.is_safe:
        logger.warning(f"[output_guard] ❌ BLOCKED — {result.reason}")
        return {
            "output_safe": False,
            "guardrail_block_reason": result.reason,
        }

    # Apply PII masking even if "safe" (masks silently)
    safe_response = guard.get_safe_response(response)
    if safe_response != response:
        logger.info("[output_guard] PII masked in response")

    logger.info("[output_guard] ✅ Output is safe")
    return {
        "output_safe": True,
        "final_response": safe_response,
    }


# ══════════════════════════════════════════════════════════
# Node 9: Save Memory
# ══════════════════════════════════════════════════════════


def save_memory_node(state: AgentState) -> dict[str, Any]:
    """
    Persist conversation data and update caches.

    Actions:
        1. Update long-term user preferences via UserStore
           (conversation history is auto-saved by LangGraph checkpointer)
        2. Write query→response pair to semantic cache

    Returns:
        {"metadata": dict} — timing and debug info
    """
    logger.info("━━━ [Node] save_memory ━━━")

    user_id = state.get("user_id", "anonymous")
    final_response = state.get("final_response", "")
    intent = state.get("intent")
    cache_hit = state.get("cache_hit", False)

    # ── 1. Update long-term user store ──
    try:
        from memory.user_memory import get_user_store
        
        # Try to use current LLM if available setup in state or env
        from app.config import get_settings
        settings = get_settings()
        
        extraction_llm = None
        if settings.openai_api_key:
            from langchain_openai import ChatOpenAI
            extraction_llm = ChatOpenAI(
                model=settings.openai_model,
                temperature=0,
                api_key=settings.openai_api_key,
            )

        store = get_user_store()
        messages = state.get("messages", [])
        
        # Call LLM extraction internally in store
        store.update_from_conversation(
            user_id=user_id,
            messages=messages,
            llm=extraction_llm
        )
    except Exception as e:
        logger.warning(f"[save_memory] User store update failed: {e}")

    # ── 2. Write to semantic cache (only on cache miss) ──
    if not cache_hit and final_response:
        try:
            from rag.semantic_cache import get_semantic_cache
            cache = get_semantic_cache()
            if cache is not None:
                query = _get_last_user_message(state)
                # messages has the AI response appended already,
                # so the user query is second-to-last
                messages = state.get("messages", [])
                # Find the last HumanMessage
                for msg in reversed(messages):
                    if isinstance(msg, HumanMessage):
                        query = msg.content
                        break

                if query:
                    cache.put(
                        query=query,
                        response=final_response,
                        intent=intent,
                    )
                    logger.info(f"[save_memory] Cached response for: '{query[:60]}...'")
        except Exception as e:
            logger.warning(f"[save_memory] Cache write failed: {e}")

    logger.info("[save_memory] ✅ Memory saved")
    return {
        "metadata": {
            "user_id": user_id,
            "intent": intent,
            "cache_hit": cache_hit,
            "response_length": len(final_response),
        },
    }


# ══════════════════════════════════════════════════════════
# Terminal Nodes
# ══════════════════════════════════════════════════════════


def blocked_response_node(state: AgentState) -> dict[str, Any]:
    """Return a safe response when input was blocked by guardrails."""
    reason = state.get("guardrail_block_reason", "Unknown")
    logger.warning(f"━━━ [Node] blocked_response — Reason: {reason} ━━━")

    response = (
        "Xin lỗi, tôi không thể xử lý yêu cầu này. "
        "Vui lòng thử lại với câu hỏi khác về menu hoặc đặt bàn nhà hàng. 🙏"
    )
    return {
        "final_response": response,
        "messages": [AIMessage(content=response)],
        "metadata": {"blocked": True, "block_reason": reason},
    }


def polite_refusal_node(state: AgentState) -> dict[str, Any]:
    """Return a polite refusal for out-of-scope queries."""
    query = _get_last_user_message(state)
    logger.info(f"━━━ [Node] polite_refusal — Query: '{query[:60]}' ━━━")

    response = (
        "Xin lỗi, tôi là trợ lý nhà hàng và chỉ có thể hỗ trợ về:\n"
        "🍜 Menu và giá cả\n"
        "📋 Thông tin nguyên liệu, dị ứng\n"
        "📅 Đặt bàn\n"
        "ℹ️ Thông tin chung về nhà hàng\n\n"
        "Bạn có câu hỏi gì về nhà hàng không? 😊"
    )
    return {
        "final_response": response,
        "messages": [AIMessage(content=response)],
        "intent": "out_of_scope",
        "metadata": {"refused": True},
    }


def safe_fallback_node(state: AgentState) -> dict[str, Any]:
    """Fallback response when output guard blocks the generated response."""
    reason = state.get("guardrail_block_reason", "Unknown")
    logger.warning(f"━━━ [Node] safe_fallback — Reason: {reason} ━━━")

    response = (
        "Xin lỗi, tôi đang gặp sự cố khi tạo câu trả lời. "
        "Vui lòng thử lại sau hoặc liên hệ nhân viên nhà hàng "
        "qua hotline 1900 xxxx. 🙏"
    )
    return {
        "final_response": response,
        "messages": [AIMessage(content=response)],
        "metadata": {"fallback": True, "reason": reason},
    }
