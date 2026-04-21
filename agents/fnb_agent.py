"""
agents/fnb_agent.py — Core F&B Agent (ReAct)
==============================================

The central reasoning agent for the F&B chatbot.
Uses the ReAct (Reasoning + Acting) pattern to:
    1. Analyze user queries
    2. Decide which tools to call
    3. Process tool results
    4. Generate grounded responses

Architecture:
    - DUAL-MODE OPERATION:
      • LLM mode:  When OPENAI_API_KEY is set → full ReAct via ChatOpenAI.bind_tools()
      • Fallback:  When no key → smart rule-based routing with regex extraction
    - Allergy-aware: Always injects user allergies into tool context
    - Grounded: Never fabricates menu items; all answers cite retrieved sources

Dependencies:
    - tools.registry for available tools
    - agents.prompts for prompt templates
    - app.config for LLM configuration
"""

from __future__ import annotations

import logging
import re
import uuid
import json
from datetime import datetime, timedelta
from typing import Any, Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool

from agents.prompts import FNB_AGENT_SYSTEM_PROMPT, BOOKING_EXTRACTION_PROMPT

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════
# F&B Agent
# ══════════════════════════════════════════════════════════


class FnBAgent:
    """
    Core F&B Agent using ReAct reasoning pattern.

    Operates in two modes:
        1. LLM mode (OPENAI_API_KEY set):
           - Uses ChatOpenAI with .bind_tools() for native tool calling
           - LLM decides which tools to call and synthesizes answers
        2. Fallback mode (no API key):
           - Smart rule-based routing with regex param extraction
           - Template-based response generation

    Example:
        agent = get_fnb_agent()
        result = agent.invoke(state)
        # result = {"tool_calls": [...], ...} or {"final_response": "...", ...}
    """

    def __init__(
        self,
        llm: Any = None,
        tools: Optional[list[BaseTool]] = None,
    ) -> None:
        """
        Initialize the F&B Agent.

        Args:
            llm: Language model instance. If None, attempts to create from config.
            tools: List of tools available to the agent.
        """
        self.tools = tools or self._load_default_tools()
        self.llm = llm or self._create_default_llm()
        self.system_prompt = FNB_AGENT_SYSTEM_PROMPT
        self._llm_available = self.llm is not None

        # Bind tools to LLM if available
        if self._llm_available and self.tools:
            try:
                self.llm_with_tools = self.llm.bind_tools(self.tools)
            except Exception as e:
                logger.warning(f"Failed to bind tools to LLM: {e}")
                self.llm_with_tools = self.llm
        else:
            self.llm_with_tools = self.llm

        mode = "LLM (ReAct)" if self._llm_available else "Rule-based Fallback"
        logger.info(
            f"FnBAgent initialized — Mode: {mode}, "
            f"Tools: {[t.name for t in self.tools]}"
        )

    # ──────────────────────────────────────────────────────
    # Initialization helpers
    # ──────────────────────────────────────────────────────

    def _load_default_tools(self) -> list[BaseTool]:
        """Load default tools from the ToolRegistry."""
        try:
            from tools.registry import get_tool_registry
            registry = get_tool_registry()
            return registry.get_tools()
        except Exception as e:
            logger.warning(f"Could not load default tools: {e}")
            return []

    def _create_default_llm(self) -> Any:
        """
        Create default LLM from application config.

        Returns:
            ChatOpenAI instance if API key is configured, else None.
        """
        try:
            from app.config import get_settings
            settings = get_settings()

            if not settings.openai_api_key:
                logger.info(
                    "No OPENAI_API_KEY configured — "
                    "agent will use rule-based fallback mode"
                )
                return None

            from langchain_openai import ChatOpenAI
            llm = ChatOpenAI(
                model=settings.openai_model,
                temperature=0.3,
                api_key=settings.openai_api_key,
            )
            logger.info(f"LLM initialized: {settings.openai_model}")
            return llm
        except ImportError:
            logger.warning(
                "langchain-openai not installed — "
                "agent will use rule-based fallback mode"
            )
            return None
        except Exception as e:
            logger.warning(f"LLM initialization failed: {e}")
            return None

    # ══════════════════════════════════════════════════════════
    # Main Invoke (entry point)
    # ══════════════════════════════════════════════════════════

    def invoke(self, state: dict[str, Any]) -> dict[str, Any]:
        """
        Run the agent's reasoning loop.

        Dispatches to LLM-based ReAct or rule-based fallback
        depending on LLM availability.

        Args:
            state: Current AgentState from the workflow.

        Returns:
            Partial state update with tool_calls and/or context.
        """
        if self._llm_available:
            return self._llm_invoke(state)
        return self._fallback_invoke(state)

    async def ainvoke(self, state: dict[str, Any]) -> dict[str, Any]:
        """
        Async version of invoke.

        Args:
            state: Current AgentState from the workflow.

        Returns:
            Partial state update with reasoning results.
        """
        if self._llm_available:
            return await self._allm_invoke(state)
        return self._fallback_invoke(state)

    # ══════════════════════════════════════════════════════════
    # LLM Mode — Full ReAct
    # ══════════════════════════════════════════════════════════

    def _llm_invoke(self, state: dict[str, Any]) -> dict[str, Any]:
        """
        LLM-based ReAct reasoning.

        Flow:
            1. Build system message with user preferences
            2. Invoke LLM with bound tools
            3. If LLM returns tool_calls → package them for tool_executor
            4. If LLM returns content → it's the final answer

        Returns:
            Partial state update.
        """
        logger.info("[FnBAgent] LLM ReAct invoke")

        messages = list(state.get("messages", []))
        preferences = state.get("user_preferences", {})

        # Build system message with user context
        system_msg = self._build_system_message(preferences)
        full_messages = [system_msg] + messages

        try:
            response = self.llm_with_tools.invoke(full_messages)

            # LLM wants to call tools
            if hasattr(response, "tool_calls") and response.tool_calls:
                tool_calls = []
                for tc in response.tool_calls:
                    tool_calls.append({
                        "tool": tc["name"],
                        "input": tc["args"],
                    })
                logger.info(
                    f"[FnBAgent] LLM decided to call tools: "
                    f"{[tc['tool'] for tc in tool_calls]}"
                )
                return {
                    "tool_calls": tool_calls,
                    "messages": [response],
                }

            # LLM answered directly (no tool needed)
            logger.info("[FnBAgent] LLM answered directly")
            return {
                "tool_calls": [],
                "retrieved_context": response.content,
                "messages": [response],
            }

        except Exception as e:
            logger.error(f"[FnBAgent] LLM invocation failed: {e}")
            # Fall back to rule-based mode on error
            return self._fallback_invoke(state)

    async def _allm_invoke(self, state: dict[str, Any]) -> dict[str, Any]:
        """Async LLM-based ReAct reasoning."""
        logger.info("[FnBAgent] LLM ReAct async invoke")

        messages = list(state.get("messages", []))
        preferences = state.get("user_preferences", {})

        system_msg = self._build_system_message(preferences)
        full_messages = [system_msg] + messages

        try:
            response = await self.llm_with_tools.ainvoke(full_messages)

            if hasattr(response, "tool_calls") and response.tool_calls:
                tool_calls = []
                for tc in response.tool_calls:
                    tool_calls.append({
                        "tool": tc["name"],
                        "input": tc["args"],
                    })
                return {
                    "tool_calls": tool_calls,
                    "messages": [response],
                }

            return {
                "tool_calls": [],
                "retrieved_context": response.content,
                "messages": [response],
            }

        except Exception as e:
            logger.error(f"[FnBAgent] Async LLM invocation failed: {e}")
            return self._fallback_invoke(state)

    # ══════════════════════════════════════════════════════════
    # Rule-Based Fallback Mode
    # ══════════════════════════════════════════════════════════

    def _fallback_invoke(self, state: dict[str, Any]) -> dict[str, Any]:
        """
        Rule-based reasoning fallback when LLM is unavailable.

        Strategy:
            - menu_query  → menu_rag_tool with enriched query
            - booking_query → extract params from text, call booking tool
            - general_fnb → return canned restaurant info
        """
        logger.info("[FnBAgent] Fallback (rule-based) invoke")

        query = self._get_query(state)
        intent = state.get("intent", "general_fnb")
        preferences = state.get("user_preferences", {})

        if intent == "menu_query":
            return self._fallback_menu(query, preferences)
        elif intent == "booking_query":
            return self._fallback_booking(query, preferences)
        elif intent == "general_fnb":
            return self._fallback_general(query)
        else:
            return {"tool_calls": [], "retrieved_context": None}

    def _fallback_menu(
        self, query: str, preferences: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Fallback menu query handling.

        Enriches query with allergy context and dispatches to RAG tool.
        """
        allergies = preferences.get("allergies", [])
        enriched_query = query

        if allergies:
            allergy_str = ", ".join(allergies)
            enriched_query = f"{query} (Lưu ý dị ứng: {allergy_str})"
            logger.info(
                f"[FnBAgent] Enriched query with allergies: {allergy_str}"
            )

        call_id = f"fallback_{uuid.uuid4().hex[:8]}"
        tool_call = {
            "id": call_id,
            "tool": "menu_rag_tool",
            "input": {"query": enriched_query},
        }
        
        return {
            "tool_calls": [tool_call],
            "messages": [AIMessage(content="", tool_calls=[{
                "id": call_id,
                "name": "menu_rag_tool",
                "args": {"query": enriched_query}
            }])],
        }

    def _fallback_booking(
        self, query: str, preferences: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Fallback booking query handling with proper Tool Call ID alignment.
        """
        params = self._extract_booking_params(query)
        logger.info(f"[FnBAgent] Extracted booking params: {params}")

        # Add allergy info to special requests if available
        allergies = preferences.get("allergies", [])
        if allergies and not params.get("special_requests"):
            params["special_requests"] = f"Dị ứng: {', '.join(allergies)}"

        call_id = f"fallback_{uuid.uuid4().hex[:8]}"
        has_full_info = all([
            params.get("customer_name"),
            params.get("phone"),
            params.get("date"),
            params.get("time"),
        ])

        if has_full_info:
            tool_name = "booking_tool"
            tool_input = {
                "customer_name": params["customer_name"],
                "phone": params["phone"],
                "date": params["date"],
                "time": params["time"],
                "guest_count": params.get("guest_count", 2),
                "special_requests": params.get("special_requests", ""),
            }
        else:
            tool_name = "check_availability_tool"
            tool_input = {
                "date": params.get("date", (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")),
                "guest_count": params.get("guest_count", 2),
            }

        return {
            "tool_calls": [{"id": call_id, "tool": tool_name, "input": tool_input}],
            "messages": [AIMessage(content="", tool_calls=[{
                "id": call_id,
                "name": tool_name,
                "args": tool_input
            }])],
        }

    def _fallback_general(self, query: str) -> dict[str, Any]:
        """Fallback for general F&B info — returns canned restaurant knowledge."""
        general_info = (
            "Thông tin nhà hàng:\n"
            "📍 Địa chỉ: 123 Nguyễn Huệ, Quận 1, TP.HCM\n"
            "🕐 Giờ mở cửa: 10:00 - 22:00 hàng ngày\n"
            "📞 Hotline: 1900 xxxx\n"
            "🅿️ Có bãi đậu xe miễn phí\n"
            "📶 WiFi miễn phí\n"
            "💳 Chấp nhận tiền mặt, thẻ, chuyển khoản\n"
            "🛵 Giao hàng qua GrabFood, ShopeeFood"
        )
        return {
            "tool_calls": [],
            "retrieved_context": general_info,
        }

    # ══════════════════════════════════════════════════════════
    # Booking Param Extraction (regex-based)
    # ══════════════════════════════════════════════════════════

    def _extract_booking_params(self, query: str) -> dict[str, Any]:
        """
        Extract booking parameters from Vietnamese free text.

        Handles patterns like:
            "Đặt bàn 4 người ngày mai lúc 7 giờ tối"
            "Đặt bàn cho 2 người tối thứ 7"
            "Booking cho Nguyễn Văn A, SĐT 0901234567, 3 người, 20/04 lúc 19h"

        Returns:
            Dict with extracted params (some may be None).
        """
        query_lower = query.lower()
        params: dict[str, Any] = {
            "customer_name": None,
            "phone": None,
            "date": None,
            "time": None,
            "guest_count": 2,  # default
            "special_requests": "",
        }

        # ── Guest count ──
        # "4 người", "cho 2 người", "nhóm 6 người"
        guest_match = re.search(
            r"(\d+)\s*(?:người|khách|ngư[oờ]i)", query_lower
        )
        if guest_match:
            params["guest_count"] = int(guest_match.group(1))

        # ── Phone number ──
        phone_match = re.search(r"(0\d{9,10})", query)
        if phone_match:
            params["phone"] = phone_match.group(1)

        # ── Date extraction ──
        today = datetime.now()

        if "hôm nay" in query_lower:
            params["date"] = today.strftime("%Y-%m-%d")
        elif "ngày mai" in query_lower:
            params["date"] = (today + timedelta(days=1)).strftime("%Y-%m-%d")
        elif "ngày kia" in query_lower or "ngày mốt" in query_lower:
            params["date"] = (today + timedelta(days=2)).strftime("%Y-%m-%d")
        else:
            # Try DD/MM or DD-MM format
            date_match = re.search(
                r"(\d{1,2})[/\-](\d{1,2})(?:[/\-](\d{2,4}))?", query
            )
            if date_match:
                day = int(date_match.group(1))
                month = int(date_match.group(2))
                year = (
                    int(date_match.group(3))
                    if date_match.group(3)
                    else today.year
                )
                if year < 100:
                    year += 2000
                try:
                    params["date"] = datetime(year, month, day).strftime(
                        "%Y-%m-%d"
                    )
                except ValueError:
                    pass

            # Day of week: "thứ 2" → "thứ 7", "chủ nhật"
            weekday_map = {
                "thứ 2": 0, "thứ hai": 0,
                "thứ 3": 1, "thứ ba": 1,
                "thứ 4": 2, "thứ tư": 2,
                "thứ 5": 3, "thứ năm": 3,
                "thứ 6": 4, "thứ sáu": 4,
                "thứ 7": 5, "thứ bảy": 5, "thứ bẩy": 5,
                "chủ nhật": 6, "cn": 6,
            }
            for day_name, weekday_num in weekday_map.items():
                if day_name in query_lower:
                    days_ahead = weekday_num - today.weekday()
                    if days_ahead <= 0:
                        days_ahead += 7
                    params["date"] = (
                        today + timedelta(days=days_ahead)
                    ).strftime("%Y-%m-%d")
                    break

        # ── Time extraction ──
        # "lúc 7 giờ", "19h", "7:30", "19:00"
        time_match = re.search(
            r"(?:lúc\s*)?(\d{1,2})\s*(?:[:hg]|giờ)\s*(\d{0,2})", query_lower
        )
        if time_match:
            hour = int(time_match.group(1))
            minute = int(time_match.group(2)) if time_match.group(2) else 0
            # Auto-adjust: if hour < 10 and context suggests evening
            if hour < 10 and any(
                kw in query_lower for kw in ["tối", "chiều", "dinner"]
            ):
                hour += 12
            params["time"] = f"{hour:02d}:{minute:02d}"
        else:
            # Keywords for time-of-day
            if "tối" in query_lower or "dinner" in query_lower:
                params["time"] = "19:00"
            elif "trưa" in query_lower or "lunch" in query_lower:
                params["time"] = "12:00"
            elif "sáng" in query_lower:
                params["time"] = "10:00"

        # ── Customer name (look for patterns like "tên ...", "cho ...") ──
        name_match = re.search(
            r"(?:tên|name|cho)\s+([A-ZÀ-Ỹ][a-zà-ỹ]*(?:\s+[A-ZÀ-Ỹ][a-zà-ỹ]*)*)",
            query,
        )
        if name_match:
            params["customer_name"] = name_match.group(1)

        # ── Special requests ──
        special_keywords = [
            "sinh nhật", "birthday", "kỷ niệm", "anniversary",
            "dị ứng", "allergy", "không ăn", "kiêng",
            "trẻ em", "baby chair", "ghế trẻ em",
            "bàn ngoài trời", "outdoor", "view",
            "phòng riêng", "private",
        ]
        found_specials = [
            kw for kw in special_keywords if kw in query_lower
        ]
        if found_specials:
            params["special_requests"] = ", ".join(found_specials)

        return params

    # ══════════════════════════════════════════════════════════
    # Helpers
    # ══════════════════════════════════════════════════════════

    def _build_system_message(
        self, preferences: dict[str, Any]
    ) -> SystemMessage:
        """
        Build the system message with user context injected.

        Args:
            preferences: User preferences (allergies, favorites, etc.)

        Returns:
            SystemMessage with populated template.
        """
        prompt = self.system_prompt.format(
            user_allergies=(
                ", ".join(preferences.get("allergies", []))
                or "Chưa biết"
            ),
            user_favorites=(
                ", ".join(preferences.get("favorite_dishes", []))
                or "Chưa biết"
            ),
            user_dietary=(
                ", ".join(preferences.get("dietary_preferences", []))
                or "Không có"
            ),
        )
        return SystemMessage(content=prompt)

    def _get_query(self, state: dict[str, Any]) -> str:
        """Extract the latest user message from state."""
        messages = state.get("messages", [])
        if not messages:
            return ""
        last = messages[-1]
        return last.content if hasattr(last, "content") else str(last)

    def _format_tools_description(self) -> str:
        """Format tool descriptions for prompt context."""
        if not self.tools:
            return "Không có tool nào."

        descriptions = []
        for tool in self.tools:
            descriptions.append(f"- **{tool.name}**: {tool.description}")
        return "\n".join(descriptions)


# ══════════════════════════════════════════════════════════
# Singleton Access
# ══════════════════════════════════════════════════════════

_agent_instance: FnBAgent | None = None


def get_fnb_agent() -> FnBAgent:
    """
    Get the global FnBAgent singleton.

    Returns:
        FnBAgent: The shared agent instance.
    """
    global _agent_instance
    if _agent_instance is None:
        _agent_instance = FnBAgent()
    return _agent_instance


def reset_fnb_agent() -> None:
    """Reset the global agent (useful for testing)."""
    global _agent_instance
    _agent_instance = None
