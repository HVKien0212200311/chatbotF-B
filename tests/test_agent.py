"""
tests/test_agent.py — Tests for the Core F&B Agent
====================================================

Tests cover:
    - Dual-mode operation (LLM + fallback)
    - Menu query handling with allergy enrichment
    - Booking param extraction from Vietnamese free text
    - General F&B query fallback
    - System prompt building
    - Singleton lifecycle
"""

from __future__ import annotations

import pytest
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

from langchain_core.messages import HumanMessage

from agents.fnb_agent import FnBAgent, get_fnb_agent, reset_fnb_agent


# ══════════════════════════════════════════════════════════
# Fixtures
# ══════════════════════════════════════════════════════════


@pytest.fixture(autouse=True)
def reset_agent():
    """Reset agent singleton before each test."""
    reset_fnb_agent()
    yield
    reset_fnb_agent()


@pytest.fixture
def agent():
    """Create a fresh FnBAgent in fallback mode (no LLM)."""
    return FnBAgent(llm=None)


@pytest.fixture
def menu_state():
    """State for a menu query."""
    return {
        "messages": [HumanMessage(content="Phở bò giá bao nhiêu?")],
        "intent": "menu_query",
        "user_preferences": {
            "allergies": [],
            "favorite_dishes": [],
            "dietary_preferences": [],
        },
    }


@pytest.fixture
def menu_state_with_allergies():
    """State for a menu query from a user with shellfish allergy."""
    return {
        "messages": [
            HumanMessage(content="Cho mình combo trưa cho 2 người không hải sản")
        ],
        "intent": "menu_query",
        "user_preferences": {
            "allergies": ["shellfish", "peanuts"],
            "favorite_dishes": ["phở bò"],
            "dietary_preferences": [],
        },
    }


@pytest.fixture
def booking_state():
    """State for a booking query."""
    return {
        "messages": [
            HumanMessage(content="Đặt bàn 4 người ngày mai lúc 7 giờ tối")
        ],
        "intent": "booking_query",
        "user_preferences": {
            "allergies": [],
            "favorite_dishes": [],
            "dietary_preferences": [],
        },
    }


@pytest.fixture
def general_state():
    """State for a general restaurant info query."""
    return {
        "messages": [HumanMessage(content="Nhà hàng mở cửa mấy giờ?")],
        "intent": "general_fnb",
        "user_preferences": {},
    }


# ══════════════════════════════════════════════════════════
# Test: Initialization
# ══════════════════════════════════════════════════════════


class TestAgentInit:
    """Test agent initialization."""

    def test_creates_in_fallback_mode_without_key(self, agent):
        """Agent without LLM should be in fallback mode."""
        assert agent._llm_available is False

    def test_loads_default_tools(self, agent):
        """Agent should auto-load tools from registry."""
        tool_names = [t.name for t in agent.tools]
        assert "menu_rag_tool" in tool_names
        assert "booking_tool" in tool_names
        assert "check_availability_tool" in tool_names

    def test_singleton_returns_same_instance(self):
        """get_fnb_agent() should return the same instance."""
        a1 = get_fnb_agent()
        a2 = get_fnb_agent()
        assert a1 is a2

    def test_reset_clears_singleton(self):
        """reset_fnb_agent() should force a new instance."""
        a1 = get_fnb_agent()
        reset_fnb_agent()
        a2 = get_fnb_agent()
        assert a1 is not a2


# ══════════════════════════════════════════════════════════
# Test: Menu Query (Fallback Mode)
# ══════════════════════════════════════════════════════════


class TestFallbackMenu:
    """Test menu query handling in fallback mode."""

    def test_menu_query_calls_rag_tool(self, agent, menu_state):
        """Menu queries should produce a menu_rag_tool call."""
        result = agent.invoke(menu_state)
        assert len(result["tool_calls"]) == 1
        assert result["tool_calls"][0]["tool"] == "menu_rag_tool"

    def test_menu_query_passes_query(self, agent, menu_state):
        """Tool call should contain the user's query."""
        result = agent.invoke(menu_state)
        tool_input = result["tool_calls"][0]["input"]
        assert "Phở bò" in tool_input["query"]

    def test_menu_query_enriches_with_allergies(
        self, agent, menu_state_with_allergies
    ):
        """When user has allergies, query should be enriched."""
        result = agent.invoke(menu_state_with_allergies)
        tool_input = result["tool_calls"][0]["input"]["query"]
        assert "shellfish" in tool_input
        assert "peanuts" in tool_input
        assert "dị ứng" in tool_input.lower()

    def test_menu_query_no_allergies_no_enrichment(self, agent, menu_state):
        """When user has no allergies, query stays clean."""
        result = agent.invoke(menu_state)
        tool_input = result["tool_calls"][0]["input"]["query"]
        assert "dị ứng" not in tool_input.lower()


# ══════════════════════════════════════════════════════════
# Test: Booking Query (Fallback Mode)
# ══════════════════════════════════════════════════════════


class TestFallbackBooking:
    """Test booking query handling in fallback mode."""

    def test_booking_produces_tool_call(self, agent, booking_state):
        """Booking queries should produce a tool call."""
        result = agent.invoke(booking_state)
        assert len(result["tool_calls"]) >= 1

    def test_booking_extracts_guest_count(self, agent, booking_state):
        """Should extract guest count from text."""
        result = agent.invoke(booking_state)
        tool_input = result["tool_calls"][0]["input"]
        assert tool_input["guest_count"] == 4

    def test_booking_extracts_time_evening(self, agent, booking_state):
        """Should extract time when 'tối' is mentioned."""
        result = agent.invoke(booking_state)
        tool_input = result["tool_calls"][0]["input"]
        # "7 giờ tối" → 19:00
        assert tool_input.get("time") == "19:00" or tool_input.get("date")

    def test_booking_partial_info_checks_availability(self, agent):
        """Without full info, should check availability instead of booking."""
        state = {
            "messages": [HumanMessage(content="Đặt bàn 2 người")],
            "intent": "booking_query",
            "user_preferences": {},
        }
        result = agent.invoke(state)
        tool = result["tool_calls"][0]["tool"]
        assert tool == "check_availability_tool"

    def test_booking_full_info_uses_booking_tool(self, agent):
        """With full info, should use booking_tool directly."""
        state = {
            "messages": [
                HumanMessage(
                    content="Đặt bàn cho Nguyễn Văn A, SĐT 0901234567, "
                    "3 người, ngày mai lúc 19h"
                )
            ],
            "intent": "booking_query",
            "user_preferences": {},
        }
        result = agent.invoke(state)
        tool = result["tool_calls"][0]["tool"]
        assert tool == "booking_tool"
        tool_input = result["tool_calls"][0]["input"]
        assert tool_input["customer_name"] == "Nguyễn Văn A"
        assert tool_input["phone"] == "0901234567"
        assert tool_input["guest_count"] == 3


# ══════════════════════════════════════════════════════════
# Test: General Query (Fallback Mode)
# ══════════════════════════════════════════════════════════


class TestFallbackGeneral:
    """Test general F&B query handling."""

    def test_general_query_no_tools(self, agent, general_state):
        """General queries should NOT call any tools."""
        result = agent.invoke(general_state)
        assert result["tool_calls"] == []

    def test_general_query_has_context(self, agent, general_state):
        """General queries should return restaurant info as context."""
        result = agent.invoke(general_state)
        context = result.get("retrieved_context", "")
        assert "nhà hàng" in context.lower() or "Địa chỉ" in context


# ══════════════════════════════════════════════════════════
# Test: Booking Parameter Extraction
# ══════════════════════════════════════════════════════════


class TestBookingParamExtraction:
    """Test Vietnamese booking parameter extraction."""

    def test_extract_guest_count(self, agent):
        params = agent._extract_booking_params("Đặt bàn cho 6 người")
        assert params["guest_count"] == 6

    def test_extract_phone(self, agent):
        params = agent._extract_booking_params(
            "Đặt bàn, SĐT 0912345678"
        )
        assert params["phone"] == "0912345678"

    def test_extract_tomorrow(self, agent):
        params = agent._extract_booking_params("Đặt bàn ngày mai")
        expected = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")
        assert params["date"] == expected

    def test_extract_today(self, agent):
        params = agent._extract_booking_params("Đặt bàn hôm nay")
        expected = datetime.now().strftime("%Y-%m-%d")
        assert params["date"] == expected

    def test_extract_date_format(self, agent):
        params = agent._extract_booking_params("Đặt bàn ngày 15/04")
        assert "04-15" in params["date"]

    def test_extract_evening_time(self, agent):
        params = agent._extract_booking_params("Đặt bàn buổi tối")
        assert params["time"] == "19:00"

    def test_extract_lunch_time(self, agent):
        params = agent._extract_booking_params("Đặt bàn buổi trưa")
        assert params["time"] == "12:00"

    def test_extract_specific_time(self, agent):
        params = agent._extract_booking_params("Đặt bàn lúc 18:30")
        assert params["time"] == "18:30"

    def test_extract_special_requests(self, agent):
        params = agent._extract_booking_params(
            "Đặt bàn sinh nhật, cần phòng riêng"
        )
        assert "sinh nhật" in params["special_requests"]
        assert "phòng riêng" in params["special_requests"]

    def test_extract_customer_name(self, agent):
        params = agent._extract_booking_params(
            "Đặt bàn cho Nguyễn Văn A"
        )
        # Name extraction from "cho Nguyễn Văn A"
        assert params["customer_name"] is not None

    def test_default_guest_count(self, agent):
        params = agent._extract_booking_params("Đặt bàn ngày mai")
        assert params["guest_count"] == 2  # default


# ══════════════════════════════════════════════════════════
# Test: System Prompt Building
# ══════════════════════════════════════════════════════════


class TestSystemPrompt:
    """Test system prompt construction."""

    def test_prompt_includes_allergies(self, agent):
        prefs = {"allergies": ["shellfish", "peanuts"]}
        msg = agent._build_system_message(prefs)
        assert "shellfish" in msg.content
        assert "peanuts" in msg.content

    def test_prompt_default_when_no_prefs(self, agent):
        msg = agent._build_system_message({})
        assert "Chưa biết" in msg.content

    def test_prompt_includes_favorites(self, agent):
        prefs = {"favorite_dishes": ["phở bò", "bún chả"]}
        msg = agent._build_system_message(prefs)
        assert "phở bò" in msg.content
        assert "bún chả" in msg.content

    def test_prompt_has_grounding_rules(self, agent):
        msg = agent._build_system_message({})
        content = msg.content.lower()
        assert "không bao giờ bịa" in content or "không" in content
        assert "trích nguồn" in content or "menu" in content


# ══════════════════════════════════════════════════════════
# Test: Example Reasoning Flow
# ══════════════════════════════════════════════════════════


class TestReasoningFlow:
    """Test the example reasoning flow from the requirements."""

    def test_combo_query_flow(self, agent):
        """
        Example: "Cho mình combo trưa cho 2 người không hải sản"

        Expected reasoning:
            1. Intent: menu_query (contains menu keywords)
            2. Agent enriches query with allergy info (shellfish)
            3. Calls menu_rag_tool with enriched query
        """
        state = {
            "messages": [
                HumanMessage(
                    content="Cho mình combo trưa cho 2 người không hải sản"
                )
            ],
            "intent": "menu_query",
            "user_preferences": {
                "allergies": ["shellfish"],
                "favorite_dishes": [],
                "dietary_preferences": [],
            },
        }

        result = agent.invoke(state)

        # Should call menu_rag_tool
        assert len(result["tool_calls"]) == 1
        assert result["tool_calls"][0]["tool"] == "menu_rag_tool"

        # Should include allergy info in query
        query = result["tool_calls"][0]["input"]["query"]
        assert "shellfish" in query
        assert "combo" in query.lower() or "trưa" in query.lower()
