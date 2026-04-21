"""
tools/registry.py — Tool Registry
====================================

Centralized registry for all tools available to the F&B agent.

Responsibilities:
    - Register and manage all tools
    - Provide tools to the agent at initialization
    - Enable/disable tools dynamically
    - Execute tool calls from agent decisions
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.tools import BaseTool

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════
# Tool Registry
# ══════════════════════════════════════════════════════════


class ToolRegistry:
    """
    Central registry for agent tools.

    Provides a single source of truth for all available tools.
    The agent queries this registry to know what tools it can use.

    Example:
        registry = ToolRegistry()
        registry.register_defaults()
        agent = FnBAgent(tools=registry.get_tools())
    """

    def __init__(self) -> None:
        """Initialize empty tool registry."""
        self._tools: dict[str, BaseTool] = {}
        logger.info("ToolRegistry initialized")

    def register(self, tool: BaseTool) -> None:
        """
        Register a tool.

        Args:
            tool: LangChain BaseTool instance to register.
        """
        self._tools[tool.name] = tool
        logger.info(f"Registered tool: {tool.name}")

    def unregister(self, tool_name: str) -> None:
        """
        Remove a tool from the registry.

        Args:
            tool_name: Name of the tool to remove.
        """
        if tool_name in self._tools:
            del self._tools[tool_name]
            logger.info(f"Unregistered tool: {tool_name}")

    def get_tool(self, tool_name: str) -> BaseTool | None:
        """
        Get a specific tool by name.

        Args:
            tool_name: The tool's name.

        Returns:
            The tool instance, or None if not found.
        """
        return self._tools.get(tool_name)

    def get_tools(self) -> list[BaseTool]:
        """
        Get all registered tools.

        Returns:
            List of all registered BaseTool instances.
        """
        return list(self._tools.values())

    def get_tool_names(self) -> list[str]:
        """
        Get names of all registered tools.

        Returns:
            List of tool names.
        """
        return list(self._tools.keys())

    def register_defaults(self) -> None:
        """
        Register all default F&B tools.

        Default tools:
            - menu_rag_tool: Menu search via RAG
            - booking_tool: Table reservation
            - check_availability_tool: Check available slots
        """
        from tools.menu_rag_tool import menu_rag_tool
        from tools.booking_tool import booking_tool, check_availability_tool

        self.register(menu_rag_tool)
        self.register(booking_tool)
        self.register(check_availability_tool)

        logger.info(
            f"Registered {len(self._tools)} default tools: "
            f"{self.get_tool_names()}"
        )

    def execute(self, tool_name: str, tool_input: dict[str, Any]) -> str:
        """
        Execute a tool by name with given input.

        Args:
            tool_name: Name of the tool to execute.
            tool_input: Input arguments for the tool.

        Returns:
            Tool execution result as string.

        Raises:
            ValueError: If tool is not found in registry.
        """
        tool = self.get_tool(tool_name)
        if tool is None:
            raise ValueError(f"Tool '{tool_name}' not found in registry")

        logger.info(f"Executing tool: {tool_name} with input: {tool_input}")
        result = tool.invoke(tool_input)
        logger.info(f"Tool {tool_name} returned: {str(result)[:200]}...")
        return str(result)


# ══════════════════════════════════════════════════════════
# Singleton Access
# ══════════════════════════════════════════════════════════

_registry: ToolRegistry | None = None


def get_tool_registry() -> ToolRegistry:
    """
    Get the global tool registry (singleton).

    Returns:
        ToolRegistry: The global registry instance.
    """
    global _registry
    if _registry is None:
        _registry = ToolRegistry()
        _registry.register_defaults()
    return _registry
