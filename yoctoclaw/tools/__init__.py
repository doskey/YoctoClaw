from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class ToolDefinition:
    """Complete definition of a callable tool."""

    name: str
    description: str
    input_schema: dict[str, Any]  # JSON Schema (object type)
    handler: Callable[[dict[str, Any]], Awaitable[str]]  # async (input_data) -> str
    requires_confirmation: bool = False


class ToolRegistry:
    """Tool registry responsible for registering and dispatching tool execution."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, tool: ToolDefinition) -> None:
        """Register a tool; overwrites if the name already exists."""
        if tool.name in self._tools:
            logger.debug(f"Overwriting already-registered tool: {tool.name}")
        self._tools[tool.name] = tool

    def schemas(self) -> list[dict[str, Any]]:
        """Return the JSON Schema list for all tools (Anthropic format).

        Each element: {"name": ..., "description": ..., "input_schema": ...}
        """
        return [
            {
                "name": t.name,
                "description": t.description,
                "input_schema": t.input_schema,
            }
            for t in self._tools.values()
        ]

    async def execute(self, name: str, input_data: dict[str, Any]) -> str:
        """Look up and execute a tool by name.

        - If name does not exist: return an error string
        - If handler raises an exception: catch it and return an error string
        """
        tool = self._tools.get(name)
        if tool is None:
            logger.warning(f"Called unknown tool: {name}")
            return f"[Error] Unknown tool: {name}"

        try:
            return await tool.handler(input_data)
        except Exception as e:
            logger.error(f"Tool {name} raised an exception: {e}", exc_info=True)
            return f"[Error] {name}: {e}"


def register_builtin_tools(
    registry: ToolRegistry,
    working_directory: str,
    dangerous_commands: list[str],
    allowed_paths: list[str] | None,
) -> None:
    """Register the 5 built-in tools into the registry.

    Built-in tools: exec, read_file, write_file, edit_file, http_request
    """
    # Deferred import to avoid circular dependencies during module initialization
    from yoctoclaw.tools.exec_tool import create_exec_tool
    from yoctoclaw.tools.file_tools import (
        create_edit_file_tool,
        create_read_file_tool,
        create_write_file_tool,
    )
    from yoctoclaw.tools.http_tool import create_http_request_tool

    registry.register(create_exec_tool(working_directory, dangerous_commands))
    registry.register(create_read_file_tool(allowed_paths, working_directory))
    registry.register(create_write_file_tool(allowed_paths, working_directory))
    registry.register(create_edit_file_tool(allowed_paths, working_directory))
    registry.register(create_http_request_tool())

    logger.debug("Registered 5 built-in tools: exec, read_file, write_file, edit_file, http_request")
