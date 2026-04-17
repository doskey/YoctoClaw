from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TextEvent:
    """Text fragment output by the LLM"""

    content: str = ""


@dataclass
class ToolCallEvent:
    """Tool call initiated by the agent"""

    name: str = ""
    input: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolResultEvent:
    """Tool execution result"""

    content: str = ""


@dataclass
class DoneEvent:
    """Single conversation turn complete; carries newly added messages for the outer layer to persist."""

    new_messages: list[dict[str, Any]] = field(default_factory=list)


# Union type of events yielded by AgentLoop and consumed by the transport layer
Event = TextEvent | ToolCallEvent | ToolResultEvent | DoneEvent
