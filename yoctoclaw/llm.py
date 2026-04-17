from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from typing import Any

import anthropic
import openai

logger = logging.getLogger(__name__)

# Maximum number of retries (rate limit / server-side 5xx)
_MAX_RETRIES = 3
# API call timeout in seconds
_TIMEOUT_SECONDS = 60.0


@dataclass
class ContentBlock:
    """Unified content block, provider-agnostic"""

    type: str  # "text" | "tool_use"
    text: str = ""  # present when type=="text"
    id: str = ""  # present when type=="tool_use"
    name: str = ""  # present when type=="tool_use"
    input: dict[str, Any] = field(default_factory=dict)  # present when type=="tool_use"


@dataclass
class Message:
    """Unified LLM response"""

    content: list[ContentBlock]
    stop_reason: str = ""  # "end_turn" | "tool_use" | "max_tokens"


def _convert_tools_to_openai(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert Anthropic tool schema to OpenAI function calling format.

    Input format (Anthropic):
        {"name": "exec", "description": "...", "input_schema": {...}}
    Output format (OpenAI):
        {"type": "function", "function": {"name": "exec", "description": "...", ...}}
    """
    result: list[dict[str, Any]] = []
    for tool in tools:
        result.append(
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "parameters": tool.get("input_schema", {}),
                },
            }
        )
    return result


def _convert_messages_to_openai(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert internal unified format (Anthropic-style) to OpenAI chat completion message format.

    Two special cases to handle:
    1. tool_use content blocks in assistant messages → OpenAI tool_calls format
    2. tool_result content blocks in user messages → standalone {"role": "tool", ...} messages
    """
    result: list[dict[str, Any]] = []

    for msg in messages:
        role: str = msg["role"]
        content = msg["content"]

        # content may be a string (plain text) or a list (mixed blocks)
        if isinstance(content, str):
            result.append({"role": role, "content": content})
            continue

        if role == "assistant":
            # Separate text blocks and tool_use blocks
            text_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []

            for block in content:
                if isinstance(block, dict):
                    if block.get("type") == "text":
                        text_parts.append(block.get("text", ""))
                    elif block.get("type") == "tool_use":
                        tool_calls.append(
                            {
                                "id": block["id"],
                                "type": "function",
                                "function": {
                                    "name": block["name"],
                                    # OpenAI requires arguments as a JSON string
                                    "arguments": json.dumps(block.get("input", {})),
                                },
                            }
                        )

            oai_msg: dict[str, Any] = {"role": "assistant"}
            if text_parts:
                oai_msg["content"] = "".join(text_parts)
            else:
                oai_msg["content"] = None
            if tool_calls:
                oai_msg["tool_calls"] = tool_calls
            result.append(oai_msg)

        elif role == "user":
            # Distinguish between regular user messages and tool_result messages
            # tool_result must be split into standalone {"role": "tool", ...} messages
            plain_blocks: list[dict[str, Any]] = []
            tool_results: list[dict[str, Any]] = []

            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    tool_results.append(
                        {
                            "role": "tool",
                            "tool_call_id": block["tool_use_id"],
                            "content": block.get("content", ""),
                        }
                    )
                else:
                    plain_blocks.append(block)

            if plain_blocks:
                # Regular user content, concatenated as text
                text = " ".join(
                    b.get("text", "") if isinstance(b, dict) else str(b)
                    for b in plain_blocks
                )
                result.append({"role": "user", "content": text})

            result.extend(tool_results)

        else:
            # system messages should not appear in the messages list (passed separately); pass through
            result.append({"role": role, "content": content})

    return result


class LLMClient:
    """Unified LLM client supporting both Anthropic and OpenAI providers."""

    def __init__(self, provider: str, api_key: str, model: str) -> None:
        """Initialize the corresponding SDK client based on the provider.

        Args:
            provider: "anthropic" or "openai"
            api_key:  API key for the corresponding provider
            model:    Model name
        """
        self.provider = provider
        self.model = model

        if provider == "anthropic":
            self._anthropic: anthropic.AsyncAnthropic = anthropic.AsyncAnthropic(
                api_key=api_key,
                timeout=_TIMEOUT_SECONDS,
            )
        elif provider == "openai":
            self._openai: openai.AsyncOpenAI = openai.AsyncOpenAI(
                api_key=api_key,
                timeout=_TIMEOUT_SECONDS,
            )
        else:
            raise ValueError(f"Unsupported provider: {provider}. Valid options: anthropic / openai")

    async def create_message(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int = 4096,
        stream: bool = True,
    ) -> Message:
        """Call the LLM API and return a unified Message.

        Args:
            system:     System prompt
            messages:   Conversation history (Anthropic unified format)
            tools:      Tool list (Anthropic schema format)
            max_tokens: Maximum output token count
            stream:     Whether to stream (ignored for now in MVP; always non-streaming)

        Returns:
            A unified Message object

        Raises:
            TimeoutError:  Request timed out (60 seconds)
            RuntimeError:  Still failing after retries are exhausted
        """
        if self.provider == "anthropic":
            return await self._create_anthropic(system, messages, tools, max_tokens)
        else:
            return await self._create_openai(system, messages, tools, max_tokens)

    async def _retry(
        self,
        operation: Callable[[], Coroutine[Any, Any, Any]],
        provider_name: str,
        retryable_exceptions: tuple[type[Exception], ...],
    ) -> Any:
        """Generic retry helper with exponential backoff.

        Args:
            operation:             Zero-argument async callable that performs the actual API call
            provider_name:         Provider name, used in log and error messages
            retryable_exceptions:  Exception types that trigger a retry (rate limit / 5xx, etc.)

        Returns:
            Return value of operation()

        Raises:
            RuntimeError:  Still failing after retries are exhausted
            TimeoutError:  Request timed out; re-raised immediately without retry
        """
        for attempt in range(_MAX_RETRIES):
            try:
                return await operation()
            except retryable_exceptions as exc:
                # RateLimitError (429) always retries; other APIStatusError only retries on 5xx, raises on 4xx
                if hasattr(exc, "status_code") and exc.status_code < 500 and exc.status_code != 429:
                    raise
                wait = 2 ** attempt
                logger.warning(
                    f"{provider_name} request failed (attempt {attempt + 1}), retrying in {wait}s: {exc}"
                )
                if attempt == _MAX_RETRIES - 1:
                    raise RuntimeError(f"{provider_name} API retries exhausted") from exc
                await asyncio.sleep(wait)
            except TimeoutError:
                raise
        # Should not reach here; defensive fallback
        raise RuntimeError(f"{provider_name} _retry logic error")

    async def _create_anthropic(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int,
    ) -> Message:
        """Anthropic provider implementation."""
        response = await self._retry(
            operation=lambda: self._anthropic.messages.create(
                model=self.model,
                system=system,
                messages=messages,  # type: ignore[arg-type]
                tools=tools,  # type: ignore[arg-type]
                max_tokens=max_tokens,
            ),
            provider_name="Anthropic",
            retryable_exceptions=(anthropic.RateLimitError, anthropic.APIStatusError),
        )

        # Map Anthropic response to unified format
        blocks: list[ContentBlock] = []
        for block in response.content:
            if block.type == "text":
                blocks.append(ContentBlock(type="text", text=block.text))
            elif block.type == "tool_use":
                blocks.append(
                    ContentBlock(
                        type="tool_use",
                        id=block.id,
                        name=block.name,
                        input=dict(block.input),
                    )
                )

        # Normalize stop_reason: end_turn / tool_use / max_tokens
        stop_reason = str(response.stop_reason) if response.stop_reason else "end_turn"

        return Message(content=blocks, stop_reason=stop_reason)

    async def _create_openai(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int,
    ) -> Message:
        """OpenAI provider implementation."""
        # Build OpenAI-format message list: system goes first
        oai_messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        oai_messages.extend(_convert_messages_to_openai(messages))
        oai_tools = _convert_tools_to_openai(tools) if tools else []

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": oai_messages,
            "max_tokens": max_tokens,
        }
        if oai_tools:
            kwargs["tools"] = oai_tools

        response = await self._retry(
            operation=lambda: self._openai.chat.completions.create(**kwargs),
            provider_name="OpenAI",
            retryable_exceptions=(openai.RateLimitError, openai.APIStatusError),
        )

        choice = response.choices[0]
        finish_reason = choice.finish_reason or "stop"

        # Map finish_reason to unified format
        stop_reason_map = {
            "stop": "end_turn",
            "tool_calls": "tool_use",
            "length": "max_tokens",
        }
        stop_reason = stop_reason_map.get(finish_reason, finish_reason)

        # Map OpenAI response to unified ContentBlock
        blocks: list[ContentBlock] = []
        msg = choice.message

        if msg.content:
            blocks.append(ContentBlock(type="text", text=msg.content))

        if msg.tool_calls:
            for tc in msg.tool_calls:
                try:
                    parsed_input: dict[str, Any] = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    logger.warning(
                        f"Failed to parse tool_call arguments: {tc.function.arguments!r}"
                    )
                    parsed_input = {}
                blocks.append(
                    ContentBlock(
                        type="tool_use",
                        id=tc.id,
                        name=tc.function.name,
                        input=parsed_input,
                    )
                )

        return Message(content=blocks, stop_reason=stop_reason)

    def count_tokens(self, messages: list[dict[str, Any]]) -> int:
        """Estimate token count for context window management.

        Anthropic provider uses string length divided by 4 as an approximation (SDK sync interface limitation).
        OpenAI provider uses the same approximation.
        Both are conservative estimates; actual token counts may differ slightly.
        """
        return len(str(messages)) // 4
