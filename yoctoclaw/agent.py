from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from typing import Any

from .config import Config
from .events import DoneEvent, Event, TextEvent, ToolCallEvent, ToolResultEvent
from .llm import ContentBlock, LLMClient
from .memory import MemoryStore
from .prompt import PromptAssembler
from .tools import ToolRegistry

logger = logging.getLogger(__name__)


def _block_to_dict(block: ContentBlock) -> dict[str, Any]:
    """Convert a ContentBlock dataclass to the dict format required by the API message."""
    if block.type == "text":
        return {"type": "text", "text": block.text}
    # tool_use
    return {
        "type": "tool_use",
        "id": block.id,
        "name": block.name,
        "input": block.input,
    }


class AgentLoop:
    """Core agent loop: drives LLM + Tool interactions and emits an event stream."""

    def __init__(
        self,
        assembler: PromptAssembler,
        llm: LLMClient,
        tool_registry: ToolRegistry,
        memory: MemoryStore,
        config: Config,
    ) -> None:
        """Initialize AgentLoop.

        Args:
            assembler:     Responsible for assembling the system prompt and message list
            llm:           LLM client (Anthropic / OpenAI)
            tool_registry: Tool registry providing schemas and execution capability
            memory:        Persistent memory store
            config:        Runtime configuration
        """
        self.assembler = assembler
        self.llm = llm
        self.tool_registry = tool_registry
        self.memory = memory
        self.config = config

    async def run(
        self,
        history: list[dict[str, Any]],
        user_message: str,
    ) -> AsyncGenerator[Event, None]:
        """Drive the core loop, yielding events incrementally.

        Args:
            history:      Current conversation history (managed externally)
            user_message: User input for this turn

        Yields:
            TextEvent       — Text fragment output by the LLM
            ToolCallEvent   — Tool call initiated by the agent (with name and input)
            ToolResultEvent — Tool execution result
            DoneEvent       — This turn's loop has finished
        """
        # Load memory
        memory_content = self.memory.load()

        # Assemble payload: system prompt, message list, tool schemas
        payload = self.assembler.assemble(
            user_message=user_message,
            history=history,
            memory=memory_content,
            tools=self.tool_registry.schemas(),
            max_context_tokens=self.config.max_context_tokens,
            count_tokens_fn=self.llm.count_tokens,
            working_directory=self.config.working_directory,
        )

        # Extract the working message list from the payload; tool rounds will append to it
        messages: list[dict[str, Any]] = payload["messages"]

        # Record the message count after payload construction to calculate new additions this turn
        initial_msg_count = len(messages)

        round_count = 0

        while round_count < self.config.max_tool_rounds:
            logger.debug(f"LLM call round {round_count + 1}, current message count: {len(messages)}")

            response = await self.llm.create_message(
                system=payload["system"],
                messages=messages,
                tools=payload["tools"],
                max_tokens=self.config.max_output_tokens,
            )

            logger.debug(
                f"LLM response stop_reason={response.stop_reason}, "
                f"block count={len(response.content)}"
            )

            # Collect tool_use blocks from this round for constructing the tool results message
            tool_use_blocks: list[ContentBlock] = []
            tool_results: list[dict[str, Any]] = []

            # Iterate over all content blocks, emit events and execute tools
            for block in response.content:
                if block.type == "text":
                    if block.text:
                        yield TextEvent(content=block.text)

                elif block.type == "tool_use":
                    yield ToolCallEvent(name=block.name, input=block.input)

                    logger.info(f"Executing tool: {block.name}, input={block.input}")
                    # ToolRegistry.execute() catches all exceptions internally and returns an error string
                    result = await self.tool_registry.execute(block.name, block.input)

                    yield ToolResultEvent(content=result)

                    tool_use_blocks.append(block)
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": result,
                        }
                    )

            # No tool_use → normal loop exit; append the final assistant response to messages for persistence
            if not tool_use_blocks:
                logger.debug("No tool_use in this round, exiting loop")
                final_content = [_block_to_dict(b) for b in response.content]
                if final_content:
                    messages.append({"role": "assistant", "content": final_content})
                break

            # Has tool_use → append assistant response and tool results, enter next round
            assistant_content = [_block_to_dict(b) for b in response.content]
            messages.append({"role": "assistant", "content": assistant_content})
            messages.append({"role": "user", "content": tool_results})

            round_count += 1

        else:
            # Reached max tool round limit, notify user and exit
            logger.warning(
                f"Reached max tool round limit ({self.config.max_tool_rounds}), forcing loop exit"
            )
            rounds = self.config.max_tool_rounds
            limit_msg = f"Reached the maximum tool call round limit ({rounds} rounds), stopping execution."
            yield TextEvent(content=limit_msg)

        # Collect messages newly added this turn (assistant + tool_result rounds + final assistant response)
        new_messages = messages[initial_msg_count:]

        yield DoneEvent(new_messages=new_messages)
