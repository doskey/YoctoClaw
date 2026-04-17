from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from yoctoclaw.agent import AgentLoop
from yoctoclaw.config import Config
from yoctoclaw.events import DoneEvent, TextEvent, ToolCallEvent, ToolResultEvent
from yoctoclaw.llm import ContentBlock, Message
from yoctoclaw.prompt import PromptAssembler

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def make_text_response(text: str) -> Message:
    """Build a plain-text LLM response."""
    return Message(
        content=[ContentBlock(type="text", text=text)],
        stop_reason="end_turn",
    )


def make_tool_response(tool_name: str, tool_id: str, tool_input: dict) -> Message:
    """Build a single tool_use LLM response."""
    return Message(
        content=[ContentBlock(type="tool_use", id=tool_id, name=tool_name, input=tool_input)],
        stop_reason="tool_use",
    )


def make_multi_tool_response(tools: list[tuple[str, str, dict]]) -> Message:
    """Build a multi-tool_use LLM response. tools is a list of (name, id, input) tuples."""
    blocks = [
        ContentBlock(type="tool_use", id=tool_id, name=name, input=inp)
        for name, tool_id, inp in tools
    ]
    return Message(content=blocks, stop_reason="tool_use")


def build_agent(
    mock_llm: MagicMock,
    tool_registry,
    memory_store,
    config: Config,
    tmp_path: Path,
) -> AgentLoop:
    """Assemble an AgentLoop with a mock LLM. tmp_path must be provided by a pytest fixture."""
    data_dir = tmp_path / "data"
    data_dir.mkdir(exist_ok=True)
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir(exist_ok=True)
    assembler = PromptAssembler(data_dir, workspace_dir)
    return AgentLoop(assembler, mock_llm, tool_registry, memory_store, config)


async def collect_events(agent: AgentLoop, history: list, prompt: str) -> list:
    """Collect all events yielded by agent.run."""
    events = []
    async for event in agent.run(history, prompt):
        events.append(event)
    return events


# ---------------------------------------------------------------------------
# Tests: plain-text responses (no tool calls)
# ---------------------------------------------------------------------------


async def test_单轮纯文本响应产出TextEvent和DoneEvent(
    tool_registry, memory_store, default_config, tmp_path
):
    """LLM returns a pure text block; verify TextEvent + DoneEvent are yielded."""
    mock_llm = MagicMock()
    mock_llm.create_message = AsyncMock(return_value=make_text_response("你好，世界"))
    mock_llm.count_tokens = MagicMock(return_value=100)

    agent = build_agent(mock_llm, tool_registry, memory_store, default_config, tmp_path)
    events = await collect_events(agent, [], "你好")

    text_events = [e for e in events if isinstance(e, TextEvent)]
    done_events = [e for e in events if isinstance(e, DoneEvent)]

    assert len(text_events) == 1
    assert text_events[0].content == "你好，世界"
    assert len(done_events) == 1


async def test_DoneEvent携带new_messages包含assistant响应(
    tool_registry, memory_store, default_config, tmp_path
):
    """Verify DoneEvent.new_messages contains the assistant message in dict format."""
    mock_llm = MagicMock()
    mock_llm.create_message = AsyncMock(return_value=make_text_response("测试响应"))
    mock_llm.count_tokens = MagicMock(return_value=100)

    agent = build_agent(mock_llm, tool_registry, memory_store, default_config, tmp_path)
    events = await collect_events(agent, [], "触发")

    done = next(e for e in events if isinstance(e, DoneEvent))
    assert len(done.new_messages) >= 1

    # The last message should be an assistant message
    last_msg = done.new_messages[-1]
    assert last_msg["role"] == "assistant"
    assert isinstance(last_msg["content"], list)
    # Content blocks should be dicts, not ContentBlock objects
    assert isinstance(last_msg["content"][0], dict)
    assert last_msg["content"][0]["type"] == "text"
    assert last_msg["content"][0]["text"] == "测试响应"


# ---------------------------------------------------------------------------
# Tests: tool call loop
# ---------------------------------------------------------------------------


async def test_单次tool调用事件顺序(tool_registry, memory_store, default_config, tmp_path):
    """LLM returns tool_use on the first round, then text on the second.
    Verify event order: ToolCallEvent → ToolResultEvent → TextEvent → DoneEvent.
    """
    mock_llm = MagicMock()
    mock_llm.create_message = AsyncMock(
        side_effect=[
            make_tool_response("exec", "tool-001", {"command": "echo hi"}),
            make_text_response("命令执行完毕"),
        ]
    )
    mock_llm.count_tokens = MagicMock(return_value=100)

    # Replace tool_registry.execute with a mock
    mock_registry = MagicMock()
    mock_registry.execute = AsyncMock(return_value="hi\n")
    mock_registry.schemas = MagicMock(return_value=[])
    mock_registry.load = MagicMock(return_value=None)

    agent = build_agent(mock_llm, mock_registry, memory_store, default_config, tmp_path)
    events = await collect_events(agent, [], "执行命令")

    types = [type(e).__name__ for e in events]
    assert types == ["ToolCallEvent", "ToolResultEvent", "TextEvent", "DoneEvent"]

    assert events[0].name == "exec"
    assert events[0].input == {"command": "echo hi"}
    assert events[1].content == "hi\n"
    assert events[2].content == "命令执行完毕"


async def test_多个tool_use_blocks均被执行(tool_registry, memory_store, default_config, tmp_path):
    """LLM returns multiple tool_use blocks; verify each is executed and produces matching events."""
    tools = [
        ("read_file", "t-001", {"path": "/tmp/a.txt"}),
        ("read_file", "t-002", {"path": "/tmp/b.txt"}),
        ("exec", "t-003", {"command": "ls"}),
    ]
    mock_llm = MagicMock()
    mock_llm.create_message = AsyncMock(
        side_effect=[
            make_multi_tool_response(tools),
            make_text_response("完成"),
        ]
    )
    mock_llm.count_tokens = MagicMock(return_value=100)

    mock_registry = MagicMock()
    mock_registry.execute = AsyncMock(side_effect=["内容A", "内容B", "file1\n"])
    mock_registry.schemas = MagicMock(return_value=[])

    agent = build_agent(mock_llm, mock_registry, memory_store, default_config, tmp_path)
    events = await collect_events(agent, [], "读文件并列目录")

    call_events = [e for e in events if isinstance(e, ToolCallEvent)]
    result_events = [e for e in events if isinstance(e, ToolResultEvent)]

    assert len(call_events) == 3
    assert len(result_events) == 3

    assert call_events[0].name == "read_file"
    assert call_events[1].name == "read_file"
    assert call_events[2].name == "exec"

    assert result_events[0].content == "内容A"
    assert result_events[1].content == "内容B"
    assert result_events[2].content == "file1\n"

    # execute should be called 3 times
    assert mock_registry.execute.call_count == 3


async def test_tool执行失败循环不中断(tool_registry, memory_store, default_config, tmp_path):
    """When registry.execute raises an exception, the loop must not abort; ToolResultEvent contains the error message."""
    mock_llm = MagicMock()
    mock_llm.create_message = AsyncMock(
        side_effect=[
            make_tool_response("exec", "t-err", {"command": "bad"}),
            make_text_response("已处理异常"),
        ]
    )
    mock_llm.count_tokens = MagicMock(return_value=100)

    mock_registry = MagicMock()
    # ToolRegistry.execute() catches all exceptions internally and returns an error string; mock simulates that behavior
    mock_registry.execute = AsyncMock(return_value="工具执行失败：Permission denied")
    mock_registry.schemas = MagicMock(return_value=[])

    agent = build_agent(mock_llm, mock_registry, memory_store, default_config, tmp_path)
    events = await collect_events(agent, [], "执行危险命令")

    # Loop did not abort; a DoneEvent was eventually produced
    done_events = [e for e in events if isinstance(e, DoneEvent)]
    assert len(done_events) == 1

    # ToolResultEvent contains an error description
    result_events = [e for e in events if isinstance(e, ToolResultEvent)]
    assert len(result_events) == 1
    result_text = result_events[0].content
    assert "Permission denied" in result_text or "工具执行失败" in result_text


# ---------------------------------------------------------------------------
# Tests: loop control
# ---------------------------------------------------------------------------


async def test_max_tool_rounds限制循环轮数(tool_registry, memory_store, tmp_path):
    """Set config.max_tool_rounds=2; LLM keeps returning tool_use; verify exit after 2 rounds."""
    config = Config(max_tool_rounds=2)

    # LLM always returns tool_use (intending an infinite loop)
    mock_llm = MagicMock()
    mock_llm.create_message = AsyncMock(
        return_value=make_tool_response("exec", "t-loop", {"command": "sleep 1"})
    )
    mock_llm.count_tokens = MagicMock(return_value=100)

    mock_registry = MagicMock()
    mock_registry.execute = AsyncMock(return_value="ok")
    mock_registry.schemas = MagicMock(return_value=[])

    agent = build_agent(mock_llm, mock_registry, memory_store, config, tmp_path)
    events = await collect_events(agent, [], "无限循环测试")

    # create_message call count == max_tool_rounds (while loop exits exactly when budget is exhausted)
    assert mock_llm.create_message.call_count == config.max_tool_rounds

    # A DoneEvent is still produced at the end
    done_events = [e for e in events if isinstance(e, DoneEvent)]
    assert len(done_events) == 1

    # Number of tool call events == max_tool_rounds
    call_events = [e for e in events if isinstance(e, ToolCallEvent)]
    assert len(call_events) == config.max_tool_rounds


# ---------------------------------------------------------------------------
# Tests: message construction
# ---------------------------------------------------------------------------


async def test_assistant_content_blocks转为dict格式(
    tool_registry, memory_store, default_config, tmp_path
):
    """Verify that content in assistant messages in DoneEvent.new_messages is a list of dicts, not ContentBlock objects."""
    mock_llm = MagicMock()
    mock_llm.create_message = AsyncMock(return_value=make_text_response("回答内容"))
    mock_llm.count_tokens = MagicMock(return_value=100)

    agent = build_agent(mock_llm, tool_registry, memory_store, default_config, tmp_path)
    events = await collect_events(agent, [], "问题")

    done = next(e for e in events if isinstance(e, DoneEvent))
    assistant_msgs = [m for m in done.new_messages if m["role"] == "assistant"]
    assert len(assistant_msgs) == 1

    content = assistant_msgs[0]["content"]
    assert isinstance(content, list)
    for block in content:
        assert isinstance(block, dict), f"Expected dict, got {type(block)}"
        assert "type" in block


async def test_tool_result消息格式(tool_registry, memory_store, default_config, tmp_path):
    """Verify that the role=user tool_result message format in DoneEvent.new_messages is correct."""
    mock_llm = MagicMock()
    mock_llm.create_message = AsyncMock(
        side_effect=[
            make_tool_response("exec", "call-999", {"command": "date"}),
            make_text_response("完成"),
        ]
    )
    mock_llm.count_tokens = MagicMock(return_value=100)

    mock_registry = MagicMock()
    mock_registry.execute = AsyncMock(return_value="Thu Apr 10 00:00:00 2026")
    mock_registry.schemas = MagicMock(return_value=[])

    agent = build_agent(mock_llm, mock_registry, memory_store, default_config, tmp_path)
    events = await collect_events(agent, [], "查询时间")

    done = next(e for e in events if isinstance(e, DoneEvent))

    # Find messages with role=user that contain tool_result
    user_tool_msgs = [
        m for m in done.new_messages
        if m["role"] == "user"
        and isinstance(m["content"], list)
        and any(
            isinstance(b, dict) and b.get("type") == "tool_result"
            for b in m["content"]
        )
    ]
    assert len(user_tool_msgs) >= 1

    tool_result_block = next(
        b for b in user_tool_msgs[0]["content"]
        if isinstance(b, dict) and b.get("type") == "tool_result"
    )
    assert tool_result_block["tool_use_id"] == "call-999"
    assert tool_result_block["content"] == "Thu Apr 10 00:00:00 2026"
