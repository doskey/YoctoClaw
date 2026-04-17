from __future__ import annotations

import os
import platform
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

from yoctoclaw.prompt import PromptAssembler

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _count_tokens(msgs: list[dict]) -> int:
    return len(str(msgs)) // 4


def _make_assembler(tmp_path: Path) -> PromptAssembler:
    """Create a PromptAssembler using a temporary directory."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    return PromptAssembler(data_dir, workspace_dir)


def _assemble(
    tmp_path: Path,
    user_message: str = "你好",
    history: list[dict] | None = None,
    memory: str | None = None,
    tools: list[dict] | None = None,
    max_context_tokens: int = 8192,
    count_tokens_fn: Callable[[list[dict]], int] = _count_tokens,
) -> dict:
    assembler = _make_assembler(tmp_path)
    return assembler.assemble(
        user_message=user_message,
        history=history if history is not None else [],
        memory=memory,
        tools=tools if tools is not None else [],
        max_context_tokens=max_context_tokens,
        count_tokens_fn=count_tokens_fn,
    )


# ---------------------------------------------------------------------------
# Basic assembly
# ---------------------------------------------------------------------------


def test_基本组装_payload包含三个顶层键(tmp_path: Path) -> None:
    """Without history or memory, the returned payload should contain three top-level keys: system, messages, tools."""
    payload = _assemble(tmp_path)
    assert "system" in payload
    assert "messages" in payload
    assert "tools" in payload


def test_system_prompt包含cwd和os_info(tmp_path: Path) -> None:
    """The system prompt should contain the working directory and OS information."""
    payload = _assemble(tmp_path)
    system = payload["system"]
    assert os.getcwd() in system
    assert platform.system() in system


# ---------------------------------------------------------------------------
# SOUL / TOOLS / USER / MEMORY injection
# ---------------------------------------------------------------------------


def test_SOUL注入到system_prompt(tmp_path: Path) -> None:
    """SOUL.md content should appear in the system prompt."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    # Override default SOUL.md
    (data_dir / "SOUL.md").write_text("你是一个测试灵魂", encoding="utf-8")
    assembler = PromptAssembler(data_dir, workspace_dir)
    payload = assembler.assemble(
        user_message="hi", history=[], memory=None, tools=[],
        max_context_tokens=8192, count_tokens_fn=_count_tokens,
    )
    assert "你是一个测试灵魂" in payload["system"]


def test_TOOLS注入且workspace路径被替换(tmp_path: Path) -> None:
    """The {workspace_path} placeholder in TOOLS.md should be replaced with the actual path."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    (data_dir / "TOOLS.md").write_text(
        "workspace 在 {workspace_path} 下", encoding="utf-8"
    )
    assembler = PromptAssembler(data_dir, workspace_dir)
    payload = assembler.assemble(
        user_message="hi", history=[], memory=None, tools=[],
        max_context_tokens=8192, count_tokens_fn=_count_tokens,
    )
    assert str(workspace_dir) in payload["system"]
    assert "{workspace_path}" not in payload["system"]


def test_USER注入到system_prompt(tmp_path: Path) -> None:
    """USER.md content should appear in the system prompt."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    (data_dir / "USER.md").write_text("我喜欢简洁回答", encoding="utf-8")
    assembler = PromptAssembler(data_dir, workspace_dir)
    payload = assembler.assemble(
        user_message="hi", history=[], memory=None, tools=[],
        max_context_tokens=8192, count_tokens_fn=_count_tokens,
    )
    assert "我喜欢简洁回答" in payload["system"]


def test_memory注入_出现在system_prompt中(tmp_path: Path) -> None:
    """When the memory parameter is not None, its content should appear in the system prompt."""
    payload = _assemble(tmp_path, memory="用户偏好简洁回答")
    assert "用户偏好简洁回答" in payload["system"]


def test_memory为None_不注入记忆区块(tmp_path: Path) -> None:
    """When memory=None, the user memory section should not appear in the system prompt."""
    payload = _assemble(tmp_path, memory=None)
    system = payload["system"]
    assert "## 用户记忆" not in system


# ---------------------------------------------------------------------------
# Default file initialization
# ---------------------------------------------------------------------------


def test_首次运行自动创建默认MD文件(tmp_path: Path) -> None:
    """When data_dir is empty, PromptAssembler should automatically copy the default SOUL/TOOLS/USER.md files."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    PromptAssembler(data_dir, workspace_dir)
    assert (data_dir / "SOUL.md").exists()
    assert (data_dir / "TOOLS.md").exists()
    assert (data_dir / "USER.md").exists()


def test_已有MD文件不被覆盖(tmp_path: Path) -> None:
    """User-customized MD files should not be overwritten by the default templates."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    custom = "我的自定义灵魂"
    (data_dir / "SOUL.md").write_text(custom, encoding="utf-8")
    PromptAssembler(data_dir, workspace_dir)
    assert (data_dir / "SOUL.md").read_text(encoding="utf-8") == custom


# ---------------------------------------------------------------------------
# History truncation
# ---------------------------------------------------------------------------


def test_历史截断_超限时早期历史被丢弃(tmp_path: Path) -> None:
    """When max_context_tokens is very small, early history messages should be dropped to fit within the budget."""
    history = [
        {"role": "user", "content": "早期问题A"},
        {"role": "assistant", "content": "早期回答A"},
        {"role": "user", "content": "早期问题B"},
        {"role": "assistant", "content": "早期回答B"},
    ]
    payload = _assemble(tmp_path, history=history, max_context_tokens=10)
    messages = payload["messages"]
    assert messages[-1]["role"] == "user"
    assert messages[-1]["content"] == "你好"
    history_in_payload = messages[:-1]
    assert len(history_in_payload) < len(history)


def test_无截断_足够token预算历史完整保留(tmp_path: Path) -> None:
    """When the token budget is sufficient, all history messages should appear intact in messages."""
    history = [
        {"role": "user", "content": "问题A"},
        {"role": "assistant", "content": "回答A"},
    ]
    payload = _assemble(tmp_path, history=history, max_context_tokens=100_000)
    messages = payload["messages"]
    history_in_payload = messages[:-1]
    assert history_in_payload == history


def test_count_tokens_fn被正确调用(tmp_path: Path) -> None:
    """count_tokens_fn should be called at least once during assemble."""
    mock_fn = MagicMock(return_value=10)
    _assemble(tmp_path, count_tokens_fn=mock_fn)
    assert mock_fn.called
