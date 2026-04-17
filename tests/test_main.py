from __future__ import annotations

from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from yoctoclaw.config import Config
from yoctoclaw.events import DoneEvent

# ── Fixture ───────────────────────────────────────────────────────────────────

@pytest.fixture
def sessions_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect _SESSIONS_DIR to a temporary directory to avoid polluting the real ~/.yoctoclaw/."""
    d = tmp_path / "sessions"
    d.mkdir()
    monkeypatch.setattr("yoctoclaw.main._SESSIONS_DIR", d)
    return d


# ── Session JSONL operations ──────────────────────────────────────────────────

class TestLoadSession:
    def test_load_空session文件不存在返回空列表(self, sessions_dir: Path) -> None:
        from yoctoclaw.main import _load_session

        result = _load_session("nonexistent")
        assert result == []

    def test_load_文件存在但内容为空返回空列表(self, sessions_dir: Path) -> None:
        from yoctoclaw.main import _load_session

        (sessions_dir / "empty.jsonl").write_text("", encoding="utf-8")
        result = _load_session("empty")
        assert result == []

    def test_load_忽略非法JSONL行(self, sessions_dir: Path) -> None:
        from yoctoclaw.main import _load_session

        (sessions_dir / "bad.jsonl").write_text(
            '{"role": "user", "content": "hi"}\nNOT_JSON\n', encoding="utf-8"
        )
        result = _load_session("bad")
        assert len(result) == 1
        assert result[0]["role"] == "user"


class TestAppendAndLoad:
    def test_append_load_round_trip(self, sessions_dir: Path) -> None:
        """After appending messages and loading, verify the content is correct and ts is stripped."""
        from yoctoclaw.main import _append_session, _load_session

        messages = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "world"},
        ]
        _append_session("roundtrip", messages)
        loaded = _load_session("roundtrip")

        assert len(loaded) == 2
        assert loaded[0]["role"] == "user"
        assert loaded[0]["content"] == "hello"
        assert loaded[1]["role"] == "assistant"
        assert loaded[1]["content"] == "world"
        # ts is stripped on load so it does not leak to the LLM API
        assert "ts" not in loaded[0]
        assert "ts" not in loaded[1]

    def test_append_多次追加内容累积(self, sessions_dir: Path) -> None:
        from yoctoclaw.main import _append_session, _load_session

        _append_session("multi", [{"role": "user", "content": "msg1"}])
        _append_session("multi", [{"role": "assistant", "content": "msg2"}])
        loaded = _load_session("multi")

        assert len(loaded) == 2
        assert loaded[0]["content"] == "msg1"
        assert loaded[1]["content"] == "msg2"

    def test_append_在目录不存在时自动创建(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """append should automatically create the sessions directory if it does not exist."""
        from yoctoclaw.main import _append_session, _load_session

        new_dir = tmp_path / "new_sessions"
        monkeypatch.setattr("yoctoclaw.main._SESSIONS_DIR", new_dir)

        _append_session("auto", [{"role": "user", "content": "test"}])
        loaded = _load_session("auto")
        assert len(loaded) == 1


class TestResetSession:
    def test_reset_清空会话(self, sessions_dir: Path) -> None:
        """After appending then resetting, load should return an empty list."""
        from yoctoclaw.main import _append_session, _load_session, _reset_session

        _append_session("todel", [{"role": "user", "content": "bye"}])
        assert len(_load_session("todel")) == 1

        _reset_session("todel")
        assert _load_session("todel") == []

    def test_reset_文件不存在不抛异常(self, sessions_dir: Path) -> None:
        from yoctoclaw.main import _reset_session

        # Should not raise any exception
        _reset_session("ghost")


class TestListSessions:
    def test_list_返回多个session(self, sessions_dir: Path) -> None:
        """Create multiple JSONL files and verify the list contents."""
        from yoctoclaw.main import _append_session, _list_sessions

        for name in ("alpha", "beta", "gamma"):
            _append_session(name, [{"role": "user", "content": name}])

        sessions = _list_sessions()
        assert set(sessions) == {"alpha", "beta", "gamma"}

    def test_list_目录不存在返回空列表(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from yoctoclaw.main import _list_sessions

        monkeypatch.setattr("yoctoclaw.main._SESSIONS_DIR", tmp_path / "no_such_dir")
        assert _list_sessions() == []

    def test_list_空目录返回空列表(self, sessions_dir: Path) -> None:
        from yoctoclaw.main import _list_sessions

        assert _list_sessions() == []


# ── _safe_session_path security tests ────────────────────────────────────────

class TestSafeSessionPath:
    def test_路径遍历被规范化(self, sessions_dir: Path) -> None:
        """When session_id contains ../, it should be normalized; directory traversal is not allowed."""
        from yoctoclaw.main import _safe_session_path

        path = _safe_session_path("../../../etc/passwd")
        # Path("../../../etc/passwd").name == "passwd"
        assert path.name == "passwd.jsonl"
        assert str(sessions_dir) in str(path)

    def test_正常session_id不变(self, sessions_dir: Path) -> None:
        """A normal session_id should be kept as-is."""
        from yoctoclaw.main import _safe_session_path

        path = _safe_session_path("my-session-2024")
        assert path.name == "my-session-2024.jsonl"


# ── _build_components ─────────────────────────────────────────────────────────

class TestBuildComponents:
    def test_正常构建返回三元组(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Given a default Config, verify that a (AgentLoop, MemoryStore, LLMClient) tuple is returned."""
        from yoctoclaw.agent import AgentLoop
        from yoctoclaw.llm import LLMClient
        from yoctoclaw.main import _build_components
        from yoctoclaw.memory import MemoryStore

        # Redirect all directories to temporary paths to avoid writing to the real ~/.yoctoclaw/
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        sessions_dir = data_dir / "sessions"
        sessions_dir.mkdir()
        workspace_dir = data_dir / "workspace"
        workspace_dir.mkdir()
        monkeypatch.setattr("yoctoclaw.main._DATA_DIR", data_dir)
        monkeypatch.setattr("yoctoclaw.main._SESSIONS_DIR", sessions_dir)
        monkeypatch.setattr("yoctoclaw.main._WORKSPACE_DIR", workspace_dir)

        config = Config()
        agent, memory, llm = _build_components(config)

        assert isinstance(agent, AgentLoop)
        assert isinstance(memory, MemoryStore)
        assert isinstance(llm, LLMClient)


# ── _parse_args ───────────────────────────────────────────────────────────────

class TestParseArgs:
    def test_无参数时默认值(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("sys.argv", ["yc"])
        from yoctoclaw.main import _parse_args

        args = _parse_args()
        assert args.prompt is None
        assert args.session == "default"
        assert args.record is False
        assert args.debug is False

    def test_带prompt参数(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("sys.argv", ["yc", "hello world"])
        from yoctoclaw.main import _parse_args

        args = _parse_args()
        assert args.prompt == "hello world"

    def test_带session参数(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("sys.argv", ["yc", "--session", "test"])
        from yoctoclaw.main import _parse_args

        args = _parse_args()
        assert args.session == "test"

    def test_带debug和record标志(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("sys.argv", ["yc", "--debug", "--record"])
        from yoctoclaw.main import _parse_args

        args = _parse_args()
        assert args.debug is True
        assert args.record is True

    def test_带config参数(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("sys.argv", ["yc", "--config", "/tmp/my.yaml"])
        from yoctoclaw.main import _parse_args

        args = _parse_args()
        assert args.config == "/tmp/my.yaml"


# ── cli entry point (integration level) ──────────────────────────────────────

def _make_mock_agent() -> MagicMock:
    """Build a mock AgentLoop whose run() returns an empty DoneEvent."""
    agent = MagicMock()
    done_event = DoneEvent(new_messages=[{"role": "assistant", "content": "ok"}])

    async def _fake_run(*args, **kwargs):
        yield done_event

    agent.run = _fake_run
    return agent


class TestCli:
    def test_pipe模式_stdin内容作为prompt执行(
        self, monkeypatch: pytest.MonkeyPatch, sessions_dir: Path
    ) -> None:
        """When stdin is not a tty, read stdin content and call agent.run."""
        mock_agent = _make_mock_agent()
        mock_memory = MagicMock()
        mock_llm = MagicMock()

        monkeypatch.setattr("sys.argv", ["yc"])
        monkeypatch.setattr("sys.stdin", StringIO("pipe content"))
        monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)

        with (
            patch("yoctoclaw.main.load_config", return_value=Config()),
            patch(
                "yoctoclaw.main._build_components",
                return_value=(mock_agent, mock_memory, mock_llm),
            ),
            patch("sys.stdin.isatty", return_value=False),
            patch("sys.stdin.read", return_value="pipe content"),
        ):
            from yoctoclaw.main import cli

            cli()

    def test_单次命令模式_prompt参数触发run_once(
        self, monkeypatch: pytest.MonkeyPatch, sessions_dir: Path
    ) -> None:
        """When isatty()=True and a prompt argument is provided, use single-command mode."""
        mock_agent = _make_mock_agent()
        mock_memory = MagicMock()
        mock_llm = MagicMock()

        monkeypatch.setattr("sys.argv", ["yc", "what is 2+2"])

        with (
            patch("yoctoclaw.main.load_config", return_value=Config()),
            patch(
                "yoctoclaw.main._build_components",
                return_value=(mock_agent, mock_memory, mock_llm),
            ),
            patch("sys.stdin.isatty", return_value=True),
        ):
            from yoctoclaw.main import cli

            cli()

    def test_pipe模式_stdin与prompt拼接(
        self, monkeypatch: pytest.MonkeyPatch, sessions_dir: Path, capsys: pytest.CaptureFixture
    ) -> None:
        """When both stdin content and a command-line prompt exist, they are joined with a blank line."""
        captured_messages: list[str] = []

        async def _fake_run(history, user_message):
            captured_messages.append(user_message)
            yield DoneEvent(new_messages=[{"role": "assistant", "content": "done"}])

        mock_agent = MagicMock()
        mock_agent.run = _fake_run
        mock_memory = MagicMock()
        mock_llm = MagicMock()

        monkeypatch.setattr("sys.argv", ["yc", "extra prompt"])

        with (
            patch("yoctoclaw.main.load_config", return_value=Config()),
            patch(
                "yoctoclaw.main._build_components",
                return_value=(mock_agent, mock_memory, mock_llm),
            ),
            patch("sys.stdin.isatty", return_value=False),
            patch("sys.stdin.read", return_value="stdin data"),
        ):
            from yoctoclaw.main import cli

            cli()

        assert len(captured_messages) == 1
        assert "stdin data" in captured_messages[0]
        assert "extra prompt" in captured_messages[0]

    def test_pipe模式_空消息不执行agent(
        self, monkeypatch: pytest.MonkeyPatch, sessions_dir: Path
    ) -> None:
        """When both stdin and prompt are empty, cli should return immediately without calling the agent."""
        call_count = 0

        async def _fake_run(history, user_message):
            nonlocal call_count
            call_count += 1
            yield DoneEvent(new_messages=[])

        mock_agent = MagicMock()
        mock_agent.run = _fake_run
        mock_memory = MagicMock()
        mock_llm = MagicMock()

        monkeypatch.setattr("sys.argv", ["yc"])

        with (
            patch("yoctoclaw.main.load_config", return_value=Config()),
            patch(
                "yoctoclaw.main._build_components",
                return_value=(mock_agent, mock_memory, mock_llm),
            ),
            patch("sys.stdin.isatty", return_value=False),
            patch("sys.stdin.read", return_value="  "),
        ):
            from yoctoclaw.main import cli

            cli()

        assert call_count == 0
