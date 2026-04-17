from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from yoctoclaw.tools import ToolRegistry
from yoctoclaw.tools.exec_tool import create_exec_tool
from yoctoclaw.tools.file_tools import (
    create_edit_file_tool,
    create_read_file_tool,
    create_write_file_tool,
)
from yoctoclaw.tools.http_tool import create_http_request_tool

# ---------------------------------------------------------------------------
# ToolRegistry basic behavior
# ---------------------------------------------------------------------------


class TestToolRegistrySchemas:
    """ToolRegistry.schemas() returns schemas for all registered tools."""

    def test_schemas_返回5个内置工具(self, tool_registry: ToolRegistry) -> None:
        """The tool_registry from conftest has 5 built-in tools registered; schemas() length should be 5."""
        schemas = tool_registry.schemas()
        assert len(schemas) == 5

    def test_schemas_name_列表正确(self, tool_registry: ToolRegistry) -> None:
        """The set of names in schemas should exactly match the set of built-in tools."""
        names = {s["name"] for s in tool_registry.schemas()}
        assert names == {"exec", "read_file", "write_file", "edit_file", "http_request"}

    def test_schemas_每项包含必要字段(self, tool_registry: ToolRegistry) -> None:
        """Each schema must contain the three required fields: name, description, input_schema."""
        for schema in tool_registry.schemas():
            assert "name" in schema
            assert "description" in schema
            assert "input_schema" in schema


class TestToolRegistryExecute:
    """ToolRegistry.execute() dispatch logic."""

    async def test_execute_未知工具返回错误字符串(self, tool_registry: ToolRegistry) -> None:
        """Calling a non-existent tool name should return an error string containing 'Unknown tool'."""
        result = await tool_registry.execute("nonexistent_tool", {})
        assert "Unknown tool" in result
        assert "nonexistent_tool" in result

    async def test_execute_已注册工具正常调用(
        self, tool_registry: ToolRegistry, tmp_path: Path,
    ) -> None:
        """Calling the registered write_file tool should successfully write the file and return a success message."""
        target = tmp_path / "hello.txt"
        result = await tool_registry.execute(
            "write_file",
            {"path": str(target), "content": "hello"},
        )
        assert "Written" in result
        assert target.exists()


# ---------------------------------------------------------------------------
# exec tool
# ---------------------------------------------------------------------------


class TestExecTool:
    """Shell command execution tool tests."""

    @pytest.fixture
    def exec_tool(self, tmp_path: Path):
        """Create an exec tool with no dangerous command restrictions."""
        return create_exec_tool(str(tmp_path), dangerous_commands=[])

    @pytest.fixture
    def exec_tool_with_dangerous(self, tmp_path: Path):
        """Create an exec tool with a dangerous command list."""
        return create_exec_tool(str(tmp_path), dangerous_commands=["rm -rf"])

    async def test_正常执行echo命令(self, exec_tool) -> None:
        """Running 'echo hello' should include 'hello' in the output."""
        result = await exec_tool.handler({"command": "echo hello"})
        assert "hello" in result

    async def test_非零退出码输出包含exit_code(self, exec_tool) -> None:
        """When a command exits with a non-zero code, the output should include [exit code: N] at the end."""
        result = await exec_tool.handler({"command": "exit 1", "timeout": 10})
        assert "[exit code: 1]" in result

    async def test_危险命令被拦截(self, exec_tool_with_dangerous) -> None:
        """Commands matching a dangerous prefix should always be rejected."""
        result = await exec_tool_with_dangerous.handler(
            {"command": "rm -rf /tmp/test"}
        )
        assert "Rejected" in result

    async def test_危险命令重复调用仍被拒绝(self, exec_tool_with_dangerous) -> None:
        """The same dangerous command called multiple times should not be automatically allowed."""
        cmd = {"command": "rm -rf /tmp/test"}
        result1 = await exec_tool_with_dangerous.handler(cmd)
        assert "Rejected" in result1
        result2 = await exec_tool_with_dangerous.handler(cmd)
        assert "Rejected" in result2

    async def test_超时命令返回超时错误(self, exec_tool) -> None:
        """A command that exceeds the timeout should return a timeout error string."""
        result = await exec_tool.handler({"command": "sleep 10", "timeout": 1})
        assert "timed out" in result


# ---------------------------------------------------------------------------
# read_file tool
# ---------------------------------------------------------------------------


class TestReadFileTool:
    """File read tool tests."""

    @pytest.fixture
    def read_tool(self):
        return create_read_file_tool(allowed_paths=None)

    async def test_正常读取文件内容(self, read_tool, tmp_path: Path) -> None:
        """After writing to a temporary file, reading it should return the complete content."""
        f = tmp_path / "sample.txt"
        f.write_text("line1\nline2\nline3\n", encoding="utf-8")
        result = await read_tool.handler({"path": str(f)})
        assert "line1" in result
        assert "line3" in result

    async def test_文件不存在返回错误(self, read_tool, tmp_path: Path) -> None:
        """Reading a non-existent file should return an error string containing 'File not found'."""
        result = await read_tool.handler({"path": str(tmp_path / "ghost.txt")})
        assert "File not found" in result

    async def test_行范围切片(self, read_tool, tmp_path: Path) -> None:
        """start_line=2, end_line=3 should return only lines 2 and 3."""
        f = tmp_path / "lines.txt"
        f.write_text("line1\nline2\nline3\nline4\n", encoding="utf-8")
        result = await read_tool.handler({"path": str(f), "start_line": 2, "end_line": 3})
        assert "line2" in result
        assert "line3" in result
        assert "line1" not in result
        assert "line4" not in result

    async def test_文件过大无行范围返回提示(self, read_tool, tmp_path: Path) -> None:
        """When the file exceeds 1MB and no line range is specified, a hint requesting line range parameters should be returned."""
        f = tmp_path / "big.txt"
        # Write slightly more than 1MB of content (1MB = 1024*1024 bytes)
        f.write_bytes(b"x" * (1024 * 1024 + 1))
        result = await read_tool.handler({"path": str(f)})
        assert "too large" in result or "start_line" in result


# ---------------------------------------------------------------------------
# write_file tool
# ---------------------------------------------------------------------------


class TestWriteFileTool:
    """File write tool tests."""

    @pytest.fixture
    def write_tool(self):
        return create_write_file_tool(allowed_paths=None)

    async def test_创建新文件(self, write_tool, tmp_path: Path) -> None:
        """Writing a new file should result in the file existing with the correct content."""
        target = tmp_path / "new.txt"
        result = await write_tool.handler({"path": str(target), "content": "hello world"})
        assert "Written" in result
        assert target.exists()
        assert target.read_text(encoding="utf-8") == "hello world"

    async def test_自动创建父目录(self, write_tool, tmp_path: Path) -> None:
        """When writing to a nested path, parent directories should be created automatically."""
        target = tmp_path / "a" / "b" / "c.txt"
        result = await write_tool.handler({"path": str(target), "content": "nested"})
        assert "Written" in result
        assert target.exists()

    async def test_覆盖已有文件(self, write_tool, tmp_path: Path) -> None:
        """Writing to the same path twice should overwrite the first write with the second."""
        target = tmp_path / "overwrite.txt"
        await write_tool.handler({"path": str(target), "content": "first"})
        await write_tool.handler({"path": str(target), "content": "second"})
        assert target.read_text(encoding="utf-8") == "second"


# ---------------------------------------------------------------------------
# edit_file tool
# ---------------------------------------------------------------------------


class TestEditFileTool:
    """File edit tool (exact string replacement) tests."""

    @pytest.fixture
    def edit_tool(self):
        return create_edit_file_tool(allowed_paths=None)

    @pytest.fixture
    def sample_file(self, tmp_path: Path) -> Path:
        f = tmp_path / "edit_me.txt"
        f.write_text("alpha beta gamma", encoding="utf-8")
        return f

    async def test_正常替换唯一匹配(self, edit_tool, sample_file: Path) -> None:
        """When old_text appears exactly once in the file, replacement should succeed and return a success message."""
        result = await edit_tool.handler(
            {"path": str(sample_file), "old_text": "beta", "new_text": "BETA"}
        )
        assert "Edited" in result
        assert sample_file.read_text(encoding="utf-8") == "alpha BETA gamma"

    async def test_未找到old_text返回错误(self, edit_tool, sample_file: Path) -> None:
        """When old_text is not in the file, an error string containing 'not found' should be returned."""
        result = await edit_tool.handler(
            {"path": str(sample_file), "old_text": "delta", "new_text": "DELTA"}
        )
        assert "not found" in result

    async def test_多次匹配返回错误(self, edit_tool, tmp_path: Path) -> None:
        """When old_text appears 2 times, an error string containing the occurrence count should be returned."""
        f = tmp_path / "dup.txt"
        f.write_text("x x", encoding="utf-8")
        result = await edit_tool.handler(
            {"path": str(f), "old_text": "x", "new_text": "y"}
        )
        assert "2" in result


# ---------------------------------------------------------------------------
# http_request tool
# ---------------------------------------------------------------------------


class TestHttpRequestTool:
    """HTTP request tool tests (all mocked, no real requests made)."""

    @pytest.fixture
    def http_tool(self):
        return create_http_request_tool()

    async def test_GET请求返回格式正确(self, http_tool) -> None:
        """Mock a successful httpx response; the returned string should include the status code and response body."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.headers = {"content-type": "application/json"}
        mock_response.text = '{"ok": true}'

        mock_client = AsyncMock()
        mock_client.request = AsyncMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch("yoctoclaw.tools.http_tool.httpx.AsyncClient", return_value=mock_client):
            result = await http_tool.handler({"method": "GET", "url": "https://example.com"})

        assert "200" in result
        assert '{"ok": true}' in result

    async def test_网络错误返回错误字符串(self, http_tool) -> None:
        """When httpx raises an HTTPError, an error string containing 'HTTP request failed' should be returned."""
        mock_client = AsyncMock()
        mock_client.request = AsyncMock(
            side_effect=httpx.HTTPError("connection refused")
        )
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch("yoctoclaw.tools.http_tool.httpx.AsyncClient", return_value=mock_client):
            result = await http_tool.handler({"method": "GET", "url": "https://nowhere.invalid"})

        assert "HTTP request failed" in result


# ---------------------------------------------------------------------------
# Path security: allowed_paths restriction
# ---------------------------------------------------------------------------


class TestAllowedPaths:
    """allowed_paths parameter restricts the file access scope."""

    async def test_访问限制外路径返回错误(self, tmp_path: Path) -> None:
        """When the read_file tool is configured with allowed_paths, accessing a path outside the restriction should return a path error."""
        allowed_dir = tmp_path / "allowed"
        allowed_dir.mkdir()

        read_tool = create_read_file_tool(allowed_paths=[str(allowed_dir)])

        # Create a file under tmp_path root (not inside allowed_dir)
        outside_file = tmp_path / "secret.txt"
        outside_file.write_text("secret", encoding="utf-8")

        result = await read_tool.handler({"path": str(outside_file)})
        assert "outside the allowed scope" in result

    async def test_allowed_paths内文件可正常访问(self, tmp_path: Path) -> None:
        """Files within the allowed_paths range should be readable normally."""
        allowed_dir = tmp_path / "allowed"
        allowed_dir.mkdir()
        inside_file = allowed_dir / "ok.txt"
        inside_file.write_text("hello", encoding="utf-8")

        read_tool = create_read_file_tool(allowed_paths=[str(allowed_dir)])
        result = await read_tool.handler({"path": str(inside_file)})
        assert "hello" in result

    async def test_路径遍历攻击被阻止(self, tmp_path: Path) -> None:
        """A directory traversal attempt using ../ should be blocked by allowed_paths."""
        allowed_dir = tmp_path / "allowed"
        allowed_dir.mkdir()
        # Create a file outside allowed_dir
        secret = tmp_path / "secret.txt"
        secret.write_text("secret data", encoding="utf-8")

        read_tool = create_read_file_tool(allowed_paths=[str(allowed_dir)])
        # Attempt to escape allowed_dir via ../
        traversal_path = str(allowed_dir / ".." / "secret.txt")
        result = await read_tool.handler({"path": traversal_path})
        assert "outside the allowed scope" in result

    async def test_write_file路径遍历被阻止(self, tmp_path: Path) -> None:
        """write_file should also block directory traversal."""
        allowed_dir = tmp_path / "allowed"
        allowed_dir.mkdir()

        write_tool = create_write_file_tool(allowed_paths=[str(allowed_dir)])
        traversal_path = str(allowed_dir / ".." / "evil.txt")
        result = await write_tool.handler({"path": traversal_path, "content": "pwned"})
        assert "outside the allowed scope" in result
        # Confirm the file was not created
        assert not (tmp_path / "evil.txt").exists()
