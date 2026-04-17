from __future__ import annotations

from pathlib import Path

import pytest

from yoctoclaw.config import Config
from yoctoclaw.memory import MemoryStore
from yoctoclaw.tools import ToolRegistry, register_builtin_tools


@pytest.fixture
def tmp_data_dir(tmp_path: Path) -> Path:
    """Temporary user data directory, simulates ~/.yoctoclaw/"""
    return tmp_path


@pytest.fixture
def default_config() -> Config:
    """Default configuration"""
    return Config()


@pytest.fixture
def tool_registry(tmp_path: Path, default_config: Config) -> ToolRegistry:
    """Registry with 5 built-in tools registered"""
    registry = ToolRegistry()
    register_builtin_tools(
        registry,
        working_directory=str(tmp_path),
        dangerous_commands=default_config.dangerous_commands,
        allowed_paths=None,
    )
    return registry


@pytest.fixture
def tmp_workspace_dir(tmp_path: Path) -> Path:
    """Temporary workspace directory"""
    ws = tmp_path / "workspace"
    ws.mkdir()
    return ws


@pytest.fixture
def memory_store(tmp_data_dir: Path) -> MemoryStore:
    """MemoryStore using a temporary directory"""
    return MemoryStore(tmp_data_dir)
