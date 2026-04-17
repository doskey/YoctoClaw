from __future__ import annotations

from pathlib import Path

from yoctoclaw.memory import MemoryStore

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _store(tmp_path: Path) -> MemoryStore:
    return MemoryStore(tmp_path)


# ---------------------------------------------------------------------------
# load tests
# ---------------------------------------------------------------------------


def test_load_文件不存在返回None(tmp_data_dir: Path) -> None:
    """load() should return None when MEMORY.md does not exist."""
    store = _store(tmp_data_dir)
    assert store.load() is None


def test_load_空文件返回None(tmp_data_dir: Path) -> None:
    """load() should return None when MEMORY.md exists but contains only whitespace."""
    store = _store(tmp_data_dir)
    (tmp_data_dir / "MEMORY.md").write_text("   \n\n  ", encoding="utf-8")
    assert store.load() is None


def test_load_正常内容(tmp_data_dir: Path) -> None:
    """After writing content, load() should return the full content (stripped of leading/trailing whitespace)."""
    store = _store(tmp_data_dir)
    (tmp_data_dir / "MEMORY.md").write_text("用户喜欢简洁的回答", encoding="utf-8")
    assert store.load() == "用户喜欢简洁的回答"


# ---------------------------------------------------------------------------
# append tests
# ---------------------------------------------------------------------------


def test_append_文件不存在时创建并写入(tmp_data_dir: Path) -> None:
    """When MEMORY.md does not exist, append() should create the file and write the content."""
    store = _store(tmp_data_dir)
    store.append("第一条记忆")
    assert (tmp_data_dir / "MEMORY.md").exists()
    assert (tmp_data_dir / "MEMORY.md").read_text(encoding="utf-8") == "第一条记忆"


def test_append_多次内容换行分隔(tmp_data_dir: Path) -> None:
    """Multiple append() calls should separate entries with newlines."""
    store = _store(tmp_data_dir)
    store.append("第一条")
    store.append("第二条")
    store.append("第三条")
    content = (tmp_data_dir / "MEMORY.md").read_text(encoding="utf-8")
    assert content == "第一条\n第二条\n第三条"


def test_append_后load_roundtrip(tmp_data_dir: Path) -> None:
    """Content written via append() should be fully readable via load() (round-trip)."""
    store = _store(tmp_data_dir)
    store.append("记忆行A")
    store.append("记忆行B")
    result = store.load()
    assert result is not None
    assert "记忆行A" in result
    assert "记忆行B" in result
