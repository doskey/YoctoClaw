from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class MemoryStore:
    """Read/write wrapper for MEMORY.md."""

    def __init__(self, memory_dir: Path) -> None:
        """
        Args:
            memory_dir: User data directory, typically ~/.yoctoclaw/
        """
        self._path = memory_dir / "MEMORY.md"

    def load(self) -> str | None:
        """Read the full contents of MEMORY.md.

        Returns:
            File content as a string; None if the file does not exist or is empty.
        """
        if not self._path.exists():
            logger.debug(f"MEMORY.md not found: {self._path}")
            return None

        content = self._path.read_text(encoding="utf-8").strip()
        return content if content else None

    def append(self, content: str) -> None:
        """Append content to MEMORY.md.

        Creates the file if it does not exist; automatically prepends a newline for non-empty files.

        Args:
            content: Text content to append
        """
        self._path.parent.mkdir(parents=True, exist_ok=True)

        existing_empty = not self._path.exists() or self._path.stat().st_size == 0
        prefix = "" if existing_empty else "\n"

        with self._path.open("a", encoding="utf-8") as f:
            f.write(f"{prefix}{content}")

        logger.debug(f"Content appended to MEMORY.md: {self._path}")
