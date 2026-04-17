from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from yoctoclaw.tools import ToolDefinition

logger = logging.getLogger(__name__)

_MAX_FILE_SIZE = 1024 * 1024  # 1MB


def _resolve_path(path: str, working_directory: str) -> Path:
    """Resolve a path relative to working_directory into a canonical absolute path (resolving .. and symlinks)."""
    p = Path(path)
    if p.is_absolute():
        return p.resolve()
    return (Path(working_directory) / p).resolve()


def _check_path_allowed(resolved: Path, allowed_paths: list[str] | None) -> str | None:
    """Check whether the resolved absolute path is within the allowed list. allowed_paths=None means no restriction.

    Returns an error message string; returns None if the path is allowed.
    """
    if allowed_paths is None:
        return None

    for allowed in allowed_paths:
        allowed_resolved = Path(allowed).resolve()
        try:
            resolved.relative_to(allowed_resolved)
            return None
        except ValueError:
            continue

    return f"[Error] Path is outside the allowed scope: {resolved}"


def create_read_file_tool(
    allowed_paths: list[str] | None,
    working_directory: str = ".",
) -> ToolDefinition:
    """Create a file reading tool."""

    async def handler(input: dict[str, Any]) -> str:
        path: str = input["path"]
        start_line: int | None = input.get("start_line")
        end_line: int | None = input.get("end_line")

        # Resolve to absolute path first, then validate against the allowlist
        file_path = _resolve_path(path, working_directory)
        err = _check_path_allowed(file_path, allowed_paths)
        if err:
            return err

        if not file_path.exists():
            return f"[Error] File not found: {path}"

        size = file_path.stat().st_size
        if size > _MAX_FILE_SIZE and start_line is None and end_line is None:
            return f"[Error] File too large ({size} bytes); use start_line/end_line to specify a line range"

        # Read content; fall back to latin-1 if UTF-8 fails
        try:
            content = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            logger.debug(f"UTF-8 decode failed, falling back to latin-1: {path}")
            content = file_path.read_text(encoding="latin-1")

        # Line slicing (1-based, inclusive on both ends)
        if start_line is not None or end_line is not None:
            lines = content.splitlines(keepends=True)
            sl = (start_line - 1) if start_line is not None else 0
            el = end_line if end_line is not None else len(lines)
            content = "".join(lines[sl:el])

        return content

    return ToolDefinition(
        name="read_file",
        description="Read the contents of a file at the specified path. Supports text files.",
        input_schema={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Absolute or relative path to the file",
                },
                "start_line": {
                    "type": "integer",
                    "description": "Starting line number (1-based), optional",
                },
                "end_line": {
                    "type": "integer",
                    "description": "Ending line number (inclusive), optional",
                },
            },
            "required": ["path"],
        },
        handler=handler,
    )


def create_write_file_tool(
    allowed_paths: list[str] | None,
    working_directory: str = ".",
) -> ToolDefinition:
    """Create a file writing tool."""

    async def handler(input: dict[str, Any]) -> str:
        path: str = input["path"]
        content: str = input["content"]

        file_path = _resolve_path(path, working_directory)
        err = _check_path_allowed(file_path, allowed_paths)
        if err:
            return err

        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content, encoding="utf-8")

        byte_count = len(content.encode("utf-8"))
        logger.debug(f"Written file: {path}, {byte_count} bytes")
        return f"[Written] {path} ({byte_count} bytes)"

    return ToolDefinition(
        name="write_file",
        description="Write content to a file at the specified path, overwriting if it exists. Parent directories are created automatically.",
        input_schema={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Absolute or relative path to the target file",
                },
                "content": {
                    "type": "string",
                    "description": "Content to write to the file",
                },
            },
            "required": ["path", "content"],
        },
        handler=handler,
    )


def create_edit_file_tool(
    allowed_paths: list[str] | None,
    working_directory: str = ".",
) -> ToolDefinition:
    """Create a file editing tool (exact string replacement)."""

    async def handler(input: dict[str, Any]) -> str:
        path: str = input["path"]
        old_text: str = input["old_text"]
        new_text: str = input["new_text"]

        file_path = _resolve_path(path, working_directory)
        err = _check_path_allowed(file_path, allowed_paths)
        if err:
            return err

        if not file_path.exists():
            return f"[Error] File not found: {path}"

        try:
            content = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            content = file_path.read_text(encoding="latin-1")

        count = content.count(old_text)
        if count == 0:
            return "[Error] old_text not found in file"
        if count >= 2:
            return f"[Error] old_text appears {count} times in the file; it must match exactly once"

        new_content = content.replace(old_text, new_text, 1)
        file_path.write_text(new_content, encoding="utf-8")

        logger.debug(f"Edited file: {path}")
        return f"[Edited] {path}"

    return ToolDefinition(
        name="edit_file",
        description="Perform an exact string replacement in a file. old_text must appear exactly once in the file.",
        input_schema={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Absolute or relative path to the target file",
                },
                "old_text": {
                    "type": "string",
                    "description": "The original text to replace (must appear exactly once in the file)",
                },
                "new_text": {
                    "type": "string",
                    "description": "The replacement text",
                },
            },
            "required": ["path", "old_text", "new_text"],
        },
        handler=handler,
    )
