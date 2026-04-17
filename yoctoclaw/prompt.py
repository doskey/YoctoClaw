from __future__ import annotations

import json
import logging
import os
import platform
from collections.abc import Callable
from importlib import resources
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Template files to copy from defaults/ to the user directory on first run
_DEFAULT_FILES = ("SOUL.md", "TOOLS.md", "USER.md")


class PromptAssembler:
    """Dynamically assembles the system prompt from SOUL.md / TOOLS.md / USER.md / MEMORY.md."""

    def __init__(self, data_dir: Path, workspace_dir: Path) -> None:
        """
        Args:
            data_dir:      User data directory (~/.yoctoclaw/), where MD files are stored
            workspace_dir: Agent-exclusive workspace directory
        """
        self._data_dir = data_dir
        self._workspace_dir = workspace_dir
        self._ensure_defaults()

    def _ensure_defaults(self) -> None:
        """On first run, copy default MD templates to the user data directory (does not overwrite existing files)."""
        defaults_pkg = resources.files("yoctoclaw.defaults")
        for name in _DEFAULT_FILES:
            target = self._data_dir / name
            if target.exists():
                continue
            source = defaults_pkg / name
            target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
            logger.info(f"Created default {name}: {target}")

    def _load_md(self, name: str) -> str:
        """Load an MD file from the user data directory; return empty string if not found."""
        path = self._data_dir / name
        if not path.exists():
            return ""
        content = path.read_text(encoding="utf-8").strip()
        return content

    def assemble(
        self,
        user_message: str,
        history: list[dict[str, Any]],
        memory: str | None,
        tools: list[dict[str, Any]],
        max_context_tokens: int,
        count_tokens_fn: Callable[[list[dict[str, Any]]], int],
        working_directory: str | None = None,
    ) -> dict[str, Any]:
        """Assemble the complete API request payload.

        System prompt assembly order: SOUL → runtime info → TOOLS → USER → MEMORY
        Context truncation priority: system prompt > tool defs > current message > history (oldest dropped first).
        """
        # ── Assemble system prompt ──────────────────────────────────────────
        cwd = str(Path(working_directory).resolve()) if working_directory else os.getcwd()

        soul = self._load_md("SOUL.md")
        tools_guide = self._load_md("TOOLS.md")
        user_prefs = self._load_md("USER.md")

        # Replace workspace path placeholder in TOOLS.md
        if tools_guide:
            tools_guide = tools_guide.replace(
                "{workspace_path}", str(self._workspace_dir)
            )

        sections: list[str] = []

        if soul:
            sections.append(soul)

        # Runtime information
        sections.append(
            f"## Runtime Environment\n\n"
            f"- Working directory: {cwd}\n"
            f"- Operating system: {platform.system()} {platform.release()}\n"
            f"- Workspace: {self._workspace_dir}"
        )

        if tools_guide:
            sections.append(tools_guide)

        if user_prefs:
            sections.append(user_prefs)

        if memory:
            sections.append(f"## User Memory\n\n{memory}")

        system_prompt = "\n\n---\n\n".join(sections)

        # ── Message list and truncation ─────────────────────────────────────
        current_message: dict[str, Any] = {"role": "user", "content": user_message}

        system_tokens = count_tokens_fn([{"role": "user", "content": system_prompt}])
        tools_tokens = count_tokens_fn(
            [{"role": "user", "content": json.dumps(tools, ensure_ascii=False)}]
        )
        current_msg_tokens = count_tokens_fn([current_message])

        fixed_tokens = system_tokens + tools_tokens + current_msg_tokens
        history_budget = max(max_context_tokens - fixed_tokens, 0)

        if fixed_tokens > max_context_tokens:
            logger.warning(
                f"Fixed portion ({fixed_tokens} tokens) exceeds context window ({max_context_tokens}); "
                "all history will be dropped; request may be rejected by the provider"
            )

        logger.debug(
            f"Token budget: total={max_context_tokens}, fixed={fixed_tokens}, "
            f"history available={history_budget}"
        )

        # Drop from the oldest turn first, in assistant/user turn pairs
        trimmed_history = list(history)
        while trimmed_history:
            used = count_tokens_fn(trimmed_history)
            if used <= history_budget:
                break
            dropped = trimmed_history.pop(0)
            logger.debug(f"Context limit exceeded, dropping oldest message: role={dropped.get('role')}")
            while trimmed_history and trimmed_history[0].get("role") == "user":
                content = trimmed_history[0].get("content")
                if isinstance(content, list) and any(
                    isinstance(b, dict) and b.get("type") == "tool_result"
                    for b in content
                ):
                    trimmed_history.pop(0)
                else:
                    break

        messages = trimmed_history + [current_message]

        return {
            "system": system_prompt,
            "messages": messages,
            "tools": tools,
        }
