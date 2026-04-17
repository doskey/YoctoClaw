from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import __version__
from .agent import AgentLoop
from .config import Config, load_config
from .events import DoneEvent, TextEvent, ToolCallEvent, ToolResultEvent
from .llm import LLMClient
from .memory import MemoryStore
from .prompt import PromptAssembler
from .tools import ToolRegistry, register_builtin_tools

logger = logging.getLogger(__name__)

_DATA_DIR = Path.home() / ".yoctoclaw"
_SESSIONS_DIR = _DATA_DIR / "sessions"
_WORKSPACE_DIR = _DATA_DIR / "workspace"


# ── Session JSONL helpers ─────────────────────────────────────────────────────

def _safe_session_path(session_id: str) -> Path:
    """Convert session_id to a safe path, rejecting directory traversal."""
    # Keep only the filename part, stripping any directory separators
    safe_name = Path(session_id).name
    if not safe_name or safe_name != session_id:
        logger.warning(f"session_id contains illegal characters, normalized: {session_id!r} → {safe_name!r}")
    return _SESSIONS_DIR / f"{safe_name}.jsonl"


def _load_session(session_id: str) -> list[dict[str, Any]]:
    """Load session history from JSONL; return an empty list if the file does not exist."""
    path = _safe_session_path(session_id)
    if not path.exists():
        return []
    messages: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    record = json.loads(line)
                    record.pop("ts", None)  # Strip the timestamp added during persistence to avoid sending it to the LLM API
                    messages.append(record)
                except json.JSONDecodeError as e:
                    logger.warning(f"JSONL parse error (skipped): {e}")
    return messages


def _append_session(session_id: str, messages: list[dict[str, Any]]) -> None:
    """Append messages to JSONL, each with a ts field (UTC ISO 8601)."""
    _SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    path = _safe_session_path(session_id)
    ts = datetime.now(UTC).isoformat()
    with path.open("a", encoding="utf-8") as f:
        for msg in messages:
            record = {**msg, "ts": ts}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _reset_session(session_id: str) -> None:
    """Delete the JSONL file."""
    path = _safe_session_path(session_id)
    if path.exists():
        path.unlink()


def _list_sessions() -> list[str]:
    """Scan the sessions directory and return a list of available session IDs."""
    if not _SESSIONS_DIR.exists():
        return []
    return [p.stem for p in sorted(_SESSIONS_DIR.glob("*.jsonl"))]


# ── Component initialization ──────────────────────────────────────────────────

def _ensure_dirs() -> None:
    """Ensure the user data directory structure exists."""
    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    _SESSIONS_DIR.mkdir(exist_ok=True)
    _WORKSPACE_DIR.mkdir(exist_ok=True)


def _build_components(config: Config) -> tuple[AgentLoop, MemoryStore, LLMClient]:
    """Create all components from config and assemble the AgentLoop."""
    _ensure_dirs()
    llm = LLMClient(config.provider, config.api_key, config.model)
    registry = ToolRegistry()
    register_builtin_tools(
        registry, config.working_directory,
        config.dangerous_commands, config.allowed_paths,
    )
    memory = MemoryStore(_DATA_DIR)
    assembler = PromptAssembler(_DATA_DIR, _WORKSPACE_DIR)
    agent = AgentLoop(assembler, llm, registry, memory, config)
    return agent, memory, llm


# ── Event consumption ─────────────────────────────────────────────────────────

async def _consume_events(
    agent: AgentLoop,
    history: list[dict[str, Any]],
    user_message: str,
) -> list[dict[str, Any]]:
    """Run the agent loop, print events to stdout, return newly added messages (including user message)."""
    new_messages: list[dict[str, Any]] = [{"role": "user", "content": user_message}]

    async for event in agent.run(history, user_message):
        if isinstance(event, TextEvent):
            print(event.content, end="", flush=True)
        elif isinstance(event, ToolCallEvent):
            print(f"\n[tool: {event.name}] {event.input}")
        elif isinstance(event, ToolResultEvent):
            print(event.content)
        elif isinstance(event, DoneEvent):
            new_messages.extend(event.new_messages)
            print()

    return new_messages


# ── Helper: extract assistant text ───────────────────────────────────────────

def _extract_assistant_text(messages: list[dict[str, Any]]) -> str:
    """Extract and concatenate all text content from assistant role messages."""
    result = ""
    for m in messages:
        if m.get("role") == "assistant":
            content = m.get("content", "")
            if isinstance(content, str):
                result += content
            elif isinstance(content, list):
                result += "".join(
                    b.get("text", "") for b in content
                    if isinstance(b, dict) and b.get("type") == "text"
                )
    return result


# ── --record learning loop ────────────────────────────────────────────────────

async def _record_summary(
    llm: LLMClient,
    memory: MemoryStore,
    user_message: str,
    assistant_text: str,
) -> None:
    """Call the LLM to generate a one-sentence summary and append it to MEMORY.md."""
    prompt = (
        "Summarize the key point of the following conversation in one sentence, no more than 50 words.\n\n"
        f"User: {user_message}\nAssistant: {assistant_text}"
    )
    try:
        response = await llm.create_message(
            system="You are a conversation summarization assistant.",
            messages=[{"role": "user", "content": prompt}],
            tools=[],
            max_tokens=200,
        )
        summary = "".join(b.text for b in response.content if b.type == "text").strip()
        if summary:
            date = datetime.now(UTC).strftime("%Y-%m-%d")
            memory.append(f"- {date}: {summary}")
            logger.info(f"--record summary appended: {summary}")
    except Exception as e:
        logger.warning(f"--record summary generation failed: {e}")


# ── Run modes ─────────────────────────────────────────────────────────────────

async def _run_once(
    agent: AgentLoop,
    memory: MemoryStore,
    llm: LLMClient,
    session_id: str,
    user_message: str,
    *,
    load_history: bool = True,
    save_history: bool = True,
    record: bool = False,
) -> None:
    """Execute a single conversation turn (shared by single-command and pipe modes)."""
    history = _load_session(session_id) if load_history else []
    new_messages = await _consume_events(agent, history, user_message)
    if save_history:
        _append_session(session_id, new_messages)

    if record:
        assistant_text = _extract_assistant_text(new_messages)
        await _record_summary(llm, memory, user_message, assistant_text)


async def _run_repl(
    agent: AgentLoop,
    memory: MemoryStore,
    llm: LLMClient,
    session_id: str,
    *,
    record: bool = False,
) -> None:
    """Interactive REPL."""
    history = _load_session(session_id)
    print(f"YoctoClaw v{__version__} — session: {session_id}")

    while True:
        try:
            user_input = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user_input:
            continue
        if user_input in ("/exit", "/quit"):
            break
        if user_input == "/reset":
            _reset_session(session_id)
            history = []
            print("[Session reset]")
            continue
        if user_input == "/sessions":
            sessions = _list_sessions()
            print("Available sessions: " + (", ".join(sessions) if sessions else "(none)"))
            continue

        new_messages = await _consume_events(agent, history, user_input)
        _append_session(session_id, new_messages)
        history.extend({"role": m["role"], "content": m["content"]} for m in new_messages)

        if record:
            assistant_text = _extract_assistant_text(new_messages)
            await _record_summary(llm, memory, user_input, assistant_text)


# ── CLI entry point ───────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="yc", description="YoctoClaw — Personal AI Agent")
    parser.add_argument("prompt", nargs="?", default=None, help="Prompt for single-command / pipe mode")
    parser.add_argument("--session", default="default", help="Session ID (default: default)")
    parser.add_argument("--record", action="store_true", help="Automatically append interaction summaries to MEMORY.md")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    parser.add_argument("--config", default=None, help="Path to a custom config file")
    return parser.parse_args()


def cli() -> None:
    """CLI entry point: detect pipe / single-command / REPL mode, load config, and start the agent."""
    args = _parse_args()

    log_level = logging.DEBUG if args.debug else logging.WARNING
    logging.basicConfig(level=log_level, format="%(levelname)s %(name)s: %(message)s")

    config_path = Path(args.config) if args.config else None
    config = load_config(config_path)
    agent, memory, llm = _build_components(config)

    is_pipe = not sys.stdin.isatty()

    try:
        if is_pipe:
            # Pipe mode: combine stdin content with the command-line prompt
            stdin_content = sys.stdin.read().strip()
            prompt = args.prompt or ""
            if stdin_content and prompt:
                user_message = f"{stdin_content}\n\n{prompt}"
            else:
                user_message = stdin_content or prompt
            if not user_message:
                return
            # Pipe mode is stateless by default (no history load/save), unless --session is explicit
            explicit_session = args.session != "default"
            asyncio.run(_run_once(
                agent, memory, llm, args.session, user_message,
                load_history=explicit_session, save_history=explicit_session,
                record=args.record,
            ))
        elif args.prompt:
            # Single-command mode
            asyncio.run(_run_once(
                agent, memory, llm, args.session, args.prompt,
                load_history=True, record=args.record,
            ))
        else:
            # REPL mode
            asyncio.run(_run_repl(
                agent, memory, llm, args.session,
                record=args.record,
            ))
    except KeyboardInterrupt:
        print("\nGoodbye.")
        sys.exit(0)


if __name__ == "__main__":
    cli()
