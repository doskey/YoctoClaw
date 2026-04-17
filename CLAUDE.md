# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

YoctoClaw — ~1600 lines of Python personal AI Agent CLI. Unix pipe-native (`stdin | yc "prompt"`), dual Anthropic/OpenAI provider support, 4 dependencies. Core selling point: "fully understandable."

**Current status**: MVP implemented, 124 unit tests all passing.

## Development Commands

```bash
# Environment
python -m venv .venv && source .venv/bin/activate
pip install .

# Run
yc                              # REPL
yc "prompt"                     # Single command
cat file | yc "analyze"         # Pipe mode
yc --debug                      # Debug mode (full prompt audit)

# Tests
python -m pytest tests/ -v
python -m pytest tests/test_config.py -v          # Single module
python -m pytest tests/test_llm.py -v -k "smoke"  # Filter by name

# Code quality
ruff check .
mypy yoctoclaw/
```

## Architecture

Single-process asyncio, direct function calls between modules, no IPC.

**Data flow**: `main.py` (mode detection + session read/write) → `PromptAssembler` (loads SOUL/TOOLS/USER/MEMORY.md, assembles system prompt + history + tool schemas) → `AgentLoop` (LLM call → tool dispatch → result backfill loop) → JSONL persistence.

**Module dependency direction**:
```
main → agent → prompt, llm, tools/, events
                prompt → memory
```

**Implementation order** (fewest to most dependencies): `config → llm → tools → memory → prompt → agent → main`

**LLM Client strategy pattern**: `llm.py` internally handles format conversion between Anthropic content blocks and OpenAI function calls; `AgentLoop` is fully provider-agnostic.

## Key Design Decisions

- **ADR-006 Unix-first pivot**: Dropped HTTP Server, Rich terminal, standalone SessionManager, and Transport layer. REPL/pipe/session are all inlined into `main.py`. HTTP Server and Rich mentioned in `tasks/todo.md` Phase 3 are obsolete — ADR-006 takes precedence.
- **ADR-005 Fixed 5 tools**: `exec`, `read_file`, `write_file`, `edit_file`, `http_request`. No plugin system; `exec` is the universal escape hatch.
- **ADR-004 Full MEMORY.md injection**: No vector search or chunking — the entire file is pushed into the system prompt. Personal memory is <5000 tokens; retrieval overhead is not worth it.
- **Layered prompt**: System prompt is dynamically assembled from SOUL.md (personality) → runtime info → TOOLS.md (tool guide) → USER.md (user preferences) → MEMORY.md (memory). Users can edit each layer. Default templates live in `yoctoclaw/defaults/` and are copied to `~/.yoctoclaw/` on first run.
- **Workspace isolation**: `~/.yoctoclaw/workspace/` is the agent's dedicated workspace; write temporary files here to avoid polluting the user's project directory.
- **ADR-007 Dual provider**: Replaces the earlier Anthropic-only approach (ADR-003 superseded).

## Project Conventions

- `~/.yoctoclaw/` is the user data directory (config.yaml, SOUL.md, TOOLS.md, USER.md, MEMORY.md, workspace/, sessions/*.jsonl)
- Sessions are stored as append-only JSONL; each message carries a `ts` timestamp field
- Context window truncation priority: system prompt > tool defs > MEMORY.md > current message > history (oldest dropped first)
- Dangerous command blocking: rejected in all modes with an error string returned; users must run blocked commands manually or remove the prefix from `security.dangerous_commands` in config.yaml
- `exec` output truncation: >10000 chars → first 4000 + `[...truncated]` + last 4000
- `edit_file`'s `old_text` must match exactly once to prevent accidental bulk replacement

## Git Commit Rules

**No AI signatures**: commit messages and PRs must not contain any AI-related attribution (`Co-Authored-By: <AI>`, `Generated with <tool>`, AI tool name + emoji, etc.). Violations pollute git history.

Commit format follows Conventional Commits: `feat:` / `fix:` / `refactor:` / `chore:` / `docs:` / `test:`.

## Documentation

The development guide is in `docs/guides/development.md`.
