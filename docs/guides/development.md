# Development Guide

> Version: v2.1 — 2026-04-11 (layered prompt revision)

---

## 1. Requirements

- Python >= 3.11 (uses match/case, type annotation features, etc.)
- Recommended: manage virtual environments with `venv` or `uv`

```bash
python -m venv .venv
source .venv/bin/activate
```

---

## 2. Installation and Dependencies

```bash
pip install .
```

After installation, the entry commands are `yc` (and `yoctoclaw`), mapped to `yoctoclaw/main.py:cli`.

### Full Dependency List

| Package | Version | Purpose |
|---------|---------|---------|
| `anthropic` | `>=0.42.0` | Anthropic SDK, streaming + tool_use support |
| `openai` | `>=1.0.0` | OpenAI SDK, streaming + tool_calls support |
| `pyyaml` | `>=6.0` | Parse `~/.yoctoclaw/config.yaml` |
| `httpx` | `>=0.27.0` | Async client for the http_request tool |

4 dependencies, no native dependencies, pure Python.

---

## 3. Project Structure

```
yoctoclaw/
├── main.py          # Entry point: CLI arg parsing, pipe detection, REPL, session JSONL read/write
├── config.py        # Config loading (YAML + environment variable overrides)
├── agent.py         # AgentLoop core loop
├── prompt.py        # PromptAssembler(data_dir, workspace_dir): dynamically assembles layered system prompt
├── llm.py           # LLMClient (Anthropic / OpenAI dual provider)
├── memory.py        # MemoryStore (MEMORY.md read/write + --record summary append)
├── events.py        # Event type definitions
├── defaults/        # Built-in default prompt files, copied to ~/.yoctoclaw/ on first run
│   ├── SOUL.md      # Agent identity and behavioral principles (system prompt layer 1)
│   ├── TOOLS.md     # Tool usage instructions (system prompt layer 3)
│   └── USER.md      # User preferences placeholder (system prompt layer 4)
└── tools/
    ├── __init__.py  # ToolRegistry
    ├── exec_tool.py
    ├── file_tools.py
    └── http_tool.py
```

---

## 4. Recommended Implementation Order

Implement modules in the following order, writing a smoke test immediately after each module is complete.

```
config → llm → tools → memory → prompt → agent → main
```

**Rationale**: Earlier modules have fewer dependencies and can be verified independently. `agent` depends on all modules except `main`; `main` is the final assembly layer (contains REPL, pipe detection, session read/write).

---

## 5. Coding Standards

### Python Version and Syntax

- Target Python 3.11+; use `match/case`, `dataclass`, `Self` type, etc.
- Every file must start with:

```python
from __future__ import annotations
```

### Type Annotations

- All functions (including private methods) must have complete type annotations
- Annotate `-> None` even when returning nothing
- Use `collections.abc.AsyncIterator` for async generator return types

### Async

- Async-first: all I/O operations (LLM calls, file I/O, subprocesses) use `async/await`
- Subprocesses: use `asyncio.create_subprocess_shell`
- HTTP requests: use `httpx.AsyncClient`

### Logging and Exceptions

- Use the `logging` module; bare `print` is not allowed (except for CLI user-visible output)
- No bare `except:`; always catch specific exception types

```python
# Wrong
try:
    ...
except:
    pass

# Correct
try:
    ...
except (anthropic.RateLimitError, openai.RateLimitError) as e:
    logger.warning("rate limit: %s", e)
```

### Comments

- Code comments in Chinese
- Public classes and functions should have docstrings (in Chinese)

### String Formatting

- Use f-strings exclusively; `%` formatting and `.format()` are not allowed

---

## 6. Testing Strategy

### Per-module Smoke Tests

After implementing each module, write a minimal smoke test immediately to verify the core path works:

```bash
# Example: verify config module
python -m pytest tests/test_config.py -v

# Example: verify llm module (requires ANTHROPIC_API_KEY)
python -m pytest tests/test_llm.py -v -k "smoke"
```

### Integration Tests

Once all modules are complete, run end-to-end integration tests:

1. Single command: `yc "create a Python file and write hello world to it"`
2. Pipe mode: `echo "test content" | yc "analyze this content"`
3. REPL mode: start `yc`, execute a multi-step task, verify tool calls are correct

```bash
python -m pytest tests/test_integration.py -v
```

### Test Tools

- Framework: `pytest`
- Async tests: `pytest-asyncio`
- External API mocking: `pytest-mock` + `unittest.mock.AsyncMock`

---

## 7. Debugging

Add the `--debug` flag at startup to print the full prompt and API interaction details:

```bash
yc --debug
```

Debug mode outputs:
- The fully assembled messages list (including system prompt)
- Each LLM API request payload (token count)
- Raw input and output for each tool call
- Logs when context is truncated (which history rounds were dropped)

You can also enable debug mode via an environment variable:

```bash
YOCTOCLAW_DEBUG=1 yc
```
