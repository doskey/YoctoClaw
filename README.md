# YoctoClaw

A personal AI agent CLI in ~1600 lines of Python. Unix pipe native, dual provider, 4 dependencies. Small enough to read entirely.

## What is this?

YoctoClaw (`yc`) is a self-contained AI agent you run from the terminal. The entire codebase is around 1600 lines — not as a constraint, but as a design goal. You can read the whole thing in an afternoon and understand exactly what it does. No magic, no hidden layers.

It speaks to Anthropic Claude or OpenAI GPT, executes shell commands and file operations on your behalf, and persists session history as plain JSONL. The Unix pipe interface is a first-class citizen: pipe anything in, get structured output back.

## Features

- **Fully understandable** — ~1600 lines total; read the source, own the tool
- **Unix pipe native** — `cat error.log | yc "what's wrong?"` works as expected
- **Dual provider** — Anthropic Claude and OpenAI GPT, switchable via config
- **Minimal dependencies** — `anthropic`, `openai`, `pyyaml`, `httpx`, nothing else
- **Layered prompt customization** — edit `SOUL.md`, `TOOLS.md`, `USER.md` to shape behavior
- **Learning loop** — `--record` appends a one-line LLM summary to `MEMORY.md` after each turn
- **Transparent sessions** — history stored as append-only JSONL; `--debug` prints the full prompt

## Quick Start

Requires Python ≥ 3.11.

```bash
git clone https://github.com/doskey/YoctoClaw.git && cd YoctoClaw
python -m venv .venv && source .venv/bin/activate
pip install .
export ANTHROPIC_API_KEY=sk-ant-...
yc "hello"
```

## Usage

```bash
# Interactive REPL (default when no stdin pipe)
yc

# One-shot command
yc "list all Python files in this directory"

# Pipe mode — stdin content is prepended to the prompt
cat error.log | yc "analyze this error and suggest a fix"
git diff | yc "write a commit message"

# With a named session (persists history across invocations)
yc --session myproject "what did we decide last time?"

# Record mode — appends a one-line summary to MEMORY.md after each turn
cat deploy.log | yc --record "summarize the deployment issues"

# Debug mode — prints the full assembled prompt
yc --debug "hello"
```

REPL built-in commands: `/reset` (clear session), `/sessions` (list saved sessions), `/exit` or `/quit`.

## Configuration

On first run, `~/.yoctoclaw/` is created automatically with default files. The config lives at `~/.yoctoclaw/config.yaml`.

```yaml
llm:
  provider: anthropic                    # or: openai
  model: claude-sonnet-4-20250514        # or: gpt-4o, etc.
  api_key: ${ANTHROPIC_API_KEY}          # env var reference
  max_context_tokens: 180000
  max_output_tokens: 8192

agent:
  max_tool_rounds: 20
  working_directory: .

security:
  dangerous_commands:                    # prefixes that are always blocked
    - "rm -rf /"
    - mkfs
    - "dd if="
    - shutdown
    - reboot
  allowed_paths: null                    # restrict file access (null = unrestricted)
```

If no config file exists, `yc` falls back to the `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` environment variable with default settings.

For OpenAI:

```yaml
llm:
  provider: openai
  model: gpt-4o
  api_key: ${OPENAI_API_KEY}
  max_context_tokens: 128000
  max_output_tokens: 4096
```

## Customization

`~/.yoctoclaw/` holds four Markdown files that shape the system prompt. Edit them freely — upgrades never overwrite them.

| File | Purpose |
|------|---------|
| `SOUL.md` | Agent identity, behavior rules, communication style |
| `TOOLS.md` | Tool usage guidance injected into the system prompt |
| `USER.md` | Your preferences and context (language, coding style, projects) |
| `MEMORY.md` | Long-term memory; `--record` appends summaries here automatically |

These are assembled in order into the system prompt on every turn. The layering is explicit and readable — see `yoctoclaw/prompt.py`.

## Architecture

Single-process `asyncio`. No IPC, no HTTP server, no plugin system.

```
main.py  →  agent.py  →  prompt.py, llm.py, tools/
                          prompt.py  →  memory.py
```

`main.py` detects the run mode (pipe / one-shot / REPL), handles session JSONL I/O, and owns the event loop. `PromptAssembler` loads the Markdown layers and assembles the system prompt. `AgentLoop` drives the LLM call → tool dispatch → result backfill cycle. `LLMClient` normalizes Anthropic content blocks and OpenAI function calls into a common format so `AgentLoop` is provider-agnostic.

Sessions are append-only JSONL files in `~/.yoctoclaw/sessions/`. Each record carries a `ts` (UTC ISO 8601) field. The agent's scratch space is `~/.yoctoclaw/workspace/` — tools write temporary files there rather than into your project directory.

## Built-in Tools

| Tool | Description |
|------|-------------|
| `exec` | Run a shell command. Output >10 000 chars is truncated (first + last 4000). Blocked prefixes are rejected outright. |
| `read_file` | Read a file with optional line-range slicing (`start_line` / `end_line`). Files >1 MB require a range. |
| `write_file` | Write (or overwrite) a file. Parent directories are created automatically. |
| `edit_file` | Exact string replacement. `old_text` must match exactly once — no accidental bulk edits. |
| `http_request` | HTTP GET / POST / PUT / DELETE via `httpx`. For large downloads use `exec curl`. |

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Run tests
python -m pytest tests/ -v

# Lint and type-check
ruff check .
mypy yoctoclaw/
```

The test suite has no network calls — all LLM and HTTP interactions are mocked.

## License

MIT
