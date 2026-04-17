from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

_DEFAULT_DANGEROUS_COMMANDS = ["rm -rf /", "mkfs", "dd if=", "shutdown", "reboot"]


@dataclass
class Config:
    """YoctoClaw configuration"""

    # LLM-related
    provider: str = "anthropic"
    model: str = "claude-sonnet-4-20250514"
    api_key: str = ""
    max_context_tokens: int = 180000
    max_output_tokens: int = 8192
    # Agent-related
    max_tool_rounds: int = 20
    working_directory: str = "."
    # Security-related
    dangerous_commands: list[str] = field(default_factory=lambda: list(_DEFAULT_DANGEROUS_COMMANDS))
    allowed_paths: list[str] | None = None


def _expand_env_vars(value: Any) -> Any:
    """Recursively replace ${ENV_VAR} in string values with the corresponding environment variable"""
    if isinstance(value, str):
        return re.sub(r"\$\{(\w+)\}", lambda m: os.environ.get(m.group(1), ""), value)
    if isinstance(value, dict):
        return {k: _expand_env_vars(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env_vars(item) for item in value]
    return value


def load_config(path: Path | None = None) -> Config:
    """Load configuration from a YAML file; return default Config if the file does not exist.

    Args:
        path: Path to the config file; defaults to ~/.yoctoclaw/config.yaml
    """
    config_path = path or Path.home() / ".yoctoclaw" / "config.yaml"

    if not config_path.exists():
        logger.debug(f"Config file not found, using defaults: {config_path}")
        # When config file is absent, check env vars for both providers
        # OPENAI_API_KEY has lower priority than ANTHROPIC_API_KEY (default provider is anthropic)
        api_key = os.environ.get("ANTHROPIC_API_KEY", "") or os.environ.get("OPENAI_API_KEY", "")
        return Config(
            api_key=api_key,
        )

    with config_path.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    raw = _expand_env_vars(raw)

    llm: dict[str, Any] = raw.get("llm", {})
    agent: dict[str, Any] = raw.get("agent", {})
    security: dict[str, Any] = raw.get("security", {})

    provider = llm.get("provider", "anthropic")
    api_key = llm.get("api_key", "")

    # Fall back to env var if api_key is empty
    if not api_key:
        env_var = "OPENAI_API_KEY" if provider == "openai" else "ANTHROPIC_API_KEY"
        api_key = os.environ.get(env_var, "")
        if api_key:
            logger.debug(f"api_key not set in config, read from env var {env_var}")

    return Config(
        provider=provider,
        model=llm.get("model", "claude-sonnet-4-20250514"),
        api_key=api_key,
        max_context_tokens=llm.get("max_context_tokens", 180000),
        max_output_tokens=llm.get("max_output_tokens", 8192),
        max_tool_rounds=agent.get("max_tool_rounds", 20),
        working_directory=agent.get("working_directory", "."),
        dangerous_commands=security.get("dangerous_commands", list(_DEFAULT_DANGEROUS_COMMANDS)),
        allowed_paths=security.get("allowed_paths"),
    )
