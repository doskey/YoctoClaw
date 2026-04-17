from __future__ import annotations

import yaml

from yoctoclaw.config import Config, load_config

_DEFAULT_DANGEROUS = ["rm -rf /", "mkfs", "dd if=", "shutdown", "reboot"]


# ---------------------------------------------------------------------------
# 1. Return default Config when file does not exist
# ---------------------------------------------------------------------------


def test_load_config_file_not_found(tmp_path):
    """Should return a default Config without raising an exception when the config file does not exist."""
    cfg = load_config(tmp_path / "nonexistent.yaml")
    assert isinstance(cfg, Config)


def test_load_config_file_not_found_returns_defaults(tmp_path):
    """Each field should have a reasonable default value when the file does not exist."""
    cfg = load_config(tmp_path / "nonexistent.yaml")
    assert cfg.provider == "anthropic"
    assert cfg.model == "claude-sonnet-4-20250514"
    assert cfg.max_tool_rounds == 20
    assert cfg.dangerous_commands == _DEFAULT_DANGEROUS


# ---------------------------------------------------------------------------
# 2. Normal YAML file loading
# ---------------------------------------------------------------------------


def test_load_config_reads_llm_section(tmp_path):
    """Fields in the YAML llm section should be correctly mapped to Config."""
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        yaml.dump(
            {
                "llm": {
                    "provider": "openai",
                    "model": "gpt-4o",
                    "api_key": "sk-test",
                    "max_context_tokens": 64000,
                    "max_output_tokens": 4096,
                }
            }
        )
    )
    cfg = load_config(config_file)
    assert cfg.provider == "openai"
    assert cfg.model == "gpt-4o"
    assert cfg.api_key == "sk-test"
    assert cfg.max_context_tokens == 64000
    assert cfg.max_output_tokens == 4096


def test_load_config_reads_agent_section(tmp_path):
    """Fields in the YAML agent section should be correctly mapped to Config."""
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        yaml.dump(
            {
                "agent": {
                    "max_tool_rounds": 5,
                    "working_directory": "/tmp",
                }
            }
        )
    )
    cfg = load_config(config_file)
    assert cfg.max_tool_rounds == 5
    assert cfg.working_directory == "/tmp"


def test_load_config_reads_security_section(tmp_path):
    """Fields in the YAML security section should be correctly mapped to Config."""
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        yaml.dump(
            {
                "security": {
                    "dangerous_commands": ["rm -rf /"],
                    "allowed_paths": ["/home/user"],
                }
            }
        )
    )
    cfg = load_config(config_file)
    assert cfg.dangerous_commands == ["rm -rf /"]
    assert cfg.allowed_paths == ["/home/user"]


# ---------------------------------------------------------------------------
# 3. Environment variable substitution — variable exists
# ---------------------------------------------------------------------------


def test_load_config_env_var_substitution(tmp_path, monkeypatch):
    """${TEST_KEY} in YAML should be replaced with the corresponding environment variable value."""
    monkeypatch.setenv("TEST_KEY", "abc")
    config_file = tmp_path / "config.yaml"
    config_file.write_text("llm:\n  api_key: ${TEST_KEY}\n")
    cfg = load_config(config_file)
    assert cfg.api_key == "abc"


# ---------------------------------------------------------------------------
# 4. Environment variable substitution — variable does not exist
# ---------------------------------------------------------------------------


def test_load_config_env_var_missing_becomes_empty(tmp_path, monkeypatch):
    """${NONEXISTENT} in YAML should be replaced with an empty string when the variable is not set."""
    monkeypatch.delenv("NONEXISTENT", raising=False)
    # Also clear provider env var fallbacks to avoid interference from real environment variables
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    config_file = tmp_path / "config.yaml"
    config_file.write_text("llm:\n  api_key: ${NONEXISTENT}\n")
    cfg = load_config(config_file)
    assert cfg.api_key == ""


# ---------------------------------------------------------------------------
# 5. Config() default value validation
# ---------------------------------------------------------------------------


def test_config_default_provider():
    """Config() default provider should be 'anthropic'."""
    assert Config().provider == "anthropic"


def test_config_default_model():
    """Config() default model should be 'claude-sonnet-4-20250514'."""
    assert Config().model == "claude-sonnet-4-20250514"


def test_config_default_max_tool_rounds():
    """Config() default max_tool_rounds should be 20."""
    assert Config().max_tool_rounds == 20


def test_config_default_dangerous_commands():
    """Config() default dangerous_commands should contain the preset dangerous command list."""
    assert Config().dangerous_commands == _DEFAULT_DANGEROUS


def test_config_default_dangerous_commands_is_independent_copy():
    """The dangerous_commands lists of two Config() instances should be independent of each other."""
    a = Config()
    b = Config()
    a.dangerous_commands.append("extra")
    assert "extra" not in b.dangerous_commands


def test_config_default_allowed_paths_is_none():
    """Config() default allowed_paths should be None."""
    assert Config().allowed_paths is None


# ---------------------------------------------------------------------------
# 6. Partial config — only llm.provider provided; rest uses defaults
# ---------------------------------------------------------------------------


def test_load_config_partial_yaml_uses_defaults(tmp_path):
    """When YAML only provides llm.provider, all other fields should retain their default values."""
    config_file = tmp_path / "config.yaml"
    config_file.write_text("llm:\n  provider: bedrock\n")
    cfg = load_config(config_file)
    assert cfg.provider == "bedrock"
    assert cfg.model == "claude-sonnet-4-20250514"
    assert cfg.max_tool_rounds == 20
    assert cfg.dangerous_commands == _DEFAULT_DANGEROUS
    assert cfg.allowed_paths is None
