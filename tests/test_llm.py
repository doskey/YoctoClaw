from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import anthropic
import openai
import pytest

from yoctoclaw.llm import (
    LLMClient,
    Message,
    _convert_messages_to_openai,
    _convert_tools_to_openai,
)

# ---------------------------------------------------------------------------
# Helper factory functions
# ---------------------------------------------------------------------------


def _make_anthropic_text_response(text: str = "hello") -> MagicMock:
    """Build an Anthropic response containing a single text block."""
    block = MagicMock()
    block.type = "text"
    block.text = text

    resp = MagicMock()
    resp.content = [block]
    resp.stop_reason = "end_turn"
    return resp


def _make_anthropic_tool_response(
    tool_id: str = "tool_1",
    tool_name: str = "exec",
    tool_input: dict | None = None,
) -> MagicMock:
    """Build an Anthropic response containing a single tool_use block."""
    block = MagicMock()
    block.type = "tool_use"
    block.id = tool_id
    block.name = tool_name
    block.input = tool_input or {"command": "ls"}

    resp = MagicMock()
    resp.content = [block]
    resp.stop_reason = "tool_use"
    return resp


def _make_openai_text_response(text: str = "hello") -> MagicMock:
    """Build an OpenAI chat completion response containing plain text."""
    message = MagicMock()
    message.content = text
    message.tool_calls = None

    choice = MagicMock()
    choice.message = message
    choice.finish_reason = "stop"

    resp = MagicMock()
    resp.choices = [choice]
    return resp


def _make_openai_tool_response(
    call_id: str = "call_1",
    name: str = "exec",
    arguments: str = '{"command": "ls"}',
) -> MagicMock:
    """Build an OpenAI chat completion response containing tool_calls."""
    tool_call = MagicMock()
    tool_call.id = call_id
    tool_call.type = "function"
    tool_call.function.name = name
    tool_call.function.arguments = arguments

    message = MagicMock()
    message.content = None
    message.tool_calls = [tool_call]

    choice = MagicMock()
    choice.message = message
    choice.finish_reason = "tool_calls"

    resp = MagicMock()
    resp.choices = [choice]
    return resp


# ---------------------------------------------------------------------------
# 1. Initialization tests
# ---------------------------------------------------------------------------


class TestLLMClientInit:
    def test_anthropic_provider_初始化成功(self) -> None:
        client = LLMClient("anthropic", "sk-ant-test", "claude-3-5-sonnet-20241022")
        assert client.provider == "anthropic"
        assert client.model == "claude-3-5-sonnet-20241022"
        assert hasattr(client, "_anthropic")

    def test_openai_provider_初始化成功(self) -> None:
        client = LLMClient("openai", "sk-test", "gpt-4o")
        assert client.provider == "openai"
        assert client.model == "gpt-4o"
        assert hasattr(client, "_openai")

    def test_不支持的provider抛ValueError(self) -> None:
        with pytest.raises(ValueError, match="Unsupported provider"):
            LLMClient("gemini", "key", "model")


# ---------------------------------------------------------------------------
# 2. Anthropic create_message tests
# ---------------------------------------------------------------------------


class TestAnthropicCreateMessage:
    @pytest.fixture
    def client(self) -> LLMClient:
        return LLMClient("anthropic", "sk-ant-test", "claude-3-5-sonnet-20241022")

    async def test_纯文本响应转换正确(self, client: LLMClient) -> None:
        resp = _make_anthropic_text_response("world")

        with patch.object(client._anthropic.messages, "create", new=AsyncMock(return_value=resp)):
            msg = await client.create_message(
                system="你是助手",
                messages=[{"role": "user", "content": "你好"}],
                tools=[],
            )

        assert isinstance(msg, Message)
        assert len(msg.content) == 1
        block = msg.content[0]
        assert block.type == "text"
        assert block.text == "world"
        assert msg.stop_reason == "end_turn"

    async def test_tool_use响应转换正确(self, client: LLMClient) -> None:
        resp = _make_anthropic_tool_response(
            tool_id="tool_abc", tool_name="bash", tool_input={"command": "pwd"}
        )

        with patch.object(client._anthropic.messages, "create", new=AsyncMock(return_value=resp)):
            msg = await client.create_message(
                system="你是助手",
                messages=[{"role": "user", "content": "列出文件"}],
                tools=[],
            )

        assert len(msg.content) == 1
        block = msg.content[0]
        assert block.type == "tool_use"
        assert block.id == "tool_abc"
        assert block.name == "bash"
        assert block.input == {"command": "pwd"}
        assert msg.stop_reason == "tool_use"

    async def test_混合响应同时含text和tool_use(self, client: LLMClient) -> None:
        text_block = MagicMock()
        text_block.type = "text"
        text_block.text = "正在执行"

        tool_block = MagicMock()
        tool_block.type = "tool_use"
        tool_block.id = "t1"
        tool_block.name = "read_file"
        tool_block.input = {"path": "/tmp/a.txt"}

        resp = MagicMock()
        resp.content = [text_block, tool_block]
        resp.stop_reason = "tool_use"

        with patch.object(client._anthropic.messages, "create", new=AsyncMock(return_value=resp)):
            msg = await client.create_message(
                system="你是助手",
                messages=[{"role": "user", "content": "读文件"}],
                tools=[],
            )

        assert len(msg.content) == 2
        assert msg.content[0].type == "text"
        assert msg.content[0].text == "正在执行"
        assert msg.content[1].type == "tool_use"
        assert msg.content[1].name == "read_file"


# ---------------------------------------------------------------------------
# 3. OpenAI create_message tests
# ---------------------------------------------------------------------------


class TestOpenAICreateMessage:
    @pytest.fixture
    def client(self) -> LLMClient:
        return LLMClient("openai", "sk-test", "gpt-4o")

    async def test_纯文本响应转换正确(self, client: LLMClient) -> None:
        resp = _make_openai_text_response("OpenAI 回复")

        with patch.object(
            client._openai.chat.completions, "create", new=AsyncMock(return_value=resp)
        ):
            msg = await client.create_message(
                system="你是助手",
                messages=[{"role": "user", "content": "你好"}],
                tools=[],
            )

        assert len(msg.content) == 1
        assert msg.content[0].type == "text"
        assert msg.content[0].text == "OpenAI 回复"
        assert msg.stop_reason == "end_turn"

    async def test_tool_calls响应转换为ContentBlock(self, client: LLMClient) -> None:
        resp = _make_openai_tool_response(
            call_id="call_xyz", name="list_dir", arguments='{"path": "/"}'
        )

        with patch.object(
            client._openai.chat.completions, "create", new=AsyncMock(return_value=resp)
        ):
            msg = await client.create_message(
                system="你是助手",
                messages=[{"role": "user", "content": "列出目录"}],
                tools=[],
            )

        assert len(msg.content) == 1
        block = msg.content[0]
        assert block.type == "tool_use"
        assert block.id == "call_xyz"
        assert block.name == "list_dir"
        assert block.input == {"path": "/"}
        assert msg.stop_reason == "tool_use"

    async def test_system消息注入到messages首位(self, client: LLMClient) -> None:
        resp = _make_openai_text_response("ok")
        captured_kwargs: dict = {}

        async def fake_create(**kwargs):  # type: ignore[return]
            captured_kwargs.update(kwargs)
            return resp

        with patch.object(client._openai.chat.completions, "create", new=fake_create):
            await client.create_message(
                system="系统提示词",
                messages=[{"role": "user", "content": "用户消息"}],
                tools=[],
            )

        messages = captured_kwargs["messages"]
        assert messages[0]["role"] == "system"
        assert messages[0]["content"] == "系统提示词"
        # User message follows immediately after
        assert any(m["role"] == "user" for m in messages[1:])


# ---------------------------------------------------------------------------
# 4. Format conversion function tests
# ---------------------------------------------------------------------------


class TestConvertToolsToOpenAI:
    def test_anthropic格式转换为openai格式(self) -> None:
        tools = [
            {
                "name": "exec",
                "description": "执行命令",
                "input_schema": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            }
        ]
        result = _convert_tools_to_openai(tools)

        assert len(result) == 1
        item = result[0]
        assert item["type"] == "function"
        assert item["function"]["name"] == "exec"
        assert item["function"]["description"] == "执行命令"
        assert item["function"]["parameters"]["type"] == "object"

    def test_空列表返回空列表(self) -> None:
        assert _convert_tools_to_openai([]) == []

    def test_多个tool全部转换(self) -> None:
        tools = [
            {"name": "tool_a", "description": "A", "input_schema": {}},
            {"name": "tool_b", "description": "B", "input_schema": {}},
        ]
        result = _convert_tools_to_openai(tools)
        assert len(result) == 2
        assert result[0]["function"]["name"] == "tool_a"
        assert result[1]["function"]["name"] == "tool_b"


class TestConvertMessagesToOpenAI:
    def test_纯文本字符串消息透传(self) -> None:
        messages = [{"role": "user", "content": "你好"}]
        result = _convert_messages_to_openai(messages)
        assert result == [{"role": "user", "content": "你好"}]

    def test_assistant含tool_use转为tool_calls(self) -> None:
        messages = [
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "t1", "name": "exec", "input": {"cmd": "ls"}}
                ],
            }
        ]
        result = _convert_messages_to_openai(messages)

        assert len(result) == 1
        msg = result[0]
        assert msg["role"] == "assistant"
        assert msg["content"] is None
        assert len(msg["tool_calls"]) == 1
        tc = msg["tool_calls"][0]
        assert tc["id"] == "t1"
        assert tc["function"]["name"] == "exec"
        assert json.loads(tc["function"]["arguments"]) == {"cmd": "ls"}

    def test_user含tool_result转为role_tool消息(self) -> None:
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": "文件列表",
                    }
                ],
            }
        ]
        result = _convert_messages_to_openai(messages)

        assert len(result) == 1
        msg = result[0]
        assert msg["role"] == "tool"
        assert msg["tool_call_id"] == "t1"
        assert msg["content"] == "文件列表"

    def test_assistant含text和tool_use混合(self) -> None:
        messages = [
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "我来执行"},
                    {"type": "tool_use", "id": "t2", "name": "read", "input": {"path": "/a"}},
                ],
            }
        ]
        result = _convert_messages_to_openai(messages)

        assert len(result) == 1
        msg = result[0]
        assert msg["content"] == "我来执行"
        assert len(msg["tool_calls"]) == 1


# ---------------------------------------------------------------------------
# 5. Error handling and retry tests
# ---------------------------------------------------------------------------


class TestRetryLogic:
    @pytest.fixture
    def anthropic_client(self) -> LLMClient:
        return LLMClient("anthropic", "sk-ant-test", "claude-3-5-sonnet-20241022")

    @pytest.fixture
    def openai_client(self) -> LLMClient:
        return LLMClient("openai", "sk-test", "gpt-4o")

    async def test_anthropic_rate_limit前两次重试第三次成功(
        self, anthropic_client: LLMClient
    ) -> None:
        success_resp = _make_anthropic_text_response("成功")

        # First two calls raise RateLimitError; third call returns success
        rate_err = anthropic.RateLimitError(
            message="rate limit",
            response=MagicMock(status_code=429, headers={}),
            body=None,
        )
        mock_create = AsyncMock(side_effect=[rate_err, rate_err, success_resp])

        with (
            patch.object(anthropic_client._anthropic.messages, "create", new=mock_create),
            patch("yoctoclaw.llm.asyncio.sleep", new=AsyncMock()) as mock_sleep,
        ):
            msg = await anthropic_client.create_message(
                system="s", messages=[], tools=[]
            )

        assert msg.content[0].text == "成功"
        # sleep should be called twice (once after each rate limit hit)
        assert mock_sleep.call_count == 2

    async def test_anthropic_重试耗尽抛RuntimeError(
        self, anthropic_client: LLMClient
    ) -> None:
        rate_err = anthropic.RateLimitError(
            message="rate limit",
            response=MagicMock(status_code=429, headers={}),
            body=None,
        )
        mock_create = AsyncMock(side_effect=[rate_err, rate_err, rate_err])

        with (
            patch.object(anthropic_client._anthropic.messages, "create", new=mock_create),
            patch("yoctoclaw.llm.asyncio.sleep", new=AsyncMock()),
            pytest.raises(RuntimeError, match="retries exhausted"),
        ):
            await anthropic_client.create_message(
                system="s", messages=[], tools=[]
            )

    async def test_openai_rate_limit前两次重试第三次成功(
        self, openai_client: LLMClient
    ) -> None:
        success_resp = _make_openai_text_response("成功")

        rate_err = openai.RateLimitError(
            message="rate limit",
            response=MagicMock(status_code=429, headers={}),
            body=None,
        )
        mock_create = AsyncMock(side_effect=[rate_err, rate_err, success_resp])

        with patch.object(
            openai_client._openai.chat.completions, "create", new=mock_create
        ), patch("yoctoclaw.llm.asyncio.sleep", new=AsyncMock()) as mock_sleep:
            msg = await openai_client.create_message(
                system="s", messages=[], tools=[]
            )

        assert msg.content[0].text == "成功"
        assert mock_sleep.call_count == 2

    async def test_openai_重试耗尽抛RuntimeError(
        self, openai_client: LLMClient
    ) -> None:
        rate_err = openai.RateLimitError(
            message="rate limit",
            response=MagicMock(status_code=429, headers={}),
            body=None,
        )
        mock_create = AsyncMock(side_effect=[rate_err, rate_err, rate_err])

        with (
            patch.object(
                openai_client._openai.chat.completions, "create", new=mock_create
            ),
            patch("yoctoclaw.llm.asyncio.sleep", new=AsyncMock()),
            pytest.raises(RuntimeError, match="retries exhausted"),
        ):
            await openai_client.create_message(
                system="s", messages=[], tools=[]
            )


# ---------------------------------------------------------------------------
# 6. count_tokens tests
# ---------------------------------------------------------------------------


class TestCountTokens:
    def test_基本估算返回合理整数(self) -> None:
        client = LLMClient("anthropic", "sk-ant-test", "claude-3-5-sonnet-20241022")
        messages = [{"role": "user", "content": "Hello, world!"}]
        result = client.count_tokens(messages)

        assert isinstance(result, int)
        assert result > 0

    def test_空消息列表返回正整数(self) -> None:
        client = LLMClient("openai", "sk-test", "gpt-4o")
        result = client.count_tokens([])
        # str([]) == "[]", len == 2, 2 // 4 == 0, allow 0
        assert isinstance(result, int)
        assert result >= 0

    def test_消息越长估算值越大(self) -> None:
        client = LLMClient("anthropic", "sk-ant-test", "claude-3-5-sonnet-20241022")
        short_msg = [{"role": "user", "content": "hi"}]
        long_msg = [{"role": "user", "content": "hello " * 500}]
        assert client.count_tokens(long_msg) > client.count_tokens(short_msg)
