from __future__ import annotations

import logging
from typing import Any

import httpx

from yoctoclaw.tools import ToolDefinition

logger = logging.getLogger(__name__)

_MAX_BODY_LENGTH = 50000


def create_http_request_tool() -> ToolDefinition:
    """Create an HTTP request tool."""

    async def handler(input: dict[str, Any]) -> str:
        method: str = input["method"]
        url: str = input["url"]
        headers: dict[str, str] | None = input.get("headers")
        body: str | None = input.get("body")

        timeout = httpx.Timeout(30.0, connect=10.0)

        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.request(
                    method=method,
                    url=url,
                    headers=headers,
                    content=body.encode("utf-8") if body is not None else None,
                )
        except httpx.HTTPError as e:
            logger.warning(f"HTTP request failed: {e}")
            return f"[Error] HTTP request failed: {e}"

        # Format response headers
        formatted_headers = "\n".join(
            f"{k}: {v}" for k, v in response.headers.items()
        )

        # Decode response body
        try:
            resp_body = response.text
        except UnicodeDecodeError:
            logger.warning("Response text decode failed, using replace mode", exc_info=True)
            resp_body = response.content.decode("utf-8", errors="replace")

        # Truncate if over the limit
        if len(resp_body) > _MAX_BODY_LENGTH:
            resp_body = resp_body[:_MAX_BODY_LENGTH] + "\n[...truncated]"

        return f"HTTP {response.status_code}\n{formatted_headers}\n\n{resp_body}"

    return ToolDefinition(
        name="http_request",
        description="Make an HTTP request to call an API or fetch web content.",
        input_schema={
            "type": "object",
            "properties": {
                "method": {
                    "type": "string",
                    "enum": ["GET", "POST", "PUT", "DELETE", "PATCH"],
                },
                "url": {
                    "type": "string",
                },
                "headers": {
                    "type": "object",
                },
                "body": {
                    "type": "string",
                },
            },
            "required": ["method", "url"],
        },
        handler=handler,
    )
