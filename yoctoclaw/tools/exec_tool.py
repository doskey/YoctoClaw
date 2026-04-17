from __future__ import annotations

import asyncio
import logging
from typing import Any

from yoctoclaw.tools import ToolDefinition

logger = logging.getLogger(__name__)


def create_exec_tool(working_directory: str, dangerous_commands: list[str]) -> ToolDefinition:
    """Create a shell command execution tool."""

    async def handler(input: dict[str, Any]) -> str:
        command: str = input["command"]
        timeout: int = input.get("timeout", 30)

        # Dangerous command interception — always reject, no automatic bypass path
        # (the model in the agent loop can auto-retry; any in-band confirmation mechanism would be circumvented)
        stripped = command.strip()
        for prefix in dangerous_commands:
            if stripped.startswith(prefix):
                return (
                    f"[Rejected] This command has been flagged as dangerous: {command}\n"
                    "Please ask the user to run this command manually, or remove the corresponding "
                    "prefix from security.dangerous_commands in config.yaml."
                )

        logger.debug(f"Executing command: {command}, timeout: {timeout}s, working directory: {working_directory}")

        try:
            process = await asyncio.create_subprocess_shell(
                command,
                cwd=working_directory,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )

            try:
                stdout_bytes, _ = await asyncio.wait_for(
                    process.communicate(), timeout=timeout
                )
            except TimeoutError:
                logger.warning(f"Command timed out ({timeout}s), terminating process: {command}")
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), timeout=5)
                except TimeoutError:
                    process.kill()
                return f"[Error] Command execution timed out ({timeout}s): {command}"

            output = stdout_bytes.decode("utf-8", errors="replace")

            # Output truncation
            if len(output) > 10000:
                truncated = len(output) - 8000
                output = (
                    output[:4000]
                    + f"\n[...truncated {truncated} chars...]\n"
                    + output[-4000:]
                )

            # Non-zero exit code
            if process.returncode != 0:
                output += f"\n[exit code: {process.returncode}]"

            return output

        except Exception as e:
            logger.error(f"Exception while executing command: {e}")
            return f"[Error] exec: {e}"

    return ToolDefinition(
        name="exec",
        description="Execute a shell command on the user's machine. Use for file operations, system administration, running scripts, etc.",
        input_schema={
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The shell command to execute",
                },
                "timeout": {
                    "type": "integer",
                    "description": "Timeout in seconds (default 30)",
                    "default": 30,
                },
            },
            "required": ["command"],
        },
        handler=handler,
        requires_confirmation=False,
    )
