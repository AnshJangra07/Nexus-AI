"""Tool backends. MCP over stdio is the real one; tests use an in-memory fake."""

import asyncio
import json
import os
import sys
from typing import Protocol

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from nexus_ai.core.errors import ServiceUnavailable


class ToolBackend(Protocol):
    def list_tools(self) -> list[dict]: ...
    def call(self, name: str, arguments: dict) -> dict: ...


class McpStdioBackend:
    """Launches an MCP server as a subprocess for each operation (simple and crash-isolated)."""

    def __init__(self, command: str, args: list[str], env: dict[str, str] | None = None,
                 timeout: float = 30.0):
        self.params = StdioServerParameters(
            command=command, args=args, env={**os.environ, **(env or {})})
        self.timeout = timeout

    async def _with_session(self, operation):
        async with stdio_client(self.params) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            return await operation(session)

    def _run(self, operation):
        try:
            return asyncio.run(asyncio.wait_for(self._with_session(operation), self.timeout))
        except Exception as exc:
            raise ServiceUnavailable(f"Tool server error: {type(exc).__name__}") from exc

    def list_tools(self) -> list[dict]:
        async def op(session):
            result = await session.list_tools()
            return [{"name": t.name, "description": t.description or ""} for t in result.tools]
        return self._run(op)

    def call(self, name: str, arguments: dict) -> dict:
        async def op(session):
            return await session.call_tool(name, arguments)
        result = self._run(op)
        if result.is_error:
            raise ServiceUnavailable("Tool reported an error")
        structured = result.structured_content
        if structured:
            return structured.get("result", structured) if set(structured) == {"result"} else structured
        for block in result.content:
            if getattr(block, "text", None):
                return json.loads(block.text)
        return {}


def hr_backend(data_file: str, ledger_file: str) -> McpStdioBackend:
    return McpStdioBackend(
        sys.executable, ["-m", "nexus_ai.tools.hr_server"],
        env={"NEXUS_HR_DATA": data_file, "NEXUS_HR_LEDGER": ledger_file})
