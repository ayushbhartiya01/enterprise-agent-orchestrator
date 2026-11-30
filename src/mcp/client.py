import json
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client

from src.logging_utils import get_logger
from src.tools.registry import ToolRegistry
from src.tools.schemas import ToolExecutionResult

logger = get_logger(__name__)


@dataclass
class MCPServerConfig:
    """Connection settings for an external MCP tool server."""

    name: str
    transport: Literal["stdio", "streamable-http"] = "stdio"
    command: str = "uv"
    args: list[str] = field(default_factory=list)
    cwd: str | Path | None = None
    env: dict[str, str] | None = None
    url: str | None = None
    allowed_tools: set[str] | None = None
    mutating_tools: set[str] = field(default_factory=set)


def _extract_result_payload(result: types.CallToolResult) -> ToolExecutionResult:
    """Convert an MCP CallToolResult into our unified ToolExecutionResult."""
    text_parts = [
        item.text for item in (result.content or []) if isinstance(item, types.TextContent)
    ]
    combined_text = "\n".join(text_parts).strip()

    if result.is_error:
        return ToolExecutionResult(
            success=False,
            error=combined_text or "MCP tool returned an unspecified error.",
        )

    if result.structured_content is not None:
        return ToolExecutionResult(success=True, data=result.structured_content)

    if combined_text:
        try:
            parsed = json.loads(combined_text)
            if isinstance(parsed, (dict, str)):
                return ToolExecutionResult(success=True, data=parsed)
            return ToolExecutionResult(success=True, data={"result": parsed})
        except json.JSONDecodeError:
            return ToolExecutionResult(success=True, data=combined_text)

    return ToolExecutionResult(success=True, data="")


class MCPToolClient:
    """Async lifecycle manager that connects to an MCP server and registers its tools."""

    def __init__(self, config: MCPServerConfig) -> None:
        self.config = config
        self._stack = AsyncExitStack()
        self.session: ClientSession | None = None

    async def __aenter__(self) -> "MCPToolClient":
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.close()

    async def connect(self) -> None:
        if self.config.transport == "stdio":
            params = StdioServerParameters(
                command=self.config.command,
                args=self.config.args,
                cwd=str(self.config.cwd) if self.config.cwd else None,
                env=self.config.env,
            )
            read_stream, write_stream = await self._stack.enter_async_context(stdio_client(params))
        elif self.config.transport == "streamable-http":
            if not self.config.url:
                raise ValueError("MCPServerConfig.url is required for streamable-http transport.")
            read_stream, write_stream, _ = await self._stack.enter_async_context(
                streamable_http_client(self.config.url)
            )
        else:
            raise ValueError(f"Unsupported MCP transport: {self.config.transport}")

        self.session = await self._stack.enter_async_context(ClientSession(read_stream, write_stream))
        await self.session.initialize()
        logger.info(
            "Connected to MCP server",
            extra={
                "event_data": {
                    "event": "mcp.connected",
                    "server": self.config.name,
                    "transport": self.config.transport,
                }
            },
        )

    async def close(self) -> None:
        await self._stack.aclose()
        self.session = None

    async def register_tools(self, registry: ToolRegistry) -> list[str]:
        """Discover tools from the MCP server and register them into ToolRegistry."""
        if self.session is None:
            raise RuntimeError("MCPToolClient must be connected before listing tools.")

        listed = await self.session.list_tools()
        registered_names: list[str] = []

        for tool in listed.tools:
            if self.config.allowed_tools is not None and tool.name not in self.config.allowed_tools:
                continue

            annotations = getattr(tool, "annotations", None)
            inferred_mutating = (
                annotations is not None and getattr(annotations, "read_only_hint", None) is False
            )
            is_mutating = (tool.name in self.config.mutating_tools) or inferred_mutating

            async def _call_remote(arguments: dict[str, Any], _name: str = tool.name) -> ToolExecutionResult:
                if self.session is None:
                    return ToolExecutionResult(success=False, error="MCP session is closed.")
                result = await self.session.call_tool(_name, arguments=arguments)
                return _extract_result_payload(result)

            registry.register(
                name=tool.name,
                description=tool.description or f"MCP tool '{tool.name}' from {self.config.name}",
                input_schema=tool.input_schema,
                handler=_call_remote,
                is_mutating=is_mutating,
                source="mcp",
            )
            registered_names.append(tool.name)

        logger.info(
            "Registered MCP tools",
            extra={
                "event_data": {
                    "event": "mcp.tools.registered",
                    "server": self.config.name,
                    "tools": registered_names,
                }
            },
        )
        return registered_names
