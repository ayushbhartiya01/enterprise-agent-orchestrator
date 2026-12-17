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

''' This is a production-grade MCP client implementation inside your Agent repository. 
Instead of hardcoding RAG logic into your agent, this file acts as a dynamic bridge that 
connects to your RAG server, 
discovers what it can do at runtime, and 
plugs those capabilities directly into your agent's existing tool system. '''


# 1. Configuration :
# This dataclass holds the "address and rules" for connecting to your RAG repo
@dataclass
class MCPServerConfig:
    """Connection settings for an external MCP tool server."""

    name: str
    # Supports two ways of talking to the RAG server:
	# "stdio" (default): Your Agent automatically launches your RAG repo as a hidden background subprocess (using uv by default) and communicates via standard input/output streams.
	# "streamable-http": Your RAG server is already running separately (like a web server), and your Agent connects to it over a network url.
    transport: Literal["stdio", "streamable-http"] = "stdio"
    command: str = "uv"
    args: list[str] = field(default_factory=list)
    cwd: str | Path | None = None
    env: dict[str, str] | None = None
    url: str | None = None
    # A security filter. Even if your RAG server exposes 10 tools, your agent will only import the ones listed here.
    allowed_tools: set[str] | None = None
    # Flags tools that modify data (e.g., uploading/deleting documents in your vector DB) versus read-only tools (searching).
    mutating_tools: set[str] = field(default_factory=set)


# 4. Response Parsing
# When your LLM decides to call the RAG tool, 
# _call_remote sends the arguments over MCP and gets back a raw CallToolResult. 
# _extract_result_payload translates that MCP format into your agent's internal ToolExecutionResult format—handling errors (is_error), 
# structured JSON outputs (structured_content), or plain text chunks returned from your vector database.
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


# 2. The Connection Lifecycle (connect & AsyncExitStack)
class MCPToolClient:
    """Async lifecycle manager that connects to an MCP server and registers its tools."""

    def __init__(self, config: MCPServerConfig) -> None:
        self.config = config
        # opening a subprocess/HTTP stream and an MCP ClientSession requires nested async context managers, 
        # _stack safely manages both and guarantees they shut down properly in close().
        self._stack = AsyncExitStack()
        self.session: ClientSession | None = None

    async def __aenter__(self) -> "MCPToolClient":
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.close()

    # MCP connections are stateful—they need to stay open while the agent works and close cleanly when finished.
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
        await self.session.initialize() # The official MCP "handshake." The Agent and RAG server introduce themselves and agree on protocol versions.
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


    # 3. Dynamic Tool Discovery
    # This is the most important method in the file. Instead of you manually telling your agent "You have a RAG search tool," this method asks the server automatically.
    async def register_tools(self, registry: ToolRegistry) -> list[str]:
        """Discover tools from the MCP server and register them into ToolRegistry."""
        if self.session is None:
            raise RuntimeError("MCPToolClient must be connected before listing tools.")

        listed = await self.session.list_tools() # Asks the RAG server for its menu of tools (including their names, descriptions, and JSON input schemas).
        registered_names: list[str] = []

        for tool in listed.tools:
            if self.config.allowed_tools is not None and tool.name not in self.config.allowed_tools:
                continue

            # 2. Safety Inference (inferred_mutating): Checks MCP annotations (read_only_hint) to see if a tool changes state, 
            # automatically marking it as is_mutating for your agent's safety checks.
            annotations = getattr(tool, "annotations", None)
            inferred_mutating = (
                annotations is not None and getattr(annotations, "read_only_hint", None) is False
            )
            is_mutating = (tool.name in self.config.mutating_tools) or inferred_mutating

            # The Wrapper (_call_remote): For every tool on the RAG server, it creates a local Python async function. 
            # Notice _name: str = tool.name —that is a crucial Python closure trick to ensure each loop iteration binds to its own tool name rather than overwriting each other.
            async def _call_remote(arguments: dict[str, Any], _name: str = tool.name) -> ToolExecutionResult:
                if self.session is None:
                    return ToolExecutionResult(success=False, error="MCP session is closed.")
                result = await self.session.call_tool(_name, arguments=arguments)
                return _extract_result_payload(result)

            # Hands that remote wrapper to your agent's native ToolRegistry (source="mcp"). 
            # To your LLM and agent loop, an external MCP tool looks completely identical to a normal local Python function.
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
