import asyncio
import copy
import json
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Literal
from pydantic import BaseModel, ValidationError
from src.reliability.resilience import CircuitBreaker
from src.tools.schemas import ToolExecutionResult

ToolInputSchema = type[BaseModel] | dict[str, Any]


@dataclass
class RegisteredTool:
    name: str
    description: str
    input_schema: ToolInputSchema
    handler: Callable[[Any], Awaitable[ToolExecutionResult]]
    is_mutating: bool = False
    source: Literal["local", "mcp"] = "local"


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register(
        self,
        name: str,
        description: str,
        input_schema: ToolInputSchema,
        handler: Callable[[Any], Awaitable[ToolExecutionResult]],
        *,
        is_mutating: bool = False,
        source: Literal["local", "mcp"] = "local",
    ) -> None:
        if name in self._tools:
            raise ValueError(f"Tool '{name}' is already registered.")
        self._tools[name] = RegisteredTool(
            name=name,
            description=description,
            input_schema=input_schema,
            handler=handler,
            is_mutating=is_mutating,
            source=source,
        )

    def has_tool(self, name: str) -> bool:
        return name in self._tools

    def get_tool(self, name: str) -> RegisteredTool | None:
        return self._tools.get(name)

    def list_tool_names(self) -> list[str]:
        return list(self._tools.keys())

    def get_openai_tools(self) -> list[dict[str, Any]]:
        """Generates OpenAI/Groq-compatible tool definitions from Pydantic or JSON schemas."""
        tools_payload = []
        for tool in self._tools.values():
            if isinstance(tool.input_schema, dict):
                schema = copy.deepcopy(tool.input_schema)
            else:
                schema = tool.input_schema.model_json_schema()
            schema.pop("title", None)
            tools_payload.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": schema,
                    },
                }
            )
        return tools_payload

    async def execute_tool(
        self,
        name: str,
        raw_arguments: str,
        *,
        timeout_seconds: float | None = None,
        circuit_breaker: CircuitBreaker | None = None,
    ) -> str:
        """Parses JSON, validates input, enforces timeout/circuit breaker, and returns JSON."""
        if name not in self._tools:
            return json.dumps(
                {"success": False, "error": f"Unknown tool '{name}'. Available: {list(self._tools.keys())}"}
            )

        tool = self._tools[name]
        if circuit_breaker is not None and not circuit_breaker.allow_request(name):
            return json.dumps(
                {
                    "success": False,
                    "error": f"Circuit open for tool '{name}'. Service temporarily unavailable; try an alternative or report the issue.",
                }
            )

        # 1. Validate JSON syntax
        try:
            parsed_json = json.loads(raw_arguments or "{}")
        except json.JSONDecodeError as e:
            return json.dumps(
                {"success": False, "error": f"Invalid JSON arguments: {e}. Fix syntax and retry."}
            )

        if not isinstance(parsed_json, dict):
            return json.dumps(
                {
                    "success": False,
                    "error": "Tool arguments must be a JSON object. Correct the payload and retry.",
                }
            )

        # 2. Validate against strict Pydantic contract (or pass dict for JSON-schema tools like MCP)
        if isinstance(tool.input_schema, dict):
            validated_args: Any = parsed_json
        else:
            try:
                validated_args = tool.input_schema.model_validate(parsed_json)
            except ValidationError as e:
                return json.dumps(
                    {
                        "success": False,
                        "error": f"Schema validation failed: {e.errors()}. Correct the fields and retry.",
                    }
                )

        # 3. Execute tool safely with timeout & circuit-breaker tracking
        try:
            coro = tool.handler(validated_args)
            if timeout_seconds is not None:
                result = await asyncio.wait_for(coro, timeout=timeout_seconds)
            else:
                result = await coro
            if circuit_breaker is not None:
                if result.success:
                    circuit_breaker.record_success(name)
                else:
                    circuit_breaker.record_failure(name)
            return result.model_dump_json()
        except asyncio.TimeoutError:
            if circuit_breaker is not None:
                circuit_breaker.record_failure(name)
            return json.dumps(
                {"success": False, "error": f"Tool '{name}' timed out after {timeout_seconds}s."}
            )
        except Exception as e:
            if circuit_breaker is not None:
                circuit_breaker.record_failure(name)
            return json.dumps({"success": False, "error": f"Tool execution error: {str(e)}"})

