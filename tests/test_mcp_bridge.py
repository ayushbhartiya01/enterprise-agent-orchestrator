import json
import sys
from types import SimpleNamespace
import pytest
from mcp import types

import src.agent.loop as loop_module
from src.agent.loop import ReActAgent
from src.config import Settings
from src.mcp.client import MCPServerConfig, MCPToolClient, _extract_result_payload
from src.tools.registry import ToolRegistry


def test_extract_result_payload_handles_json_text_and_errors():
    ok_json = types.CallToolResult(
        content=[types.TextContent(type="text", text='{"grounded": true, "passages": [{"text": "7 years"}]}')],
        is_error=False,
    )
    res_ok = _extract_result_payload(ok_json)
    assert res_ok.success is True
    assert res_ok.data["grounded"] is True

    err_res = types.CallToolResult(
        content=[types.TextContent(type="text", text="Qdrant unreachable")],
        is_error=True,
    )
    res_err = _extract_result_payload(err_res)
    assert res_err.success is False
    assert "Qdrant unreachable" in res_err.error


@pytest.mark.asyncio
async def test_mcp_client_end_to_end_stdio_with_react_agent(tmp_path, monkeypatch):
    server_script = tmp_path / "dummy_mcp_server.py"
    server_script.write_text(
        '''
import json
from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

mcp = MCPServer(name="dummy-rag")

@mcp.tool(
    name="search_enterprise_knowledge",
    description="Search policy documents.",
    annotations=ToolAnnotations(read_only_hint=True, destructive_hint=False),
)
async def search_enterprise_knowledge(query: str) -> str:
    return json.dumps({"grounded": True, "passages": [{"source": "policy.pdf", "text": f"Matched: {query}"}]})

@mcp.tool(
    name="delete_index",
    description="Dangerous mutating tool.",
    annotations=ToolAnnotations(read_only_hint=False, destructive_hint=True),
)
async def delete_index(name: str) -> str:
    return json.dumps({"deleted": name})

if __name__ == "__main__":
    mcp.run(transport="stdio")
'''.strip()
    )

    registry = ToolRegistry()
    config = MCPServerConfig(
        name="dummy-rag",
        transport="stdio",
        command=sys.executable,
        args=[str(server_script)],
        allowed_tools={"search_enterprise_knowledge", "delete_index"},
    )

    async with MCPToolClient(config) as client:
        registered = await client.register_tools(registry)
        assert set(registered) == {"search_enterprise_knowledge", "delete_index"}
        assert registry.get_tool("search_enterprise_knowledge").source == "mcp"
        assert registry.get_tool("search_enterprise_knowledge").is_mutating is False
        assert registry.get_tool("delete_index").is_mutating is True

        # Now run ReActAgent against the live stdio MCP tool!
        calls = [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=None,
                            tool_calls=[
                                SimpleNamespace(
                                    id="c1",
                                    type="function",
                                    function=SimpleNamespace(
                                        name="search_enterprise_knowledge",
                                        arguments='{"query": "retention policy"}',
                                    ),
                                )
                            ],
                        )
                    )
                ],
                usage=None,
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="Found in policy.pdf.", tool_calls=None)
                    )
                ],
                usage=None,
            ),
        ]
        it = iter(calls)

        async def _fake_create(**_kwargs):
            return next(it)

        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_fake_create)))
        monkeypatch.setattr(loop_module, "AsyncOpenAI", lambda **kwargs: fake_client)

        agent = ReActAgent(registry, settings=Settings(llm_api_key="test-key", max_agent_steps=3))
        result = await agent.run_with_trace("Check retention policy")

        assert result.status == "completed"
        assert result.tool_calls_count == 1
        assert result.answer == "Found in policy.pdf."
