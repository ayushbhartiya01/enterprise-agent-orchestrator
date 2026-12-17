import argparse
import asyncio
from contextlib import AsyncExitStack
from pathlib import Path
from src.agent.loop import ReActAgent
from src.config import get_settings
from src.logging_utils import configure_logging
from src.mcp.client import MCPServerConfig, MCPToolClient
from src.reliability.guards import ApprovalGate, cli_approval_prompt
from src.security.rbac import Role, UserContext
from src.tools.action_tools import create_support_ticket, search_enterprise_knowledge
from src.tools.registry import ToolRegistry
from src.tools.schemas import CreateSupportTicketInput, SearchKnowledgeInput


async def run(
    query: str,
    *,
    auto_approve: bool = False,
    use_mcp: bool = False,
    mcp_url: str | None = None,
    user_id: str = "cli-user",
    role: Role = "security_admin",
    department: str = "all",
) -> None:
    settings = get_settings()
    configure_logging(settings.log_level)

    registry = ToolRegistry()
    registry.register(
        name="create_support_ticket",
        description="Create an internal IT or security support ticket.",
        input_schema=CreateSupportTicketInput,
        handler=create_support_ticket,
        is_mutating=True,
    )

    transport = settings.mcp_rag_transport
    if mcp_url:
        transport = "streamable-http"
    elif use_mcp and transport == "none":
        transport = "stdio"

    async with AsyncExitStack() as stack:
        if transport == "stdio":
            rag_dir = Path(settings.mcp_rag_project_dir).resolve()
            mcp_client = await stack.enter_async_context(
                MCPToolClient(
                    MCPServerConfig(
                        name="enterprise-llama-rag",
                        transport="stdio",
                        command="uv",
                        args=["--directory", str(rag_dir), "run", "python", "mcp_server.py"],
                        cwd=rag_dir,
                        allowed_tools={"search_enterprise_knowledge"},
                    )
                )
            )
            await mcp_client.register_tools(registry)
        elif transport == "streamable-http":
            mcp_client = await stack.enter_async_context(
                MCPToolClient(
                    MCPServerConfig(
                        name="enterprise-llama-rag",
                        transport="streamable-http",
                        url=mcp_url or settings.mcp_rag_url,
                        allowed_tools={"search_enterprise_knowledge"},
                    )
                )
            )
            await mcp_client.register_tools(registry)
        else:
            registry.register(
                name="search_enterprise_knowledge",
                description="Search internal enterprise policy documents for specific facts or rules.",
                input_schema=SearchKnowledgeInput,
                handler=search_enterprise_knowledge,
                is_mutating=False,
            )

        approval_gate = (
            ApprovalGate(mode="auto_approve")
            if auto_approve
            else ApprovalGate(mode="callback", callback=cli_approval_prompt)
        )
        agent = ReActAgent(registry=registry, settings=settings, approval_gate=approval_gate)
        user_context = UserContext(user_id=user_id, role=role, department=department)

        result = await agent.run_with_trace(query, user_context=user_context)
        print(f"\nFinal Response:\n{result.answer}")
        print(
            f"\n[Run Summary] trace_id={result.trace_id} status={result.status} "
            f"steps={result.steps_taken} tools={result.tool_calls_count} "
            f"tokens={result.total_tokens} latency_ms={result.latency_ms}"
        )


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run the enterprise operations agent.")
    parser.add_argument("query", nargs="?", help="Question or operation for the agent.")
    parser.add_argument(
        "--auto-approve",
        action="store_true",
        help="Skip interactive approval prompts for mutating tools.",
    )
    parser.add_argument(
        "--mcp",
        action="store_true",
        help="Connect to the live enterprise-llama-rag MCP server over stdio.",
    )
    parser.add_argument(
        "--mcp-url",
        default=None,
        help="Connect to an enterprise-llama-rag MCP server via Streamable HTTP URL.",
    )
    parser.add_argument("--user-id", default="cli-user", help="Actor user ID for RBAC & audit.")
    parser.add_argument(
        "--role",
        choices=["employee", "it_support", "security_admin"],
        default="security_admin",
        help="Actor role for RBAC enforcement.",
    )
    parser.add_argument("--department", default="all", help="Actor department scope.")
    parsed = parser.parse_args()
    query = parsed.query or (
        "Check our employee data retention policy, and if there is a rule about "
        "security incidents involving data exposure, create an appropriate support ticket "
        "for an exposed laptop reported by user u-409."
    )
    await run(
        query,
        auto_approve=parsed.auto_approve,
        use_mcp=parsed.mcp,
        mcp_url=parsed.mcp_url,
        user_id=parsed.user_id,
        role=parsed.role,
        department=parsed.department,
    )


if __name__ == "__main__":
    asyncio.run(main())
