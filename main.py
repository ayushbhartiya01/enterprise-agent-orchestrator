import argparse
import asyncio
from src.agent.loop import ReActAgent
from src.config import get_settings
from src.logging_utils import configure_logging
from src.reliability.guards import ApprovalGate, cli_approval_prompt
from src.tools.action_tools import create_support_ticket, search_enterprise_knowledge
from src.tools.registry import ToolRegistry
from src.tools.schemas import CreateSupportTicketInput, SearchKnowledgeInput


async def run(query: str, *, auto_approve: bool = False) -> None:
    settings = get_settings()
    configure_logging(settings.log_level)

    registry = ToolRegistry()
    registry.register(
        name="search_enterprise_knowledge",
        description="Search internal enterprise policy documents for specific facts or rules.",
        input_schema=SearchKnowledgeInput,
        handler=search_enterprise_knowledge,
        is_mutating=False,
    )
    registry.register(
        name="create_support_ticket",
        description="Create an internal IT or security support ticket.",
        input_schema=CreateSupportTicketInput,
        handler=create_support_ticket,
        is_mutating=True,
    )

    approval_gate = (
        ApprovalGate(mode="auto_approve")
        if auto_approve
        else ApprovalGate(mode="callback", callback=cli_approval_prompt)
    )
    agent = ReActAgent(registry=registry, settings=settings, approval_gate=approval_gate)

    result = await agent.run_with_trace(query)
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
    parsed = parser.parse_args()
    query = parsed.query or (
        "Check our employee data retention policy, and if there is a rule about "
        "security incidents involving data exposure, create an appropriate support ticket "
        "for an exposed laptop reported by user u-409."
    )
    await run(query, auto_approve=parsed.auto_approve)


if __name__ == "__main__":
    asyncio.run(main())
