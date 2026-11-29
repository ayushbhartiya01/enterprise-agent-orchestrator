import asyncio
import os
from src.tools.schemas import (
    CreateSupportTicketInput,
    SearchKnowledgeInput,
    ToolExecutionResult,
)
from src.tools.ticket_store import TicketStore

_DEFAULT_STORE: TicketStore | None = None


def get_ticket_store() -> TicketStore:
    global _DEFAULT_STORE
    if _DEFAULT_STORE is None:
        _DEFAULT_STORE = TicketStore(os.getenv("TICKET_DB_PATH", ".data/tickets.db"))
    return _DEFAULT_STORE


def set_ticket_store(store: TicketStore | None) -> None:
    """Allow tests or callers to swap/reset the durable ticket store."""
    global _DEFAULT_STORE
    _DEFAULT_STORE = store


async def search_enterprise_knowledge(args: SearchKnowledgeInput) -> ToolExecutionResult:
    """Temporary stub—will be replaced by your live enterprise-llama-rag MCP tool in Phase 3."""
    await asyncio.sleep(0.05)
    query_lower = args.query.lower()

    if "retention" in query_lower or "data" in query_lower:
        return ToolExecutionResult(
            success=True,
            data=(
                "[Policy Doc - Sec 4.2]: Employee data must be retained for 7 years "
                "after offboarding in encrypted cold storage. Critical security incidents "
                "involving data exposure require a 'critical' priority IT ticket within 2 hours."
            ),
        )

    return ToolExecutionResult(
        success=True,
        data="No matching policy documents found above grounding threshold (0.4).",
    )


async def create_support_ticket(args: CreateSupportTicketInput) -> ToolExecutionResult:
    """Create a support ticket in SQLite with durable idempotency across restarts."""
    await asyncio.sleep(0.05)
    store = get_ticket_store()
    status, ticket = await asyncio.to_thread(
        store.create_or_get,
        idempotency_key=args.idempotency_key,
        title=args.title,
        priority=args.priority,
        description=args.description,
    )
    return ToolExecutionResult(
        success=True,
        data={"status": status, "ticket": ticket},
    )

