import pytest

from src.tools.action_tools import create_support_ticket, set_ticket_store
from src.tools.schemas import CreateSupportTicketInput
from src.tools.ticket_store import TicketStore


@pytest.fixture(autouse=True)
def isolated_ticket_store(tmp_path):
    db_file = tmp_path / "tickets.db"
    set_ticket_store(TicketStore(db_file))
    yield db_file
    set_ticket_store(None)


@pytest.mark.asyncio
async def test_ticket_creation_is_idempotent_and_durable(isolated_ticket_store):
    args = CreateSupportTicketInput(
        title="Exposed laptop incident",
        priority="critical",
        description="Laptop u-409 exposed employee data.",
        idempotency_key="ticket-u-409-exposed-laptop",
    )

    first = await create_support_ticket(args)
    # Simulate process restart with a brand-new TicketStore instance on the same SQLite file
    set_ticket_store(TicketStore(isolated_ticket_store))
    second = await create_support_ticket(args)

    assert first.success is True
    assert first.data["status"] == "created"
    assert second.success is True
    assert second.data["status"] == "already_exists_idempotent_hit"
    assert first.data["ticket"] == second.data["ticket"]

