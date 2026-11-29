import json
import sqlite3
from pathlib import Path
from typing import Any


class TicketStore:
    """SQLite-backed durable ticket store with idempotency_key deduplication."""

    def __init__(self, db_path: str | Path = ".data/tickets.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS support_tickets (
                    idempotency_key TEXT PRIMARY KEY,
                    ticket_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    description TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.commit()

    def create_or_get(
        self,
        *,
        idempotency_key: str,
        title: str,
        priority: str,
        description: str,
    ) -> tuple[str, dict[str, Any]]:
        """Insert a ticket once per idempotency_key, or return the existing one."""
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            existing = conn.execute(
                "SELECT ticket_id, title, priority, description FROM support_tickets WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if existing is not None:
                return "already_exists_idempotent_hit", dict(existing)

            count = conn.execute("SELECT COUNT(*) FROM support_tickets").fetchone()[0]
            ticket_id = f"INC-{1001 + count}"
            conn.execute(
                """
                INSERT INTO support_tickets (idempotency_key, ticket_id, title, priority, description)
                VALUES (?, ?, ?, ?, ?)
                """,
                (idempotency_key, ticket_id, title, priority, description),
            )
            conn.commit()
            ticket = {
                "ticket_id": ticket_id,
                "title": title,
                "priority": priority,
                "description": description,
            }
            return "created", ticket

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM support_tickets")
            conn.commit()
