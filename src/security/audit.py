import hashlib
import sqlite3
from pathlib import Path
from src.security.sanitizer import redact_pii


class AuditLogger:
    """Durable SQLite audit log recording every tool authorization & execution event."""

    def __init__(self, db_path: str | Path = ".data/audit.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trace_id TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    user_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    args_hash TEXT NOT NULL,
                    args_redacted TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    success INTEGER NOT NULL,
                    injection_flagged INTEGER NOT NULL DEFAULT 0,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.commit()

    def record(
        self,
        *,
        trace_id: str,
        step: int,
        user_id: str,
        role: str,
        tool_name: str,
        raw_arguments: str,
        decision: str,
        success: bool,
        injection_flagged: bool = False,
        latency_ms: float = 0.0,
    ) -> None:
        args_hash = hashlib.sha256((raw_arguments or "").encode("utf-8")).hexdigest()[:16]
        args_redacted = redact_pii(raw_arguments or "{}")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_logs (
                    trace_id, step, user_id, role, tool_name, args_hash,
                    args_redacted, decision, success, injection_flagged, latency_ms
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace_id,
                    step,
                    user_id,
                    role,
                    tool_name,
                    args_hash,
                    args_redacted,
                    decision,
                    1 if success else 0,
                    1 if injection_flagged else 0,
                    latency_ms,
                ),
            )
            conn.commit()

    def fetch_by_trace(self, trace_id: str) -> list[dict]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM audit_logs WHERE trace_id = ? ORDER BY id ASC",
                (trace_id,),
            ).fetchall()
            return [dict(r) for r in rows]
