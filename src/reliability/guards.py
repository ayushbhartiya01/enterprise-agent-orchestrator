import asyncio
import json
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Literal


class RepeatCallGuard:
    """Stops the agent from repeating the exact same tool call in an infinite loop."""

    def __init__(self, max_identical_calls: int = 2) -> None:
        self.max_identical_calls = max_identical_calls
        self._counts: dict[tuple[str, str], int] = {}

    @staticmethod
    def _normalize_args(raw_arguments: str) -> str:
        try:
            parsed = json.loads(raw_arguments or "{}")
            return json.dumps(parsed, sort_keys=True, separators=(",", ":"))
        except json.JSONDecodeError:
            return (raw_arguments or "").strip()

    def check_and_record(self, tool_name: str, raw_arguments: str) -> bool:
        """Return True if allowed, False if identical calls exceeded the limit."""
        key = (tool_name, self._normalize_args(raw_arguments))
        count = self._counts.get(key, 0) + 1
        self._counts[key] = count
        return count <= self.max_identical_calls


@dataclass
class ApprovalRequest:
    tool_name: str
    raw_arguments: str
    trace_id: str
    step: int


ApprovalCallback = Callable[[ApprovalRequest], Awaitable[bool]]


class ApprovalGate:
    """Human-in-the-Loop gate for mutating or high-impact tool calls."""

    def __init__(
        self,
        mode: Literal["auto_approve", "deny_mutating", "callback"] = "auto_approve",
        callback: ApprovalCallback | None = None,
    ) -> None:
        if mode == "callback" and callback is None:
            raise ValueError("ApprovalGate in 'callback' mode requires a callback function.")
        self.mode = mode
        self.callback = callback

    async def request_approval(self, request: ApprovalRequest) -> bool:
        if self.mode == "auto_approve":
            return True
        if self.mode == "deny_mutating":
            return False
        assert self.callback is not None
        return await self.callback(request)


async def cli_approval_prompt(request: ApprovalRequest) -> bool:
    """Interactive terminal confirmation prompt for mutating actions."""
    print(f"\n[APPROVAL REQUIRED] Tool '{request.tool_name}' wants to make a change:")
    print(f"  Arguments: {request.raw_arguments}")
    answer = await asyncio.to_thread(input, "  Approve this action? [y/N]: ")
    return answer.strip().lower() in {"y", "yes"}
