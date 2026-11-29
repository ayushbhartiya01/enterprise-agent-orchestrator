import asyncio
import json
from types import SimpleNamespace
import pytest
import src.agent.loop as loop_module
from src.agent.loop import ReActAgent
from src.config import Settings
from src.reliability.guards import ApprovalGate, RepeatCallGuard
from src.reliability.resilience import CircuitBreaker, retry_async
from src.tools.registry import ToolRegistry
from src.tools.schemas import SearchKnowledgeInput, ToolExecutionResult


@pytest.mark.asyncio
async def test_retry_async_retries_transient_then_succeeds():
    attempts = 0

    async def flaky():
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise TimeoutError("temporary timeout")
        return "ok"

    async def no_sleep(_):
        return None

    result = await retry_async(flaky, max_retries=2, sleep_fn=no_sleep)
    assert result == "ok"
    assert attempts == 3


@pytest.mark.asyncio
async def test_retry_async_does_not_retry_non_transient_error():
    attempts = 0

    async def bad_request():
        nonlocal attempts
        attempts += 1
        raise ValueError("bad input")

    with pytest.raises(ValueError, match="bad input"):
        await retry_async(bad_request, max_retries=3)
    assert attempts == 1


def test_circuit_breaker_opens_and_recovers():
    now = 100.0
    cb = CircuitBreaker(failure_threshold=2, cooldown_seconds=10.0, clock=lambda: now)

    assert cb.allow_request("rag") is True
    assert cb.record_failure("rag") is False
    assert cb.record_failure("rag") is True
    assert cb.allow_request("rag") is False

    now = 111.0
    assert cb.allow_request("rag") is True
    cb.record_success("rag")
    assert cb.allow_request("rag") is True


@pytest.mark.asyncio
async def test_registry_enforces_timeout_and_trips_circuit_breaker():
    registry = ToolRegistry()

    async def slow_tool(_args: SearchKnowledgeInput) -> ToolExecutionResult:
        await asyncio.sleep(0.2)
        return ToolExecutionResult(success=True, data="done")

    registry.register("slow", "Slow search", SearchKnowledgeInput, slow_tool)
    cb = CircuitBreaker(failure_threshold=1, cooldown_seconds=60.0)

    timed_out = json.loads(
        await registry.execute_tool("slow", '{"query": "retention"}', timeout_seconds=0.02, circuit_breaker=cb)
    )
    assert timed_out["success"] is False
    assert "timed out" in timed_out["error"]

    fast_rejected = json.loads(
        await registry.execute_tool("slow", '{"query": "retention"}', timeout_seconds=0.02, circuit_breaker=cb)
    )
    assert fast_rejected["success"] is False
    assert "Circuit open" in fast_rejected["error"]


def test_repeat_call_guard_normalizes_json_key_order():
    guard = RepeatCallGuard(max_identical_calls=1)
    assert guard.check_and_record("search", '{"query": "policy", "top_k": 3}') is True
    assert guard.check_and_record("search", '{"top_k": 3, "query": "policy"}') is False


@pytest.mark.asyncio
async def test_agent_approval_gate_blocks_mutating_but_allows_readonly(monkeypatch):
    executed = []
    registry = ToolRegistry()

    async def _read(_args: SearchKnowledgeInput) -> ToolExecutionResult:
        executed.append("read")
        return ToolExecutionResult(success=True, data="policy text")

    async def _write(_args: SearchKnowledgeInput) -> ToolExecutionResult:
        executed.append("write")
        return ToolExecutionResult(success=True, data="written")

    registry.register("read_docs", "Read", SearchKnowledgeInput, _read, is_mutating=False)
    registry.register("write_ticket", "Write", SearchKnowledgeInput, _write, is_mutating=True)

    calls = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            SimpleNamespace(id="c1", type="function", function=SimpleNamespace(name="read_docs", arguments='{"query": "retention"}')),
                            SimpleNamespace(id="c2", type="function", function=SimpleNamespace(name="write_ticket", arguments='{"query": "create ticket"}')),
                        ],
                    )
                )
            ],
            usage=None,
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Read succeeded, ticket was denied.", tool_calls=None))],
            usage=None,
        ),
    ]
    it = iter(calls)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_kw: asyncio.sleep(0, result=next(it)))))
    monkeypatch.setattr(loop_module, "AsyncOpenAI", lambda **kwargs: client)

    agent = ReActAgent(
        registry,
        settings=Settings(llm_api_key="test-key", max_agent_steps=3),
        approval_gate=ApprovalGate(mode="deny_mutating"),
    )
    result = await agent.run_with_trace("Check policy and create ticket")

    assert result.status == "completed"
    assert executed == ["read"]
