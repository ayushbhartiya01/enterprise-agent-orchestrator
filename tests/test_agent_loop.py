import json
from types import SimpleNamespace
import pytest
import src.agent.loop as loop_module
from src.agent.loop import ReActAgent
from src.config import Settings
from src.tools.registry import ToolRegistry
from src.tools.schemas import SearchKnowledgeInput, ToolExecutionResult


class FakeCompletions:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return next(self.responses)


class FakeClient:
    def __init__(self, responses):
        self.completions = FakeCompletions(responses)
        self.chat = SimpleNamespace(completions=self.completions)


def make_tool_call(call_id: str, name: str, arguments: str):
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def make_message(content=None, tool_calls=None, extra_field=None):
    msg = SimpleNamespace(content=content, tool_calls=tool_calls)
    if extra_field is not None:
        msg.x_groq = extra_field
    return msg


def response(message, prompt_tokens=10, completion_tokens=5):
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def _make_settings():
    return Settings(llm_api_key="test-key", max_agent_steps=4)


@pytest.mark.asyncio
async def test_agent_returns_direct_answer_without_sending_tool_choice(monkeypatch):
    client = FakeClient([response(make_message(content="No relevant policy found."))])
    monkeypatch.setattr(loop_module, "AsyncOpenAI", lambda **kwargs: client)

    agent = ReActAgent(ToolRegistry(), settings=_make_settings())
    result = await agent.run_with_trace("What is the data retention policy?")

    assert result.answer == "No relevant policy found."
    assert result.status == "completed"
    assert result.steps_taken == 1
    assert result.total_tokens == 15
    assert "tools" not in client.completions.calls[0]
    assert "tool_choice" not in client.completions.calls[0]


@pytest.mark.asyncio
async def test_agent_handles_provider_failure(monkeypatch):
    class FailingClient:
        def __init__(self, **kwargs):
            async def create(**_kwargs):
                raise RuntimeError("provider unavailable")

            self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))

    monkeypatch.setattr(loop_module, "AsyncOpenAI", FailingClient)

    agent = ReActAgent(ToolRegistry(), settings=_make_settings())
    result = await agent.run_with_trace("Search the retention policy.")

    assert result.status == "provider_error"
    assert "RuntimeError" in result.answer
    assert "provider unavailable" in result.answer


@pytest.mark.asyncio
async def test_agent_self_corrects_invalid_tool_args_and_sanitizes_history(monkeypatch):
    registry = ToolRegistry()

    async def _search(args: SearchKnowledgeInput) -> ToolExecutionResult:
        return ToolExecutionResult(success=True, data={"fact": "7 years retention"})

    registry.register("search", "Search docs", SearchKnowledgeInput, _search)

    client = FakeClient(
        [
            # Step 1: invalid query (<5 chars) + provider-specific field that must not leak back
            response(
                make_message(
                    tool_calls=[make_tool_call("call_1", "search", '{"query": "hi"}')],
                    extra_field={"id": "req_123"},
                )
            ),
            # Step 2: corrected query
            response(
                make_message(
                    tool_calls=[make_tool_call("call_2", "search", '{"query": "retention policy"}')]
                )
            ),
            # Step 3: final answer
            response(make_message(content="Policy requires 7 years retention.")),
        ]
    )
    monkeypatch.setattr(loop_module, "AsyncOpenAI", lambda **kwargs: client)

    agent = ReActAgent(registry, settings=_make_settings())
    result = await agent.run_with_trace("What is the retention policy?")

    assert result.status == "completed"
    assert result.steps_taken == 3
    assert result.tool_calls_count == 2
    assert result.answer == "Policy requires 7 years retention."
    # Verify provider-specific extra_field was stripped from assistant message history
    sent_messages = client.completions.calls[1]["messages"]
    assert "x_groq" not in sent_messages[2]
    # Verify validation error was fed back to the LLM
    assert "Schema validation failed" in sent_messages[3]["content"]


@pytest.mark.asyncio
async def test_agent_executes_parallel_tool_calls_and_stops_at_max_steps(monkeypatch):
    registry = ToolRegistry()

    async def _search(args: SearchKnowledgeInput) -> ToolExecutionResult:
        return ToolExecutionResult(success=True, data=args.query)

    registry.register("search", "Search docs", SearchKnowledgeInput, _search)

    # Always return tool calls to trigger max_steps_reached
    repeated_calls = [
        response(
            make_message(
                tool_calls=[
                    make_tool_call("c1", "search", '{"query": "policy one"}'),
                    make_tool_call("c2", "search", '{"query": "policy two"}'),
                ]
            )
        )
        for _ in range(2)
    ]
    client = FakeClient(repeated_calls)
    monkeypatch.setattr(loop_module, "AsyncOpenAI", lambda **kwargs: client)

    agent = ReActAgent(registry, settings=Settings(llm_api_key="test-key", max_agent_steps=2))
    result = await agent.run_with_trace("Check both policies")

    assert result.status == "max_steps_reached"
    assert result.steps_taken == 2
    assert result.tool_calls_count == 4
    assert "Maximum reasoning steps reached" in result.answer

