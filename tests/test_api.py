from types import SimpleNamespace
from fastapi.testclient import TestClient
import src.agent.loop as loop_module
from src.api.app import create_app
from src.config import Settings


def test_api_health_run_audit_and_traces(tmp_path, monkeypatch):
    def _resp(content=None, tool_calls=None):
        usage = SimpleNamespace(prompt_tokens=20, completion_tokens=10, total_tokens=30)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls))],
            usage=usage,
        )

    calls = iter(
        [
            _resp(
                tool_calls=[
                    SimpleNamespace(
                        id="c1",
                        type="function",
                        function=SimpleNamespace(
                            name="search_enterprise_knowledge",
                            arguments='{"query": "employee data retention"}',
                        ),
                    )
                ]
            ),
            _resp(content="Retention is 7 years."),
        ]
    )

    async def _create(**_kwargs):
        return next(calls)

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create)))
    monkeypatch.setattr(loop_module, "AsyncOpenAI", lambda **kwargs: fake_client)

    cfg = Settings(
        llm_api_key="test-key",
        audit_db_path=str(tmp_path / "audit.db"),
        trace_log_path=str(tmp_path / "traces.jsonl"),
        ticket_db_path=str(tmp_path / "tickets.db"),
        _env_file=None,
    )
    app = create_app(settings_override=cfg)

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert "search_enterprise_knowledge" in health.json()["tools"]

        run_res = client.post(
            "/v1/agent/run",
            json={"query": "What is our data retention policy?", "user_id": "u-1", "role": "employee"},
        )
        assert run_res.status_code == 200
        body = run_res.json()
        assert body["status"] == "completed"
        assert "7 years" in body["answer"]
        trace_id = body["trace_id"]

        audit_res = client.get(f"/v1/audit/{trace_id}")
        assert audit_res.status_code == 200
        assert len(audit_res.json()["records"]) == 1

        trace_res = client.get(f"/v1/traces/{trace_id}")
        assert trace_res.status_code == 200
        span_names = {s["name"] for s in trace_res.json()["spans"]}
        assert {"agent.run", "llm.chat", "tool.execute"}.issubset(span_names)
