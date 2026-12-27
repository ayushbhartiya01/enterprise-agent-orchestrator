# Enterprise Agent Orchestrator

An enterprise-grade **Agentic AI & LLMOps** orchestration platform built with Python 3.12, Pydantic, FastAPI, SQLite, and the **Model Context Protocol (MCP)**. It connects an OpenAI/Groq-compatible ReAct agent to a decoupled **LlamaIndex + Qdrant + Cohere Rerank** RAG microservice (`enterprise-llama-rag`) and executes authorized operational actions with production reliability, security, observability, and automated evaluations.

> **Visual Revision & Study Guide:** Open [`docs/index.html`](docs/index.html) in any browser for a clean dark-mode cheat sheet covering all concepts, architecture, 5 phases, commands, and interview Q&A.

---

## Architecture

```text
User / API Client
       │
       ▼
FastAPI (`src/api/app.py`) or CLI (`main.py`)
       │
       ▼
ReActAgent (`src/agent/loop.py`)
  ├── Reliability (`src/reliability/`): Exponential Retries, Circuit Breaker, Tool Timeouts, Loop Guard, HITL Gate
  ├── Security (`src/security/`): Tool & Arg RBAC, PII Redaction, Prompt-Injection Boundary, SQLite Audit Trail
  ├── Observability (`src/observability/`): Structured JSON Logs + Parent/Child Span Tracing + Cost Estimation
  └── ToolRegistry (`src/tools/registry.py`): Pydantic Self-Correction + Dynamic MCP JSON Schemas
        ├── Local Tools (`create_support_ticket` -> durable SQLite `idempotency_key` deduplication)
        └── MCP Client (`src/mcp/client.py` via `stdio` or `streamable-http`)
              └── `enterprise-llama-rag` (`mcp_server.py`) -> Qdrant + Cohere Rerank + Grounding Guard + RBAC Filter
```

---

## MCP: End-to-End Flow in Action

Instead of mixing heavy PyTorch/LlamaIndex dependencies into the orchestrator, the agent treats the RAG project as an external **MCP Server** (`mcp>=2.3.0` v2 SDK):

1. **Configure:** The orchestrator initializes `MCPServerConfig` pointing either to the local `enterprise-llama-rag` directory (`stdio` subprocess) or to its containerized HTTP endpoint (`streamable-http`, e.g., `http://rag-mcp:8001/mcp`).
2. **Discover & Register:** `MCPToolClient` opens a `ClientSession`, performs the MCP handshake, calls `list_tools()`, inspects `ToolAnnotations` (`read_only_hint`), and dynamically registers remote tools (`search_enterprise_knowledge`) into `ToolRegistry` with `source="mcp"`.
3. **Reason & Validate:** When you ask a question, the LLM sees unified OpenAI-compatible schemas for both local and MCP tools. Local Pydantic tools get strict schema validation (`extra="forbid"`) with automatic self-correction feedback on invalid arguments.
4. **Guard & Execute:** Before execution, the loop runs `RepeatCallGuard` (blocks identical loops), `RBACPolicy` (checks role + priority), and `ApprovalGate` (human confirmation for mutating tools). Approved calls run concurrently via `asyncio.gather` protected by `tool_timeout_seconds` and `CircuitBreaker`.
5. **Retrieve & Sanitize:** `_call_remote` forwards the query across the MCP session to Qdrant + Cohere Rerank + `EnterpriseGroundingGuard` (returning grounded chunks, filenames, and scores). Returned content is scanned for indirect prompt injection and wrapped inside `<tool_output trust="untrusted_data">` before returning to the LLM.

---

## Enterprise Capabilities

| Layer | What It Solves | Implementation |
| --- | --- | --- |
| **Core Loop** | Lazy env config, clean OpenAI message history, token/latency tracking | `src/agent/loop.py`, `src/config.py`, `src/logging_utils.py` |
| **Reliability** | Transient 429/5xx retries, fast-fail circuit breaker, hung-tool timeouts, infinite-loop block, HITL approval, restart-safe ticket deduplication | `src/reliability/resilience.py`, `src/reliability/guards.py`, `src/tools/ticket_store.py` |
| **MCP Bridge** | Decoupled cross-repo tool execution (`stdio` locally, `streamable-http` in Docker) | `src/mcp/client.py`, `enterprise-llama-rag/src/llama_rag/mcp_server.py` |
| **Security & RBAC** | Tool + argument RBAC (`employee` cannot open `critical` tickets), Qdrant `department` filtering, PII/key redaction, prompt-injection isolation, SQLite audit log | `src/security/rbac.py`, `src/security/sanitizer.py`, `src/security/audit.py` |
| **LLMOps & Evals** | Parent/child span tracing (`agent.run`, `llm.chat`, `tool.execute`), FastAPI endpoints, 6-case offline/live eval suite, Docker Compose stack | `src/observability/tracer.py`, `src/api/app.py`, `evals/`, `docker-compose.yml` |


---

## Setup

Requirements: Python 3.12+ and `uv`.

```bash
cp .env.example .env
uv sync
```

Set `LLM_API_KEY` in `.env`. (Tip: When running cold-start local MCP RAG queries, set `TOOL_TIMEOUT_SECONDS=45.0` so `BAAI/bge-large-en-v1.5` has time to load on the first call.)

---

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_API_KEY` | Required | API key for Groq or OpenAI-compatible provider |
| `LLM_BASE_URL` | `https://api.groq.com/openai/v1` | OpenAI-compatible base URL |
| `LLM_MODEL` | `llama-3.3-70b-versatile` | Reasoning/tool-calling model ID |
| `MAX_AGENT_STEPS` | `6` | Maximum ReAct iterations per run (`1..50`) |
| `LOG_LEVEL` | `INFO` | Structured JSON log verbosity |
| `TOOL_TIMEOUT_SECONDS` | `15.0` | Per-tool execution timeout (`45.0` recommended for cold-start MCP) |
| `LLM_MAX_RETRIES` | `2` | Retries with exponential backoff + jitter on transient LLM errors |
| `CIRCUIT_BREAKER_THRESHOLD` | `3` | Consecutive failures before tripping a tool's circuit breaker |
| `CIRCUIT_BREAKER_COOLDOWN_SECONDS` | `30.0` | Cooldown before allowing a half-open probe |
| `MAX_IDENTICAL_TOOL_CALLS` | `2` | Max identical `(tool, args)` calls allowed per run |
| `MCP_RAG_TRANSPORT` | `none` | `none` (local stub), `stdio`, or `streamable-http` |
| `MCP_RAG_PROJECT_DIR` | `../../RAG project/enterprise-llama-rag` | Path to RAG repo for `stdio` MCP |
| `MCP_RAG_URL` | `http://127.0.0.1:8001/mcp` | RAG MCP endpoint for `streamable-http` |
| `TICKET_DB_PATH` | `.data/tickets.db` | SQLite path for durable idempotent tickets |
| `AUDIT_DB_PATH` | `.data/audit.db` | SQLite path for immutable security audit logs |
| `TRACE_LOG_PATH` | `.data/traces.jsonl` | JSONL path for OpenTelemetry-style spans |

---

## Usage

### 1. CLI Mode (Offline Stub or Live MCP)

```bash
# Offline demo (local knowledge stub + interactive [y/N] human approval)
uv run python main.py

# Live LlamaIndex + Qdrant RAG via MCP (stdio)
uv run python main.py --mcp "What is our employee data retention policy?"

# Connect to an already-running Streamable HTTP MCP server
uv run python main.py --mcp-url http://127.0.0.1:8001/mcp "What does the security policy say?"

# Test RBAC blocking a standard employee from opening a 'critical' ticket
uv run python main.py --role employee --user-id u-409 --auto-approve
```

### 2. FastAPI Microservice

```bash
uv run uvicorn src.api.app:app --reload --port 8000
```

Endpoints:
- `GET /health` — Health status, active model, MCP transport, registered tools
- `POST /v1/agent/run` — Execute agent with `{query, user_id, role, department, approve_mutating}`
- `GET /v1/audit/{trace_id}` — Retrieve SQLite audit trail for a run
- `GET /v1/traces/{trace_id}` — Retrieve span timings (`agent.run`, `llm.chat`, `tool.execute`)

### 3. Automated Agent Evaluations

```bash
# Fast deterministic CI evals (6 scenarios, zero API cost)
uv run python -m evals.run_evals --mode offline

# Live LLM evals (uses .env credentials)
uv run python -m evals.run_evals --mode live
```

### 4. Docker Compose (Qdrant + RAG MCP Server + Orchestrator API)

```bash
docker compose up --build
```

---

## Tests & Project Layout

```bash
uv run pytest -v
```

- `main.py`: CLI entry point (`--mcp`, `--mcp-url`, `--auto-approve`, `--role`, `--user-id`, `--department`)
- `docs/index.html`: Visual study guide & interview cheat sheet
- `src/agent/loop.py`: ReAct loop, history sanitization, span & token accounting
- `src/tools/`: `schemas.py`, `registry.py`, `action_tools.py`, `ticket_store.py`
- `src/reliability/`: `resilience.py` (retry, circuit breaker), `guards.py` (loop guard, HITL approval)
- `src/mcp/client.py`: Async MCP client bridge (`stdio` & `streamable-http`)
- `src/security/`: `rbac.py`, `sanitizer.py`, `audit.py`
- `src/observability/tracer.py`: Span collector & cost estimation
- `src/api/app.py`: FastAPI service
- `evals/`: Golden benchmark dataset & offline/live runner
- `tests/`: Unit & integration test suite (25 tests)