from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.agent.loop import ReActAgent
from src.config import Settings, get_settings
from src.logging_utils import configure_logging
from src.mcp.client import MCPServerConfig, MCPToolClient
from src.observability.tracer import TraceCollector
from src.reliability.guards import ApprovalGate
from src.security.audit import AuditLogger
from src.security.rbac import Role, UserContext
from src.tools.action_tools import create_support_ticket, search_enterprise_knowledge
from src.tools.registry import ToolRegistry
from src.tools.schemas import CreateSupportTicketInput, SearchKnowledgeInput


class AgentRunRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=4000)
    user_id: str = Field(default="api-user", min_length=1, max_length=100)
    role: Role = "employee"
    department: str = Field(default="all", min_length=1, max_length=100)
    approve_mutating: bool = False


class AgentRunResponse(BaseModel):
    trace_id: str
    status: Literal["completed", "max_steps_reached", "provider_error"]
    answer: str
    steps_taken: int
    tool_calls_count: int
    total_tokens: int
    estimated_cost_usd: float
    latency_ms: float


async def _register_rag_tool(stack: AsyncExitStack, cfg: Settings, registry: ToolRegistry) -> None:
    if cfg.mcp_rag_transport == "stdio":
        rag_dir = Path(cfg.mcp_rag_project_dir).resolve()
        client = await stack.enter_async_context(
            MCPToolClient(
                MCPServerConfig(
                    name="enterprise-llama-rag",
                    transport="stdio",
                    command="uv",
                    args=["--directory", str(rag_dir), "run", "python", "mcp_server.py"],
                    cwd=rag_dir,
                    allowed_tools={"search_enterprise_knowledge"},
                )
            )
        )
        await client.register_tools(registry)
    elif cfg.mcp_rag_transport == "streamable-http":
        client = await stack.enter_async_context(
            MCPToolClient(
                MCPServerConfig(
                    name="enterprise-llama-rag",
                    transport="streamable-http",
                    url=cfg.mcp_rag_url,
                    allowed_tools={"search_enterprise_knowledge"},
                )
            )
        )
        await client.register_tools(registry)
    else:
        registry.register(
            name="search_enterprise_knowledge",
            description="Search internal enterprise policy documents for specific facts or rules.",
            input_schema=SearchKnowledgeInput,
            handler=search_enterprise_knowledge,
            is_mutating=False,
        )


def create_app(settings_override: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        cfg = settings_override or get_settings()
        configure_logging(cfg.log_level)
        registry = ToolRegistry()
        registry.register(
            name="create_support_ticket",
            description="Create an internal IT or security support ticket.",
            input_schema=CreateSupportTicketInput,
            handler=create_support_ticket,
            is_mutating=True,
        )
        async with AsyncExitStack() as stack:
            await _register_rag_tool(stack, cfg, registry)
            fastapi_app.state.settings = cfg
            fastapi_app.state.registry = registry
            fastapi_app.state.audit_logger = AuditLogger(cfg.audit_db_path)
            fastapi_app.state.trace_collector = TraceCollector(cfg.trace_log_path)
            yield

    fastapi_app = FastAPI(title="Enterprise Agent Orchestrator", version="0.1.0", lifespan=lifespan)

    @fastapi_app.get("/health")
    async def health():
        cfg: Settings = fastapi_app.state.settings
        registry: ToolRegistry = fastapi_app.state.registry
        return {
            "status": "ok",
            "model": cfg.llm_model,
            "mcp_transport": cfg.mcp_rag_transport,
            "tools": registry.list_tool_names(),
        }

    @fastapi_app.post("/v1/agent/run", response_model=AgentRunResponse)
    async def run_agent(payload: AgentRunRequest):
        cfg: Settings = fastapi_app.state.settings
        gate = ApprovalGate(mode="auto_approve" if payload.approve_mutating else "deny_mutating")
        agent = ReActAgent(
            registry=fastapi_app.state.registry,
            settings=cfg,
            approval_gate=gate,
            audit_logger=fastapi_app.state.audit_logger,
            trace_collector=fastapi_app.state.trace_collector,
        )
        actor = UserContext(user_id=payload.user_id, role=payload.role, department=payload.department)
        result = await agent.run_with_trace(payload.query, user_context=actor)
        return AgentRunResponse(
            trace_id=result.trace_id,
            status=result.status,
            answer=result.answer,
            steps_taken=result.steps_taken,
            tool_calls_count=result.tool_calls_count,
            total_tokens=result.total_tokens,
            estimated_cost_usd=result.estimated_cost_usd,
            latency_ms=result.latency_ms,
        )

    @fastapi_app.get("/v1/audit/{trace_id}")
    async def get_audit(trace_id: str):
        rows = fastapi_app.state.audit_logger.fetch_by_trace(trace_id)
        if not rows:
            raise HTTPException(status_code=404, detail=f"No audit records found for trace '{trace_id}'.")
        return {"trace_id": trace_id, "records": rows}

    @fastapi_app.get("/v1/traces/{trace_id}")
    async def get_trace(trace_id: str):
        spans = fastapi_app.state.trace_collector.read_trace(trace_id)
        if not spans:
            raise HTTPException(status_code=404, detail=f"No trace spans found for trace '{trace_id}'.")
        return {"trace_id": trace_id, "spans": spans}

    return fastapi_app


app = create_app()

