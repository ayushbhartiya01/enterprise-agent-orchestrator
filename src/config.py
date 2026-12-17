from functools import lru_cache
from pathlib import Path
from typing import Literal
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_DEFAULT_RAG_DIR = str(
    (Path(__file__).resolve().parents[3] / "RAG project" / "enterprise-llama-rag")
)


class Settings(BaseSettings):
    llm_api_key: str
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_model: str = "llama-3.3-70b-versatile"
    max_agent_steps: int = Field(default=6, ge=1, le=50)
    log_level: str = "INFO"

    # Reliability settings (Phase 2)
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    tool_timeout_seconds: float = Field(default=15.0, ge=0.5, le=120.0)
    circuit_breaker_threshold: int = Field(default=3, ge=1, le=20)
    circuit_breaker_cooldown_seconds: float = Field(default=30.0, ge=1.0, le=300.0)
    max_identical_tool_calls: int = Field(default=2, ge=1, le=10)
    require_human_approval: bool = False
    ticket_db_path: str = ".data/tickets.db"
    audit_db_path: str = ".data/audit.db"
    trace_log_path: str = ".data/traces.jsonl"

    # MCP settings (Phase 3)
    mcp_rag_transport: Literal["none", "stdio", "streamable-http"] = "none"
    mcp_rag_project_dir: str = _DEFAULT_RAG_DIR
    mcp_rag_url: str = "http://127.0.0.1:8001/mcp"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    """Load and cache application settings on first use."""
    return Settings()

