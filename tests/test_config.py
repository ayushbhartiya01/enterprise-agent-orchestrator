from src.config import Settings, get_settings


def test_settings_can_be_constructed_without_env_file():
    cfg = Settings(llm_api_key="dummy-key", _env_file=None)
    assert cfg.llm_api_key == "dummy-key"
    assert cfg.max_agent_steps == 6
    assert cfg.log_level == "INFO"


def test_get_settings_reads_env_and_caches(monkeypatch):
    get_settings.cache_clear()
    monkeypatch.setenv("LLM_API_KEY", "env-key-123")
    monkeypatch.setenv("MAX_AGENT_STEPS", "8")

    first = get_settings()
    second = get_settings()

    assert first is second
    assert first.llm_api_key == "env-key-123"
    assert first.max_agent_steps == 8
    get_settings.cache_clear()
