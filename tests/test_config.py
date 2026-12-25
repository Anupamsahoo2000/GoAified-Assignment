from goaified_assignment.config import Settings, get_settings


def test_settings_defaults(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://postgres:2505@localhost:5432/helpdesk")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gem-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    s = Settings(_env_file=None)
    assert s.llm_model == "qwen/qwen3.8-27b"
    assert s.embedding_dimensions == 768
    assert s.stt_model == "whisper-large-v3-turbo"


def test_settings_accepts_google_api_key_alias(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("DATABASE_URL", "postgresql://postgres:2505@localhost:5432/helpdesk")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    get_settings.cache_clear()
    s = get_settings()
    assert s.gemini_api_key == "test-google-key"
    get_settings.cache_clear()
