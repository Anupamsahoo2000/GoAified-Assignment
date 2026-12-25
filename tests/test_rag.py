from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from goaified_assignment.config import Settings
from goaified_assignment.rag.ingest import chunk_markdown, embed_texts, ingest_policies
from goaified_assignment.rag.retriever import rag_search


def _make_settings() -> Settings:
    return Settings(
        _env_file=None,
        database_url="postgresql://postgres:2505@localhost:5432/helpdesk",
        gemini_api_key="test-gemini-key",
        embedding_model="gemini-embedding-2-001",
        embedding_dimensions=768,
    )


def _mock_psycopg_connect(fetchone_value=None, fetchall_value=None):
    cursor = MagicMock()
    cursor.fetchone.return_value = fetchone_value
    cursor.fetchall.return_value = fetchall_value or []

    cursor_cm = MagicMock()
    cursor_cm.__enter__.return_value = cursor
    cursor_cm.__exit__.return_value = False

    conn = MagicMock()
    conn.cursor.return_value = cursor_cm

    conn_cm = MagicMock()
    conn_cm.__enter__.return_value = conn
    conn_cm.__exit__.return_value = False
    return conn_cm, conn, cursor


def test_chunk_markdown_preserves_section_and_source():
    md = "# Leave Policy\n\n## Annual Leave\nEmployees receive 20 days.\n\n## Sick Leave\nEmployees receive 10 days."
    chunks = chunk_markdown(md, source_doc="hr_leave_policy.md", max_chars=80, overlap=10)
    assert len(chunks) >= 2
    assert all(c["source_doc"] == "hr_leave_policy.md" for c in chunks)
    assert any("Annual Leave" in c["section"] for c in chunks)
    assert any("Sick Leave" in c["section"] for c in chunks)


def test_chunk_markdown_splits_long_section_with_overlap():
    long_body = " ".join(f"word{i}" for i in range(60))
    md = f"# IT Policy\n\n## Passwords\n{long_body}"
    chunks = chunk_markdown(md, source_doc="it_security_policy.md", max_chars=120, overlap=20)
    assert len(chunks) >= 2
    assert all(c["source_doc"] == "it_security_policy.md" for c in chunks)
    assert all("Passwords" in c["section"] for c in chunks)
    assert all(len(c["content"]) <= 120 for c in chunks)


def test_chunk_markdown_handles_all_policy_files():
    policies_dir = Path(__file__).resolve().parents[1] / "data" / "policies"
    md_files = sorted(policies_dir.glob("*.md"))
    assert len(md_files) == 4
    for md_file in md_files:
        chunks = chunk_markdown(md_file.read_text(encoding="utf-8"), source_doc=md_file.name)
        assert chunks
        assert all(c["source_doc"] == md_file.name for c in chunks)
        assert all(len(c["content"]) <= 600 for c in chunks)


def test_embed_texts_uses_gemini_client_and_dimensions(monkeypatch):
    captured = {}

    class FakeModels:
        def embed_content(self, *, model, contents, config):
            captured["model"] = model
            captured["contents"] = contents
            captured["config"] = config
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=[0.1, 0.2, 0.3]) for _ in contents]
            )

    class FakeClient:
        def __init__(self, *, api_key):
            captured["api_key"] = api_key
            self.models = FakeModels()

    monkeypatch.setattr("goaified_assignment.rag.ingest.genai.Client", FakeClient)

    vectors = embed_texts(["hello", "world"], _make_settings())
    assert vectors == [[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]]
    assert captured["api_key"] == "test-gemini-key"
    assert captured["model"] == "gemini-embedding-2-001"
    assert captured["config"] == {"output_dimensionality": 768}


def test_ingest_policies_skips_when_already_populated(monkeypatch, tmp_path):
    (tmp_path / "sample.md").write_text("# Title\n\n## Section\nSome policy text.", encoding="utf-8")
    conn_cm, _, cursor = _mock_psycopg_connect(fetchone_value=(5,))

    monkeypatch.setattr("goaified_assignment.rag.ingest.psycopg.connect", lambda dsn: conn_cm)
    embed_mock = MagicMock()
    monkeypatch.setattr("goaified_assignment.rag.ingest.embed_texts", embed_mock)

    inserted = ingest_policies(tmp_path, _make_settings(), force=False)
    assert inserted == 0
    embed_mock.assert_not_called()
    cursor.executemany.assert_not_called()


def test_ingest_policies_force_reingests(monkeypatch, tmp_path):
    (tmp_path / "sample.md").write_text("# Title\n\n## Section\nSome policy text.", encoding="utf-8")
    conn_cm, conn, cursor = _mock_psycopg_connect(fetchone_value=(5,))

    monkeypatch.setattr("goaified_assignment.rag.ingest.psycopg.connect", lambda dsn: conn_cm)
    monkeypatch.setattr(
        "goaified_assignment.rag.ingest.embed_texts",
        lambda texts, settings: [[0.25] * 768 for _ in texts],
    )

    inserted = ingest_policies(tmp_path, _make_settings(), force=True)
    assert inserted == 1
    executed_sql = [call.args[0] for call in cursor.execute.call_args_list]
    assert any("DELETE FROM policy_chunks" in sql for sql in executed_sql)
    cursor.executemany.assert_called_once()
    conn.commit.assert_called_once()


def test_rag_search_returns_formatted_excerpts(monkeypatch):
    conn_cm, _, cursor = _mock_psycopg_connect(
        fetchall_value=[
            ("hr_leave_policy.md", "Acme Corp HR Leave Policy > Annual Leave", "Employees receive 20 days."),
            ("hr_leave_policy.md", "Acme Corp HR Leave Policy > Sick Leave", "Employees receive 10 days."),
        ]
    )

    monkeypatch.setattr("goaified_assignment.rag.retriever.get_settings", _make_settings)
    monkeypatch.setattr(
        "goaified_assignment.rag.retriever.embed_texts",
        lambda texts, settings: [[0.5, 0.25, 0.0]],
    )
    monkeypatch.setattr("goaified_assignment.rag.retriever.psycopg.connect", lambda dsn: conn_cm)

    result = rag_search("How many annual leave days do I get?", top_k=2)

    assert "[hr_leave_policy.md | Acme Corp HR Leave Policy > Annual Leave]" in result
    assert "Employees receive 20 days." in result
    assert "[hr_leave_policy.md | Acme Corp HR Leave Policy > Sick Leave]" in result

    sql, params = cursor.execute.call_args.args
    assert "<=>" in sql
    assert "::vector" in sql
    assert "distance <= 0.60" in sql
    assert params[0].startswith("[0.5")
    assert params[1] == 2


def test_rag_search_handles_empty_results_and_invalid_top_k(monkeypatch):
    conn_cm, _, _ = _mock_psycopg_connect(fetchall_value=[])
    monkeypatch.setattr("goaified_assignment.rag.retriever.get_settings", _make_settings)
    monkeypatch.setattr(
        "goaified_assignment.rag.retriever.embed_texts",
        lambda texts, settings: [[0.1, 0.2]],
    )
    monkeypatch.setattr("goaified_assignment.rag.retriever.psycopg.connect", lambda dsn: conn_cm)

    assert rag_search("unknown topic") == "No relevant policy documents found."
    assert rag_search("   ") == "No relevant policy documents found."
    with pytest.raises(ValueError):
        rag_search("leave", top_k=0)
