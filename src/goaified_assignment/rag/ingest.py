import re
from pathlib import Path

import psycopg
from google import genai
from pgvector import Vector

from goaified_assignment.config import Settings, get_settings

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_EMBED_BATCH_SIZE = 100


def _split_text(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split a block of text into chunks bounded by ``max_chars`` with overlap."""
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= max_chars:
        return [stripped]

    effective_overlap = max(0, min(overlap, max_chars - 1))
    chunks: list[str] = []
    start = 0
    total_len = len(stripped)

    while start < total_len:
        end = min(start + max_chars, total_len)
        if end < total_len:
            split_at = stripped.rfind("\n", start + max_chars // 2, end)
            if split_at == -1:
                split_at = stripped.rfind(" ", start + max_chars // 2, end)
            if split_at > start:
                end = split_at

        piece = stripped[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= total_len:
            break

        next_start = max(start + 1, end - effective_overlap)
        while next_start < end and stripped[next_start].isspace():
            next_start += 1
        start = next_start

    return chunks


def chunk_markdown(
    text: str,
    source_doc: str,
    max_chars: int = 600,
    overlap: int = 80,
) -> list[dict[str, str]]:
    """Split a markdown document into section-aware chunks."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap < 0:
        raise ValueError("overlap must be non-negative")

    chunks: list[dict[str, str]] = []
    heading_stack: list[tuple[int, str]] = []
    buffer: list[str] = []

    def flush_buffer() -> None:
        if not buffer:
            return
        body = "\n".join(buffer).strip()
        buffer.clear()
        if not body:
            return
        section = " > ".join(title for _, title in heading_stack) or "General"
        for piece in _split_text(body, max_chars=max_chars, overlap=overlap):
            chunks.append(
                {
                    "source_doc": source_doc,
                    "section": section,
                    "content": piece,
                }
            )

    for line in text.splitlines():
        match = _HEADING_RE.match(line)
        if match:
            flush_buffer()
            level = len(match.group(1))
            title = match.group(2).strip()
            heading_stack = [(lvl, t) for lvl, t in heading_stack if lvl < level]
            heading_stack.append((level, title))
        else:
            buffer.append(line)

    flush_buffer()
    return chunks


def embed_texts(texts: list[str], settings: Settings) -> list[list[float]]:
    """Generate fixed-dimension embeddings for a list of texts using Gemini."""
    if not texts:
        return []

    client = genai.Client(api_key=settings.gemini_api_key)
    vectors: list[list[float]] = []

    for idx in range(0, len(texts), _EMBED_BATCH_SIZE):
        batch = texts[idx : idx + _EMBED_BATCH_SIZE]
        response = client.models.embed_content(
            model=settings.embedding_model,
            contents=batch,
            config={"output_dimensionality": settings.embedding_dimensions},
        )
        embeddings = response.embeddings or []
        if len(embeddings) != len(batch) and len(batch) > 1:
            embeddings = []
            for text in batch:
                single = client.models.embed_content(
                    model=settings.embedding_model,
                    contents=text,
                    config={"output_dimensionality": settings.embedding_dimensions},
                )
                if not single.embeddings:
                    raise RuntimeError("Embedding response returned empty embeddings")
                embeddings.append(single.embeddings[0])

        for item in embeddings:
            if item.values is None:
                raise RuntimeError("Embedding response returned empty vector values")
            vectors.append(list(item.values))

    if len(vectors) != len(texts):
        raise RuntimeError(
            f"Expected {len(texts)} embeddings, received {len(vectors)}"
        )

    return vectors


_INIT_SQL_PATH = Path(__file__).resolve().parents[3] / "db" / "init.sql"


def _ensure_schema(cur: psycopg.Cursor) -> None:
    """Create schema and seed data from db/init.sql if policy_chunks is missing."""
    cur.execute("SELECT to_regclass('public.policy_chunks')")
    row = cur.fetchone()
    if row is None or row[0] is None:
        if not _INIT_SQL_PATH.exists():
            raise FileNotFoundError(f"Schema init file not found: {_INIT_SQL_PATH}")
        cur.execute(_INIT_SQL_PATH.read_text(encoding="utf-8"))


def ingest_policies(
    policies_dir: Path,
    settings: Settings,
    force: bool = False,
) -> int:
    """Chunk, embed, and store policy markdown files into pgvector.

    Returns the number of inserted chunks, or 0 if already populated and
    ``force`` is False.
    """
    policy_files = sorted(policies_dir.glob("*.md"))
    all_chunks: list[dict[str, str]] = []
    for path in policy_files:
        text = path.read_text(encoding="utf-8")
        all_chunks.extend(chunk_markdown(text, source_doc=path.name))

    with psycopg.connect(settings.database_url) as conn:
        with conn.cursor() as cur:
            _ensure_schema(cur)
            cur.execute("SELECT COUNT(*) FROM policy_chunks")
            row = cur.fetchone()
            existing_count = int(row[0]) if row else 0

            if existing_count > 0 and not force:
                return 0

            if not all_chunks:
                if force and existing_count > 0:
                    cur.execute("DELETE FROM policy_chunks")
                    conn.commit()
                return 0

            embeddings = embed_texts(
                [chunk["content"] for chunk in all_chunks],
                settings=settings,
            )

            if force and existing_count > 0:
                cur.execute("DELETE FROM policy_chunks")

            rows = [
                (
                    chunk["source_doc"],
                    chunk["section"],
                    chunk["content"],
                    Vector(embedding).to_text(),
                )
                for chunk, embedding in zip(all_chunks, embeddings, strict=True)
            ]
            cur.executemany(
                """
                INSERT INTO policy_chunks (source_doc, section, content, embedding)
                VALUES (%s, %s, %s, %s::vector)
                """,
                rows,
            )
        conn.commit()

    return len(all_chunks)


if __name__ == "__main__":
    default_dir = Path(__file__).resolve().parents[3] / "data" / "policies"
    inserted = ingest_policies(default_dir, get_settings())
    print(f"Ingested {inserted} policy chunks.")
