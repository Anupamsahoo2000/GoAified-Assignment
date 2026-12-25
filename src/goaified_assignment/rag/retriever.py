import psycopg
from pgvector import Vector

from goaified_assignment.config import get_settings
from goaified_assignment.rag.ingest import embed_texts


def rag_search(query: str, top_k: int = 4) -> str:
    """Search policy documents in pgvector using cosine similarity."""
    if top_k <= 0:
        raise ValueError("top_k must be positive")

    cleaned_query = query.strip()
    if not cleaned_query:
        return "No relevant policy documents found."

    settings = get_settings()
    query_embedding = embed_texts([cleaned_query], settings=settings)[0]
    query_vector = Vector(query_embedding).to_text()

    with psycopg.connect(settings.database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT source_doc, section, content
                FROM (
                    SELECT source_doc, section, content, embedding <=> %s::vector AS distance
                    FROM policy_chunks
                    ORDER BY distance
                    LIMIT %s
                ) ranked
                WHERE distance <= 0.60
                """,
                (query_vector, top_k),
            )
            rows = cur.fetchall()

    if not rows:
        return "No relevant policy documents found."

    formatted = [
        f"[{source_doc} | {section}]\n{content}"
        for source_doc, section, content in rows
    ]
    return "\n\n".join(formatted)
