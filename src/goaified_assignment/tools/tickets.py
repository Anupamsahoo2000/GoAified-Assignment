from typing import Any

import psycopg

from goaified_assignment.config import get_settings

VALID_CATEGORIES = frozenset({"HR", "IT"})
VALID_PRIORITIES = frozenset({"low", "medium", "high"})


def _require_non_empty(value: str, field_name: str) -> str:
    """Trim a string argument and reject blank or non-string values."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty")
    return cleaned


def create_ticket(
    employee_id: str,
    category: str,
    subject: str,
    description: str,
    priority: str = "medium",
) -> dict[str, Any]:
    """Create an HR/IT support ticket in Postgres."""
    cleaned_employee_id = _require_non_empty(employee_id, "employee_id").upper()
    cleaned_category = _require_non_empty(category, "category").upper()
    if cleaned_category not in VALID_CATEGORIES:
        raise ValueError(f"category must be one of {sorted(VALID_CATEGORIES)}, got {category!r}")

    cleaned_priority = _require_non_empty(priority, "priority").lower()
    if cleaned_priority not in VALID_PRIORITIES:
        raise ValueError(f"priority must be one of {sorted(VALID_PRIORITIES)}, got {priority!r}")

    cleaned_subject = _require_non_empty(subject, "subject")
    cleaned_description = _require_non_empty(description, "description")

    settings = get_settings()

    conn = psycopg.connect(settings.database_url)
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO tickets (
                    ticket_id,
                    employee_id,
                    category,
                    subject,
                    description,
                    priority
                )
                VALUES ('TKT-' || nextval('ticket_id_seq'), %s, %s, %s, %s, %s)
                RETURNING ticket_id
                """,
                (
                    cleaned_employee_id,
                    cleaned_category,
                    cleaned_subject,
                    cleaned_description,
                    cleaned_priority,
                ),
            )
            row = cur.fetchone()
        conn.commit()
    finally:
        conn.close()

    if row is None:
        raise RuntimeError("Failed to retrieve generated ticket_id from Postgres")

    return {
        "ticket_id": row[0],
        "employee_id": cleaned_employee_id,
        "category": cleaned_category,
        "subject": cleaned_subject,
        "description": cleaned_description,
        "priority": cleaned_priority,
        "status": "open",
    }
