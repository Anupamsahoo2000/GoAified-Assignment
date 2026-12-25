import logging
from typing import Any

import httpx
import psycopg

from goaified_assignment.config import get_settings

logger = logging.getLogger(__name__)

VALID_CATEGORIES = frozenset({"HR", "IT"})
VALID_PRIORITIES = frozenset({"low", "medium", "high"})
MONDAY_API_URL = "https://api.monday.com/v2"
_CREATE_ITEM_MUTATION = """
mutation ($boardId: ID!, $itemName: String!) {
    create_item(board_id: $boardId, item_name: $itemName) {
        id
    }
}
"""


def _require_non_empty(value: str, field_name: str) -> str:
    """Trim a string argument and reject blank or non-string values."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty")
    return cleaned


def _sync_to_monday(
    api_key: str,
    board_id: str,
    ticket_id: str,
    category: str,
    priority: str,
    subject: str,
) -> bool:
    """Best-effort sync of a newly created ticket to monday.com."""
    item_name = f"[{ticket_id}] ({category}/{priority}) {subject}"
    try:
        response = httpx.post(
            MONDAY_API_URL,
            headers={
                "Authorization": api_key,
                "Content-Type": "application/json",
            },
            json={
                "query": _CREATE_ITEM_MUTATION,
                "variables": {
                    "boardId": board_id,
                    "itemName": item_name,
                },
            },
            timeout=5.0,
        )
        response.raise_for_status()
        payload = response.json()
        if isinstance(payload, dict) and payload.get("errors"):
            logger.warning("monday.com GraphQL errors for %s: %s", ticket_id, payload["errors"])
            return False
        return True
    except Exception as exc:
        logger.warning("Failed to sync ticket %s to monday.com: %s", ticket_id, exc)
        return False


def create_ticket(
    employee_id: str,
    category: str,
    subject: str,
    description: str,
    priority: str = "medium",
) -> dict[str, Any]:
    """Create an HR/IT support ticket in Postgres and optionally sync to monday.com."""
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
    ticket_id = row[0]

    monday_api_key = (settings.monday_api_key or "").strip()
    monday_board_id = (settings.monday_board_id or "").strip()
    monday_synced = False
    if monday_api_key and monday_board_id:
        monday_synced = _sync_to_monday(
            api_key=monday_api_key,
            board_id=monday_board_id,
            ticket_id=ticket_id,
            category=cleaned_category,
            priority=cleaned_priority,
            subject=cleaned_subject,
        )

    return {
        "ticket_id": ticket_id,
        "employee_id": cleaned_employee_id,
        "category": cleaned_category,
        "subject": cleaned_subject,
        "description": cleaned_description,
        "priority": cleaned_priority,
        "status": "open",
        "monday_synced": monday_synced,
    }
