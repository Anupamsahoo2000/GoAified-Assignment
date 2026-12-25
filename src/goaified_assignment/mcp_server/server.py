import os
import re
from datetime import date, datetime
from decimal import Decimal
from typing import Any

import psycopg
from mcp.server.fastmcp import FastMCP
from psycopg.rows import dict_row

from goaified_assignment.config import get_settings

MAX_READONLY_ROWS = 25

_FORBIDDEN_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|GRANT|REVOKE|COPY|EXECUTE)\b",
    re.IGNORECASE,
)

mcp = FastMCP("hr-it-postgres-mcp")


def _get_database_url() -> str:
    """Resolve the Postgres connection string from env or application settings."""
    return os.environ.get("DATABASE_URL") or get_settings().database_url


def _normalize_employee_id(employee_id: str) -> str:
    """Trim and uppercase an employee ID, rejecting blank values."""
    cleaned = employee_id.strip().upper()
    if not cleaned:
        raise ValueError("employee_id must not be empty")
    return cleaned


def _serialize_value(value: Any) -> Any:
    """Convert database field values into JSON-serializable primitives."""
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    return value


def _serialize_row(row: dict[str, Any]) -> dict[str, Any]:
    """Convert a database row dictionary into JSON-serializable primitives."""
    return {key: _serialize_value(val) for key, val in row.items()}


def _connect() -> psycopg.Connection[dict[str, Any]]:
    """Open a Postgres connection configured with dict_row."""
    return psycopg.connect(_get_database_url(), row_factory=dict_row)


def validate_readonly_sql(query: str) -> str:
    """Validate that a SQL query is a single read-only SELECT statement."""
    if not isinstance(query, str):
        raise ValueError("SQL query must be a string")

    cleaned = query.strip()
    if not cleaned:
        raise ValueError("SQL query must not be empty")

    if ";" in cleaned:
        raise ValueError("Semicolons are not allowed in read-only SQL queries")

    if "--" in cleaned or "/*" in cleaned or "*/" in cleaned:
        raise ValueError("SQL comments are not allowed in read-only SQL queries")

    if not re.match(r"^SELECT\b", cleaned, re.IGNORECASE):
        raise ValueError("Only SELECT queries are allowed")

    forbidden_match = _FORBIDDEN_SQL_RE.search(cleaned)
    if forbidden_match:
        raise ValueError(
            f"Forbidden SQL keyword detected: {forbidden_match.group(1).upper()}"
        )

    return cleaned


@mcp.tool()
def get_employee_leave(employee_id: str) -> dict[str, Any]:
    """Return annual and sick leave balances and remaining days for an employee."""
    emp_id = _normalize_employee_id(employee_id)
    with _connect() as conn:
        conn.read_only = True
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    lb.employee_id,
                    e.full_name,
                    lb.annual_total,
                    lb.annual_used,
                    lb.carryover_days,
                    lb.sick_total,
                    lb.sick_used
                FROM leave_balances lb
                LEFT JOIN employees e ON e.employee_id = lb.employee_id
                WHERE lb.employee_id = %s
                """,
                (emp_id,),
            )
            row = cur.fetchone()

    if row is None:
        return {"error": f"Leave balance not found for employee '{emp_id}'."}

    result = _serialize_row(row)
    result["annual_remaining"] = (
        int(result["annual_total"])
        + int(result["carryover_days"])
        - int(result["annual_used"])
    )
    result["sick_remaining"] = int(result["sick_total"]) - int(result["sick_used"])
    return result


@mcp.tool()
def get_employee_assets(employee_id: str) -> list[dict[str, Any]]:
    """Return all IT assets assigned to an employee."""
    emp_id = _normalize_employee_id(employee_id)
    with _connect() as conn:
        conn.read_only = True
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    asset_id,
                    employee_id,
                    device_type,
                    model,
                    serial_number,
                    status,
                    assigned_date
                FROM it_assets
                WHERE employee_id = %s
                ORDER BY assigned_date DESC, asset_id ASC
                """,
                (emp_id,),
            )
            rows = cur.fetchall()

    return [_serialize_row(row) for row in rows]


@mcp.tool()
def get_employee_profile(employee_id: str) -> dict[str, Any]:
    """Return the employee profile record from the HR directory."""
    emp_id = _normalize_employee_id(employee_id)
    with _connect() as conn:
        conn.read_only = True
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    employee_id,
                    full_name,
                    department,
                    role,
                    email,
                    phone,
                    ssn,
                    salary,
                    manager_id,
                    hire_date
                FROM employees
                WHERE employee_id = %s
                """,
                (emp_id,),
            )
            row = cur.fetchone()

    if row is None:
        return {"error": f"Employee '{emp_id}' not found."}

    return _serialize_row(row)


@mcp.tool()
def list_employee_tickets(employee_id: str) -> list[dict[str, Any]]:
    """Return all HR/IT helpdesk tickets submitted by an employee."""
    emp_id = _normalize_employee_id(employee_id)
    with _connect() as conn:
        conn.read_only = True
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    ticket_id,
                    employee_id,
                    category,
                    subject,
                    description,
                    priority,
                    status,
                    created_at
                FROM tickets
                WHERE employee_id = %s
                ORDER BY created_at DESC, ticket_id DESC
                """,
                (emp_id,),
            )
            rows = cur.fetchall()

    return [_serialize_row(row) for row in rows]


@mcp.tool()
def run_readonly_sql(query: str) -> list[dict[str, Any]]:
    """Execute a validated read-only SELECT query and return up to 25 rows."""
    cleaned_query = validate_readonly_sql(query)
    with _connect() as conn:
        conn.read_only = True
        with conn.cursor() as cur:
            cur.execute(cleaned_query)
            rows = cur.fetchmany(MAX_READONLY_ROWS)

    return [_serialize_row(row) for row in rows]


if __name__ == "__main__":
    mcp.run(transport="stdio")
