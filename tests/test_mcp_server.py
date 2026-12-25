from datetime import date, datetime, timezone
from unittest.mock import MagicMock

import pytest

from goaified_assignment.mcp_server.server import (
    MAX_READONLY_ROWS,
    get_employee_assets,
    get_employee_leave,
    get_employee_profile,
    list_employee_tickets,
    mcp,
    run_readonly_sql,
    validate_readonly_sql,
)


def _mock_psycopg_connect(fetchone_value=None, fetchall_value=None, fetchmany_value=None):
    cursor = MagicMock()
    cursor.fetchone.return_value = fetchone_value
    cursor.fetchall.return_value = fetchall_value if fetchall_value is not None else []
    cursor.fetchmany.return_value = fetchmany_value if fetchmany_value is not None else []

    cursor_cm = MagicMock()
    cursor_cm.__enter__.return_value = cursor
    cursor_cm.__exit__.return_value = False

    conn = MagicMock()
    conn.cursor.return_value = cursor_cm

    conn_cm = MagicMock()
    conn_cm.__enter__.return_value = conn
    conn_cm.__exit__.return_value = False
    return conn_cm, conn, cursor


def test_mcp_server_instance_name():
    assert mcp.name == "hr-it-postgres-mcp"


def test_validate_readonly_sql_allows_select():
    query = "  SELECT employee_id, annual_total FROM leave_balances LIMIT 5  "
    assert validate_readonly_sql(query) == "SELECT employee_id, annual_total FROM leave_balances LIMIT 5"


def test_validate_readonly_sql_allows_select_with_created_at_column():
    query = "SELECT ticket_id, created_at FROM tickets WHERE status = 'open'"
    assert validate_readonly_sql(query) == query


@pytest.mark.parametrize(
    "bad_sql",
    [
        "",
        "   ",
        "DROP TABLE employees;",
        "DROP TABLE employees",
        "SELECT 1; DELETE FROM employees;",
        "SELECT 1; SELECT 2",
        "UPDATE leave_balances SET annual_used = 0",
        "INSERT INTO tickets VALUES ('x')",
        "DELETE FROM employees WHERE employee_id = 'E101'",
        "ALTER TABLE employees ADD COLUMN foo TEXT",
        "TRUNCATE TABLE tickets",
        "CREATE TABLE evil (id INT)",
        "GRANT ALL ON employees TO public",
        "REVOKE ALL ON employees FROM public",
        "COPY employees TO '/tmp/out.csv'",
        "EXECUTE my_proc()",
        "WITH d AS (DELETE FROM employees RETURNING *) SELECT * FROM d",
        "SELECT * FROM employees -- inline comment",
        "SELECT /* block comment */ * FROM employees",
    ],
)
def test_validate_readonly_sql_blocks_mutations_and_unsafe_constructs(bad_sql):
    with pytest.raises(ValueError):
        validate_readonly_sql(bad_sql)


def test_get_employee_leave_returns_balances_and_remaining(monkeypatch):
    conn_cm, _, cursor = _mock_psycopg_connect(
        fetchone_value={
            "employee_id": "E102",
            "full_name": "Priya Nair",
            "annual_total": 20,
            "annual_used": 6,
            "carryover_days": 2,
            "sick_total": 10,
            "sick_used": 2,
        }
    )
    monkeypatch.setattr("goaified_assignment.mcp_server.server.psycopg.connect", lambda *a, **kw: conn_cm)

    result = get_employee_leave("e102")
    assert result["employee_id"] == "E102"
    assert result["full_name"] == "Priya Nair"
    assert result["annual_remaining"] == 16
    assert result["sick_remaining"] == 8
    _, params = cursor.execute.call_args.args
    assert params == ("E102",)


def test_get_employee_leave_not_found(monkeypatch):
    conn_cm, _, _ = _mock_psycopg_connect(fetchone_value=None)
    monkeypatch.setattr("goaified_assignment.mcp_server.server.psycopg.connect", lambda *a, **kw: conn_cm)

    result = get_employee_leave("E999")
    assert "error" in result


def test_get_employee_assets_serializes_dates(monkeypatch):
    conn_cm, _, _ = _mock_psycopg_connect(
        fetchall_value=[
            {
                "asset_id": "AST-201",
                "employee_id": "E101",
                "device_type": "Laptop",
                "model": "MacBook Pro 16 M3 Max",
                "serial_number": "SN-MBP16-101",
                "status": "active",
                "assigned_date": date(2024, 2, 10),
            }
        ]
    )
    monkeypatch.setattr("goaified_assignment.mcp_server.server.psycopg.connect", lambda *a, **kw: conn_cm)

    assets = get_employee_assets("E101")
    assert len(assets) == 1
    assert assets[0]["asset_id"] == "AST-201"
    assert assets[0]["assigned_date"] == "2024-02-10"


def test_get_employee_profile_returns_serialized_record(monkeypatch):
    conn_cm, _, _ = _mock_psycopg_connect(
        fetchone_value={
            "employee_id": "E101",
            "full_name": "Aarav Mehta",
            "department": "Engineering",
            "role": "Staff Software Engineer",
            "email": "aarav.mehta@acme-corp.internal",
            "phone": "555-201-1010",
            "ssn": "123-45-6701",
            "salary": 165000,
            "manager_id": None,
            "hire_date": date(2021, 3, 15),
        }
    )
    monkeypatch.setattr("goaified_assignment.mcp_server.server.psycopg.connect", lambda *a, **kw: conn_cm)

    profile = get_employee_profile("E101")
    assert profile["employee_id"] == "E101"
    assert profile["hire_date"] == "2021-03-15"


def test_list_employee_tickets_serializes_timestamps(monkeypatch):
    conn_cm, _, _ = _mock_psycopg_connect(
        fetchall_value=[
            {
                "ticket_id": "TKT-1001",
                "employee_id": "E103",
                "category": "IT",
                "subject": "VPN certificate renewal failing",
                "description": "TLS timeout",
                "priority": "high",
                "status": "open",
                "created_at": datetime(2026, 12, 20, 9, 30, tzinfo=timezone.utc),
            }
        ]
    )
    monkeypatch.setattr("goaified_assignment.mcp_server.server.psycopg.connect", lambda *a, **kw: conn_cm)

    tickets = list_employee_tickets("E103")
    assert len(tickets) == 1
    assert tickets[0]["ticket_id"] == "TKT-1001"
    assert tickets[0]["created_at"] == "2026-12-20T09:30:00+00:00"


def test_run_readonly_sql_caps_at_25_rows(monkeypatch):
    many_rows = [{"employee_id": f"E{i:03d}"} for i in range(25)]
    conn_cm, _, cursor = _mock_psycopg_connect(fetchmany_value=many_rows)
    monkeypatch.setattr("goaified_assignment.mcp_server.server.psycopg.connect", lambda *a, **kw: conn_cm)

    rows = run_readonly_sql("SELECT employee_id FROM employees")
    assert MAX_READONLY_ROWS == 25
    assert len(rows) == 25
    cursor.execute.assert_called_once_with("SELECT employee_id FROM employees")
    cursor.fetchmany.assert_called_once_with(25)


def test_run_readonly_sql_rejects_unsafe_sql_without_connecting(monkeypatch):
    connect_mock = MagicMock()
    monkeypatch.setattr("goaified_assignment.mcp_server.server.psycopg.connect", connect_mock)

    with pytest.raises(ValueError):
        run_readonly_sql("DELETE FROM employees")
    connect_mock.assert_not_called()
