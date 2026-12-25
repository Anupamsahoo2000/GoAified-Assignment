from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from goaified_assignment.tools.tickets import create_ticket


def test_create_ticket_inserts_into_postgres():
    mock_conn = MagicMock()
    mock_cur = mock_conn.cursor.return_value.__enter__.return_value
    mock_cur.fetchone.return_value = ("TKT-1003",)
    with patch("goaified_assignment.tools.tickets.psycopg.connect", return_value=mock_conn):
        res = create_ticket("E102", "IT", "Laptop VPN issue", "Cannot connect to VPN", "high")
    assert res["ticket_id"].startswith("TKT-")
    assert res["status"] == "open"


def test_create_ticket_normalizes_inputs_and_commits_postgres():
    mock_conn = MagicMock()
    mock_cur = mock_conn.cursor.return_value.__enter__.return_value
    mock_cur.fetchone.return_value = ("TKT-1004",)
    settings = SimpleNamespace(
        database_url="postgresql://postgres:2505@localhost:5432/helpdesk",
    )

    with (
        patch("goaified_assignment.tools.tickets.get_settings", return_value=settings),
        patch("goaified_assignment.tools.tickets.psycopg.connect", return_value=mock_conn) as mock_connect,
    ):
        res = create_ticket(" e102 ", " hr ", " Payroll question ", " Missing bonus ", "MEDIUM")

    mock_connect.assert_called_once_with(settings.database_url)
    sql, params = mock_cur.execute.call_args.args
    assert "INSERT INTO tickets" in sql
    assert "nextval('ticket_id_seq')" in sql
    assert params == ("E102", "HR", "Payroll question", "Missing bonus", "medium")
    mock_conn.commit.assert_called_once()
    mock_conn.close.assert_called_once()

    assert res == {
        "ticket_id": "TKT-1004",
        "employee_id": "E102",
        "category": "HR",
        "subject": "Payroll question",
        "description": "Missing bonus",
        "priority": "medium",
        "status": "open",
    }


@pytest.mark.parametrize(
    ("employee_id", "category", "subject", "description", "priority"),
    [
        ("", "IT", "VPN issue", "Details", "medium"),
        ("   ", "IT", "VPN issue", "Details", "medium"),
        ("E101", "FINANCE", "VPN issue", "Details", "medium"),
        ("E101", "IT", "", "Details", "medium"),
        ("E101", "IT", "VPN issue", "   ", "medium"),
        ("E101", "IT", "VPN issue", "Details", "urgent"),
    ],
)
def test_create_ticket_validates_inputs_before_connecting(
    employee_id, category, subject, description, priority
):
    with patch("goaified_assignment.tools.tickets.psycopg.connect") as mock_connect:
        with pytest.raises(ValueError):
            create_ticket(employee_id, category, subject, description, priority)
    mock_connect.assert_not_called()
