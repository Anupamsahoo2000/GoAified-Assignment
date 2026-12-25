from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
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
        monday_api_key=None,
        monday_board_id=None,
    )

    with (
        patch("goaified_assignment.tools.tickets.get_settings", return_value=settings),
        patch("goaified_assignment.tools.tickets.psycopg.connect", return_value=mock_conn) as mock_connect,
        patch("goaified_assignment.tools.tickets.httpx.post") as mock_post,
    ):
        res = create_ticket(" e102 ", " hr ", " Payroll question ", " Missing bonus ", "MEDIUM")

    mock_connect.assert_called_once_with(settings.database_url)
    sql, params = mock_cur.execute.call_args.args
    assert "INSERT INTO tickets" in sql
    assert "nextval('ticket_id_seq')" in sql
    assert params == ("E102", "HR", "Payroll question", "Missing bonus", "medium")
    mock_conn.commit.assert_called_once()
    mock_conn.close.assert_called_once()
    mock_post.assert_not_called()

    assert res == {
        "ticket_id": "TKT-1004",
        "employee_id": "E102",
        "category": "HR",
        "subject": "Payroll question",
        "description": "Missing bonus",
        "priority": "medium",
        "status": "open",
        "monday_synced": False,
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


def test_create_ticket_syncs_to_monday_when_configured():
    mock_conn = MagicMock()
    mock_cur = mock_conn.cursor.return_value.__enter__.return_value
    mock_cur.fetchone.return_value = ("TKT-1005",)
    settings = SimpleNamespace(
        database_url="postgresql://postgres:2505@localhost:5432/helpdesk",
        monday_api_key="monday-secret-token",
        monday_board_id="123456789",
    )
    mock_response = MagicMock()
    mock_response.json.return_value = {"data": {"create_item": {"id": "999"}}}

    with (
        patch("goaified_assignment.tools.tickets.get_settings", return_value=settings),
        patch("goaified_assignment.tools.tickets.psycopg.connect", return_value=mock_conn),
        patch("goaified_assignment.tools.tickets.httpx.post", return_value=mock_response) as mock_post,
    ):
        res = create_ticket("E105", "IT", "Monitor replacement", "Screen flickers", "low")

    mock_post.assert_called_once()
    call_args, call_kwargs = mock_post.call_args
    assert call_args[0] == "https://api.monday.com/v2"
    assert call_kwargs["headers"]["Authorization"] == "monday-secret-token"
    assert "create_item" in call_kwargs["json"]["query"]
    assert call_kwargs["json"]["variables"]["boardId"] == "123456789"
    assert "TKT-1005" in call_kwargs["json"]["variables"]["itemName"]
    assert res["monday_synced"] is True


def test_create_ticket_succeeds_if_monday_request_fails():
    mock_conn = MagicMock()
    mock_cur = mock_conn.cursor.return_value.__enter__.return_value
    mock_cur.fetchone.return_value = ("TKT-1006",)
    settings = SimpleNamespace(
        database_url="postgresql://postgres:2505@localhost:5432/helpdesk",
        monday_api_key="monday-secret-token",
        monday_board_id="123456789",
    )

    with (
        patch("goaified_assignment.tools.tickets.get_settings", return_value=settings),
        patch("goaified_assignment.tools.tickets.psycopg.connect", return_value=mock_conn),
        patch(
            "goaified_assignment.tools.tickets.httpx.post",
            side_effect=httpx.ConnectError("network unreachable"),
        ),
    ):
        res = create_ticket("E105", "IT", "Monitor replacement", "Screen flickers")

    assert res["ticket_id"] == "TKT-1006"
    assert res["status"] == "open"
    assert res["priority"] == "medium"
    assert res["monday_synced"] is False


def test_create_ticket_skips_monday_when_api_returns_graphql_errors_is_handled():
    mock_conn = MagicMock()
    mock_cur = mock_conn.cursor.return_value.__enter__.return_value
    mock_cur.fetchone.return_value = ("TKT-1007",)
    settings = SimpleNamespace(
        database_url="postgresql://postgres:2505@localhost:5432/helpdesk",
        monday_api_key="monday-secret-token",
        monday_board_id="123456789",
    )
    mock_response = MagicMock()
    mock_response.json.return_value = {"errors": [{"message": "Invalid board id"}]}

    with (
        patch("goaified_assignment.tools.tickets.get_settings", return_value=settings),
        patch("goaified_assignment.tools.tickets.psycopg.connect", return_value=mock_conn),
        patch("goaified_assignment.tools.tickets.httpx.post", return_value=mock_response),
    ):
        res = create_ticket("E105", "IT", "Monitor replacement", "Screen flickers")

    assert res["ticket_id"] == "TKT-1007"
    assert res["monday_synced"] is False


def test_create_ticket_skips_monday_when_partially_configured():
    mock_conn = MagicMock()
    mock_cur = mock_conn.cursor.return_value.__enter__.return_value
    mock_cur.fetchone.return_value = ("TKT-1008",)
    settings = SimpleNamespace(
        database_url="postgresql://postgres:2505@localhost:5432/helpdesk",
        monday_api_key="monday-secret-token",
        monday_board_id="   ",
    )

    with (
        patch("goaified_assignment.tools.tickets.get_settings", return_value=settings),
        patch("goaified_assignment.tools.tickets.psycopg.connect", return_value=mock_conn),
        patch("goaified_assignment.tools.tickets.httpx.post") as mock_post,
    ):
        res = create_ticket("E105", "HR", "Leave adjustment", "Please check carryover")

    mock_post.assert_not_called()
    assert res["monday_synced"] is False
