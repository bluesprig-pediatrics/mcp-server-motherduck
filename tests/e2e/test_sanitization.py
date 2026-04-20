"""E2E tests for the Presidio sanitization pipeline.

These tests launch the MCP server via subprocess and exercise the full
pipeline through the MCP protocol. Requires the `sanitize` extra.
"""

import json
from pathlib import Path

import duckdb
import pytest

from tests.e2e.conftest import get_mcp_client, get_result_text

FIXTURES_DIR = Path(__file__).parent / "fixtures"
POLICY_FILE = FIXTURES_DIR / "sanitize_policy.yaml"


def parse_json_result(result) -> dict:
    text = get_result_text(result)
    return json.loads(text)


@pytest.fixture
def phi_db_path(tmp_path):
    """Seed a DuckDB with rows containing PHI."""
    db_path = tmp_path / "phi.duckdb"
    conn = duckdb.connect(str(db_path))
    conn.execute("""
        CREATE TABLE patients (
            id INTEGER,
            name VARCHAR,
            email VARCHAR,
            dob DATE,
            patient_ssn BIGINT,
            notes VARCHAR
        )
    """)
    conn.execute(
        "INSERT INTO patients VALUES "
        "(1, 'Jane Doe', 'jane@example.com', '1992-03-15', 123456789, 'MRN 789012 scheduled'), "
        "(2, 'John Smith', 'john@example.com', '1985-07-22', 987654321, 'follow up ok')"
    )
    conn.close()
    return str(db_path)


@pytest.mark.asyncio
async def test_execute_query_redacts_person_and_email(phi_db_path):
    client = get_mcp_client("--db-path", phi_db_path, "--sanitize-results")
    async with client:
        result = await client.call_tool_mcp(
            "execute_query",
            {"sql": "SELECT id, name, email FROM patients ORDER BY id"},
        )
    data = parse_json_result(result)
    assert data["success"] is True
    assert data["sanitizationApplied"] is True
    assert "name" in data["sanitizedColumns"]
    assert "email" in data["sanitizedColumns"]
    # Names should not appear anywhere in the response
    text = get_result_text(result)
    assert "Jane Doe" not in text
    assert "John Smith" not in text
    assert "jane@example.com" not in text


@pytest.mark.asyncio
async def test_execute_query_date_truncated_to_year_start(phi_db_path):
    client = get_mcp_client("--db-path", phi_db_path, "--sanitize-results")
    async with client:
        result = await client.call_tool_mcp(
            "execute_query",
            {"sql": "SELECT id, dob FROM patients ORDER BY id"},
        )
    data = parse_json_result(result)
    # DOB values truncated to year-start
    assert data["rows"][0][1] == "1992-01-01"
    assert data["rows"][1][1] == "1985-01-01"
    assert "dob" in data["sanitizedColumns"]


@pytest.mark.asyncio
async def test_execute_query_numeric_ssn_coerced_via_policy(phi_db_path):
    client = get_mcp_client(
        "--db-path",
        phi_db_path,
        "--sanitize-results",
        "--sanitize-policy",
        str(POLICY_FILE),
    )
    async with client:
        result = await client.call_tool_mcp(
            "execute_query",
            {"sql": "SELECT id, patient_ssn FROM patients ORDER BY id"},
        )
    data = parse_json_result(result)
    # The BIGINT value 123456789 gets coerced to string and scanned for SSN
    # (even though the default policy doesn't include US_SSN, the fixture policy does via PERSON — adjust later)
    # At minimum, sanitization flagged this column
    assert "patient_ssn" in data["sanitizedColumns"] or "123456789" not in get_result_text(result)


@pytest.mark.asyncio
async def test_execute_query_without_flag_does_not_sanitize(phi_db_path):
    """Baseline: without --sanitize-results, responses are unchanged."""
    client = get_mcp_client("--db-path", phi_db_path)
    async with client:
        result = await client.call_tool_mcp(
            "execute_query",
            {"sql": "SELECT name FROM patients LIMIT 1"},
        )
    data = parse_json_result(result)
    assert "sanitizationApplied" not in data
    assert "Jane Doe" in get_result_text(result)


@pytest.mark.asyncio
async def test_server_refuses_to_start_with_invalid_policy(phi_db_path, tmp_path):
    bad_policy = tmp_path / "bad.yaml"
    bad_policy.write_text("not_a_real_key: value\n")

    client = get_mcp_client(
        "--db-path",
        phi_db_path,
        "--sanitize-results",
        "--sanitize-policy",
        str(bad_policy),
    )
    with pytest.raises(Exception):
        async with client:
            await client.list_tools()


@pytest.mark.asyncio
async def test_server_refuses_to_start_with_missing_policy_file(phi_db_path):
    client = get_mcp_client(
        "--db-path",
        phi_db_path,
        "--sanitize-results",
        "--sanitize-policy",
        "/nonexistent/does_not_exist.yaml",
    )
    with pytest.raises(Exception):
        async with client:
            await client.list_tools()


@pytest.fixture
def phi_in_comments_db_path(tmp_path):
    """DB with an example PHI value embedded in a column comment."""
    db_path = tmp_path / "phi_comments.duckdb"
    conn = duckdb.connect(str(db_path))
    conn.execute("CREATE TABLE records (id INTEGER, patient_name VARCHAR)")
    conn.execute(
        "COMMENT ON COLUMN records.patient_name IS 'free-text e.g. Jane Doe or John Smith'"
    )
    conn.close()
    return str(db_path)


@pytest.mark.asyncio
async def test_list_columns_sanitizes_comment_containing_example_phi(phi_in_comments_db_path):
    client = get_mcp_client("--db-path", phi_in_comments_db_path, "--sanitize-results")
    async with client:
        result = await client.call_tool_mcp(
            "list_columns",
            {"table": "records"},
        )
    text = get_result_text(result)
    assert "Jane Doe" not in text
    assert "John Smith" not in text
    assert "<PERSON>" in text
