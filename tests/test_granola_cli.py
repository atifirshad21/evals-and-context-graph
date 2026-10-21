"""CLI wiring for `relay granola ...`, with the database pointed at the test db."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import pytest
from typer.testing import CliRunner

from relay.granola import cli

FIXTURES = Path(__file__).parent / "fixtures" / "granola"
runner = CliRunner()


@pytest.fixture
def wired(conn, monkeypatch):
    monkeypatch.setattr(cli.db, "connect", lambda: nullcontext(conn))
    return conn


def test_import_csv_prints_report(wired):
    result = runner.invoke(cli.app, ["import-csv", str(FIXTURES / "alt_headers.csv")])
    assert result.exit_code == 0, result.output
    assert "title=Meeting" in result.output
    assert "imported=3" in result.output
    assert "assumed America/New_York" in result.output


def test_dry_run_writes_nothing(wired):
    result = runner.invoke(cli.app, ["import-csv", str(FIXTURES / "alt_headers.csv"), "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "would import=3" in result.output
    assert wired.execute("select count(*) from meetings").fetchone()[0] == 0


def test_row_errors_exit_nonzero(wired):
    result = runner.invoke(cli.app, ["import-csv", str(FIXTURES / "granola_export.csv")])
    assert result.exit_code == 1
    assert "row 3 skipped: no summary" in result.output
    assert "row 5 failed" in result.output


def test_unmappable_csv_exits_with_message(wired, tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("foo,bar\n1,2\n")
    result = runner.invoke(cli.app, ["import-csv", str(bad)])
    assert result.exit_code == 1
    assert "no title or date column" in result.output


def test_list_shows_date_title_count(wired):
    assert "no granola meetings" in runner.invoke(cli.app, ["list"]).output
    runner.invoke(cli.app, ["import-csv", str(FIXTURES / "alt_headers.csv")])
    out = runner.invoke(cli.app, ["list"]).output
    assert "2024-07-09 04:00 UTC  Hallway chat  participants=0" in out
    assert "Pricing review  participants=1" in out
    limited = runner.invoke(cli.app, ["list", "--limit", "1"]).output
    assert limited.count("participants=") == 1


def test_import_mcp_prints_counts_and_dry_run_writes_nothing(wired):
    path = str(FIXTURES / "mcp_export.xml")
    dry = runner.invoke(cli.app, ["import-mcp", path, "--dry-run"])
    assert dry.exit_code == 0, dry.output
    assert "meetings=3 would import=2 skipped=1 errors=0 (dry run, nothing written)" in dry.output
    assert wired.execute("select count(*) from meetings").fetchone()[0] == 0

    result = runner.invoke(cli.app, ["import-mcp", path, path])
    assert result.exit_code == 0, result.output
    assert "meetings=6 imported=4 skipped=2 errors=0" in result.output
    assert "Quick sync skipped: no summary" in result.output
    assert wired.execute("select count(*) from meetings").fetchone()[0] == 2
