"""Granola MCP importer: parsing the saved connector output. No network."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from psycopg.rows import dict_row

from relay import repo
from relay.granola import mcp_import
from relay.granola.mcp_import import import_mcp, parse_participants
from relay.models import Meeting

FIXTURE = Path(__file__).parent / "fixtures" / "granola" / "mcp_export.xml"
KICKOFF = "aaaaaaaa-1111-4222-8333-444444444444"
CHAT = "bbbbbbbb-1111-4222-8333-444444444444"


def _get(conn, source_id) -> Meeting:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("select * from meetings where source_id = %s", (source_id,))
        return Meeting(**cur.fetchone())


def test_imports_two_and_skips_the_empty_summary(conn):
    report = import_mcp(conn, [FIXTURE])
    assert (report.meetings, report.imported, report.skipped, report.errors) == (3, 2, 1, [])
    assert report.skipped_reasons[0][1] == "no summary"
    assert "Quick sync" in report.skipped_reasons[0][0]
    ids = sorted(r[0] for r in conn.execute("select source_id from meetings").fetchall())
    assert ids == [KICKOFF, CHAT]


def test_participants_title_date_and_raw(conn):
    import_mcp(conn, [FIXTURE])
    m = _get(conn, KICKOFF)
    assert m.source == "granola"
    assert m.title == "Kickoff with Dana & team"
    assert m.meeting_at == datetime(2026, 10, 21, 18, 0, tzinfo=UTC)
    assert m.participant_emails == ["pat@example.test", "dana@example.test", "lee@example.test"]
    assert m.raw["url"] == "https://notes.granola.ai/d/aaaaaaaa-1111-4222-8333-444444444444"
    assert m.raw["date_label"] == "Oct 21, 2026"
    assert m.raw["participants"] == [
        {"name": "Pat Doe", "company": None, "email": "pat@example.test"},
        {"name": "Dana Reyes", "company": "Example Widgets", "email": "dana@example.test"},
        {"name": "Lee Park", "company": None, "email": "lee@example.test"},
    ]
    assert m.summary_md.startswith("# Kickoff")
    assert m.summary_md.endswith("onboarding deck.")
    assert m.transcript_md is None


def test_escaped_title_with_apostrophes_and_quotes(conn):
    import_mcp(conn, [FIXTURE])
    assert _get(conn, CHAT).title == 'Dana\'s "pricing" <draft> chat'


def test_reimport_is_idempotent_and_keeps_a_transcript(conn):
    import_mcp(conn, [FIXTURE])
    conn.execute("update meetings set transcript_md = 'kept' where source_id = %s", (KICKOFF,))
    report = import_mcp(conn, [FIXTURE, FIXTURE])
    assert report.imported == 4 and report.errors == []
    assert conn.execute("select count(*) from meetings").fetchone()[0] == 2
    assert _get(conn, KICKOFF).transcript_md == "kept"


def test_dry_run_writes_nothing(conn):
    report = import_mcp(conn, [FIXTURE], dry_run=True)
    assert (report.imported, report.skipped, report.dry_run) == (2, 1, True)
    assert conn.execute("select count(*) from meetings").fetchone()[0] == 0


def test_other_unusable_summaries_and_bad_meetings(conn, tmp_path):
    path = tmp_path / "odd.xml"
    path.write_text(
        "<meetings_data>\n"
        '<meeting id="d1" title="A" meeting_at="2026-10-01T10:00:00.000-04:00">'
        "<summary>\nNot enough information to summarize.\n</summary></meeting>\n"
        '<meeting id="d2" title="B" meeting_at="2026-10-01T10:00:00.000-04:00">'
        "<summary></summary></meeting>\n"
        '<meeting id="d3" title="C" meeting_at="yesterday">'
        "<summary>Real notes</summary></meeting>\n"
        '<meeting title="D" meeting_at="2026-10-01T10:00:00.000-04:00">'
        "<summary>Real notes</summary></meeting>\n"
        '<meeting id="D5" title="E" meeting_at="2026-10-01T10:00:00.000-04:00">'
        "<summary>Real notes</summary></meeting>\n"
        "</meetings_data>\n"
    )
    report = import_mcp(conn, [path])
    assert (report.meetings, report.imported, report.skipped) == (5, 1, 2)
    assert [r for _, r in report.skipped_reasons] == [
        "not enough content for a summary",
        "no summary",
    ]
    assert sorted(m for _, m in report.errors) == [
        "bad meeting_at 'yesterday'",
        "meeting has no id",
    ]
    # no participants block: stored with an empty list; id is lowercased
    assert _get(conn, "d5").participant_emails == []


def test_parse_participants_variants():
    block = (
        "Pat Doe (note creator) (pat@example.test), Dana Reyes from Example Widgets "
        "(Dana@Example.test), Dana again (dana@example.test), Name Only"
    )
    assert parse_participants(block) == [
        {"name": "Pat Doe", "company": None, "email": "pat@example.test"},
        {"name": "Dana Reyes", "company": "Example Widgets", "email": "dana@example.test"},
    ]
    assert parse_participants("") == []
    assert parse_participants("Q &amp; A Team (qa@example.test)")[0]["name"] == "Q & A Team"


def test_module_uses_repo_upsert():
    assert mcp_import.repo is repo
