"""Granola CSV importer: column detection, parsing, idempotency. No network."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from relay import repo
from relay.granola import csv_import
from relay.granola.csv_import import ColumnMappingError, import_csv
from relay.models import Meeting

FIXTURES = Path(__file__).parent / "fixtures" / "granola"
GRANOLA = FIXTURES / "granola_export.csv"
ALT = FIXTURES / "alt_headers.csv"
INTRO_ID = "0a1b2c3d-1111-4222-8333-444455556666"


def _meetings(conn):
    rows = conn.execute("select source_id from meetings").fetchall()
    return sorted(r[0] for r in rows)


def _get(conn, source_id):
    from psycopg.rows import dict_row

    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("select * from meetings where source_id = %s", (source_id,))
        return Meeting(**cur.fetchone())


def test_detects_granola_like_headers():
    cols = csv_import.detect_columns(["Title", "Date", "Attendees", "Summary", "Transcript", "URL"])
    assert cols == {
        "title": ["Title"],
        "date": ["Date"],
        "participants": ["Attendees"],
        "transcript": ["Transcript"],
        "summary": ["Summary"],
        "id": ["URL"],
    }


def test_detects_alternative_headers_case_insensitively(conn):
    report = import_csv(conn, ALT, dry_run=True)
    assert report.mapping == {
        "title": "Meeting",
        "date": "Start",
        "participants": "Participants",
        "transcript": None,
        "summary": "AI Summary",
        "id": None,
    }


def test_missing_title_or_date_column_fails_clearly(conn, tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("Foo,Summary\nx,y\n")
    with pytest.raises(ColumnMappingError, match="title or date"):
        import_csv(conn, path)
    empty = tmp_path / "empty.csv"
    empty.write_text("")
    with pytest.raises(ColumnMappingError, match="no header"):
        import_csv(conn, empty)


def test_import_report_counts_and_reasons(conn):
    report = import_csv(conn, GRANOLA)
    assert report.rows == 5
    assert report.imported == 3
    assert report.skipped == 1
    assert report.skipped_reasons == [(3, "no summary")]
    assert len(report.errors) == 1 and report.errors[0][0] == 5
    assert "unrecognized date" in report.errors[0][1]
    assert "Empty note" not in {m for (m,) in conn.execute("select title from meetings")}


def test_emails_extracted_lowercased_deduped(conn):
    import_csv(conn, GRANOLA)
    meeting = _get(conn, INTRO_ID)
    assert meeting.participant_emails == [
        "alice@example.test",
        "bob@example.test",
        "alice.smith@example.test",
    ]
    assert meeting.raw["_import"]["participants_without_email"] == ["Carol Nameonly"]
    assert meeting.source == "granola"


def test_dates_converted_to_utc(conn):
    import_csv(conn, GRANOLA)
    # Explicit Z stays put.
    assert _get(conn, INTRO_ID).meeting_at == datetime(2024, 3, 4, 14, 30, tzinfo=UTC)
    # Naive 09:00 on 2024-03-05 is New York standard time (UTC-5).
    weekly = _get(conn, "9f8e7d6c-aaaa-4bbb-8ccc-ddddeeeeffff")
    assert weekly.meeting_at == datetime(2024, 3, 5, 14, 0, tzinfo=UTC)
    assert weekly.raw["_import"]["date_tz_assumed"] == "America/New_York"
    assert _get(conn, INTRO_ID).raw["_import"]["date_tz_assumed"] is None


def test_us_dates_and_dst(conn):
    import_csv(conn, ALT)
    rows = {
        title: at for title, at in conn.execute("select title, meeting_at from meetings").fetchall()
    }
    # 2:30 PM EST (before DST starts on 2024-03-10) is 19:30 UTC.
    assert rows["Pricing review"] == datetime(2024, 3, 4, 19, 30, tzinfo=UTC)
    # July is EDT (UTC-4); a date-only cell means local midnight.
    assert rows["Hallway chat"] == datetime(2024, 7, 9, 4, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    ("text", "expected", "assumed"),
    [
        ("2024-03-04T14:30:00Z", datetime(2024, 3, 4, 14, 30, tzinfo=UTC), False),
        ("2024-03-04 09:30:00 -0500", datetime(2024, 3, 4, 14, 30, tzinfo=UTC), False),
        ("2024-03-04 14:30:00 UTC", datetime(2024, 3, 4, 14, 30, tzinfo=UTC), False),
        ("3/4/2024 9:30 AM", datetime(2024, 3, 4, 14, 30, tzinfo=UTC), True),
        ("03/04/2024 09:30", datetime(2024, 3, 4, 14, 30, tzinfo=UTC), True),
        ("Mar 4, 2024", datetime(2024, 3, 4, 5, 0, tzinfo=UTC), True),
        ("March 4, 2024 9:30 AM", datetime(2024, 3, 4, 14, 30, tzinfo=UTC), True),
    ],
)
def test_parse_date_formats(text, expected, assumed):
    assert csv_import.parse_date(text) == (expected, assumed)


def test_summary_header_fallback_for_participants(conn):
    import_csv(conn, ALT)
    board = conn.execute(
        "select participant_emails from meetings where title = 'Board prep'"
    ).fetchone()[0]
    assert board == ["lena@example.test", "mo@example.test"]


def test_names_only_participants_kept_in_raw(conn):
    import_csv(conn, ALT)
    emails, raw = conn.execute(
        "select participant_emails, raw from meetings where title = 'Hallway chat'"
    ).fetchone()
    assert emails == []
    assert raw["_import"]["participants_without_email"] == ["Jon Nameonly", "Kim Nameonly"]


def test_transcript_goes_to_its_own_column_not_the_summary(conn):
    import_csv(conn, GRANOLA)
    meeting = _get(conn, INTRO_ID)
    assert meeting.summary_md.startswith("### Overview")
    assert "## Transcript" not in meeting.summary_md
    assert "Me: Hi Alice." not in meeting.summary_md
    assert meeting.transcript_md == "Me: Hi Alice.\nAlice: Hi there."
    assert "Transcript" not in meeting.raw
    assert meeting.raw["Title"] == "Intro call with Alice"
    # No transcript cell: nothing stored.
    assert _get(conn, "9f8e7d6c-aaaa-4bbb-8ccc-ddddeeeeffff").transcript_md is None


def test_oversized_transcript_is_stored_but_summary_stays_short(conn):
    import_csv(conn, GRANOLA)
    huge = _get(conn, "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee")
    assert huge.summary_md == "Short summary"
    assert len(huge.transcript_md) > 50_000
    assert huge.raw["_import"]["transcript_included"] is True


def test_reimport_without_a_transcript_keeps_the_stored_one(conn):
    import_csv(conn, GRANOLA)
    repo.upsert_meeting(conn, Meeting(source_id=INTRO_ID, title="again", summary_md="s"))
    meeting = _get(conn, INTRO_ID)
    assert meeting.title == "again"
    assert meeting.transcript_md == "Me: Hi Alice.\nAlice: Hi there."


def test_source_id_parsed_from_url(conn):
    import_csv(conn, GRANOLA)
    assert INTRO_ID in _meetings(conn)
    url = "https://notes.granola.ai/d/ABCDEF12-1111-4222-8333-444455556666?x=1"
    assert csv_import.parse_source_id(url) == "abcdef12-1111-4222-8333-444455556666"
    assert csv_import.parse_source_id("https://notes.granola.ai/d/abc123") == "abc123"
    assert csv_import.parse_source_id("note-42") == "note-42"
    assert csv_import.parse_source_id("  ") is None


def test_hash_fallback_when_no_id_is_stable(conn):
    report = import_csv(conn, ALT)
    assert report.hash_id_rows == 3
    ids = _meetings(conn)
    assert len(ids) == 3 and all(i.startswith(csv_import.HASH_ID_PREFIX) for i in ids)
    expected = csv_import.hash_source_id("Pricing review", datetime(2024, 3, 4, 19, 30, tzinfo=UTC))
    assert expected in ids
    assert any("hash of title + date" in n for n in report.notes)
    assert any("assumed America/New_York" in n for n in report.notes)


def test_reimport_is_idempotent(conn):
    import_csv(conn, GRANOLA)
    import_csv(conn, ALT)
    first = _meetings(conn)
    assert len(first) == 3 + 3
    again = import_csv(conn, GRANOLA)
    import_csv(conn, ALT)
    assert again.imported == 3
    assert _meetings(conn) == first
    assert conn.execute("select count(*) from meetings").fetchone()[0] == 6


def test_reimport_updates_changed_summary(conn, tmp_path):
    path = tmp_path / "x.csv"
    header = "Title,Date,Summary,URL\n"
    url = "https://notes.granola.ai/d/0a1b2c3d-1111-4222-8333-444455556666"
    path.write_text(header + f"T,2024-03-04T14:30:00Z,old,{url}\n")
    import_csv(conn, path)
    path.write_text(header + f"T,2024-03-04T14:30:00Z,new,{url}\n")
    import_csv(conn, path)
    assert conn.execute("select count(*), max(summary_md) from meetings").fetchone() == (1, "new")


def test_dry_run_writes_nothing(conn):
    report = import_csv(conn, GRANOLA, dry_run=True)
    assert report.dry_run and report.imported == 3 and report.skipped == 1
    assert conn.execute("select count(*) from meetings").fetchone()[0] == 0


def test_multiline_quoted_cells_and_blank_rows(conn, tmp_path):
    path = tmp_path / "q.csv"
    path.write_text(
        'Title,Date,Summary\n"A, B",2024-01-02,"line1\nline2, with comma"\n,,\n', encoding="utf-8"
    )
    report = import_csv(conn, path)
    assert (report.rows, report.imported) == (1, 1)
    assert conn.execute("select title, summary_md from meetings").fetchone() == (
        "A, B",
        "line1\nline2, with comma",
    )
