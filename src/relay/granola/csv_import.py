"""Import Granola's "Generate CSV" export into the `meetings` table.

Granola's free plan has no API, and the CSV's column names are undocumented, so
the importer detects columns case-insensitively by synonym and reports the
mapping it used. Imports are idempotent: rows are upserted on `source_id`, which
is the note id from the URL/id column when present and a stable hash of
title + date otherwise.
"""

from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import psycopg

from relay import repo
from relay.models import Meeting

LOCAL_TZ_NAME = "America/New_York"
LOCAL_TZ = ZoneInfo(LOCAL_TZ_NAME)
MAX_TRANSCRIPT_CHARS = 50_000
HASH_ID_PREFIX = "granola-csv:"

# Field -> accepted header names, in priority order (first match wins).
COLUMN_SYNONYMS: dict[str, tuple[str, ...]] = {
    "title": ("title", "name", "meeting"),
    "date": ("date", "created_at", "meeting_date", "start"),
    "participants": ("attendees", "participants", "people", "emails"),
    "summary": ("summary", "ai_summary", "notes", "enhanced_notes"),
    "transcript": ("transcript",),
    "id": ("id", "note_id", "url", "link"),
}

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+'\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")
_UUID_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)
_SPLIT_RE = re.compile(r"[,;\n|]+")
_HEADER_LINES = 15  # how far into the summary to look for an attendee header

_DATE_FORMATS = (
    "%m/%d/%Y %H:%M:%S",
    "%m/%d/%Y %H:%M",
    "%m/%d/%Y %I:%M:%S %p",
    "%m/%d/%Y %I:%M %p",
    "%m/%d/%Y",
    "%m/%d/%y %H:%M:%S",
    "%m/%d/%y %H:%M",
    "%m/%d/%y %I:%M %p",
    "%m/%d/%y",
    "%m-%d-%Y %H:%M",
    "%m-%d-%Y",
    "%b %d, %Y %I:%M %p",
    "%b %d, %Y %H:%M",
    "%b %d, %Y",
    "%B %d, %Y %I:%M %p",
    "%B %d, %Y %H:%M",
    "%B %d, %Y",
    "%a, %b %d, %Y %I:%M %p",
    "%d %b %Y %H:%M",
    "%d %b %Y",
    "%Y/%m/%d %H:%M:%S",
    "%Y/%m/%d %H:%M",
    "%Y/%m/%d",
)
_TZ_AWARE_FORMATS = (
    "%Y-%m-%d %H:%M:%S %z",
    "%Y-%m-%d %H:%M %z",
    "%Y-%m-%dT%H:%M:%S %z",
    "%m/%d/%Y %H:%M:%S %z",
    "%m/%d/%Y %I:%M %p %z",
)


class ColumnMappingError(ValueError):
    """The CSV has no usable title or date column (or no header at all)."""


@dataclass
class ImportReport:
    rows: int = 0
    imported: int = 0  # rows upserted; in a dry run, rows that would be
    skipped: int = 0
    errors: list[tuple[int, str]] = field(default_factory=list)
    # Extras. Row numbers are 1-based data rows (the header is not counted).
    skipped_reasons: list[tuple[int, str]] = field(default_factory=list)
    mapping: dict[str, str | None] = field(default_factory=dict)
    tz_assumed_rows: int = 0
    hash_id_rows: int = 0
    dry_run: bool = False
    notes: list[str] = field(default_factory=list)


def normalize_header(name: str) -> str:
    return re.sub(r"[\s\-]+", "_", name.strip().lower())


def detect_columns(headers: list[str]) -> dict[str, list[str]]:
    """Map each field to the original header names that match, in synonym priority order.

    Raises ColumnMappingError when there is no title or no date column.
    """
    by_norm: dict[str, str] = {}
    for header in headers:
        by_norm.setdefault(normalize_header(header), header)
    mapping: dict[str, list[str]] = {}
    taken: set[str] = set()
    # Resolve in this order so a header claimed by an earlier field is not reused.
    for fld in ("title", "date", "participants", "transcript", "summary", "id"):
        matches = [
            by_norm[syn]
            for syn in COLUMN_SYNONYMS[fld]
            if syn in by_norm and by_norm[syn] not in taken
        ]
        if fld != "id":
            matches = matches[:1]
        taken.update(matches)
        mapping[fld] = matches
    missing = [f for f in ("title", "date") if not mapping[f]]
    if missing:
        raise ColumnMappingError(
            f"no {' or '.join(missing)} column found in headers {headers!r}; "
            f"expected one of {', '.join(sum((COLUMN_SYNONYMS[f] for f in missing), ()))}"
        )
    return mapping


def parse_date(value: str) -> tuple[datetime, bool]:
    """Parse a date cell to UTC. Returns (utc datetime, timezone_was_assumed).

    Naive values are read as America/New_York.
    """
    text = value.strip()
    if not text:
        raise ValueError("empty date")
    text = re.sub(r"(?<=\d)\s*(UTC|GMT)$", "Z", text)
    parsed: datetime | None = None
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        for fmt in _TZ_AWARE_FORMATS + _DATE_FORMATS:
            try:
                parsed = datetime.strptime(text, fmt)
                break
            except ValueError:
                continue
    if parsed is None:
        raise ValueError(f"unrecognized date {value!r}")
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=LOCAL_TZ).astimezone(UTC), True
    return parsed.astimezone(UTC), False


def extract_emails(text: str) -> list[str]:
    seen: dict[str, None] = {}
    for match in _EMAIL_RE.findall(text or ""):
        seen.setdefault(match.lower().rstrip(".'"), None)
    return list(seen)


def names_without_email(cell: str) -> list[str]:
    """Participant tokens in a cell that carry no email address."""
    names = []
    for token in _SPLIT_RE.split(cell or ""):
        token = token.strip()
        if token and not _EMAIL_RE.search(token):
            names.append(token)
    return names


def parse_source_id(value: str) -> str | None:
    """Note id from an id/url cell: the uuid if there is one, else the last URL segment."""
    text = value.strip()
    if not text:
        return None
    uuid = _UUID_RE.search(text)
    if uuid:
        return uuid.group(0).lower()
    if "://" in text:
        segment = text.split("?", 1)[0].split("#", 1)[0].rstrip("/").rsplit("/", 1)[-1]
        return segment or None
    return text


def hash_source_id(title: str | None, meeting_at: datetime) -> str:
    key = f"{(title or '').strip().lower()}|{meeting_at.astimezone(UTC).isoformat()}"
    return HASH_ID_PREFIX + hashlib.sha256(key.encode()).hexdigest()[:16]


def build_summary_md(summary: str, transcript: str) -> str:
    body = summary.strip()
    transcript = transcript.strip()
    if transcript and len(transcript) < MAX_TRANSCRIPT_CHARS:
        body += f"\n\n## Transcript\n\n{transcript}"
    return body


def _cell(row: dict[str, str], columns: list[str]) -> str:
    for column in columns:
        value = (row.get(column) or "").strip()
        if value:
            return value
    return ""


def _row_to_meeting(
    row: dict[str, str], cols: dict[str, list[str]]
) -> tuple[Meeting | None, str | None, bool, bool]:
    """Returns (meeting, skip_reason, tz_assumed, used_hash_id). Raises ValueError on bad dates."""
    summary = _cell(row, cols["summary"])
    if not summary:
        return None, "no summary", False, False
    title = _cell(row, cols["title"]) or None
    meeting_at, tz_assumed = parse_date(_cell(row, cols["date"]))

    participants_cell = _cell(row, cols["participants"])
    emails = extract_emails(participants_cell)
    if not participants_cell:
        header = "\n".join(summary.splitlines()[:_HEADER_LINES])
        emails = extract_emails(header)
    names = names_without_email(participants_cell)

    source_id = None
    for column in cols["id"]:
        source_id = parse_source_id(row.get(column) or "")
        if source_id:
            break
    used_hash = source_id is None
    if used_hash:
        source_id = hash_source_id(title, meeting_at)

    transcript = _cell(row, cols["transcript"])
    transcript_cols = set(cols["transcript"])
    raw: dict[str, object] = {k: v for k, v in row.items() if k not in transcript_cols}
    raw["_import"] = {
        "participants_without_email": names,
        "date_tz_assumed": LOCAL_TZ_NAME if tz_assumed else None,
        "transcript_included": bool(transcript) and len(transcript) < MAX_TRANSCRIPT_CHARS,
    }
    meeting = Meeting(
        source="granola",
        source_id=source_id,
        title=title,
        meeting_at=meeting_at,
        participant_emails=emails,
        summary_md=build_summary_md(summary, transcript),
        raw=raw,
    )
    return meeting, None, tz_assumed, used_hash


def import_csv(
    conn: psycopg.Connection, path: str | Path, *, dry_run: bool = False
) -> ImportReport:
    """Import a Granola CSV export. Idempotent: re-importing updates rows in place.

    Raises ColumnMappingError if no title or date column can be found.
    """
    report = ImportReport(dry_run=dry_run)
    csv.field_size_limit(2**30)
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ColumnMappingError("CSV has no header row")
        cols = detect_columns(list(reader.fieldnames))
        report.mapping = {fld: ", ".join(names) or None for fld, names in cols.items()}

        for index, raw_row in enumerate(reader, start=1):
            row = {k: v for k, v in raw_row.items() if k is not None and isinstance(v, str)}
            if not any(v.strip() for v in row.values()):
                continue
            report.rows += 1
            try:
                meeting, reason, tz_assumed, used_hash = _row_to_meeting(row, cols)
            except ValueError as exc:
                report.errors.append((index, str(exc)))
                continue
            if meeting is None:
                report.skipped += 1
                report.skipped_reasons.append((index, reason or "skipped"))
                continue
            if not dry_run:
                try:
                    with conn.transaction():
                        repo.upsert_meeting(conn, meeting)
                except psycopg.Error as exc:
                    report.errors.append((index, f"database error: {exc}"))
                    continue
            report.imported += 1
            report.tz_assumed_rows += tz_assumed
            report.hash_id_rows += used_hash

    if report.tz_assumed_rows:
        report.notes.append(
            f"{report.tz_assumed_rows} row(s) had no timezone; assumed {LOCAL_TZ_NAME}"
        )
    if report.hash_id_rows:
        report.notes.append(
            f"{report.hash_id_rows} row(s) had no id/url; source_id is a hash of title + date"
        )
    return report
