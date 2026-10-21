"""Import meetings from saved Granola MCP output (the Claude desktop connector).

Granola's free plan has no API, but the connector's output can be saved to a file. The
format is XML-like and not guaranteed to be well-formed XML, so it is parsed with regexes:

    <meetings_data ...>
    <meeting id="UUID" title="..." date="..." meeting_at="2026-10-21T14:00:00.000-04:00" ...>
      <known_participants>
      Name (note creator) (a@b.c), Name from Company (d@e.f)
      </known_participants>
      <summary>
    # markdown
    </summary>
    </meeting>

Attribute values are HTML-escaped. Imports are idempotent: meetings are upserted on `source_id`,
which is the note id (lowercased, so it matches the id the CSV importer reads from a note URL).
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import psycopg

from relay import repo
from relay.models import Meeting

_MEETING_RE = re.compile(r"<meeting\s+([^>]*)>(.*?)</meeting>", re.DOTALL)
_ATTR_RE = re.compile(r"""([\w:-]+)\s*=\s*(?:"([^"]*)"|'([^']*)')""")
_SUMMARY_RE = re.compile(r"<summary>(.*?)</summary>", re.DOTALL)
_PARTICIPANTS_RE = re.compile(r"<known_participants>(.*?)</known_participants>", re.DOTALL)
_EMAIL_PAREN_RE = re.compile(r"\(\s*([^()\s,]+@[^()\s,]+)\s*\)")
_NOTE_PARENS_RE = re.compile(r"\([^()@]*\)")  # "(note creator)" and similar tags
_EMPTY_SUMMARIES = {"", "no summary", "no summary."}


@dataclass
class McpImportReport:
    meetings: int = 0
    imported: int = 0  # meetings upserted; in a dry run, meetings that would be
    skipped: int = 0
    errors: list[tuple[str, str]] = field(default_factory=list)
    skipped_reasons: list[tuple[str, str]] = field(default_factory=list)
    dry_run: bool = False


def parse_attrs(text: str) -> dict[str, str]:
    attrs: dict[str, str] = {}
    for name, double, single in _ATTR_RE.findall(text):
        attrs[name] = html.unescape(double or single).strip()
    return attrs


def parse_participants(block: str) -> list[dict[str, Any]]:
    """Participants from "Name from Company (email), Name (email)" text.

    Entries without an email address are dropped. "(note creator)" style tags are removed.
    """
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    position = 0
    text = html.unescape(block)
    for match in _EMAIL_PAREN_RE.finditer(text):
        label = text[position : match.start()]
        position = match.end()
        label = _NOTE_PARENS_RE.sub(" ", label).strip(" \t\r\n,;")
        email = match.group(1).lower().rstrip(".")
        if email in seen:
            continue
        seen.add(email)
        name, company = label, None
        if " from " in label:
            name, _, company = label.partition(" from ")
        out.append(
            {
                "name": " ".join(name.split()) or None,
                "company": " ".join((company or "").split()) or None,
                "email": email,
            }
        )
    return out


def skip_reason(summary: str) -> str | None:
    flat = summary.strip()
    if flat.lower() in _EMPTY_SUMMARIES:
        return "no summary"
    if flat.lower().startswith("not enough"):
        return "not enough content for a summary"
    return None


def parse_meeting(attrs: dict[str, str], body: str) -> tuple[Meeting | None, str | None]:
    """(meeting, skip_reason). Raises ValueError on a missing id or an unparseable meeting_at."""
    source_id = attrs.get("id", "").lower()
    if not source_id:
        raise ValueError("meeting has no id")
    summary_match = _SUMMARY_RE.search(body)
    summary = summary_match.group(1).strip() if summary_match else ""
    reason = skip_reason(summary)
    if reason:
        return None, reason
    try:
        meeting_at = datetime.fromisoformat(attrs.get("meeting_at", ""))
    except ValueError as exc:
        raise ValueError(f"bad meeting_at {attrs.get('meeting_at')!r}") from exc
    if meeting_at.tzinfo is None:
        raise ValueError(f"meeting_at has no timezone offset: {attrs['meeting_at']!r}")
    participants_match = _PARTICIPANTS_RE.search(body)
    participants = parse_participants(participants_match.group(1) if participants_match else "")
    return (
        Meeting(
            source="granola",
            source_id=source_id,
            title=attrs.get("title") or None,
            meeting_at=meeting_at,
            participant_emails=[p["email"] for p in participants],
            summary_md=summary,
            raw={
                "url": attrs.get("url"),
                "participants": participants,
                "date_label": attrs.get("date"),
            },
        ),
        None,
    )


def import_mcp(
    conn: psycopg.Connection, paths: list[str | Path], *, dry_run: bool = False
) -> McpImportReport:
    """Import one or more saved MCP outputs. Idempotent: re-importing updates rows in place."""
    report = McpImportReport(dry_run=dry_run)
    for path in paths:
        text = Path(path).read_text(encoding="utf-8-sig")
        for index, match in enumerate(_MEETING_RE.finditer(text), start=1):
            attrs = parse_attrs(match.group(1))
            label = f"{Path(path).name} #{index} {attrs.get('title') or attrs.get('id') or ''}"
            label = label.strip()
            report.meetings += 1
            try:
                meeting, reason = parse_meeting(attrs, match.group(2))
            except ValueError as exc:
                report.errors.append((label, str(exc)))
                continue
            if meeting is None:
                report.skipped += 1
                report.skipped_reasons.append((label, reason or "skipped"))
                continue
            if not dry_run:
                try:
                    with conn.transaction():
                        repo.upsert_meeting(conn, meeting)
                except psycopg.Error as exc:
                    report.errors.append((label, f"database error: {exc}"))
                    continue
            report.imported += 1
    return report
