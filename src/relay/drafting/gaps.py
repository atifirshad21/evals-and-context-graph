"""Context-gap report: what facts did the agent keep missing, and what did it have to work with?

Reads `decisions.judge->'missing_items'` (written by the edit judge, migration 0003) for
every `edit` decision in the window, clusters near-duplicate items cheaply (normalise, then
a small synonym map; no model call), and joins `drafts.trajectory` to show which sources
the agent had when it got the facts wrong.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import psycopg
from psycopg.rows import dict_row

from relay.triage.context import account_id_for

TOP_N = 20
EXAMPLES_PER_ITEM = 3

# Normalised phrase -> canonical cluster name. Keys are matched after `normalise_item`,
# so write them lowercase with no punctuation. Extend as real data shows new synonyms.
SYNONYMS: dict[str, str] = {
    "meeting time": "scheduling",
    "meeting date": "scheduling",
    "meeting schedule": "scheduling",
    "meeting availability": "scheduling",
    "availability": "scheduling",
    "date": "scheduling",
    "time": "scheduling",
    "date and time": "scheduling",
    "call time": "scheduling",
    "proposed time": "scheduling",
    "scheduling": "scheduling",
    "schedule": "scheduling",
    "attachment": "attachment",
    "attached file": "attachment",
    "attached document": "attachment",
    "file attachment": "attachment",
    "document": "attachment",
    "price": "pricing",
    "pricing": "pricing",
    "cost": "pricing",
    "quote": "pricing",
    "rate": "pricing",
    "fee": "pricing",
    "meeting location": "location",
    "meeting room": "location",
    "venue": "location",
    "location": "location",
    "address": "location",
    "deadline": "deadline",
    "due date": "deadline",
    "timeline": "deadline",
    "phone number": "contact details",
    "contact number": "contact details",
    "contact details": "contact details",
    "contact info": "contact details",
    "link": "link",
    "url": "link",
    "meeting link": "link",
    "zoom link": "link",
    "video call link": "link",
}


def normalise_item(item: str) -> str:
    """Lowercase, replace punctuation with spaces, collapse whitespace."""
    return " ".join(re.sub(r"[^\w\s]", " ", item.lower()).replace("_", " ").split())


def cluster_key(item: str) -> str | None:
    """Cluster name for one missing item, or None when it normalises to nothing."""
    norm = normalise_item(item)
    if not norm:
        return None
    return SYNONYMS.get(norm, norm)


@dataclass
class GapItem:
    label: str
    count: int  # decisions that listed this item (an item listed twice counts once)
    subjects: list[str] = field(default_factory=list)  # example thread subjects


@dataclass
class SourceStats:
    """How many of a group of edit decisions had each source available."""

    total: int = 0
    no_meetings: int = 0
    no_related_threads: int = 0
    no_prior_decisions: int = 0
    meetings: int = 0  # summed over drafts
    related_threads: int = 0
    prior_decisions: int = 0

    def add(self, trajectory: dict | None) -> None:
        t = trajectory or {}
        m, r, d = (len(t.get(k) or []) for k in ("meetings", "related_threads", "decisions"))
        self.total += 1
        self.meetings += m
        self.related_threads += r
        self.prior_decisions += d
        self.no_meetings += m == 0
        self.no_related_threads += r == 0
        self.no_prior_decisions += d == 0


@dataclass
class GapReport:
    since_days: int
    account_email: str | None
    edit_total: int = 0
    categories: dict[str, int] = field(default_factory=dict)  # edit_category -> n ("unjudged" too)
    judged: int = 0  # edits carrying a judge verdict
    top_items: list[GapItem] = field(default_factory=list)
    sources_missing_context: SourceStats = field(default_factory=SourceStats)
    sources_style_tone: SourceStats = field(default_factory=SourceStats)

    def as_text(self) -> str:
        scope = self.account_email or "all accounts"
        lines = [
            f"Context gap report: {scope}, last {self.since_days} days",
            f"edits: {self.edit_total} ({self.judged} with a judge verdict)",
        ]
        lines += [f"  {cat}: {n}" for cat, n in sorted(self.categories.items())]

        lines += ["", f"Top missing items (up to {TOP_N})"]
        if not self.top_items:
            lines.append("  none recorded")
        for i, item in enumerate(self.top_items, 1):
            lines.append(f"{i:>2}. {item.label}  x{item.count}")
            lines += [f"      e.g. {s}" for s in item.subjects]

        mc = self.sources_missing_context
        lines += ["", "Sources available on missing_context edits"]
        if not mc.total:
            lines.append("  no missing_context edits")
        else:
            lines += [
                f"  {mc.total} edit(s); {_share(mc.no_meetings, mc.total)} had no meeting note, "
                f"{_share(mc.no_related_threads, mc.total)} no related thread, "
                f"{_share(mc.no_prior_decisions, mc.total)} no prior decision",
                f"  average per draft: {mc.meetings / mc.total:.1f} meeting(s), "
                f"{mc.related_threads / mc.total:.1f} related thread(s), "
                f"{mc.prior_decisions / mc.total:.1f} prior decision(s)",
            ]
            if mc.no_meetings * 2 > mc.total:
                lines.append(
                    "  -> most missing-context edits happened on threads with no meeting note"
                )
        st = self.sources_style_tone
        if st.total:
            lines.append(
                f"  for comparison, style_tone edits: {_share(st.no_meetings, st.total)} "
                "had no meeting note"
            )
        return "\n".join(lines)


def _share(n: int, total: int) -> str:
    return f"{n} of {total} ({n / total:.0%})"


def context_gap_report(
    conn: psycopg.Connection,
    account_email: str | None = None,
    since_days: int = 90,
    *,
    now: datetime | None = None,
) -> GapReport:
    """Summarise edit decisions from the last `since_days` days.

    `account_email` limits it to threads of that account (unknown account -> ValueError).
    """
    account_id = account_id_for(conn, account_email) if account_email else None
    cutoff = (now or datetime.now(UTC)) - timedelta(days=since_days)
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            select d.id, d.edit_category, d.judge, dr.trajectory, t.subject
            from decisions d
            join drafts dr on dr.id = d.draft_id
            join threads t on t.id = dr.thread_id
            where d.label = 'edit'
              and d.created_at >= %(cutoff)s
              and (%(account)s::uuid is null or t.account_id = %(account)s::uuid)
            order by d.created_at desc, d.id
            """,
            {"cutoff": cutoff, "account": account_id},
        )
        rows = cur.fetchall()

    report = GapReport(since_days=since_days, account_email=account_email)
    counts: Counter[str] = Counter()
    examples: dict[str, list[str]] = {}
    categories: Counter[str] = Counter()

    for r in rows:
        report.edit_total += 1
        categories[r["edit_category"] or "unjudged"] += 1
        if r["edit_category"] == "missing_context":
            report.sources_missing_context.add(r["trajectory"])
        elif r["edit_category"] == "style_tone":
            report.sources_style_tone.add(r["trajectory"])
        judge = r["judge"]
        if not judge:
            continue
        report.judged += 1
        keys = {
            k
            for item in judge.get("missing_items") or []
            if isinstance(item, str) and (k := cluster_key(item))
        }
        for key in keys:
            counts[key] += 1
            subject = (r["subject"] or "(no subject)").strip()
            if subject not in examples.setdefault(key, []) and (
                len(examples[key]) < EXAMPLES_PER_ITEM
            ):
                examples[key].append(subject)

    report.categories = dict(categories)
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_N]
    report.top_items = [GapItem(key, n, examples[key]) for key, n in ranked]
    return report
