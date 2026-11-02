"""The user's 1-5 voice ratings, and whether the rubric's voice score agrees with them.

The rubric judge scores `voice_match` (does the draft read like the user wrote it), but a
model's opinion of voice is not worth acting on until it tracks the user's own. The user
rates drafts (`relay evals rate`); `calibration` has the judge score the same drafts and
compares the two. Only a passing calibration (`voice_trusted`) lets the voice score drive
self-check revisions. Replay and the eval report always show voice, trusted or not.

Ratings are append-only (migration 0014). Calibration calls the rubric model once per
rated draft, so it costs credits; tests pass a stub. Nothing here talks to Gmail.
"""

from __future__ import annotations

import logging
import os
import statistics
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any
from uuid import UUID

import psycopg
from psycopg.rows import dict_row

from relay.dashboard import store
from relay.drafting import context as ctx
from relay.drafting.answered import counterpart_emails
from relay.drafting.graph import model_name
from relay.drafting.quoting import strip_quoted
from relay.drafting.rubric import (
    RUBRIC_PROMPT_VERSION,
    AnthropicRubricModel,
    RubricError,
    RubricModel,
    band_for,
    judge_draft,
    trigger_text,
)
from relay.triage.context import account_id_for

log = logging.getLogger(__name__)

TRIGGER_CHARS = 1_200
MIN_RATED = 15
MIN_WITHIN_ONE = 0.7
MIN_SPEARMAN = 0.4
HELDOUT_EVERY = 3  # every third rating, in rating order, is reported as a held-out split
TRUST_ENV = "RELAY_VOICE_TRUST"
CALIBRATION_NAME = "voice-calibration"


# --- drafts to rate -----------------------------------------------------------------------


@dataclass
class DraftToRate:
    draft_id: UUID
    source: str  # "inbox" (live, or no decision yet) or "backfill"
    subject: str | None
    counterpart: str | None  # email address only
    trigger: str  # the message answered, quoted history stripped, cut to 1200 chars
    draft_body: str
    final_body: str | None  # what the user actually sent, when a decision recorded it


def _counterpart(
    conn: psycopg.Connection, thread_id: UUID, to_emails: list[str] | None
) -> str | None:
    found = counterpart_emails(conn, thread_id)
    if found:
        return found[0]
    return to_emails[0] if to_emails else None


def _clip(text: str | None, snippet: str | None) -> str:
    text = (strip_quoted(text or "") or snippet or "").strip()
    return text if len(text) <= TRIGGER_CHARS else text[:TRIGGER_CHARS] + " [cut]"


def unrated_drafts(
    conn: psycopg.Connection,
    account_email: str,
    limit: int = 20,
    *,
    include_backfill: bool = True,
) -> list[DraftToRate]:
    """Drafts of this mailbox the user has not rated, live ones first, newest first.

    Live means the draft's decision came from the inbox, or it has no decision yet.
    Backfill drafts (the agent redrafting mail the user already answered) follow them,
    unless `include_backfill` is False. Each row carries what the rater needs to see.
    """
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            select * from (
                select dr.id as draft_id, dr.thread_id, dr.body as draft_body,
                       coalesce(dec.source, 'inbox') as source, dec.final_body,
                       t.subject, tm.body_text, tm.snippet, tm.to_emails,
                       case when coalesce(dec.source, 'inbox') = 'backfill'
                            then coalesce(tm.sent_at, dr.created_at)
                            else dr.created_at end as event_at
                from drafts dr
                join threads t on t.id = dr.thread_id
                join accounts a on a.id = t.account_id
                left join messages tm on tm.id = dr.trigger_message_id
                left join lateral (
                    select d.source, d.final_body from decisions d
                    where d.draft_id = dr.id
                    order by d.created_at desc, d.id limit 1
                ) dec on true
                where a.email = %(account)s
                  and not exists (select 1 from draft_ratings r where r.draft_id = dr.id)
            ) cases
            where (%(backfill)s or source <> 'backfill')
            order by (source = 'backfill'), event_at desc, draft_id
            limit %(limit)s
            """,
            {"account": account_email, "backfill": include_backfill, "limit": limit},
        )
        rows = list(cur.fetchall())
    return [
        DraftToRate(
            draft_id=r["draft_id"],
            source=r["source"],
            subject=r["subject"],
            counterpart=_counterpart(conn, r["thread_id"], r["to_emails"]),
            trigger=_clip(r["body_text"], r["snippet"]),
            draft_body=r["draft_body"],
            final_body=r["final_body"],
        )
        for r in rows
    ]


def insert_rating(
    conn: psycopg.Connection, draft_id: UUID | str, rating: int, note: str | None = None
) -> UUID:
    """Append the user's 1-5 rating of a draft and return its id."""
    if not 1 <= rating <= 5:
        raise ValueError("rating must be between 1 and 5")
    row = conn.execute(
        "insert into draft_ratings (draft_id, rating, note) values (%s, %s, %s) returning id",
        (draft_id, rating, (note or "").strip() or None),
    ).fetchone()
    assert row is not None
    return row[0]


def list_ratings(
    conn: psycopg.Connection, account_email: str | None = None
) -> list[dict[str, Any]]:
    """Ratings newest first with the thread subject (no message text)."""
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            select r.id, r.draft_id, r.rating, r.note, r.rater, r.created_at, t.subject
            from draft_ratings r
            join drafts dr on dr.id = r.draft_id
            join threads t on t.id = dr.thread_id
            join accounts a on a.id = t.account_id
            where (%(account)s::text is null or a.email = %(account)s::text)
            order by r.created_at desc, r.id
            """,
            {"account": account_email},
        )
        return list(cur.fetchall())


# --- calibration --------------------------------------------------------------------------


def _ranks(values: list[float]) -> list[float]:
    """1-based ranks, ties share the average rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(xs: list[float], ys: list[float]) -> float | None:
    """Spearman rank correlation; None when it is undefined (under 2 pairs, or one side
    constant)."""
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    rx, ry = _ranks(list(xs)), _ranks(list(ys))
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    sx = sum((a - mx) ** 2 for a in rx)
    sy = sum((b - my) ** 2 for b in ry)
    if sx == 0 or sy == 0:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True)) / (sx * sy) ** 0.5


@dataclass
class CalibrationReport:
    n: int = 0  # rated drafts the judge scored
    rated: int = 0  # drafts with a rating
    errors: int = 0  # rated drafts that could not be judged
    spearman: float | None = None
    mean_abs_diff: float | None = None
    within_one: float | None = None
    # {user rating: {judge voice_match: drafts}}, string keys so it stores as JSON
    confusion: dict[str, dict[str, int]] = field(default_factory=dict)
    # Every third rated draft in rating order, scored separately: a judge prompt tuned
    # against the ratings should still rank these. Reported, not part of `passed`.
    heldout_n: int = 0
    heldout_spearman: float | None = None
    heldout_within_one: float | None = None
    passed: bool = False
    run_id: UUID | None = None

    def metrics(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "rated": self.rated,
            "errors": self.errors,
            "spearman": self.spearman,
            "mean_abs_diff": self.mean_abs_diff,
            "within_one": self.within_one,
            "confusion": self.confusion,
            "heldout_n": self.heldout_n,
            "heldout_spearman": self.heldout_spearman,
            "heldout_within_one": self.heldout_within_one,
            "passed": self.passed,
        }

    def as_text(self) -> str:
        def num(v: float | None) -> str:
            return "n/a" if v is None else f"{v:.2f}"

        lines = [
            f"voice calibration: {self.n} rated drafts judged"
            + (f", {self.errors} could not be judged" if self.errors else ""),
            f"  spearman            {num(self.spearman)}",
            f"  mean abs difference {num(self.mean_abs_diff)}",
            f"  within one          {num(self.within_one)}",
            "  confusion (rows: your rating, columns: judge's voice_match)",
            "        " + " ".join(f"{j:>3}" for j in range(1, 6)),
        ]
        for u in range(1, 6):
            row = self.confusion.get(str(u), {})
            lines.append(f"    {u}   " + " ".join(f"{row.get(str(j), 0):>3}" for j in range(1, 6)))
        lines.append(
            f"  held-out (every {HELDOUT_EVERY}rd rating by rating time): n={self.heldout_n}, "
            f"spearman {num(self.heldout_spearman)}, within one {num(self.heldout_within_one)}"
        )
        lines.append(
            "voice dimension TRUSTED"
            if self.passed
            else "voice dimension NOT trusted (needs n>=15, within-one>=0.7, spearman>=0.4)"
        )
        return "\n".join(lines)


def _rated_drafts(conn: psycopg.Connection, account_email: str | None) -> list[dict[str, Any]]:
    """Each rated draft once, with its latest rating and what replay needs for its as-of."""
    account_id = account_id_for(conn, account_email) if account_email else None
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            select dr.id as draft_id, dr.thread_id, dr.kind, dr.body, dr.created_at,
                   dr.trajectory, rt.rating, rt.rated_at,
                   coalesce(dec.source, 'inbox') as source,
                   tm.sent_at as trigger_sent_at, rm.sent_at as reply_sent_at
            from drafts dr
            join threads t on t.id = dr.thread_id
            join lateral (
                select r.rating, r.created_at as rated_at from draft_ratings r
                where r.draft_id = dr.id order by r.created_at desc, r.id desc limit 1
            ) rt on true
            left join lateral (
                select d.source from decisions d
                where d.draft_id = dr.id order by d.created_at desc, d.id limit 1
            ) dec on true
            left join messages tm on tm.id = dr.trigger_message_id
            left join messages rm on coalesce(dec.source, 'inbox') = 'backfill'
                 and rm.id = case
                     when jsonb_typeof(dr.trajectory) = 'object'
                          and dr.trajectory ->> 'reply_message_id'
                              ~ '^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$'
                     then (dr.trajectory ->> 'reply_message_id')::uuid end
            where (%(account)s::uuid is null or t.account_id = %(account)s::uuid)
            order by dr.created_at, dr.id
            """,
            {"account": account_id},
        )
        return list(cur.fetchall())


def _as_of(row: dict[str, Any]) -> Any:
    """The instant the draft was written, as the replay computes it."""
    if row["source"] == "backfill":
        if row["reply_sent_at"] is not None:
            return row["reply_sent_at"] - timedelta(seconds=1)
        return row["trigger_sent_at"]
    return row["created_at"]


def heldout_pairs(rated_at: list[Any], user: list[int], judged: list[int]) -> list[tuple[int, int]]:
    """(user rating, judge score) for every HELDOUT_EVERY-th draft in rating order (ties keep
    the drafts' own order), starting with the third."""
    order = sorted(range(len(user)), key=lambda i: rated_at[i])
    return [
        (user[i], judged[i]) for k, i in enumerate(order) if k % HELDOUT_EVERY == HELDOUT_EVERY - 1
    ]


def calibration(
    conn: psycopg.Connection,
    *,
    rubric_model: RubricModel | None = None,
    account_email: str | None = None,
) -> CalibrationReport:
    """Judge every rated draft with the rubric and compare `voice_match` with the rating.

    One rubric call per rated draft (the rubric sees the context as of the draft). The
    result is stored as an `eval_runs` row of kind 'calibration' and returned. `passed`
    needs n >= 15, within-one >= 0.7 and spearman >= 0.4.
    """
    model = rubric_model if rubric_model is not None else AnthropicRubricModel()
    rows = _rated_drafts(conn, account_email)
    report = CalibrationReport(rated=len(rows))
    user: list[int] = []
    judged: list[int] = []
    rated_at: list[Any] = []
    for row in rows:
        bundle = ctx.gather(
            conn, row["thread_id"], as_of=_as_of(row), kind=row["kind"], precedents=False
        )
        if not bundle.messages:
            report.errors += 1
            continue
        try:
            verdict = judge_draft(
                trigger_text=trigger_text(bundle, row["kind"]),
                draft_body=row["body"],
                bundle=bundle,
                band=band_for(conn, bundle),
                model=model,
            )
        except RubricError as exc:
            log.warning("calibration: rubric error on draft %s: %s", row["draft_id"], exc)
            report.errors += 1
            continue
        user.append(row["rating"])
        judged.append(verdict.voice_match)
        rated_at.append(row["rated_at"])

    report.n = len(user)
    if user:
        diffs = [abs(j - u) for j, u in zip(judged, user, strict=True)]
        report.mean_abs_diff = statistics.fmean(diffs)
        report.within_one = sum(d <= 1 for d in diffs) / len(diffs)
        report.spearman = spearman([float(u) for u in user], [float(j) for j in judged])
        for u, j in zip(user, judged, strict=True):
            cell = report.confusion.setdefault(str(u), {})
            cell[str(j)] = cell.get(str(j), 0) + 1
        held = heldout_pairs(rated_at, user, judged)
        report.heldout_n = len(held)
        if held:
            report.heldout_within_one = sum(abs(j - u) <= 1 for u, j in held) / len(held)
            report.heldout_spearman = spearman(
                [float(u) for u, _ in held], [float(j) for _, j in held]
            )
    report.passed = bool(
        report.n >= MIN_RATED
        and report.within_one is not None
        and report.within_one >= MIN_WITHIN_ONE
        and report.spearman is not None
        and report.spearman >= MIN_SPEARMAN
    )
    report.run_id = store.insert_eval_run(
        conn,
        "calibration",
        CALIBRATION_NAME,
        account_email,
        {
            "rubric_prompt_version": RUBRIC_PROMPT_VERSION,
            "rubric_model": model_name(model),
            "min_n": MIN_RATED,
            "min_within_one": MIN_WITHIN_ONE,
            "min_spearman": MIN_SPEARMAN,
        },
        report.metrics(),
    )
    return report


def voice_trusted(conn: psycopg.Connection) -> bool:
    """Did the latest calibration pass (for the current rubric prompt version)?

    `RELAY_VOICE_TRUST=on|off` overrides the lookup, for tests and to force either way.
    """
    forced = os.environ.get(TRUST_ENV, "").strip().lower()
    if forced in ("on", "off"):
        return forced == "on"
    row = conn.execute(
        "select config, metrics from eval_runs where kind = 'calibration' "
        "order by created_at desc, id desc limit 1"
    ).fetchone()
    if row is None:
        return False
    config, metrics = row
    version = (config or {}).get("rubric_prompt_version")
    if version is not None and version != RUBRIC_PROMPT_VERSION:
        return False  # calibrated against a different judge prompt
    return bool((metrics or {}).get("passed"))
