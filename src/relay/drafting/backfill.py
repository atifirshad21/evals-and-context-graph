"""Backfill the decision log from past sent mail.

For every inbound message the user actually replied to, draft what the agent would have
written at that moment (`context.gather(as_of=...)` hides the reply and everything after
it) and treat the user's real reply as the human's edit. The result is `drafts` plus
`decisions` rows with `source='backfill'`: day-one data for the eval harness.

Each pair costs one draft-model call (Sonnet), one rubric call (Sonnet, unless the rubric
is off) and, when the draft differs from the real reply, one judge call. A draft that fails
the self-check costs a second draft call and a second rubric call. Nothing here talks to
Gmail.
"""

from __future__ import annotations

import difflib
import logging
import statistics
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from uuid import UUID

import psycopg
from psycopg.rows import dict_row

from relay import repo
from relay.drafting import context as ctx
from relay.drafting.calibration import BaseRates, compute_base_rates
from relay.drafting.graph import DraftModel, model_name
from relay.drafting.judge import JudgeModel, classify_edit, compute_diff, judge_record
from relay.drafting.model import AnthropicDraftModel, AnthropicJudgeModel, DraftModelError
from relay.drafting.prompts import (
    DRAFT_PROMPT_VERSION,
    DraftOutput,
    build_payload,
    normalize_output,
)
from relay.drafting.quoting import strip_quoted
from relay.drafting.rubric import (
    DIMENSIONS,
    RubricModel,
    RubricVerdict,
    band_for,
    trigger_text,
)
from relay.drafting.selfcheck import SelfCheckRecord, check_and_revise, profile_for
from relay.models import Decision, Draft
from relay.triage.context import account_id_for, not_draft_sql, not_reaction_sql

log = logging.getLogger(__name__)

REPLY_WINDOW_DAYS = 14
ACCEPT_THRESHOLD = 0.9
MIN_REPLY_CHARS = 15
SKIP_ALREADY = "already backfilled"
SKIP_TOO_SHORT = "reply too short"
SKIP_NO_CONTEXT = "no readable messages"


@dataclass(frozen=True)
class Pair:
    """An inbound message and the user's first real reply to it."""

    message_id: UUID
    thread_id: UUID
    reply_id: UUID
    reply_sent_at: datetime
    reply_body: str
    backfilled: bool


@dataclass(frozen=True)
class Skipped:
    message_id: UUID
    reason: str


@dataclass
class BackfillReport:
    candidates: int = 0  # reply pairs found in the window
    processed: int = 0  # drafted and compared (inserted unless dry_run)
    skipped: list[Skipped] = field(default_factory=list)
    errors: int = 0  # pairs lost to a model error
    accepts: int = 0
    edits: int = 0
    edit_categories: dict[str, int] = field(default_factory=dict)
    similarities: list[float] = field(default_factory=list)
    # predicted -> [pairs, correct]
    predictions: dict[str, list[int]] = field(default_factory=dict)
    # similarity of drafts that asked the user questions vs. those that did not; asking is
    # scored like any other draft (the human's real reply had the answers), so the cost of
    # asking shows up here instead of being hidden
    asked_similarities: list[float] = field(default_factory=list)
    unasked_similarities: list[float] = field(default_factory=list)
    # rubric verdicts (drafting.rubric) on the drafts; empty when the rubric is off
    rubric_verdicts: list[RubricVerdict] = field(default_factory=list)
    # drafts the self-check sent back to the model for a revision (drafting.selfcheck)
    revised: int = 0
    dry_run: bool = False

    @property
    def skipped_reasons(self) -> dict[str, int]:
        return dict(Counter(s.reason for s in self.skipped))

    @property
    def mean_similarity(self) -> float | None:
        return statistics.fmean(self.similarities) if self.similarities else None

    @property
    def median_similarity(self) -> float | None:
        return statistics.median(self.similarities) if self.similarities else None

    @property
    def asked(self) -> int:
        """Processed drafts that came with questions for the user."""
        return len(self.asked_similarities)

    @property
    def mean_similarity_asked(self) -> float | None:
        return statistics.fmean(self.asked_similarities) if self.asked_similarities else None

    @property
    def mean_similarity_not_asked(self) -> float | None:
        return statistics.fmean(self.unasked_similarities) if self.unasked_similarities else None

    @property
    def sendable_rate(self) -> float | None:
        v = self.rubric_verdicts
        return sum(1 for x in v if x.sendable) / len(v) if v else None

    @property
    def mean_rubric_score(self) -> float | None:
        v = self.rubric_verdicts
        return statistics.fmean(x.score() for x in v) if v else None

    @property
    def rubric_failures(self) -> dict[str, int]:
        """Drafts that failed each rubric dimension."""
        counts = Counter(d for x in self.rubric_verdicts for d in x.failed())
        return {d: counts[d] for d in DIMENSIONS}

    @property
    def prediction_accuracy(self) -> float | None:
        """Share of processed pairs where the predicted outcome matched the label.

        accept = label accept; edit = label edit with style_tone; rewrite = label edit with
        missing_context.
        """
        total = sum(n for n, _ in self.predictions.values())
        correct = sum(c for _, c in self.predictions.values())
        return correct / total if total else None

    def as_text(self) -> str:
        def num(v: float | None) -> str:
            return "n/a" if v is None else f"{v:.2f}"

        head = "Drafting backfill" + (" (dry run, nothing written)" if self.dry_run else "")
        lines = [
            head,
            f"candidates: {self.candidates}",
            f"processed:  {self.processed}",
            f"revised:    {self.revised} (draft failed the self-check and was rewritten once)",
            f"skipped:    {len(self.skipped)}",
        ]
        lines += [f"  {reason}: {n}" for reason, n in sorted(self.skipped_reasons.items())]
        lines += [
            f"errors:     {self.errors} (draft/judge failure: pair left for a re-run; "
            "rubric failure: pair kept)",
            "",
            f"accept (similarity >= {ACCEPT_THRESHOLD}): {self.accepts}",
            f"edit:                       {self.edits}",
        ]
        lines += [f"  {cat}: {n}" for cat, n in sorted(self.edit_categories.items())]
        lines += [
            "",
            f"similarity mean {num(self.mean_similarity)}, median {num(self.median_similarity)}",
            f"asked questions: {self.asked} of {self.processed}; similarity mean "
            f"asked {num(self.mean_similarity_asked)}, "
            f"not asked {num(self.mean_similarity_not_asked)}",
            f"prediction accuracy: {num(self.prediction_accuracy)}",
        ]
        for predicted, (n, correct) in sorted(self.predictions.items()):
            lines.append(f"  predicted {predicted}: {correct} of {n} right")
        if self.rubric_verdicts:
            failed = ", ".join(f"{d} {n}" for d, n in self.rubric_failures.items())
            lines += [
                "",
                f"rubric ({len(self.rubric_verdicts)} drafts judged on their own terms): "
                f"sendable {num(self.sendable_rate)}, mean score {num(self.mean_rubric_score)}",
                f"  failed dimensions: {failed}",
            ]
        return "\n".join(lines)


def find_pairs(
    conn: psycopg.Connection,
    account_email: str,
    *,
    since_days: int = 180,
    now: datetime | None = None,
) -> list[Pair]:
    """Inbound messages the user replied to, newest first.

    Same attribution rule as the triage backfill: the reply is a non-draft, non-reaction
    outbound in the same thread, sent within 14 days after the inbound message, and the
    inbound message is the latest inbound before that reply. When the user sent several
    messages after one inbound, the first one is the reply. `since_days` bounds the reply date.
    """
    account_id = account_id_for(conn, account_email)
    cutoff = (now or datetime.now(UTC)) - timedelta(days=since_days)
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            f"""
            select m.id, m.thread_id, o.id as reply_id, o.sent_at as reply_sent_at,
                   coalesce(o.body_text, '') as reply_body,
                   exists (
                       select 1
                       from decisions d join drafts dr on dr.id = d.draft_id
                       where d.source = 'backfill'
                         and dr.thread_id = m.thread_id
                         and dr.trigger_message_id = m.id
                   ) as backfilled
            from messages m
            join lateral (
                select o.id, o.sent_at, o.body_text
                from messages o
                where o.thread_id = m.thread_id
                  and o.direction = 'outbound'
                  and {not_draft_sql("o")}
                  and {not_reaction_sql("o")}
                  and o.sent_at > m.sent_at
                  and o.sent_at <= m.sent_at + make_interval(days => %(window)s)
                  and not exists (
                      select 1 from messages i
                      where i.thread_id = m.thread_id
                        and i.direction = 'inbound'
                        and i.sent_at > m.sent_at
                        and i.sent_at < o.sent_at
                  )
                order by o.sent_at, o.id
                limit 1
            ) o on true
            where m.account_id = %(account)s
              and m.direction = 'inbound'
              and {not_draft_sql("m")}
              and m.sent_at is not null
              and o.sent_at >= %(cutoff)s
            order by m.sent_at desc, m.id
            """,
            {"window": REPLY_WINDOW_DAYS, "account": account_id, "cutoff": cutoff},
        )
        return [
            Pair(
                message_id=r["id"],
                thread_id=r["thread_id"],
                reply_id=r["reply_id"],
                reply_sent_at=r["reply_sent_at"],
                reply_body=r["reply_body"],
                backfilled=r["backfilled"],
            )
            for r in cur.fetchall()
        ]


def _normalise(text: str) -> str:
    return " ".join(text.lower().split())


def similarity(draft_body: str, reply_body: str) -> float:
    """Character-level likeness of two bodies after lowercasing and collapsing whitespace."""
    return difflib.SequenceMatcher(None, _normalise(draft_body), _normalise(reply_body)).ratio()


def backfill_drafts(
    conn: psycopg.Connection,
    account_email: str,
    *,
    limit: int = 50,
    since_days: int = 180,
    dry_run: bool = False,
    draft_model: DraftModel | None = None,
    judge_model: JudgeModel | None = None,
    rubric_model: RubricModel | None = None,
    now: datetime | None = None,
) -> BackfillReport:
    """Draft, compare and log past replies. At most `limit` pairs reach a model.

    Pairs that were backfilled before, and replies too short to learn from, are skipped
    without a model call and do not count toward `limit`, so a re-run moves on to older
    mail. With `dry_run` the models still run (the comparison needs a draft) but no rows
    are written. `rubric_model` judges each draft on its own terms and stores the verdict in
    the draft's `trajectory["rubric"]`; `None` skips the rubric. A rubric error counts in
    `errors` but does not block the decision row. Every draft goes through the self-check
    (`drafting.selfcheck`): a draft with filler, an unsourced claim about the user or a
    rubric-flagged unsupported claim is revised once, and the revised draft is the one
    compared with the real reply. The record is stored in `trajectory["self_check"]`.
    """
    drafter: DraftModel = draft_model if draft_model is not None else AnthropicDraftModel()
    judge: JudgeModel = judge_model if judge_model is not None else AnthropicJudgeModel()
    pairs = find_pairs(conn, account_email, since_days=since_days, now=now)
    report = BackfillReport(candidates=len(pairs), dry_run=dry_run)
    # One snapshot of the log from before this run, so cases do not calibrate on each other.
    rates = compute_base_rates(conn, account_id_for(conn, account_email), now=now)

    attempted = 0
    for pair in pairs:
        if pair.backfilled:
            report.skipped.append(Skipped(pair.message_id, SKIP_ALREADY))
            continue
        final_body = strip_quoted(pair.reply_body)
        if len(final_body) < MIN_REPLY_CHARS:
            report.skipped.append(Skipped(pair.message_id, SKIP_TOO_SHORT))
            continue
        if attempted >= limit:
            break
        attempted += 1

        bundle = ctx.gather(
            conn,
            pair.thread_id,
            as_of=pair.reply_sent_at - timedelta(seconds=1),
            precedents=False,
        )
        if not bundle.messages:
            report.skipped.append(Skipped(pair.message_id, SKIP_NO_CONTEXT))
            continue
        try:
            payload = build_payload(bundle, kind="reply", base_rates=rates)
            out, check = check_and_revise(
                payload=payload,
                output=normalize_output(drafter.invoke(payload)),
                draft_model=drafter,
                rubric_model=rubric_model,
                bundle=bundle,
                band=band_for(conn, bundle) if rubric_model is not None else None,
                trigger_text=trigger_text(bundle, "reply"),
                profile_md=profile_for(bundle),
                conn=conn,
            )
            score = similarity(out.body, final_body)
            label = "accept" if score >= ACCEPT_THRESHOLD else "edit"
            category, diff, judged = None, None, None
            if label == "edit":
                diff = compute_diff(out.body, final_body)
                verdict = classify_edit(out.body, final_body, bundle, judge)
                category = verdict.category
                judged = judge_record(verdict, model_name(judge))
        except DraftModelError as exc:
            log.warning("backfill: model error on message %s: %s", pair.message_id, exc)
            report.errors += 1
            continue

        if rubric_model is not None and check.rubric_error:
            report.errors += 1  # counted, never blocks the decision row
        if not dry_run:
            _record(
                conn, pair, bundle, out, final_body, label, category, diff, judged, score, drafter,
                rates, check,
            )  # fmt: skip
        report.revised += int(check.revised)
        _tally(report, out, score, label, category, check.verdict_after)
    return report


def _record(
    conn: psycopg.Connection,
    pair: Pair,
    bundle: ctx.ContextBundle,
    out: DraftOutput,
    final_body: str,
    label: str,
    category: str | None,
    diff: list[str] | None,
    judged: dict | None,
    score: float,
    drafter: DraftModel,
    rates: BaseRates,
    check: SelfCheckRecord,
) -> None:
    with conn.transaction():
        draft = repo.insert_draft(
            conn,
            Draft(
                thread_id=pair.thread_id,
                trigger_message_id=pair.message_id,
                kind="reply",
                body=out.body,
                rationale=out.rationale,
                model=model_name(drafter),
                prompt_version=DRAFT_PROMPT_VERSION,
                trajectory={
                    **bundle.trajectory(),
                    "context_used": out.context_used,
                    "questions": out.questions,
                    "base_rates": rates.as_dict(),
                    "round": 1,
                    "feedback": None,
                    "backfill": True,
                    "reply_message_id": str(pair.reply_id),
                    "self_check": check.as_dict(),
                    **({"rubric": check.rubric_after} if check.rubric_after is not None else {}),
                },
                predicted_decision=out.predicted_decision,
                prediction_confidence=out.prediction_confidence,
            ),
        )
        repo.insert_decision(
            conn,
            Decision(
                draft_id=draft.id,
                label=label,  # type: ignore[arg-type]
                final_body=final_body,
                edit_category=category,  # type: ignore[arg-type]
                diff=diff,
                judge=judged,
                feedback=f"backfill similarity={score:.2f}",
                source="backfill",
            ),
        )


def _tally(
    report: BackfillReport,
    out: DraftOutput,
    score: float,
    label: str,
    category: str | None,
    verdict: RubricVerdict | None = None,
) -> None:
    report.processed += 1
    if verdict is not None:
        report.rubric_verdicts.append(verdict)
    report.similarities.append(score)
    (report.asked_similarities if out.questions else report.unasked_similarities).append(score)
    if label == "accept":
        report.accepts += 1
    else:
        report.edits += 1
        if category:
            report.edit_categories[category] = report.edit_categories.get(category, 0) + 1
    correct = {
        "accept": label == "accept",
        "edit": label == "edit" and category == "style_tone",
        "rewrite": label == "edit" and category == "missing_context",
    }[out.predicted_decision]
    counts = report.predictions.setdefault(out.predicted_decision, [0, 0])
    counts[0] += 1
    counts[1] += int(correct)
