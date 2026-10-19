"""Triage eval: a labeled test set built from history, scored in dry-run mode.

Ground truth is binary and behavioural (see `ground_truth`); the headline metrics
are precision and recall of `draft_reply` against it, with missed replies called out.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from uuid import UUID

import anthropic
import psycopg

from relay.triage.context import account_id_for, not_draft_sql
from relay.triage.graph import TriageModel, build_graph, run_graph
from relay.triage.model import TriageModelError

log = logging.getLogger(__name__)

MATURITY_DAYS = 14
REPLY_WINDOW_DAYS = 14
NEEDS_REPLY = "needs_reply"
NO_REPLY = "no_reply"
TRUTHS = (NEEDS_REPLY, NO_REPLY)
LABELS = ("ignore", "notify", "draft_reply")
DRAFT_REPLY = "draft_reply"


@dataclass(frozen=True)
class LabeledCase:
    message_id: UUID
    truth: str  # NEEDS_REPLY or NO_REPLY


def ground_truth(replied_within_window: bool) -> str:
    """Only the binary label is trustworthy: whether the user sent a non-draft reply within 14 days
    is observed behaviour, whereas ignore vs notify is a judgment that history never records.
    Any ignore/notify truth would be defined by a rule, so that rule would score 100% by design.
    """
    return NEEDS_REPLY if replied_within_window else NO_REPLY


def build_labeled_set(
    conn: psycopg.Connection,
    account_email: str,
    limit: int | None = None,
    now: datetime | None = None,
) -> list[LabeledCase]:
    """Labeled inbound messages, newest first (so `limit` keeps the most recent).

    A message needs a reply only if it is the latest inbound before some non-draft
    outbound in its thread and that outbound is within 14 days after it (the same
    attribution rule as `detect_misses`); superseded earlier inbounds are no_reply.

    Messages without a `sent_at` are left out: their reply window cannot be placed.
    """
    account_id = account_id_for(conn, account_email)
    cutoff = (now or datetime.now(UTC)) - timedelta(days=MATURITY_DAYS)
    rows = conn.execute(
        f"""
        select m.id,
               exists (
                   select 1 from messages o
                   where o.thread_id = m.thread_id
                     and o.direction = 'outbound'
                     and {not_draft_sql("o")}
                     and o.sent_at > m.sent_at
                     and o.sent_at <= m.sent_at + make_interval(days => %(window)s)
                     and not exists (
                         select 1 from messages i
                         where i.thread_id = m.thread_id
                           and i.direction = 'inbound'
                           and i.sent_at > m.sent_at
                           and i.sent_at < o.sent_at
                     )
               ) as replied
        from messages m
        where m.account_id = %(account)s
          and m.direction = 'inbound'
          and m.sent_at < %(cutoff)s
        order by m.sent_at desc, m.id
        limit %(limit)s
        """,
        {"window": REPLY_WINDOW_DAYS, "account": account_id, "cutoff": cutoff, "limit": limit},
    ).fetchall()
    return [LabeledCase(r[0], ground_truth(r[1])) for r in rows]


@dataclass
class EvalReport:
    total: int = 0
    errors: int = 0  # cases skipped because the model call failed
    # matrix[truth][predicted label]: truth is needs_reply / no_reply, predicted is
    # the full triage label so ignore vs notify stays visible.
    matrix: dict[str, dict[str, int]] = field(default_factory=dict)
    by_rule: int = 0
    by_model: int = 0
    rule_counts: dict[str, int] = field(default_factory=dict)  # rule id -> messages decided

    def count(self, truth: str, predicted: str) -> int:
        return self.matrix.get(truth, {}).get(predicted, 0)

    def _row_total(self, truth: str) -> int:
        return sum(self.matrix.get(truth, {}).values())

    # --- binary confusion: predicted draft_reply or not, against truth ---------

    @property
    def true_positives(self) -> int:
        return self.count(NEEDS_REPLY, DRAFT_REPLY)

    @property
    def false_positives(self) -> int:
        """Drafted a reply nobody needed (wasted attention, cheap)."""
        return self.count(NO_REPLY, DRAFT_REPLY)

    @property
    def missed_replies(self) -> int:
        """The user had to reply but the agent did not draft one (the costly error)."""
        return self._row_total(NEEDS_REPLY) - self.true_positives

    @property
    def true_negatives(self) -> int:
        return self._row_total(NO_REPLY) - self.false_positives

    def missed_replies_by_label(self) -> dict[str, int]:
        """What the agent predicted instead, for each missed reply."""
        return {
            label: n
            for label, n in sorted(self.matrix.get(NEEDS_REPLY, {}).items())
            if label != DRAFT_REPLY and n
        }

    @property
    def precision(self) -> float | None:
        """Of the replies the agent drafted, the share the user really sent."""
        predicted = self.true_positives + self.false_positives
        return self.true_positives / predicted if predicted else None

    @property
    def recall(self) -> float | None:
        """Of the replies the user really sent, the share the agent drafted."""
        actual = self._row_total(NEEDS_REPLY)
        return self.true_positives / actual if actual else None

    # --- descriptive, no ground truth ------------------------------------------

    def predicted_counts(self) -> dict[str, int]:
        """How many messages got each predicted label (ignore vs notify has no truth)."""
        totals: Counter[str] = Counter()
        for row in self.matrix.values():
            totals.update(row)
        ordered = {label: totals.get(label, 0) for label in LABELS}
        ordered.update({k: v for k, v in sorted(totals.items()) if k not in ordered})
        return ordered

    @property
    def rule_share(self) -> float:
        return self.by_rule / self.total if self.total else 0.0

    @property
    def model_share(self) -> float:
        return self.by_model / self.total if self.total else 0.0

    def as_text(self) -> str:
        def pct(v: float | None) -> str:
            return "n/a" if v is None else f"{v:.2f}"

        needs, no = self._row_total(NEEDS_REPLY), self._row_total(NO_REPLY)
        col = 22
        lines = [f"Triage eval: {self.total} messages ({self.errors} skipped on model errors)"]
        lines += [
            "",
            "Ground truth is behavioural and binary: needs_reply = the user sent a reply in the "
            "thread within 14 days (drafts excluded), no_reply = they did not.",
            "",
            "Confusion matrix (rows = truth, columns = predicted)",
            f"{'':<{col}}{'draft_reply':>14}{'not draft_reply':>18}{'total':>8}",
            f"{'needs_reply':<{col}}{self.true_positives:>14}{self.missed_replies:>18}{needs:>8}",
            f"{'no_reply':<{col}}{self.false_positives:>14}{self.true_negatives:>18}{no:>8}",
            "",
            f"draft_reply precision: {pct(self.precision)}  "
            f"(of {self.true_positives + self.false_positives} drafted)",
            f"draft_reply recall:    {pct(self.recall)}  (of {needs} that needed a reply)",
            "",
            f"MISSED REPLIES: {self.missed_replies} (needed a reply, not drafted)",
        ]
        for label, n in self.missed_replies_by_label().items():
            lines.append(f"  predicted {label}: {n}")
        lines += ["", "Predicted labels (descriptive only, no ground truth for ignore vs notify)"]
        lines += [f"  {label:<12}{n:>6}" for label, n in self.predicted_counts().items()]
        lines += [
            "",
            f"decided by rules: {self.by_rule} ({self.rule_share:.0%}), "
            f"by model: {self.by_model} ({self.model_share:.0%})",
        ]
        if self.rule_counts:
            lines.append("rule decisions:")
            lines += [f"  {rule:<30}{n:>6}" for rule, n in sorted(self.rule_counts.items())]
        return "\n".join(lines)


def evaluate(
    conn: psycopg.Connection,
    account_email: str,
    limit: int | None = None,
    model: TriageModel | None = None,
    now: datetime | None = None,
) -> EvalReport:
    """Run triage in dry-run mode over the labeled set. Inserts nothing.

    With no `model` the default Claude Haiku model is used, which makes paid
    API calls for every message the rules do not decide.
    """
    cases = build_labeled_set(conn, account_email, limit=limit, now=now)
    graph = build_graph(conn, model)
    report = EvalReport()
    for case in cases:
        try:
            decision = run_graph(graph, case.message_id, dry_run=True)
        except (TriageModelError, anthropic.APIError) as exc:
            log.warning("eval skipped message %s: %s", case.message_id, exc)
            report.errors += 1
            continue
        report.total += 1
        row = report.matrix.setdefault(case.truth, {})
        row[decision.label] = row.get(decision.label, 0) + 1
        trajectory = decision.trajectory if isinstance(decision.trajectory, dict) else {}
        rule_id = trajectory.get("rule")
        if rule_id:
            report.by_rule += 1
            report.rule_counts[rule_id] = report.rule_counts.get(rule_id, 0) + 1
        else:
            report.by_model += 1
    return report
