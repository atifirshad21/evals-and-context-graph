"""Triage eval: a labeled test set built from history, scored in dry-run mode.

Ground truth needs no model. For each inbound message older than 14 days:
  - `draft_reply` if the user sent a message in the same thread within 14 days after it;
  - else `ignore` if Gmail filed it under promotions / social / forums;
  - else `notify`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from uuid import UUID

import anthropic
import psycopg

from relay.triage.context import account_id_for
from relay.triage.graph import TriageModel, build_graph, run_graph
from relay.triage.model import TriageModelError
from relay.triage.rules import PROMO_LABELS

log = logging.getLogger(__name__)

MATURITY_DAYS = 14
REPLY_WINDOW_DAYS = 14
LABELS = ("ignore", "notify", "draft_reply")


@dataclass(frozen=True)
class LabeledCase:
    message_id: UUID
    truth: str


def ground_truth(replied_within_window: bool, labels: list[str] | None) -> str:
    if replied_within_window:
        return "draft_reply"
    if set(labels or []) & PROMO_LABELS:
        return "ignore"
    return "notify"


def build_labeled_set(
    conn: psycopg.Connection,
    account_email: str,
    limit: int | None = None,
    now: datetime | None = None,
) -> list[LabeledCase]:
    """Labeled inbound messages, newest first (so `limit` keeps the most recent)."""
    account_id = account_id_for(conn, account_email)
    cutoff = (now or datetime.now(UTC)) - timedelta(days=MATURITY_DAYS)
    rows = conn.execute(
        """
        select m.id, m.labels,
               exists (
                   select 1 from messages o
                   where o.thread_id = m.thread_id
                     and o.direction = 'outbound'
                     and o.sent_at > m.sent_at
                     and o.sent_at <= m.sent_at + make_interval(days => %(window)s)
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
    return [LabeledCase(r[0], ground_truth(r[2], r[1])) for r in rows]


@dataclass
class EvalReport:
    total: int = 0
    errors: int = 0  # cases skipped because the model call failed
    matrix: dict[str, dict[str, int]] = field(default_factory=dict)  # matrix[truth][predicted]
    by_rule: int = 0
    by_model: int = 0

    @property
    def labels(self) -> list[str]:
        seen = {p for row in self.matrix.values() for p in row} | set(self.matrix)
        return [*LABELS, *sorted(seen - set(LABELS))]

    def count(self, truth: str, predicted: str) -> int:
        return self.matrix.get(truth, {}).get(predicted, 0)

    def precision(self, label: str) -> float | None:
        predicted = sum(self.count(t, label) for t in self.labels)
        return self.count(label, label) / predicted if predicted else None

    def recall(self, label: str) -> float | None:
        actual = sum(self.count(label, p) for p in self.labels)
        return self.count(label, label) / actual if actual else None

    def support(self, label: str) -> int:
        return sum(self.count(label, p) for p in self.labels)

    @property
    def accuracy(self) -> float | None:
        correct = sum(self.count(label, label) for label in self.labels)
        return correct / self.total if self.total else None

    @property
    def rule_share(self) -> float:
        return self.by_rule / self.total if self.total else 0.0

    @property
    def model_share(self) -> float:
        return self.by_model / self.total if self.total else 0.0

    def as_text(self) -> str:
        labels = self.labels
        width = max(len(x) for x in labels) + 2

        def pct(v: float | None) -> str:
            return "n/a" if v is None else f"{v:.2f}"

        lines = [f"Triage eval: {self.total} messages ({self.errors} skipped on model errors)"]
        lines += ["", "Confusion matrix (rows = truth, columns = predicted)"]
        lines.append(" " * width + "".join(f"{p:>{width}}" for p in labels))
        for t in labels:
            lines.append(f"{t:<{width}}" + "".join(f"{self.count(t, p):>{width}}" for p in labels))
        lines += ["", f"{'label':<{width}}{'precision':>11}{'recall':>9}{'support':>9}"]
        for label in labels:
            lines.append(
                f"{label:<{width}}{pct(self.precision(label)):>11}"
                f"{pct(self.recall(label)):>9}{self.support(label):>9}"
            )
        lines += [
            "",
            f"accuracy: {pct(self.accuracy)}",
            f"decided by rules: {self.by_rule} ({self.rule_share:.0%}), "
            f"by model: {self.by_model} ({self.model_share:.0%})",
        ]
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
        if trajectory.get("rule"):
            report.by_rule += 1
        else:
            report.by_model += 1
    return report
