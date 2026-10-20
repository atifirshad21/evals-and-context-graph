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

from relay.models import TriageDecision
from relay.triage.context import account_id_for, not_draft_sql, not_reaction_sql
from relay.triage.graph import TriageModel, build_graph, run_graph
from relay.triage.model import TriageModelError
from relay.triage.prompts import PromptPayload, TriageOutput

log = logging.getLogger(__name__)

MATURITY_DAYS = 14
REPLY_WINDOW_DAYS = 14
NEEDS_REPLY = "needs_reply"
NO_REPLY = "no_reply"
TRUTHS = (NEEDS_REPLY, NO_REPLY)
LABELS = ("ignore", "notify", "draft_reply")
DRAFT_REPLY = "draft_reply"
SAMPLE_RECENT = "recent"
SAMPLE_STRATIFIED = "stratified"
SAMPLES = (SAMPLE_RECENT, SAMPLE_STRATIFIED)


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
    sample: str = SAMPLE_RECENT,
) -> list[LabeledCase]:
    """Labeled inbound messages, newest first.

    A message needs a reply only if it is the latest inbound before some non-draft,
    non-reaction outbound in its thread and that outbound is within 14 days after it
    (the same attribution rule as `detect_misses`); superseded earlier inbounds are
    no_reply. A reaction (a bare emoji, Gmail's "reacted via" mail) is not a reply.

    `sample` picks which messages `limit` keeps:
    - "recent": the newest `limit` messages, which a mailbox of newsletters fills
      almost entirely with no_reply.
    - "stratified": up to `limit // 2` needs_reply messages (newest first) and the
      rest no_reply (newest first), so recall has positives to measure. If one side
      runs short the other fills the gap. With no `limit` everything is returned.

    Messages without a `sent_at` are left out: their reply window cannot be placed.
    """
    if sample not in SAMPLES:
        raise ValueError(f"unknown sample {sample!r}; expected one of {', '.join(SAMPLES)}")
    account_id = account_id_for(conn, account_email)
    cutoff = (now or datetime.now(UTC)) - timedelta(days=MATURITY_DAYS)
    sql_limit = limit if sample == SAMPLE_RECENT else None
    rows = conn.execute(
        f"""
        select m.id,
               exists (
                   select 1 from messages o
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
               ) as replied
        from messages m
        where m.account_id = %(account)s
          and m.direction = 'inbound'
          and m.sent_at < %(cutoff)s
        order by m.sent_at desc, m.id
        limit %(limit)s
        """,
        {"window": REPLY_WINDOW_DAYS, "account": account_id, "cutoff": cutoff, "limit": sql_limit},
    ).fetchall()
    cases = [LabeledCase(r[0], ground_truth(r[1])) for r in rows]
    if sample == SAMPLE_STRATIFIED and limit is not None:
        cases = _stratify(cases, limit)
    return cases


def _stratify(cases: list[LabeledCase], limit: int) -> list[LabeledCase]:
    """Pick `limit` cases from newest-first `cases`: half needs_reply, the rest no_reply."""
    positives = [c for c in cases if c.truth == NEEDS_REPLY]
    negatives = [c for c in cases if c.truth == NO_REPLY]
    take_pos = min(len(positives), limit // 2)
    take_neg = min(len(negatives), limit - take_pos)
    take_pos = min(len(positives), limit - take_neg)  # negatives ran short: positives fill in
    chosen = {c.message_id for c in positives[:take_pos]} | {
        c.message_id for c in negatives[:take_neg]
    }
    return [c for c in cases if c.message_id in chosen]  # keeps newest-first order


@dataclass(frozen=True)
class Flip:
    """A model-decided message whose repeated calls disagreed."""

    message_id: UUID
    truth: str
    labels: tuple[str, ...]  # label from each call, in call order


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
    sample: str = SAMPLE_RECENT  # how the labeled set was drawn
    limit: int | None = None
    rules_only: bool = False
    model_only: bool = False
    # rules_only: messages the rules did not decide (no model call), by ground truth.
    undecided_by_truth: dict[str, int] = field(default_factory=dict)
    # model_only: rule-decided messages that were counted and then left out of the eval.
    rule_skipped: int = 0
    # Decision stability (repeats > 1): the model is called `repeats` times per
    # model-decided message; `stability_measured` of them were checked.
    repeats: int = 1
    stability_measured: int = 0
    flips: list[Flip] = field(default_factory=list)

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
    def undecided(self) -> int:
        return sum(self.undecided_by_truth.values())

    @property
    def stability(self) -> float | None:
        """Share of repeated model-decided messages where every call gave the same label."""
        if not self.stability_measured:
            return None
        return (self.stability_measured - len(self.flips)) / self.stability_measured

    @property
    def rule_share(self) -> float:
        return self.by_rule / self.total if self.total else 0.0

    @property
    def model_share(self) -> float:
        return self.by_model / self.total if self.total else 0.0

    def _sampling_line(self) -> str:
        n = "all messages" if self.limit is None else f"{self.limit} messages"
        if self.sample == SAMPLE_STRATIFIED:
            return (
                f"Sampling: stratified (up to half of {n} the user replied to, newest first; "
                "the rest not replied to, newest first)"
            )
        return f"Sampling: recent (the newest {n}, whatever the mix of replied and not replied)"

    def as_text(self) -> str:
        def pct(v: float | None) -> str:
            return "n/a" if v is None else f"{v:.2f}"

        needs, no = self._row_total(NEEDS_REPLY), self._row_total(NO_REPLY)
        col = 22
        lines = [
            f"Triage eval: {self.total} messages ({self.errors} skipped on model errors)",
            self._sampling_line(),
        ]
        if self.model_only:
            lines.append(
                f"Model-only: {self.rule_skipped} rule-decided message(s) skipped; the metrics "
                "below cover only the messages the rules did not decide."
            )
        if self.rules_only:
            lines.append(
                f"Rules-only: the model was not called; {self.undecided} message(s) undecided "
                "(the rules did not decide them). The metrics below cover only rule-decided "
                "messages."
            )
        lines += [
            "",
            "Ground truth is behavioural and binary: needs_reply = the user sent a reply in the "
            "thread within 14 days (drafts and emoji reactions excluded), no_reply = they did not.",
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
        lines.append("")
        if self.model_only:
            lines.append(f"decided by model: {self.by_model} (all evaluated)")
        elif self.rules_only:
            lines.append(
                f"decided by rules: {self.by_rule} ({self.rule_share:.0%}), "
                f"undecided: {self.undecided} ({self.undecided_share:.0%})"
            )
            for truth in TRUTHS:
                if self.undecided_by_truth.get(truth):
                    lines.append(f"  undecided {truth}: {self.undecided_by_truth[truth]}")
        else:
            lines.append(
                f"decided by rules: {self.by_rule} ({self.rule_share:.0%}), "
                f"by model: {self.by_model} ({self.model_share:.0%})"
            )
        if self.rule_counts:
            lines.append("rule decisions:")
            lines += [f"  {rule:<30}{n:>6}" for rule, n in sorted(self.rule_counts.items())]
        if self.repeats > 1:
            lines += self._stability_lines()
        return "\n".join(lines)

    @property
    def undecided_share(self) -> float:
        return self.undecided / self.total if self.total else 0.0

    def _stability_lines(self) -> list[str]:
        lines = ["", f"Decision stability ({self.repeats} model calls per model-decided message)"]
        if self.stability is None:
            return lines + ["  no model-decided messages to repeat"]
        lines.append(
            f"  stability: {self.stability:.2f}  "
            f"({self.stability_measured - len(self.flips)} of {self.stability_measured} "
            "messages got the same label every time)"
        )
        lines.append(f"  flipped: {len(self.flips)}")
        for flip in self.flips:
            seen = ", ".join(f"{label} x{n}" for label, n in Counter(flip.labels).most_common())
            lines.append(f"    {flip.message_id}  truth {flip.truth}  labels: {seen}")
        return lines


class _ModelNotAllowed(Exception):
    """Raised by `_NoModel` when the rules abstain in a rules-only eval."""


class _NoModel:
    """Stands in for the model in `rules_only` runs: reaching it means "undecided"."""

    model_name = "rules-only"

    def invoke(self, payload: PromptPayload) -> TriageOutput:
        raise _ModelNotAllowed


def evaluate(
    conn: psycopg.Connection,
    account_email: str,
    limit: int | None = None,
    model: TriageModel | None = None,
    now: datetime | None = None,
    *,
    rules_only: bool = False,
    model_only: bool = False,
    repeats: int = 1,
    sample: str = SAMPLE_RECENT,
) -> EvalReport:
    """Run triage in dry-run mode over the labeled set. Inserts nothing.

    With no `model` the default Claude Haiku model is used, which makes paid
    API calls for every message the rules do not decide.

    - `rules_only`: never call the model. Messages the rules do not decide are
      counted as undecided (by ground truth) and left out of the matrix. Free.
    - `model_only`: evaluate only the messages the rules do not decide. Rule-decided
      ones are counted in `rule_skipped` and otherwise left out.
    - `repeats` > 1: call the model that many times for each model-decided message
      and report how often the label flipped. Cost scales with `repeats`. The
      confusion matrix uses the first call's label.
    - `sample`: "recent" or "stratified", see `build_labeled_set`.
    """
    if rules_only and model_only:
        raise ValueError("rules_only and model_only are mutually exclusive")
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    if rules_only and repeats > 1:
        raise ValueError("repeats needs the model, so it cannot be combined with rules_only")
    cases = build_labeled_set(conn, account_email, limit=limit, now=now, sample=sample)
    graph = build_graph(conn, _NoModel() if rules_only else model)
    report = EvalReport(
        sample=sample, limit=limit, rules_only=rules_only, model_only=model_only, repeats=repeats
    )
    for case in cases:
        try:
            decision = run_graph(graph, case.message_id, dry_run=True)
            rule_id = _rule_id(decision)
            labels = [decision.label]
            if rule_id is None and repeats > 1:
                labels += [
                    run_graph(graph, case.message_id, dry_run=True).label
                    for _ in range(repeats - 1)
                ]
        except _ModelNotAllowed:
            report.total += 1
            report.undecided_by_truth[case.truth] = report.undecided_by_truth.get(case.truth, 0) + 1
            continue
        except (TriageModelError, anthropic.APIError) as exc:
            log.warning("eval skipped message %s: %s", case.message_id, exc)
            report.errors += 1
            continue
        if rule_id is not None and model_only:
            report.rule_skipped += 1
            continue
        report.total += 1
        row = report.matrix.setdefault(case.truth, {})
        row[decision.label] = row.get(decision.label, 0) + 1
        if rule_id is not None:
            report.by_rule += 1
            report.rule_counts[rule_id] = report.rule_counts.get(rule_id, 0) + 1
        else:
            report.by_model += 1
            if repeats > 1:
                report.stability_measured += 1
                if len(set(labels)) > 1:
                    report.flips.append(Flip(case.message_id, case.truth, tuple(labels)))
    return report


def _rule_id(decision: TriageDecision) -> str | None:
    trajectory = decision.trajectory if isinstance(decision.trajectory, dict) else {}
    return trajectory.get("rule") or None
