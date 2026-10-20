"""Replay past human decisions under a candidate drafting configuration.

Every logged decision (accept / edit) is a regression case: the human's `final_body` is the
truth. For each case this rebuilds the context as of the original draft, drafts again with
a candidate prompt / model / effort, and scores the new draft against the human's text with
the same scorer the backfill uses (`drafting.backfill.similarity`). The baseline is the
stored draft, rescored with that scorer rather than read from an old number, so both sides
are measured identically.

Replays are experiments, not decisions: nothing is written to the event tables.

Cost: one draft-model call per case, plus one judge call for each candidate draft that is
not already near-identical to the human's text. Nothing here talks to Gmail.
"""

from __future__ import annotations

import json
import logging
import statistics
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg
from psycopg.rows import dict_row

from relay.drafting import context as ctx
from relay.drafting.backfill import ACCEPT_THRESHOLD, similarity
from relay.drafting.graph import DraftModel, model_name
from relay.drafting.judge import JudgeModel, classify_edit
from relay.drafting.model import (
    DRAFT_MODEL,
    AnthropicDraftModel,
    AnthropicJudgeModel,
    DraftModelError,
)
from relay.drafting.prompts import build_payload
from relay.triage.context import account_id_for

log = logging.getLogger(__name__)

DELTA_THRESHOLD = 0.05  # a change in similarity beyond this counts as improved / regressed
WORST_REGRESSIONS = 5
NO_CATEGORY = "none"  # matrix label for "no judged gap" (accepted, or no stored verdict)
TRAJECTORY_KEYS = ("messages_read", "related_threads", "meetings", "decisions", "style_samples")
SKIP_NO_CUTOFF = "no reply or trigger message to anchor the as-of time"
SKIP_NO_CONTEXT = "no readable messages at the as-of time"
SKIP_NO_FINAL = "decision has no final text"


@dataclass(frozen=True)
class Candidate:
    """A configuration to test. `None` fields mean "the current default"."""

    prompt_version: str
    system_prompt: str | None = None  # None: the current prompt in drafting.prompts
    model_name: str | None = None  # None: the default draft model
    effort: str | None = None  # None: the draft model's default effort


@dataclass
class CaseResult:
    decision_id: UUID
    draft_id: UUID
    thread_id: UUID
    subject: str | None
    label: str
    source: str
    baseline_similarity: float
    candidate_similarity: float
    baseline_category: str | None  # stored judge verdict (edit_category as fallback), or None
    candidate_category: str | None  # judge verdict on the candidate; None when no gap judged
    missing_items: list[str]  # facts the judge says the candidate lacked
    candidate_body: str
    trajectory_mismatch: list[str]  # trajectory keys whose ids differ from the stored draft's
    stored_trajectory: dict[str, list[str]]
    replay_trajectory: dict[str, list[str]]
    as_of: datetime
    candidate_questions: list[str] = field(default_factory=list)  # asked by the candidate draft
    baseline_questions: list[str] = field(default_factory=list)  # trajectory.questions, if any

    @property
    def delta(self) -> float:
        return self.candidate_similarity - self.baseline_similarity


@dataclass
class ReplayReport:
    candidate: Candidate
    draft_model: str = ""
    judge_model: str = ""
    cases: list[CaseResult] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)  # {decision_id, reason}
    errors: list[dict[str, str]] = field(default_factory=list)  # {decision_id, error}

    @property
    def n(self) -> int:
        return len(self.cases)

    def _stat(self, fn: Any, values: list[float]) -> float | None:
        return fn(values) if values else None

    @property
    def baseline_mean(self) -> float | None:
        return self._stat(statistics.fmean, [c.baseline_similarity for c in self.cases])

    @property
    def baseline_median(self) -> float | None:
        return self._stat(statistics.median, [c.baseline_similarity for c in self.cases])

    @property
    def candidate_mean(self) -> float | None:
        return self._stat(statistics.fmean, [c.candidate_similarity for c in self.cases])

    @property
    def candidate_median(self) -> float | None:
        return self._stat(statistics.median, [c.candidate_similarity for c in self.cases])

    @property
    def improved(self) -> int:
        return sum(1 for c in self.cases if c.delta > DELTA_THRESHOLD)

    @property
    def regressed(self) -> int:
        return sum(1 for c in self.cases if c.delta < -DELTA_THRESHOLD)

    @property
    def unchanged(self) -> int:
        return self.n - self.improved - self.regressed

    @staticmethod
    def _mean(values: list[float]) -> float | None:
        return statistics.fmean(values) if values else None

    @property
    def asked(self) -> int:
        """Candidate drafts that came with questions for the user."""
        return sum(1 for c in self.cases if c.candidate_questions)

    @property
    def baseline_asked(self) -> int:
        """Stored drafts that asked questions (drafts from before `questions` read as none)."""
        return sum(1 for c in self.cases if c.baseline_questions)

    @property
    def candidate_mean_asked(self) -> float | None:
        return self._mean([c.candidate_similarity for c in self.cases if c.candidate_questions])

    @property
    def candidate_mean_not_asked(self) -> float | None:
        return self._mean([c.candidate_similarity for c in self.cases if not c.candidate_questions])

    @property
    def baseline_mean_asked(self) -> float | None:
        return self._mean([c.baseline_similarity for c in self.cases if c.baseline_questions])

    @property
    def baseline_mean_not_asked(self) -> float | None:
        return self._mean([c.baseline_similarity for c in self.cases if not c.baseline_questions])

    @property
    def trajectory_mismatches(self) -> int:
        return sum(1 for c in self.cases if c.trajectory_mismatch)

    @property
    def category_shifts(self) -> dict[str, dict[str, int]]:
        """{baseline category: {candidate category: cases}}; null categories read "none"."""
        matrix: dict[str, Counter[str]] = {}
        for c in self.cases:
            row = matrix.setdefault(c.baseline_category or NO_CATEGORY, Counter())
            row[c.candidate_category or NO_CATEGORY] += 1
        return {b: dict(sorted(row.items())) for b, row in sorted(matrix.items())}

    @property
    def largest_regressions(self) -> list[CaseResult]:
        worst = [c for c in self.cases if c.delta < -DELTA_THRESHOLD]
        return sorted(worst, key=lambda c: (c.delta, str(c.decision_id)))[:WORST_REGRESSIONS]

    def to_dict(self) -> dict[str, Any]:
        """JSON-able form. Includes each candidate draft body, so treat the file as private."""
        return {
            "candidate": asdict(self.candidate),
            "draft_model": self.draft_model,
            "judge_model": self.judge_model,
            "summary": {
                "n": self.n,
                "baseline_mean": self.baseline_mean,
                "baseline_median": self.baseline_median,
                "candidate_mean": self.candidate_mean,
                "candidate_median": self.candidate_median,
                "improved": self.improved,
                "regressed": self.regressed,
                "unchanged": self.unchanged,
                "trajectory_mismatches": self.trajectory_mismatches,
                "asked": self.asked,
                "baseline_asked": self.baseline_asked,
                "candidate_mean_asked": self.candidate_mean_asked,
                "candidate_mean_not_asked": self.candidate_mean_not_asked,
                "baseline_mean_asked": self.baseline_mean_asked,
                "baseline_mean_not_asked": self.baseline_mean_not_asked,
                "skipped": len(self.skipped),
                "errors": len(self.errors),
                "category_shifts": self.category_shifts,
            },
            "cases": [{**asdict(c), "delta": c.delta} for c in self.cases],
            "skipped": self.skipped,
            "errors": self.errors,
        }

    def write_json(self, path: Path | str) -> Path:
        out = Path(path)
        out.write_text(json.dumps(self.to_dict(), indent=2, default=str) + "\n")
        return out

    def as_text(self) -> str:
        def num(v: float | None) -> str:
            return "n/a" if v is None else f"{v:.2f}"

        cand = self.candidate
        lines = [
            f"Replay of candidate {cand.prompt_version!r}",
            f"draft model: {self.draft_model or 'default'}"
            + (f", effort {cand.effort}" if cand.effort else "")
            + f"; judge: {self.judge_model or 'default'}"
            + ("; custom system prompt" if cand.system_prompt is not None else ""),
            f"cases: {self.n}, skipped: {len(self.skipped)}, errors: {len(self.errors)}",
            "",
            "similarity to the human's text   baseline  candidate",
            f"  mean                           {num(self.baseline_mean):>8}  "
            f"{num(self.candidate_mean):>9}",
            f"  median                         {num(self.baseline_median):>8}  "
            f"{num(self.candidate_median):>9}",
            "",
            "drafts that asked the user questions (asking costs similarity: the human's real "
            "text had the answers)",
            f"  asked: {self.baseline_asked} of {self.n}      {self.asked} of {self.n}",
            f"  mean, asked                    {num(self.baseline_mean_asked):>8}  "
            f"{num(self.candidate_mean_asked):>9}",
            f"  mean, not asked                {num(self.baseline_mean_not_asked):>8}  "
            f"{num(self.candidate_mean_not_asked):>9}",
            "",
            f"improved (delta > +{DELTA_THRESHOLD}): {self.improved}",
            f"regressed (delta < -{DELTA_THRESHOLD}): {self.regressed}",
            f"unchanged: {self.unchanged}",
            f"trajectory mismatches (context differs from the stored draft's): "
            f"{self.trajectory_mismatches}",
            "",
            "category shift (baseline -> candidate):",
        ]
        shifts = self.category_shifts
        if not shifts:
            lines.append("  (no cases)")
        for baseline, row in shifts.items():
            cells = ", ".join(f"{cat} {n}" for cat, n in row.items())
            lines.append(f"  {baseline:<16} -> {cells}")
        lines += ["", f"largest regressions (up to {WORST_REGRESSIONS}):"]
        worst = self.largest_regressions
        if not worst:
            lines.append("  (none)")
        for c in worst:
            lines.append(
                f"  {c.delta:+.2f}  {num(c.baseline_similarity)} -> "
                f"{num(c.candidate_similarity)}  {c.subject or '(no subject)'}  "
                f"[decision {str(c.decision_id)[:8]}]"
            )
        for item in self.errors:
            lines.append(f"error on decision {item['decision_id'][:8]}: {item['error']}")
        return "\n".join(lines)


# --- case selection -----------------------------------------------------------------------


def _fetch_cases(
    conn: psycopg.Connection,
    *,
    account_id: UUID | None,
    labels: tuple[str, ...],
    source: str | None,
    since: datetime,
    limit: int,
) -> list[dict[str, Any]]:
    """Decisions with their drafts, newest first by when the original event happened.

    "When" is the draft's creation time for inbox decisions, and the real reply's send time
    (the trigger message's, when the reply is gone) for backfill decisions, whose own
    timestamps only say when the backfill ran.
    """
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            select * from (
                select d.id as decision_id, d.label, d.source, d.final_body, d.edit_category,
                       d.judge, dr.id as draft_id, dr.body as draft_body, dr.kind,
                       dr.trajectory, dr.thread_id, dr.created_at as draft_created_at,
                       t.subject, rm.sent_at as reply_sent_at, tm.sent_at as trigger_sent_at,
                       case when d.source = 'backfill'
                            then coalesce(rm.sent_at, tm.sent_at, dr.created_at)
                            else dr.created_at end as event_at
                from decisions d
                join drafts dr on dr.id = d.draft_id
                join threads t on t.id = dr.thread_id
                left join messages tm on tm.id = dr.trigger_message_id
                left join messages rm on d.source = 'backfill'
                     and rm.id = case
                         when jsonb_typeof(dr.trajectory) = 'object'
                              and dr.trajectory ->> 'reply_message_id'
                                  ~ '^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$'
                         then (dr.trajectory ->> 'reply_message_id')::uuid end
                where d.label = any(%(labels)s)
                  and (%(source)s::text is null or d.source = %(source)s::text)
                  and (%(account)s::uuid is null or t.account_id = %(account)s::uuid)
            ) cases
            where event_at >= %(since)s
            order by event_at desc, decision_id
            limit %(limit)s
            """,
            {
                "labels": list(labels),
                "source": source,
                "account": account_id,
                "since": since,
                "limit": limit,
            },
        )
        return list(cur.fetchall())


def _cutoff(row: dict[str, Any]) -> datetime | None:
    """The instant the original draft was written, so the replay sees no later mail."""
    if row["source"] == "backfill":
        if row["reply_sent_at"] is not None:
            return row["reply_sent_at"] - timedelta(seconds=1)
        # The real reply row is gone: the trigger message is a safe, slightly early anchor.
        return row["trigger_sent_at"]
    return row["draft_created_at"]


def _stored_trajectory(raw: Any) -> dict[str, list[str]]:
    if not isinstance(raw, dict):
        return {}
    return {
        key: [str(i) for i in raw[key]] for key in TRAJECTORY_KEYS if isinstance(raw.get(key), list)
    }


def _stored_questions(raw: Any) -> list[str]:
    """Questions the stored draft asked (`trajectory.questions`); none for older drafts."""
    questions = raw.get("questions") if isinstance(raw, dict) else None
    return [str(q) for q in questions] if isinstance(questions, list) else []


def _trajectory_diff(stored: dict[str, list[str]], replay: dict[str, list[str]]) -> list[str]:
    """Keys the stored trajectory recorded whose ids differ in the rebuilt context."""
    return [k for k, ids in stored.items() if sorted(ids) != sorted(replay.get(k, []))]


def _baseline_category(row: dict[str, Any]) -> str | None:
    judge = row["judge"]
    if isinstance(judge, dict) and judge.get("category"):
        return str(judge["category"])
    return row["edit_category"]


# --- the replay ---------------------------------------------------------------------------


def replay(
    conn: psycopg.Connection,
    *,
    candidate: Candidate,
    account_email: str | None = None,
    limit: int = 50,
    since_days: int = 180,
    labels: tuple[str, ...] = ("edit", "accept"),
    source: str | None = None,
    draft_model: DraftModel | None = None,
    judge_model: JudgeModel | None = None,
    now: datetime | None = None,
) -> ReplayReport:
    """Redraft up to `limit` past decisions with `candidate` and compare with the baseline.

    `draft_model` / `judge_model` replace the real models (tests inject stubs); when a draft
    model is injected, `candidate.model_name` and `candidate.effort` are not applied to it.
    A model error on a case is recorded in `errors` and the case is left out of the stats.
    Nothing is written to the database.
    """
    if draft_model is None:
        real = AnthropicDraftModel(candidate.model_name or DRAFT_MODEL)
        if candidate.effort:
            real.effort = candidate.effort  # per-instance override of the class default
        drafter: DraftModel = real
    else:
        drafter = draft_model
    judge: JudgeModel = judge_model if judge_model is not None else AnthropicJudgeModel()

    account_id = account_id_for(conn, account_email) if account_email else None
    since = (now or datetime.now(UTC)) - timedelta(days=since_days)
    rows = _fetch_cases(
        conn, account_id=account_id, labels=labels, source=source, since=since, limit=limit
    )
    report = ReplayReport(
        candidate=candidate, draft_model=model_name(drafter), judge_model=model_name(judge)
    )

    for row in rows:
        decision_id = str(row["decision_id"])
        final_body = row["final_body"]
        if final_body is None and row["label"] == "accept":
            final_body = row["draft_body"]  # an accept sends the draft as it is
        if final_body is None:
            report.skipped.append({"decision_id": decision_id, "reason": SKIP_NO_FINAL})
            continue
        as_of = _cutoff(row)
        if as_of is None:
            report.skipped.append({"decision_id": decision_id, "reason": SKIP_NO_CUTOFF})
            continue
        bundle = ctx.gather(conn, row["thread_id"], as_of=as_of)
        if not bundle.messages:
            report.skipped.append({"decision_id": decision_id, "reason": SKIP_NO_CONTEXT})
            continue

        try:
            out = drafter.invoke(
                build_payload(bundle, row["kind"], system_prompt_override=candidate.system_prompt)
            )
            score = similarity(out.body, final_body)
            category, missing = None, []
            if score < ACCEPT_THRESHOLD:
                verdict = classify_edit(out.body, final_body, bundle, judge)
                category, missing = verdict.category, list(verdict.missing_items)
        except DraftModelError as exc:
            log.warning("replay: model error on decision %s: %s", decision_id, exc)
            report.errors.append({"decision_id": decision_id, "error": str(exc)})
            continue

        stored = _stored_trajectory(row["trajectory"])
        replayed = bundle.trajectory()
        report.cases.append(
            CaseResult(
                decision_id=row["decision_id"],
                draft_id=row["draft_id"],
                thread_id=row["thread_id"],
                subject=row["subject"],
                label=row["label"],
                source=row["source"],
                baseline_similarity=similarity(row["draft_body"], final_body),
                candidate_similarity=score,
                baseline_category=_baseline_category(row),
                candidate_category=category,
                missing_items=missing,
                candidate_body=out.body,
                trajectory_mismatch=_trajectory_diff(stored, replayed),
                stored_trajectory=stored,
                replay_trajectory=replayed,
                as_of=as_of,
                candidate_questions=list(out.questions),
                baseline_questions=_stored_questions(row["trajectory"]),
            )
        )
    return report
