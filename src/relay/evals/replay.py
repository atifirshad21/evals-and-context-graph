"""Replay past human decisions under a candidate drafting configuration.

Every logged decision (accept / edit) is a regression case: the human's `final_body` is the
truth. For each case this rebuilds the context as of the original draft, drafts again with
a candidate prompt / model / effort, and scores the new draft against the human's text with
the same scorer the backfill uses (`drafting.backfill.similarity`). The baseline is the
stored draft, rescored with that scorer rather than read from an old number, so both sides
are measured identically.

Replays are experiments, not decisions: nothing is written to the event tables.

Each case also gets a rubric verdict (`drafting.rubric`) on BOTH the stored baseline draft
and the candidate, from the same context and length band, so they are compared on whether
they could be sent, not only on how close the wording is to the human's text.

Cost: one draft-model call per case (two when the self-check revises the candidate), plus
one judge call for each candidate draft that is not already near-identical to the human's
text, plus two rubric calls (Sonnet) per case (three when revised). Nothing here talks to Gmail.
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
from relay.drafting.facts import Fact, asked_about_known_fact
from relay.drafting.graph import DraftModel, model_name
from relay.drafting.judge import JudgeModel, classify_edit
from relay.drafting.model import (
    DRAFT_MODEL,
    AnthropicDraftModel,
    AnthropicJudgeModel,
    DraftModelError,
)
from relay.drafting.prompts import build_payload, normalize_output
from relay.drafting.rubric import (
    DIMENSIONS,
    RubricError,
    RubricModel,
    RubricVerdict,
    band_for,
    judge_draft,
    rubric_record,
    trigger_text,
)
from relay.drafting.selfcheck import check_and_revise, profile_for, repetition_violations
from relay.triage.context import account_id_for
from relay.usage import LEDGER

log = logging.getLogger(__name__)

DELTA_THRESHOLD = 0.05  # a change in similarity beyond this counts as improved / regressed
WORST_REGRESSIONS = 5
NO_CATEGORY = "none"  # matrix label for "no judged gap" (accepted, or no stored verdict)
TRAJECTORY_KEYS = (
    "messages_read",
    "related_threads",
    "meetings",
    "decisions",
    "style_samples",
    "exemplars",
)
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
    # Replace the style profile in every case's context (a proposed profile, not stored).
    # None: the profile stored as of each draft.
    style_profile_override: str | None = None
    # Replace the user facts in every case's context, whatever the case's as-of time (the
    # facts now, or a proposed set). None: the facts written before each draft.
    user_facts_override: list[Fact] | None = None
    # Look up precedents (past decisions in a similar situation) for every case. False leaves
    # the <precedents> block empty: the A/B switch against the same prompt.
    precedents: bool = True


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
    baseline_rubric: dict[str, Any] | None = None  # rubric record; None when off or errored
    candidate_rubric: dict[str, Any] | None = None
    # the candidate draft failed the self-check and was revised once (drafting.selfcheck)
    candidate_revised: bool = False
    # the candidate's questions name a key or value of a user fact it was given
    candidate_asked_known_fact: bool = False
    # repetition findings (`selfcheck.repetition_violations`) of each draft against the user's
    # own earlier mail in the thread at the case's as-of time
    baseline_repetition: int = 0
    candidate_repetition: int = 0
    # the candidate cited a precedent (prec-N) in context_used, and one whose outcome was good
    candidate_cited_precedent: bool = False
    candidate_cited_worked_precedent: bool = False
    # how many precedents the drafter was shown, and how many sentences of the final draft
    # copy one (report-only: reusing his own template is fine)
    precedents_shown: int = 0
    candidate_precedent_copy: int = 0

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
    # {decision_id, side, error}: the case stays in the stats, only that rubric is missing
    rubric_errors: list[dict[str, str]] = field(default_factory=list)
    # token usage and cost of the run (`usage_summary`); None when nothing was measured
    usage: dict[str, Any] | None = None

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
    def asked_about_known_fact(self) -> int:
        """Candidate drafts that asked about something an injected user fact already answers."""
        return sum(1 for c in self.cases if c.candidate_asked_known_fact)

    @property
    def revised(self) -> int:
        """Candidate drafts the self-check sent back for a revision."""
        return sum(1 for c in self.cases if c.candidate_revised)

    # --- repetition (deterministic) ------------------------------------------------------

    @property
    def baseline_repetition_rate(self) -> float | None:
        """Fraction of cases whose stored draft restates the user's earlier mail in the thread."""
        if not self.cases:
            return None
        return sum(1 for c in self.cases if c.baseline_repetition) / self.n

    @property
    def candidate_repetition_rate(self) -> float | None:
        if not self.cases:
            return None
        return sum(1 for c in self.cases if c.candidate_repetition) / self.n

    @property
    def repetition_fixed(self) -> int:
        """Cases where the stored draft repeated and the candidate does not."""
        return sum(1 for c in self.cases if c.baseline_repetition and not c.candidate_repetition)

    @property
    def repetition_broke(self) -> int:
        """Cases where the candidate repeats and the stored draft did not."""
        return sum(1 for c in self.cases if c.candidate_repetition and not c.baseline_repetition)

    @property
    def precedent_citation_rate(self) -> float | None:
        """Fraction of candidate drafts that cite any precedent (prec-N) in context_used."""
        if not self.cases:
            return None
        return sum(1 for c in self.cases if c.candidate_cited_precedent) / self.n

    @property
    def worked_precedent_citation_rate(self) -> float | None:
        """Fraction of candidate drafts that cite a precedent that worked (a reply or a
        meeting followed it)."""
        if not self.cases:
            return None
        return sum(1 for c in self.cases if c.candidate_cited_worked_precedent) / self.n

    @property
    def mean_precedents_shown(self) -> float | None:
        return self._mean([float(c.precedents_shown) for c in self.cases])

    @property
    def precedent_copy_rate(self) -> float | None:
        """Fraction of candidate drafts with any sentence copied from a shown precedent."""
        if not self.cases:
            return None
        return sum(1 for c in self.cases if c.candidate_precedent_copy) / self.n

    def precedent_metrics(self) -> dict[str, float | None]:
        return {
            "mean_precedents_shown": self.mean_precedents_shown,
            "precedent_copy_rate": self.precedent_copy_rate,
            "precedent_citation_rate": self.precedent_citation_rate,
            "worked_precedent_citation_rate": self.worked_precedent_citation_rate,
        }

    def repetition_metrics(self) -> dict[str, float | None]:
        return {
            "baseline_repetition_rate": self.baseline_repetition_rate,
            "repetition_rate": self.candidate_repetition_rate,
        }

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

    # --- rubric -------------------------------------------------------------------------

    def _rubrics(self, side: str) -> list[dict[str, Any]]:
        found = (getattr(c, f"{side}_rubric") for c in self.cases)
        return [r for r in found if r is not None]

    def _sendable_rate(self, side: str) -> float | None:
        rubrics = self._rubrics(side)
        return sum(1 for r in rubrics if r["sendable"]) / len(rubrics) if rubrics else None

    def _rubric_mean(self, side: str) -> float | None:
        return self._mean([r["score"] for r in self._rubrics(side)])

    def _correctness_mean(self, side: str) -> float | None:
        # records from before rubric-v2 have only `score`, which was the correctness score
        return self._mean([r.get("correctness_score", r["score"]) for r in self._rubrics(side)])

    def _voice_mean(self, side: str) -> float | None:
        return self._mean([r["voice_match"] for r in self._rubrics(side) if "voice_match" in r])

    def _prose_ok_rate(self, side: str) -> float | None:
        flags = [r["prose_ok"] for r in self._rubrics(side) if "prose_ok" in r]
        return sum(1 for f in flags if f) / len(flags) if flags else None

    @property
    def baseline_correctness_mean(self) -> float | None:
        return self._correctness_mean("baseline")

    @property
    def candidate_correctness_mean(self) -> float | None:
        return self._correctness_mean("candidate")

    @property
    def baseline_voice_mean(self) -> float | None:
        """Mean 1-5 voice_match the rubric gave the stored drafts."""
        return self._voice_mean("baseline")

    @property
    def candidate_voice_mean(self) -> float | None:
        return self._voice_mean("candidate")

    @property
    def baseline_prose_ok_rate(self) -> float | None:
        return self._prose_ok_rate("baseline")

    @property
    def candidate_prose_ok_rate(self) -> float | None:
        return self._prose_ok_rate("candidate")

    @property
    def baseline_sendable_rate(self) -> float | None:
        return self._sendable_rate("baseline")

    @property
    def candidate_sendable_rate(self) -> float | None:
        return self._sendable_rate("candidate")

    @property
    def baseline_rubric_mean(self) -> float | None:
        return self._rubric_mean("baseline")

    @property
    def candidate_rubric_mean(self) -> float | None:
        return self._rubric_mean("candidate")

    @property
    def rubric_shifts(self) -> dict[str, dict[str, int]]:
        """Per rubric dimension, over cases judged on both sides: drafts failing it at the
        baseline and candidate, how many the candidate fixed and how many it broke.
        Empty when no case has both verdicts."""
        both = [
            (c.baseline_rubric, c.candidate_rubric)
            for c in self.cases
            if c.baseline_rubric is not None and c.candidate_rubric is not None
        ]
        if not both:
            return {}
        table: dict[str, dict[str, int]] = {}
        for dim in (*DIMENSIONS, "unsendable"):

            def failed(r: dict[str, Any], dim: str = dim) -> bool:
                return not r["sendable"] if dim == "unsendable" else dim in r["failed"]

            table[dim] = {
                "baseline_failed": sum(failed(b) for b, _ in both),
                "candidate_failed": sum(failed(c) for _, c in both),
                "fixed": sum(failed(b) and not failed(c) for b, c in both),
                "broke": sum(failed(c) and not failed(b) for b, c in both),
            }
        return table

    def rubric_metrics(self) -> dict[str, float | None]:
        return {
            "baseline_sendable_rate": self.baseline_sendable_rate,
            "candidate_sendable_rate": self.candidate_sendable_rate,
            "baseline_rubric_mean": self.baseline_rubric_mean,
            "candidate_rubric_mean": self.candidate_rubric_mean,
            "baseline_correctness_mean": self.baseline_correctness_mean,
            "candidate_correctness_mean": self.candidate_correctness_mean,
            "baseline_voice_mean": self.baseline_voice_mean,
            "candidate_voice_mean": self.candidate_voice_mean,
            "baseline_prose_ok_rate": self.baseline_prose_ok_rate,
            "candidate_prose_ok_rate": self.candidate_prose_ok_rate,
        }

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

    def cost_metrics(self) -> dict[str, Any]:
        """Cost numbers for eval_runs; every value is None when the run measured no usage."""
        usage = self.usage or {}
        return {
            "cost_total": usage.get("cost_total"),
            "cost_per_case": usage.get("cost_per_case"),
            "cost_drafter": usage.get("cost_drafter"),
            "cost_judges": usage.get("cost_judges"),
            "drafter_tokens_in": usage.get("drafter_tokens_in"),
            "drafter_tokens_out": usage.get("drafter_tokens_out"),
        }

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
                "asked_about_known_fact": self.asked_about_known_fact,
                "revised": self.revised,
                "baseline_asked": self.baseline_asked,
                "candidate_mean_asked": self.candidate_mean_asked,
                "candidate_mean_not_asked": self.candidate_mean_not_asked,
                "baseline_mean_asked": self.baseline_mean_asked,
                "baseline_mean_not_asked": self.baseline_mean_not_asked,
                "skipped": len(self.skipped),
                "errors": len(self.errors),
                "rubric_errors": len(self.rubric_errors),
                **self.rubric_metrics(),
                "baseline_repetition_rate": self.baseline_repetition_rate,
                "candidate_repetition_rate": self.candidate_repetition_rate,
                "repetition_fixed": self.repetition_fixed,
                "repetition_broke": self.repetition_broke,
                **self.precedent_metrics(),
                "rubric_shifts": self.rubric_shifts,
                "category_shifts": self.category_shifts,
            },
            "cases": [{**asdict(c), "delta": c.delta} for c in self.cases],
            "skipped": self.skipped,
            "errors": self.errors,
            "rubric_errors": self.rubric_errors,
            "cost": self.usage,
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
            + ("; custom system prompt" if cand.system_prompt is not None else "")
            + ("; custom style profile" if cand.style_profile_override is not None else "")
            + ("" if cand.precedents else "; precedents off")
            + (
                f"; user facts overridden ({len(cand.user_facts_override)})"
                if cand.user_facts_override is not None
                else ""
            ),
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
            f"  asked about a fact the user already gave us: {self.asked_about_known_fact} of "
            f"{self.n}",
            f"candidate drafts revised by the self-check: {self.revised} of {self.n}",
            f"  mean, asked                    {num(self.baseline_mean_asked):>8}  "
            f"{num(self.candidate_mean_asked):>9}",
            f"  mean, not asked                {num(self.baseline_mean_not_asked):>8}  "
            f"{num(self.candidate_mean_not_asked):>9}",
            *self._rubric_lines(num),
            "",
            "repetition (deterministic, against the user's own earlier mail in the thread)",
            f"  cases repeating it             {num(self.baseline_repetition_rate):>8}  "
            f"{num(self.candidate_repetition_rate):>9}",
            f"  fixed by the candidate: {self.repetition_fixed}, broken by it: "
            f"{self.repetition_broke}",
            "",
            "precedents (past decisions shown to the candidate)",
            f"  mean precedents shown          {num(self.mean_precedents_shown):>9}",
            f"  drafts copying a precedent     {num(self.precedent_copy_rate):>9}",
            f"  drafts citing a precedent      {num(self.precedent_citation_rate):>9}",
            f"  drafts citing one that worked  {num(self.worked_precedent_citation_rate):>9}",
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
        for item in self.rubric_errors:
            lines.append(
                f"rubric error ({item['side']}) on decision {item['decision_id'][:8]}: "
                f"{item['error']}"
            )
        lines += self._cost_lines()
        return "\n".join(lines)

    def _cost_lines(self) -> list[str]:
        usage = self.usage
        if not usage or not usage.get("models"):
            return []

        def usd(v: float | None) -> str:
            return "n/a" if v is None else f"${v:.4f}"

        lines = ["", "cost (token usage priced per model)"]
        for name, row in usage["models"].items():
            cache = row["cache_write_tokens"] + row["cache_read_tokens"]
            lines.append(
                f"  {name}: {row['calls']} calls, {row['input_tokens']} in, "
                f"{row['output_tokens']} out"
                + (f", {cache} cached" if cache else "")
                + f", {usd(row['cost'])}"
            )
        calls_per_case = usage.get("drafter_calls_per_case")
        lines.append(
            f"  drafter ({usage['drafter_model']}): {usd(usage['cost_drafter'])}"
            + ("" if calls_per_case is None else f", {calls_per_case:.2f} calls per case")
        )
        lines.append(f"  judges (everything else): {usd(usage['cost_judges'])}")
        lines.append(
            f"  total: {usd(usage['cost_total'])}; per case: {usd(usage['cost_per_case'])}"
        )
        if usage["unknown_models"]:
            lines.append(f"  unknown pricing for {', '.join(usage['unknown_models'])}")
        return lines

    def _rubric_lines(self, num: Any) -> list[str]:
        if not self._rubrics("baseline") and not self._rubrics("candidate"):
            return []
        lines = [
            "",
            "rubric (judged on its own terms)  baseline  candidate",
            f"  sendable rate                  {num(self.baseline_sendable_rate):>8}  "
            f"{num(self.candidate_sendable_rate):>9}",
            f"  mean score (6 dimensions)      {num(self.baseline_rubric_mean):>8}  "
            f"{num(self.candidate_rubric_mean):>9}",
            f"  mean correctness score (4)     {num(self.baseline_correctness_mean):>8}  "
            f"{num(self.candidate_correctness_mean):>9}",
            "",
            "voice (1-5 against your own mail; not trusted until `relay evals calibrate` passes)",
            f"  mean voice_match               {num(self.baseline_voice_mean):>8}  "
            f"{num(self.candidate_voice_mean):>9}",
            f"  prose ok rate                  {num(self.baseline_prose_ok_rate):>8}  "
            f"{num(self.candidate_prose_ok_rate):>9}",
        ]
        shifts = self.rubric_shifts
        if shifts:
            lines.append("  failures by dimension (cases judged on both sides)")
            lines.append(f"    {'':<12} {'baseline':>8} {'candidate':>9} {'fixed':>6} {'broke':>6}")
            for dim, row in shifts.items():
                lines.append(
                    f"    {dim:<12} {row['baseline_failed']:>8} {row['candidate_failed']:>9} "
                    f"{row['fixed']:>6} {row['broke']:>6}"
                )
        return lines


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


def _rubric(
    report: ReplayReport,
    decision_id: str,
    side: str,
    body: str,
    trigger: str,
    bundle: ctx.ContextBundle,
    band: tuple[float, float] | None,
    model: RubricModel,
) -> dict[str, Any] | None:
    """The rubric record for one draft, or None after logging a `rubric_errors` entry."""
    try:
        verdict: RubricVerdict = judge_draft(
            trigger_text=trigger, draft_body=body, bundle=bundle, band=band, model=model
        )
    except RubricError as exc:
        log.warning("replay: rubric error (%s) on decision %s: %s", side, decision_id, exc)
        report.rubric_errors.append({"decision_id": decision_id, "side": side, "error": str(exc)})
        return None
    return rubric_record(verdict, model_name(model), band)


# --- the replay ---------------------------------------------------------------------------


def usage_summary(snapshot: dict[str, Any], drafter_model: str, n_cases: int) -> dict[str, Any]:
    """A ledger snapshot plus the drafter / judges split and cost per scored case.

    The drafter is `drafter_model`; every other model in the snapshot is a judge. The split is
    by model name, so a candidate drafting on the same model the judges use cannot be separated.
    """
    models = snapshot["models"]
    drafter = models.get(drafter_model)
    judges = [row["cost"] for name, row in models.items() if name != drafter_model]
    total = snapshot["total_cost"]
    return {
        **snapshot,
        "drafter_model": drafter_model,
        "cases": n_cases,
        "cost_total": total,
        "cost_per_case": total / n_cases if n_cases else None,
        "cost_drafter": drafter["cost"] if drafter else 0.0,
        "cost_judges": sum(c for c in judges if c is not None),
        "drafter_calls_per_case": (drafter["calls"] if drafter else 0) / n_cases
        if n_cases
        else None,
        "drafter_tokens_in": drafter["input_tokens"] if drafter else 0,
        "drafter_tokens_out": drafter["output_tokens"] if drafter else 0,
    }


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
    rubric_model: RubricModel | None = None,
    now: datetime | None = None,
) -> ReplayReport:
    """Redraft up to `limit` past decisions with `candidate` and compare with the baseline.

    `draft_model` / `judge_model` replace the real models (tests inject stubs); when a draft
    model is injected, `candidate.model_name` and `candidate.effort` are not applied to it.
    A model error on a case is recorded in `errors` and the case is left out of the stats.
    `rubric_model` judges the baseline and the candidate draft of every case (same context,
    same length band); `None` skips the rubric. A rubric error goes to `rubric_errors` and
    only that verdict is missing; the case stays in the stats. Nothing is written to the database.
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
    with LEDGER.track():
        _replay_cases(conn, rows, report, candidate, drafter, judge, rubric_model)
        report.usage = usage_summary(LEDGER.snapshot(), report.draft_model, report.n)
    return report


def _replay_cases(
    conn: psycopg.Connection,
    rows: list[dict[str, Any]],
    report: ReplayReport,
    candidate: Candidate,
    drafter: DraftModel,
    judge: JudgeModel,
    rubric_model: RubricModel | None,
) -> None:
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
        bundle = ctx.gather(
            conn, row["thread_id"], as_of=as_of, kind=row["kind"], precedents=candidate.precedents
        )
        if not bundle.messages:
            report.skipped.append({"decision_id": decision_id, "reason": SKIP_NO_CONTEXT})
            continue
        if candidate.style_profile_override is not None:
            bundle.style_profile = candidate.style_profile_override
        if candidate.user_facts_override is not None:
            bundle.user_facts = list(candidate.user_facts_override)

        band = band_for(conn, bundle) if rubric_model is not None else None
        trigger = trigger_text(bundle, row["kind"])
        try:
            # The candidate goes through the same check-and-revise loop as a shipped draft,
            # so the replay measures what the user would have been shown.
            payload = build_payload(
                bundle, row["kind"], system_prompt_override=candidate.system_prompt
            )
            out, check = check_and_revise(
                payload=payload,
                output=normalize_output(drafter.invoke(payload)),
                draft_model=drafter,
                rubric_model=rubric_model,
                bundle=bundle,
                band=band,
                trigger_text=trigger,
                profile_md=profile_for(bundle),
                conn=conn,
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

        baseline_rubric = None
        candidate_rubric = check.rubric_after if rubric_model is not None else None
        if rubric_model is not None:
            baseline_rubric = _rubric(
                report, decision_id, "baseline", row["draft_body"], trigger, bundle, band,
                rubric_model,
            )  # fmt: skip
            if check.rubric_error:
                report.rubric_errors.append(
                    {"decision_id": decision_id, "side": "candidate", "error": check.rubric_error}
                )

        said = [a.text for a in bundle.already_said]
        cited = [p for p in bundle.precedents if p.tag in out.context_used]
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
                baseline_rubric=baseline_rubric,
                candidate_rubric=candidate_rubric,
                candidate_revised=check.revised,
                baseline_repetition=len(repetition_violations(row["draft_body"], said)),
                candidate_repetition=len(repetition_violations(out.body, said)),
                precedents_shown=len(bundle.precedents),
                candidate_precedent_copy=check.precedent_copy_after,
                candidate_cited_precedent=bool(cited),
                candidate_cited_worked_precedent=any(p.worked is True for p in cited),
                candidate_asked_known_fact=asked_about_known_fact(
                    list(out.questions), bundle.user_facts
                ),
            )
        )
