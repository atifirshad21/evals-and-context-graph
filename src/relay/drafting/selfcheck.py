"""Check the draft, then revise it once if it breaks a rule it should have kept.

Two live drafts wrote a sentence and then said in their own rationale that it was wrong
("I've been working on a project", "Hope things are going well"). The prompt now makes the
model think first (`DraftOutput.checks`), and this module is the safety net behind it:
deterministic checks for filler phrases and for user claims the model itself marked as
unsourced, plus the rubric judge's unsupported claims and commitments. If anything is
found the same draft model gets one revision call with the violations listed, and the
checks run again on the result.

Questions left unaddressed are NOT a violation: a draft that asks the user is allowed to
leave those open.

Nothing here talks to Gmail, and nothing is written to the database.
"""

from __future__ import annotations

import dataclasses
import logging
import re
from dataclasses import dataclass
from typing import Any, Protocol

from relay.drafting.context import ContextBundle
from relay.drafting.model import DraftModelError
from relay.drafting.prompts import DraftOutput, DraftPayload, normalize_output
from relay.drafting.rubric import (
    Band,
    RubricError,
    RubricModel,
    RubricVerdict,
    judge_draft,
    rubric_record,
)
from relay.drafting.style import DEFAULT_STYLE_PROFILE, profile_for_group

log = logging.getLogger(__name__)

EMPTY_BODY = "The body is empty. Write the reply the message calls for."

OPENER_SENTENCES = 2  # an opener phrase counts when it is in the first two sentences

# Greeting-style fillers: banned in the first two sentences of the body.
BUILTIN_OPENER_PHRASES: tuple[str, ...] = (
    "hope this finds you well",
    "hope you're doing well",
    "hope things are going well",
    "thank you for reaching out",
    "thanks for reaching out",
    "i wanted to reach out",
)
# Banned anywhere in the body.
BUILTIN_ANYWHERE_PHRASES: tuple[str, ...] = ("just checking in",)

REVISE_INSTRUCTION = (
    "Return the corrected DraftOutput; remove or replace each listed sentence; "
    "do not add new facts."
)

_QUOTED = re.compile(r"[\"“]([^\"”]{4,}?)[\"”]")
# A bullet quotes banned phrases only when it says so ("Never open with", "no", "avoid").
# A bare "not" does not count ("first name or not, "Hi" or "Hey"" is an instruction to use them).
_NEGATION = re.compile(
    r"\b(never|no|avoid|don't|do not|must not|mustn't|shouldn't|without)\b", re.I
)
_SECTION = re.compile(r"^##\s+(.*?)\s*$")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


class _Drafter(Protocol):
    def invoke(self, payload: DraftPayload) -> DraftOutput: ...


def _norm(text: str) -> str:
    """Lowercase, straighten curly quotes, collapse whitespace."""
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return " ".join(text.lower().split())


def _norm_sentence(text: str) -> str:
    return _norm(text).strip(" \t\n.!?,;:\"'")


def _model_name(model: Any) -> str:
    return str(getattr(model, "model_name", None) or type(model).__name__)


@dataclass(frozen=True)
class BannedPhrases:
    opener: tuple[str, ...]  # banned in the first two sentences
    anywhere: tuple[str, ...]  # banned anywhere in the body


def banned_phrases(profile_md: str) -> BannedPhrases:
    """The banned phrases a style profile and the built-in list imply.

    Quoted phrases in a `## Never` bullet are banned anywhere; in a `## Openers` bullet,
    in the opening. Only bullets that carry a negation count, so a rule that says to reuse
    the thread's "Hi" or "Hey" does not ban them.
    """
    opener: list[str] = list(BUILTIN_OPENER_PHRASES)
    anywhere: list[str] = list(BUILTIN_ANYWHERE_PHRASES)
    section = ""
    for line in profile_md.splitlines():
        head = _SECTION.match(line.strip())
        if head:
            section = head.group(1).strip().lower()
            continue
        if section not in ("never", "openers") or not line.lstrip().startswith(("-", "*")):
            continue
        if not _NEGATION.search(_QUOTED.sub("", line)):
            continue
        target = anywhere if section == "never" else opener
        target += [p for q in _QUOTED.findall(line) if (p := _norm_sentence(q))]
    return BannedPhrases(tuple(dict.fromkeys(opener)), tuple(dict.fromkeys(anywhere)))


def _opening(body: str) -> str:
    """The first two sentences of the body, after a leading greeting line ("Hi Alice,")."""
    parts = [p.strip() for p in _SENTENCE_SPLIT.split(body) if p and p.strip()]
    if parts and parts[0].endswith(","):
        parts = parts[1:]
    return " ".join(parts[:OPENER_SENTENCES])


def filler_violations(body: str, profile_md: str) -> list[str]:
    """Banned filler phrases found in the body (lowercased, in list order).

    Opener phrases (the profile's `## Openers` bullets and the built-in greeting fillers)
    count only in the first two sentences; the `## Never` phrases and "just checking in"
    count anywhere. Case-insensitive. A phrase inside another match is not listed twice.
    An empty profile leaves only the built-in lists.
    """
    phrases = banned_phrases(profile_md)
    whole, opening = _norm(body), _norm(_opening(body))
    found = [p for p in phrases.opener if _norm_sentence(p) in opening]
    found += [p for p in phrases.anywhere if p not in found and _norm_sentence(p) in whole]
    # "i hope this finds you well" also contains the built-in "hope this finds you well"
    return [p for p in found if not any(p != q and p in q for q in found)]


def unresolved_claims(output: DraftOutput) -> list[str]:
    """User claims the model marked as having no source whose sentence is still in the body."""
    body = _norm(output.body)
    found: list[str] = []
    for claim in output.checks.user_claims:
        if claim.source_tag is not None and claim.source_tag.strip():
            continue
        needle = _norm_sentence(claim.sentence)
        if needle and needle in body and claim.sentence not in found:
            found.append(claim.sentence)
    return found


def describe_violations(
    fillers: list[str],
    claims: list[str],
    verdict: RubricVerdict | None,
) -> list[str]:
    """One line per violation, in the form the revision prompt lists them."""
    lines = [f'filler phrase the style profile forbids: "{p}"' for p in fillers]
    lines += [f'claim about the user with no source in the context: "{c}"' for c in claims]
    if verdict is not None:
        lines += [f"unsupported claim: {c}" for c in verdict.unsupported_claims]
        lines += [f"unsupported commitment: {c}" for c in verdict.unsupported_commitments]
    return lines


@dataclass
class SelfCheckRecord:
    """What the check found and what the revision did; stored as `trajectory["self_check"]`."""

    prompt_version: str
    violations_before: list[str]
    revised: bool = False
    violations_after: list[str] = dataclasses.field(default_factory=list)
    rubric_before: dict[str, Any] | None = None
    rubric_after: dict[str, Any] | None = None
    rubric_error: str | None = None
    revision_error: str | None = None
    # the final verdict as an object, for callers that tally it (not stored)
    verdict_after: RubricVerdict | None = None

    def as_dict(self) -> dict[str, Any]:
        out = dataclasses.asdict(self)
        out.pop("verdict_after")
        return out


@dataclass
class _Check:
    violations: list[str]
    verdict: RubricVerdict | None
    rubric: dict[str, Any] | None
    rubric_error: str | None


def _check(
    output: DraftOutput,
    *,
    rubric_model: RubricModel | None,
    bundle: ContextBundle,
    band: Band | None,
    trigger: str,
    profile_md: str,
) -> _Check:
    verdict, record, error = None, None, None
    if rubric_model is not None:
        try:
            verdict = judge_draft(
                trigger_text=trigger,
                draft_body=output.body,
                bundle=bundle,
                band=band,
                model=rubric_model,
            )
            record = rubric_record(verdict, _model_name(rubric_model), band)
        except RubricError as exc:
            log.warning("self-check: rubric error on thread %s: %s", bundle.thread_id, exc)
            error = str(exc)
    violations = describe_violations(
        filler_violations(output.body, profile_md), unresolved_claims(output), verdict
    )
    if not output.body.strip():
        # An empty body is a silent failure, not a "no reply needed" signal: the schema has
        # no such field, and the replay cases are all messages the user did answer.
        violations.insert(0, EMPTY_BODY)
    return _Check(violations, verdict, record, error)


def revision_payload(payload: DraftPayload, body: str, violations: list[str]) -> DraftPayload:
    """The original payload with a `<revise>` block: the draft, each violation, the instruction."""
    listed = "\n".join(f"- {v}" for v in violations)
    block = (
        f"\n<revise>\nYour draft body was:\n{body}\n\n"
        f"It has these problems:\n{listed}\n\n{REVISE_INSTRUCTION}\n</revise>\n"
    )
    return dataclasses.replace(payload, user=payload.user + block)


def profile_for(bundle: ContextBundle) -> str:
    profile = (bundle.style_profile or DEFAULT_STYLE_PROFILE).strip()
    return profile_for_group(profile, bundle.style_group).strip()


def check_and_revise(
    *,
    payload: DraftPayload,
    output: DraftOutput,
    draft_model: _Drafter,
    rubric_model: RubricModel | None,
    bundle: ContextBundle,
    band: Band | None,
    trigger_text: str,
    profile_md: str,
    max_revisions: int = 1,
) -> tuple[DraftOutput, SelfCheckRecord]:
    """Check `output`; when it has violations, ask `draft_model` to revise it (at most
    `max_revisions` times) and check the result again.

    Violations: filler phrases, user claims the model left unsourced but still wrote, and
    (with a rubric) the judge's unsupported claims and commitments. A rubric error is
    recorded and the deterministic checks carry on. A model error during a revision keeps
    the draft that was already there and is recorded in `revision_error`.
    """
    kwargs: dict[str, Any] = {
        "rubric_model": rubric_model,
        "bundle": bundle,
        "band": band,
        "trigger": trigger_text,
        "profile_md": profile_md,
    }
    first = _check(output, **kwargs)
    record = SelfCheckRecord(
        prompt_version=payload.prompt_version,
        violations_before=first.violations,
        violations_after=first.violations,
        rubric_before=first.rubric,
        rubric_after=first.rubric,
        rubric_error=first.rubric_error,
        verdict_after=first.verdict,
    )
    current, state = output, first
    for _ in range(max_revisions):
        if not state.violations:
            break
        try:
            revised = normalize_output(
                draft_model.invoke(revision_payload(payload, current.body, state.violations))
            )
        except DraftModelError as exc:
            log.warning("self-check: revision failed on thread %s: %s", bundle.thread_id, exc)
            record.revision_error = str(exc)
            break
        current, state = revised, _check(revised, **kwargs)
        record.revised = True
        record.violations_after = state.violations
        record.rubric_after = state.rubric
        record.verdict_after = state.verdict
        record.rubric_error = state.rubric_error or record.rubric_error
    return current, record
