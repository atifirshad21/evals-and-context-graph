"""Check the draft, then revise it once if it breaks a rule it should have kept.

Two live drafts wrote a sentence and then said in their own rationale that it was wrong
("I've been working on a project", "Hope things are going well"). The prompt now makes the
model think first (`DraftOutput.checks`), and this module is the safety net behind it:
deterministic checks for filler phrases and for user claims the model itself marked as
unsourced, deterministic prose checks (placeholders, hedging, over-long sentences), a
repetition check (sentences that restate what the user already sent earlier in the same
thread, `repetition_violations`), plus the rubric judge's unsupported claims and
commitments. Sentences lifted from the emails shown as precedents are only counted
(`precedent_copy_violations`): the user reuses his own templates, so it never causes a
revision. The judge's voice and prose findings count only once the voice score has been
calibrated against the user's own ratings (`evals.ratings.voice_trusted`). If anything is
found the same draft model gets one revision call with the violations listed, and the
checks run again on the result.

Questions left unaddressed are NOT a violation: a draft that asks the user is allowed to
leave those open.

Nothing here talks to Gmail, and nothing is written to the database.
"""

from __future__ import annotations

import dataclasses
import difflib
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import psycopg

from relay.drafting.context import ContextBundle
from relay.drafting.model import DraftModelError
from relay.drafting.precedents import Precedent
from relay.drafting.prompts import DraftOutput, DraftPayload, normalize_output
from relay.drafting.rubric import (
    VOICE_FAIL_AT,
    Band,
    RubricError,
    RubricModel,
    RubricVerdict,
    judge_draft,
    prose_violations,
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

REPEAT_INSTRUCTION = (
    "The lines that begin 'repeats what the user already sent' are sentences the user already "
    "sent earlier in this thread (see <already_said>); the counterpart has read them. Drop "
    "each one or replace it with what is new, and do not repeat the earlier message in new "
    "words."
)
REPEATS_LINE = "repeats what the user already sent"
REPEATS_BODY_LINE = "the draft largely repeats the user's earlier message"

COPIES_LINE = "copies a precedent"
COPIES_BODY_LINE = "the draft largely copies a precedent"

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


# --- repetition of the user's own earlier mail in the thread ---------------------------------

REPETITION_MIN_WORDS = 6  # shorter sentences are greetings, sign-offs and acknowledgements
REPETITION_RATIO = 0.75  # SequenceMatcher ratio at which two sentences are the same sentence
REPETITION_JACCARD = 0.6  # content-token overlap at which two sentences say the same thing
REPETITION_SHARED_TOKENS = 6
REPETITION_BODY_RATIO = 0.5  # whole-body near-duplication of an earlier message
REPETITION_MAX_LINES = 5

_REPEAT_SPLIT = re.compile(r"[.!?]+(?:\s+|$)|\n+")
_GREETING = re.compile(
    r"^(?:hi|hey|hello|dear|good (?:morning|afternoon|evening))\b[^,\n]{0,40},\s*", re.I
)
_SIGNOFF = re.compile(
    r"^(?:best|best regards|kind regards|regards|warm regards|thanks|thank you|many thanks|"
    r"cheers|sincerely|talk soon|speak soon)\b[\w\s,]{0,30}$",
    re.I,
)
_NON_WORD = re.compile(r"[^a-z0-9\s]")
_REPEAT_STOPWORDS = frozenset(
    """
    a an and are as at be been but by can could did do does for from had has have he her his
    how i if in into is it its just me my of on or our she so that the their them then there
    these they this to up us was we were what when which who will with would you your
    """.split()
)


def _repeat_norm(text: str) -> str:
    """Lowercase, apostrophes dropped, other punctuation to spaces, whitespace collapsed."""
    text = text.replace("’", "'").lower().replace("'", "")
    return " ".join(_NON_WORD.sub(" ", text).split())


def _repeat_sentences(text: str) -> list[tuple[str, str]]:
    """(original, normalised) for each sentence of at least REPETITION_MIN_WORDS words;
    greeting and sign-off lines do not count (a leading "Hi Alice," is cut off)."""
    out: list[tuple[str, str]] = []
    for raw in _REPEAT_SPLIT.split(text or ""):
        sentence = _GREETING.sub("", raw.strip()).strip()
        if not sentence or _SIGNOFF.match(sentence):
            continue
        norm = _repeat_norm(sentence)
        if len(norm.split()) >= REPETITION_MIN_WORDS:
            out.append((sentence, norm))
    return out


def _content_tokens(norm: str) -> set[str]:
    return {t for t in norm.split() if t not in _REPEAT_STOPWORDS}


def _same_sentence(a: str, a_tokens: set[str], b: str, b_tokens: set[str]) -> bool:
    if difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() >= REPETITION_RATIO:
        return True
    shared = a_tokens & b_tokens
    return len(shared) >= REPETITION_SHARED_TOKENS and (
        len(shared) / len(a_tokens | b_tokens) >= REPETITION_JACCARD
    )


def _overlap_lines(body: str, texts: Sequence[str], line: str, body_line: str) -> list[str]:
    """The overlap logic shared by the repetition and precedent-copy checks: `line: "sentence"`
    for each sentence of `body` that restates a sentence of one of `texts`, and `body_line`
    when the whole body is near-duplicate of one of them. At most REPETITION_MAX_LINES."""
    said = [t for t in texts if t and t.strip()]
    if not body.strip() or not said:
        return []
    earlier = [
        (norm, _content_tokens(norm)) for text in said for _, norm in _repeat_sentences(text)
    ]
    lines: list[str] = []
    whole = _repeat_norm(_GREETING.sub("", body.strip()))
    if len(whole.split()) >= REPETITION_MIN_WORDS and any(
        difflib.SequenceMatcher(None, whole, _repeat_norm(text), autojunk=False).ratio()
        >= REPETITION_BODY_RATIO
        for text in said
    ):
        lines.append(body_line)
    seen: set[str] = set()
    for sentence, norm in _repeat_sentences(body):
        if norm in seen:
            continue
        tokens = _content_tokens(norm)
        if any(_same_sentence(norm, tokens, b, b_tokens) for b, b_tokens in earlier):
            seen.add(norm)
            lines.append(f'{line}: "{sentence}"')
    return lines[:REPETITION_MAX_LINES]


def repetition_violations(body: str, already_said: Sequence[str]) -> list[str]:
    """Sentences of `body` that restate something the user already sent in this thread.

    A sentence (6 words or more; greeting and sign-off lines do not count) repeats when it
    is within 0.75 SequenceMatcher ratio of a sentence of an already-said text, or shares
    at least 6 content words with it at a token Jaccard of 0.6. A body that is overall at
    least 0.5 similar to an earlier message is flagged as a whole. No model is involved.
    At most REPETITION_MAX_LINES lines, the whole-body finding first.
    """
    return _overlap_lines(body, already_said, REPEATS_LINE, REPEATS_BODY_LINE)


def precedent_copy_violations(body: str, precedents: Sequence[Precedent]) -> list[str]:
    """Sentences of `body` copied from a precedent: what the agent drafted there or what the
    user sent there. Same overlap rules as `repetition_violations`; the words of another
    thread's email must not turn up in this one."""
    texts = [t for p in precedents for t in (p.atif_sent, p.agent_draft)]
    return _overlap_lines(body, texts, COPIES_LINE, COPIES_BODY_LINE)


def describe_violations(
    fillers: list[str],
    claims: list[str],
    verdict: RubricVerdict | None,
    *,
    prose: list[str] | None = None,
    voice_gate: bool = False,
    repetition: list[str] | None = None,
) -> list[str]:
    """One line per violation, in the form the revision prompt lists them.

    `prose` are the deterministic prose findings and `repetition` those of
    `repetition_violations` (already worded). The judge's voice and prose findings are
    listed only with `voice_gate` (the voice score is calibrated)."""
    lines = [f'filler phrase the style profile forbids: "{p}"' for p in fillers]
    lines += [f'claim about the user with no source in the context: "{c}"' for c in claims]
    lines += [f"prose: {v}" for v in prose or []]
    lines += list(repetition or [])
    if verdict is not None:
        lines += [f"unsupported claim: {c}" for c in verdict.unsupported_claims]
        lines += [f"unsupported commitment: {c}" for c in verdict.unsupported_commitments]
        if voice_gate:
            if verdict.voice_match <= VOICE_FAIL_AT:
                mismatch = verdict.voice_mismatch.strip() or "does not read like the user"
                lines.append(f"voice: {mismatch}")
            if not verdict.prose_ok:
                lines += [f"prose: {issue}" for issue in verdict.prose_issues]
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
    # lines of `repetition_violations` (the draft restating the user's earlier mail in the
    # thread) before and after the revision
    repetition_before: int = 0
    repetition_after: int = 0
    # lines of `precedent_copy_violations` (the draft copying a precedent) before and after
    precedent_copy_before: int = 0
    precedent_copy_after: int = 0
    # the judge's voice and prose findings were allowed to drive revisions (calibrated)
    voice_gate: bool = False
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
    repetition: int = 0  # how many of `violations` are repetition findings
    precedent_copy: int = 0  # precedent-copy findings; counted, never a violation


def _check(
    output: DraftOutput,
    *,
    rubric_model: RubricModel | None,
    bundle: ContextBundle,
    band: Band | None,
    trigger: str,
    profile_md: str,
    voice_gate: bool = False,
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
    fillers = filler_violations(output.body, profile_md)
    prose = [
        v
        for v in prose_violations(output.body)
        # a placeholder with a question beside it is the sanctioned way to ask for a fact
        # only the user has; a revision cannot fill it in
        if not (v.startswith("placeholder") and output.questions)
        # already listed as a filler phrase
        and not any(f in v for f in fillers)
    ]
    repetition = repetition_violations(output.body, [a.text for a in bundle.already_said])
    # report-only: the user reuses his own templates, so copying a precedent is not a fault
    copies = precedent_copy_violations(output.body, bundle.precedents)
    violations = describe_violations(
        fillers,
        unresolved_claims(output),
        verdict,
        prose=prose,
        voice_gate=voice_gate,
        repetition=repetition,
    )
    closed = bundle.followup is not None and bundle.followup.closure is not None
    if not output.body.strip() and not closed:
        # An empty body is a silent failure, not a "no reply needed" signal: the schema has
        # no such field, and the replay cases are all messages the user did answer. The one
        # exception is a follow-up on a thread the counterpart closed: the prompt tells the
        # model to return an empty body and a question saying why.
        violations.insert(0, EMPTY_BODY)
    return _Check(violations, verdict, record, error, len(repetition), len(copies))


def revision_payload(payload: DraftPayload, body: str, violations: list[str]) -> DraftPayload:
    """The original payload with a `<revise>` block: the draft, each violation, the instruction."""
    listed = "\n".join(f"- {v}" for v in violations)
    repeated = any(v.startswith(REPEATS_LINE) or v == REPEATS_BODY_LINE for v in violations)
    extra = f" {REPEAT_INSTRUCTION}" if repeated else ""
    block = (
        f"\n<revise>\nYour draft body was:\n{body}\n\n"
        f"It has these problems:\n{listed}\n\n{REVISE_INSTRUCTION}{extra}\n</revise>\n"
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
    voice_trusted: bool | None = None,
    conn: psycopg.Connection | None = None,
) -> tuple[DraftOutput, SelfCheckRecord]:
    """Check `output`; when it has violations, ask `draft_model` to revise it (at most
    `max_revisions` times) and check the result again.

    Violations: filler phrases, deterministic prose findings, sentences repeating the user's
    earlier mail in the thread, user claims the model left
    unsourced but still wrote, and (with a rubric) the judge's unsupported claims and
    commitments. With `voice_trusted` the judge's voice and prose findings count too; None
    looks the calibration up once through `conn`, and without a `conn` is False. A rubric
    error is recorded and the deterministic checks carry on. A model error during a revision
    keeps the draft that was already there and is recorded in `revision_error`.
    """
    if voice_trusted is None:
        voice_trusted = False
        if conn is not None:
            from relay.evals.ratings import voice_trusted as lookup  # evals imports drafting

            voice_trusted = lookup(conn)
    kwargs: dict[str, Any] = {
        "rubric_model": rubric_model,
        "bundle": bundle,
        "band": band,
        "trigger": trigger_text,
        "profile_md": profile_md,
        "voice_gate": voice_trusted,
    }
    first = _check(output, **kwargs)
    record = SelfCheckRecord(
        prompt_version=payload.prompt_version,
        violations_before=first.violations,
        violations_after=first.violations,
        rubric_before=first.rubric,
        rubric_after=first.rubric,
        rubric_error=first.rubric_error,
        repetition_before=first.repetition,
        repetition_after=first.repetition,
        precedent_copy_before=first.precedent_copy,
        precedent_copy_after=first.precedent_copy,
        voice_gate=voice_trusted,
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
        record.repetition_after = state.repetition
        record.precedent_copy_after = state.precedent_copy
        record.verdict_after = state.verdict
        record.rubric_error = state.rubric_error or record.rubric_error
    return current, record
