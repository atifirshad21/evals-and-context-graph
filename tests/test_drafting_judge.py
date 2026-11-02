"""Edit classifier: diff generation, payload contents, verdict parsing (stub model)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pydantic
import pytest

from relay.drafting.context import gather
from relay.drafting.judge import EditVerdict, build_judge_payload, classify_edit, compute_diff
from relay.drafting.model import JUDGE_MODEL, AnthropicJudgeModel, DraftModelError
from test_drafting_support import StubJudge, seed_world

DRAFT = "Hi Alice,\n\nThursday works for me.\n\nPat"
FINAL = "Hi Alice,\n\nThursday at 3 works for me. Orion room?\n\nPat"


def test_diff_is_a_json_serialisable_list_of_unified_diff_lines():
    diff = compute_diff(DRAFT, FINAL)
    assert isinstance(diff, list) and all(isinstance(line, str) for line in diff)
    assert diff[:2] == ["--- draft", "+++ final"]
    assert "-Thursday works for me." in diff
    assert "+Thursday at 3 works for me. Orion room?" in diff
    assert " Pat" in diff  # context line kept
    json.dumps(diff)


def test_diff_is_empty_when_nothing_changed():
    assert compute_diff(DRAFT, DRAFT) == []


def test_classify_edit_prompts_with_both_texts_diff_and_context_items(conn):
    w = seed_world(conn)
    bundle = gather(conn, w.thread.id)
    stub = StubJudge()
    verdict = classify_edit(DRAFT, FINAL, bundle, stub)

    assert verdict == stub.verdict
    (payload,) = stub.calls
    assert "style_tone" in payload.system and "missing_context" in payload.system
    assert DRAFT in payload.user and FINAL in payload.user
    assert "-Thursday works for me." in payload.user  # the diff
    assert (
        "msg-3" in payload.user and "meeting-1: " in payload.user and "Q3 planning" in payload.user
    )
    assert payload.prompt_version == "edit-judge-v1"


def test_payload_marks_an_empty_diff(conn):
    w = seed_world(conn)
    bundle = gather(conn, w.thread.id)
    assert "(no line changes)" in build_judge_payload(DRAFT, DRAFT, bundle, []).user


def test_precedents_are_not_context_the_draft_could_have_used(conn):
    from uuid import uuid4

    from relay.drafting.precedents import Precedent
    from test_drafting_support import day

    w = seed_world(conn)
    bundle = gather(conn, w.thread.id)
    bundle.precedents = [
        Precedent(
            tag="prec-1",
            decision_id=uuid4(),
            decided_at=day(1),
            org_label="Other Co",
            opportunity_label=None,
            situation_text="recruiter, reply",
            they_wrote="x",
            agent_draft="a",
            atif_sent="s",
            change="c",
            outcome_text="no reply",
            worked=False,
        )  # fmt: skip
    ]
    assert "prec-1" in dict(bundle.items())  # the drafter saw it
    user = build_judge_payload(DRAFT, FINAL, bundle, []).user
    assert "prec-1" not in user and "Other Co" not in user
    assert "msg-3" in user  # everything else is still listed


def test_verdict_parsing():
    v = EditVerdict.model_validate_json(
        '{"category": "missing_context", "explanation": "Added the room.",'
        ' "missing_items": ["meeting room"]}'
    )
    assert v.category == "missing_context" and v.missing_items == ["meeting room"]
    assert EditVerdict(category="style_tone", explanation="Shorter.").missing_items == []
    with pytest.raises(pydantic.ValidationError):
        EditVerdict.model_validate_json('{"category": "rewrite", "explanation": "x"}')


class FakeClient:
    """Stands in for anthropic.Anthropic: records the parse() call."""

    def __init__(self, parsed=None, stop_reason="end_turn"):
        self.calls: list[dict] = []
        self.messages = SimpleNamespace(parse=self._parse)
        self._response = SimpleNamespace(parsed_output=parsed, stop_reason=stop_reason)

    def _parse(self, **kwargs):
        self.calls.append(kwargs)
        return self._response


def test_judge_model_calls_haiku_with_structured_output(conn):
    w = seed_world(conn)
    bundle = gather(conn, w.thread.id)
    verdict = EditVerdict(category="style_tone", explanation="Same facts.")
    client = FakeClient(verdict)
    model = AnthropicJudgeModel(client=client)

    assert classify_edit(DRAFT, FINAL, bundle, model) == verdict
    (call,) = client.calls
    assert call["model"] == JUDGE_MODEL == "claude-haiku-5-5"
    assert call["output_format"] is EditVerdict
    assert call["max_tokens"] == 4096
    assert "<draft>" in call["messages"][0]["content"]


def test_judge_model_without_parsed_output_is_a_model_error():
    model = AnthropicJudgeModel(client=FakeClient(None, stop_reason="refusal"))
    with pytest.raises(DraftModelError, match="refusal"):
        model.invoke(SimpleNamespace(system="s", user="u"))
