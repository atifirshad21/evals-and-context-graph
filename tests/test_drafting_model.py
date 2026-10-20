"""AnthropicDraftModel / AnthropicJudgeModel: lazy client, error mapping. No network."""

from __future__ import annotations

from types import SimpleNamespace

import anthropic
import pydantic
import pytest

from relay.drafting.model import (
    DRAFT_MODEL,
    MAX_TOKENS,
    AnthropicDraftModel,
    AnthropicJudgeModel,
    DraftModelError,
)
from relay.drafting.prompts import DraftOutput, DraftPayload

PAYLOAD = DraftPayload(system="sys", user="usr")
OUTPUT = DraftOutput(
    body="b", rationale="r", context_used=["msg-1"], predicted_decision="accept",
    prediction_confidence=0.9,
)  # fmt: skip


class FakeMessages:
    def __init__(self, result=None, raises=None):
        self.result, self.raises, self.calls = result, raises, []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        if self.raises:
            raise self.raises
        return self.result


def client_with(**kw):
    return SimpleNamespace(messages=FakeMessages(**kw))


def validation_error() -> pydantic.ValidationError:
    try:
        DraftOutput.model_validate({"body": "only"})
    except pydantic.ValidationError as exc:
        return exc
    raise AssertionError("expected a ValidationError")


def test_draft_model_sends_a_structured_sonnet_request():
    client = client_with(result=SimpleNamespace(parsed_output=OUTPUT, stop_reason="end_turn"))
    out = AnthropicDraftModel(client=client).invoke(PAYLOAD)
    assert out == OUTPUT
    (call,) = client.messages.calls
    assert call["model"] == DRAFT_MODEL == "claude-sonnet-5-5"
    assert call["max_tokens"] == MAX_TOKENS == 4096
    assert call["output_format"] is DraftOutput
    assert call["system"] == "sys"
    assert call["messages"] == [{"role": "user", "content": "usr"}]


@pytest.mark.parametrize("model_cls", [AnthropicDraftModel, AnthropicJudgeModel])
def test_validation_errors_become_draft_model_errors(model_cls):
    model = model_cls(client=client_with(raises=validation_error()))
    with pytest.raises(DraftModelError, match="not valid structured JSON"):
        model.invoke(PAYLOAD)


@pytest.mark.parametrize("model_cls", [AnthropicDraftModel, AnthropicJudgeModel])
def test_api_errors_become_draft_model_errors(model_cls):
    err = anthropic.APIConnectionError(request=None)  # type: ignore[arg-type]
    model = model_cls(client=client_with(raises=err))
    with pytest.raises(DraftModelError, match="APIConnectionError"):
        model.invoke(PAYLOAD)


def test_a_response_with_no_parsed_output_is_an_error():
    client = client_with(result=SimpleNamespace(parsed_output=None, stop_reason="refusal"))
    with pytest.raises(DraftModelError, match="stop_reason=refusal"):
        AnthropicDraftModel(client=client).invoke(PAYLOAD)


def test_importing_needs_no_api_key_or_database(tmp_path):
    """A clean interpreter, no .env, no ANTHROPIC_API_KEY, no DATABASE_URL."""
    import os
    import subprocess
    import sys

    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "DATABASE_URL")}
    code = "import relay.drafting.graph, relay.drafting.model, relay.drafting.cli; print('ok')"
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"


def test_constructing_the_models_builds_no_client(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("relay.drafting.model._api_key", lambda: None)
    draft, judge = AnthropicDraftModel(), AnthropicJudgeModel()
    assert draft._client is None and judge._client is None
    assert draft.model_name == "claude-sonnet-5-5" and judge.model_name == "claude-haiku-5-5"
    with pytest.raises(DraftModelError, match="ANTHROPIC_API_KEY is not set"):
        _ = draft.client


def test_building_the_graph_with_default_models_needs_no_api_key(conn, monkeypatch):
    monkeypatch.setattr("relay.drafting.model._api_key", lambda: None)
    from relay.drafting.graph import build_graph

    assert build_graph(conn) is not None  # models are only built on first use


def test_the_langgraph_entry_point_is_a_zero_arg_factory(conn, monkeypatch):
    from relay.drafting import graph as graph_module

    monkeypatch.setattr(graph_module, "_default_graph", lambda: "compiled")
    assert graph_module.graph() == "compiled"
    import inspect

    assert not inspect.signature(graph_module.graph).parameters
