"""Default drafting and judge models: Claude via the Anthropic SDK.

Clients are built on first use, so importing this module (or the graph) never
needs an API key and tests that inject stubs never touch the network.
"""

from __future__ import annotations

from typing import Any, ClassVar

import anthropic
import pydantic

from relay.drafting.facts import ExtractedFacts, FactsPayload
from relay.drafting.judge import EditVerdict, JudgePayload
from relay.drafting.prompts import DraftOutput, DraftPayload
from relay.triage.model import MODEL_MAX_RETRIES, MODEL_TIMEOUT_S, _api_key
from relay.usage import LEDGER

DRAFT_MODEL = "claude-sonnet-5-5"
JUDGE_MODEL = "claude-haiku-5-5"

# Thinking tokens count against max_tokens, so leave room for the answer after them.
MAX_TOKENS = 4096


class DraftModelError(RuntimeError):
    """A model call finished without a usable structured answer."""


class _StructuredModel:
    """`invoke(payload) -> output_type` backed by `messages.parse` structured output."""

    output_type: ClassVar[type[pydantic.BaseModel]]
    effort: ClassVar[str] = "medium"
    max_tokens: ClassVar[int] = MAX_TOKENS  # subclasses with long answers raise it
    # Seconds per attempt. The SDK default (10 min, 2 retries) let one stalled call block a
    # graph build for 15 minutes and would stall a watch cycle the same way.
    timeout_s: ClassVar[float] = MODEL_TIMEOUT_S

    def __init__(self, model: str, client: Any | None = None) -> None:
        self.model_name = model
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            api_key = _api_key()
            if not api_key:
                raise DraftModelError(
                    "ANTHROPIC_API_KEY is not set: add it to .env or the environment"
                )
            self._client = anthropic.Anthropic(
                api_key=api_key, timeout=self.timeout_s, max_retries=MODEL_MAX_RETRIES
            )
        return self._client

    def _parse(self, system: str, user: str) -> Any:
        try:
            response = self.client.messages.parse(
                model=self.model_name,
                max_tokens=self.max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_format=self.output_type,
                output_config={"effort": self.effort},
            )
        except pydantic.ValidationError as exc:
            # `messages.parse` validates while it builds the response, so a refusal
            # or JSON cut off at max_tokens raises here, before stop_reason can be read.
            raise DraftModelError(
                "model output was not valid structured JSON (refusal or truncated output)"
            ) from exc
        except anthropic.APIError as exc:
            raise DraftModelError(f"Anthropic API error: {type(exc).__name__}: {exc}") from exc
        LEDGER.record(self.model_name, getattr(response, "usage", None))
        if response.parsed_output is None:
            raise DraftModelError(f"no structured output (stop_reason={response.stop_reason})")
        return response.parsed_output


class AnthropicDraftModel(_StructuredModel):
    """Writes the draft and predicts accept / edit / rewrite."""

    output_type = DraftOutput
    effort = "medium"

    def __init__(self, model: str = DRAFT_MODEL, client: Any | None = None) -> None:
        super().__init__(model, client)

    def invoke(self, payload: DraftPayload) -> DraftOutput:
        return self._parse(payload.system, payload.user)


class AnthropicJudgeModel(_StructuredModel):
    """Classifies a human edit as style_tone or missing_context."""

    output_type = EditVerdict
    effort = "low"

    def __init__(self, model: str = JUDGE_MODEL, client: Any | None = None) -> None:
        super().__init__(model, client)

    def invoke(self, payload: JudgePayload) -> EditVerdict:
        return self._parse(payload.system, payload.user)


class AnthropicFactsModel(_StructuredModel):
    """Pulls the facts about the user out of what they wrote into a draft or a note."""

    output_type = ExtractedFacts
    effort = "low"

    def __init__(self, model: str = JUDGE_MODEL, client: Any | None = None) -> None:
        super().__init__(model, client)

    def invoke(self, payload: FactsPayload) -> ExtractedFacts:
        return self._parse(payload.system, payload.user)
