"""Default triage model: Claude Haiku via the Anthropic SDK.

The client is built on first use, so importing this module (or the graph) never
needs an API key and tests that inject a stub never touch the network.
"""

from __future__ import annotations

import os
from typing import Any

import anthropic
import pydantic

from relay.settings import get_settings
from relay.triage.prompts import PromptPayload, TriageOutput

TRIAGE_MODEL = "claude-haiku-5-5"

# Thinking tokens count against max_tokens, so this must leave room for the
# short structured answer after the model has reasoned.
MAX_TOKENS = 4096


# Seconds per attempt for every model client in the repo (the SDK default is 10 minutes).
MODEL_TIMEOUT_S = 90.0
MODEL_MAX_RETRIES = 2


class TriageModelError(RuntimeError):
    """The model call finished without a usable structured answer."""


def _api_key() -> str | None:
    """Key from Settings (which reads `.env`; pydantic-settings does not export it
    to `os.environ`), falling back to the plain environment variable."""
    try:
        key = get_settings().anthropic_api_key
    except pydantic.ValidationError:  # other required settings (DATABASE_URL) missing
        key = None
    return key or os.environ.get("ANTHROPIC_API_KEY") or None


class AnthropicTriageModel:
    """`invoke(payload) -> TriageOutput` backed by `messages.parse` structured output."""

    def __init__(self, model: str = TRIAGE_MODEL, client: Any | None = None) -> None:
        self.model_name = model
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            api_key = _api_key()
            if not api_key:
                raise TriageModelError(
                    "ANTHROPIC_API_KEY is not set: add it to .env or the environment"
                )
            self._client = anthropic.Anthropic(
                api_key=api_key, timeout=MODEL_TIMEOUT_S, max_retries=MODEL_MAX_RETRIES
            )
        return self._client

    def invoke(self, payload: PromptPayload) -> TriageOutput:
        try:
            response = self.client.messages.parse(
                model=self.model_name,
                max_tokens=MAX_TOKENS,
                system=payload.system,
                messages=[{"role": "user", "content": payload.user}],
                output_format=TriageOutput,
                # Classification: shallow reasoning is enough and keeps cost down.
                output_config={"effort": "low"},
            )
        except pydantic.ValidationError as exc:
            # `messages.parse` validates the text while it builds the response, so a
            # refusal message or JSON cut off at max_tokens raises here, before any
            # stop_reason could be read.
            raise TriageModelError(
                "model output was not valid structured JSON (refusal or truncated output)"
            ) from exc
        except anthropic.APIError as exc:
            raise TriageModelError(f"Anthropic API error: {type(exc).__name__}: {exc}") from exc
        if response.parsed_output is None:
            # A response with no text block at all (e.g. an empty refusal).
            raise TriageModelError(f"no structured output (stop_reason={response.stop_reason})")
        return response.parsed_output
