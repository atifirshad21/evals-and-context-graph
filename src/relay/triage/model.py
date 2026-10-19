"""Default triage model: Claude Haiku via the Anthropic SDK.

The client is built on first use, so importing this module (or the graph) never
needs an API key and tests that inject a stub never touch the network.
"""

from __future__ import annotations

from typing import Any

from relay.triage.prompts import PromptPayload, TriageOutput

TRIAGE_MODEL = "claude-haiku-5-5"


class TriageModelError(RuntimeError):
    """The model call finished without a usable structured answer."""


class AnthropicTriageModel:
    """`invoke(payload) -> TriageOutput` backed by `messages.parse` structured output."""

    def __init__(self, model: str = TRIAGE_MODEL, client: Any | None = None) -> None:
        self.model_name = model
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            import anthropic  # imported lazily: needs ANTHROPIC_API_KEY only when called

            self._client = anthropic.Anthropic()
        return self._client

    def invoke(self, payload: PromptPayload) -> TriageOutput:
        response = self.client.messages.parse(
            model=self.model_name,
            max_tokens=1024,
            system=payload.system,
            messages=[{"role": "user", "content": payload.user}],
            output_format=TriageOutput,
            # Classification: shallow reasoning is enough and keeps cost down.
            output_config={"effort": "low"},
        )
        if response.stop_reason == "refusal":
            raise TriageModelError("model refused to classify this message")
        if response.parsed_output is None:
            raise TriageModelError(f"no structured output (stop_reason={response.stop_reason})")
        return response.parsed_output
