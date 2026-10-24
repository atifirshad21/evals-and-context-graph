"""UsageLedger arithmetic and the `_parse` hook. No network."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from relay.drafting.model import AnthropicDraftModel, AnthropicJudgeModel
from relay.usage import LEDGER, PRICES_PER_MTOK, UsageLedger
from test_drafting_model import OUTPUT, PAYLOAD, client_with


def usage(i=0, o=0, write=0, read=0):
    return SimpleNamespace(
        input_tokens=i,
        output_tokens=o,
        cache_creation_input_tokens=write,
        cache_read_input_tokens=read,
    )


@pytest.fixture(autouse=True)
def clean_ledger():
    LEDGER.reset()
    yield
    LEDGER.reset()


def test_price_table_is_the_agreed_one():
    assert PRICES_PER_MTOK == {
        "claude-opus-5-5": (4.00, 20.00, 0.20),
        "claude-sonnet-5-5": (2.00, 10.00, 0.20),
        "claude-haiku-5-5": (0.10, 0.50, 0.01),
    }


def test_cost_arithmetic_with_cache_tokens():
    ledger = UsageLedger()
    ledger.record("claude-opus-5-5", usage(i=1_000_000, o=100_000, write=200_000, read=500_000))
    ledger.record("claude-opus-5-5", usage(i=1_000_000))
    # input 2M * 4 + output 0.1M * 20 + cache write 0.2M * 4 * 1.25 + cache read 0.5M * 0.2
    assert ledger.cost("claude-opus-5-5") == pytest.approx(8 + 2 + 1 + 0.1)
    row = ledger.snapshot()["models"]["claude-opus-5-5"]
    assert row["calls"] == 2 and row["input_tokens"] == 2_000_000
    assert row["cache_write_tokens"] == 200_000 and row["cache_read_tokens"] == 500_000
    assert ledger.total_cost() == pytest.approx(11.1) and not ledger.has_unknown


def test_unknown_model_has_no_cost_and_is_flagged():
    ledger = UsageLedger()
    ledger.record("claude-sonnet-5-5", usage(i=1_000_000))
    ledger.record("mystery-model", usage(i=5_000_000, o=5_000_000))
    assert ledger.cost("mystery-model") is None and ledger.cost("never-seen") is None
    assert ledger.total_cost() == pytest.approx(2.0)  # known models only
    assert ledger.has_unknown
    snap = ledger.snapshot()
    assert (
        snap["unknown_models"] == ["mystery-model"]
        and snap["models"]["mystery-model"]["cost"] is None
    )
    json.dumps(snap)  # serialisable


def test_record_never_raises_and_skips_missing_usage():
    ledger = UsageLedger()
    ledger.record("claude-sonnet-5-5", None)
    ledger.record("claude-sonnet-5-5", object())  # no token attributes: counts as zeros
    ledger.record("claude-sonnet-5-5", SimpleNamespace(input_tokens=None, output_tokens="x"))
    assert ledger.counters("claude-sonnet-5-5")["input_tokens"] == 0
    assert ledger.models() == ["claude-sonnet-5-5"] and ledger.cost("claude-sonnet-5-5") == 0.0


def test_track_resets_on_entry():
    ledger = UsageLedger()
    ledger.record("claude-haiku-5-5", usage(i=10))
    with ledger.track() as tracked:
        assert tracked is ledger and ledger.models() == []
        ledger.record("claude-haiku-5-5", usage(o=3))
    assert ledger.counters("claude-haiku-5-5")["output_tokens"] == 3  # readable after the block
    ledger.reset()
    assert ledger.snapshot()["models"] == {} and ledger.total_cost() == 0


def test_parse_records_usage_per_model_name():
    ok = SimpleNamespace(
        parsed_output=OUTPUT, stop_reason="end_turn", usage=usage(i=120, o=30, read=7)
    )
    AnthropicDraftModel(client=client_with(result=ok)).invoke(PAYLOAD)
    AnthropicDraftModel("claude-opus-5-5", client=client_with(result=ok)).invoke(PAYLOAD)
    assert LEDGER.counters("claude-sonnet-5-5") == {
        "calls": 1,
        "input_tokens": 120,
        "output_tokens": 30,
        "cache_write_tokens": 0,
        "cache_read_tokens": 7,
    }
    assert LEDGER.counters("claude-opus-5-5")["calls"] == 1


def test_parse_without_usage_still_returns_the_answer():
    no_usage = SimpleNamespace(parsed_output=OUTPUT, stop_reason="end_turn")
    assert AnthropicJudgeModel(client=client_with(result=no_usage)).invoke(PAYLOAD) == OUTPUT
    assert LEDGER.models() == []
