"""Triage graph against a real (throwaway) Postgres with a scripted stub model."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import anthropic
import pydantic
import pytest

from relay import repo
from relay.models import Account, Decision, Draft, Message, Thread
from relay.triage.backfill import evaluate
from relay.triage.graph import build_graph, pending_message_ids, triage_message, triage_pending
from relay.triage.model import TRIAGE_MODEL, AnthropicTriageModel, TriageModelError
from relay.triage.prompts import PREFERENCES_NOTE, PROMPT_VERSION, PromptPayload, TriageOutput
from relay.triage.rules import RULES_VERSION

NOW = datetime.now(UTC)


def ago(days: float) -> datetime:
    return NOW - timedelta(days=days)


class StubModel:
    model_name = "stub-model"

    def __init__(
        self,
        label="draft_reply",
        reason="Alice asks a direct question.",
        fail=False,
        confidence=0.8,
    ):
        self.output = TriageOutput(label=label, reason=reason, confidence=confidence)
        self.fail = fail
        self.calls: list[PromptPayload] = []

    def invoke(self, payload):
        self.calls.append(payload)
        if self.fail:
            raise TriageModelError("boom")
        return self.output


def add_message(conn, account, thread_key, mid, direction, sent_at, **kw):
    thread = repo.upsert_thread(
        conn,
        Thread(
            account_id=account.id,
            provider_thread_id=thread_key,
            subject=kw.pop("subject", "Hello"),
        ),
    )
    defaults = {
        "from_email": "alice@example.test" if direction == "inbound" else account.email,
        "to_emails": [account.email] if direction == "inbound" else ["alice@example.test"],
        "body_text": f"body of {mid}",
        "labels": ["INBOX"],
    }
    return repo.upsert_message(
        conn,
        Message(
            thread_id=thread.id,
            account_id=account.id,
            provider_message_id=mid,
            direction=direction,
            sent_at=sent_at,
            **{**defaults, **kw},
        ),
    )


def make_known(conn, email):
    person = conn.execute("insert into people (name) values ('P') returning id").fetchone()[0]
    conn.execute("insert into person_emails (email, person_id) values (%s, %s)", (email, person))


@pytest.fixture
def account(conn):
    return repo.upsert_account(conn, Account(email="me@example.test"))


def decisions(conn):
    return conn.execute("select count(*) from triage_decisions").fetchone()[0]


def tell_the_agent(conn, account, thread_key, sender, text, label="ignore"):
    """A decision with user text on a thread whose other party is `sender`."""
    m = add_message(
        conn, account, thread_key, f"{thread_key}-m", "inbound", ago(20), from_email=sender
    )
    draft = repo.insert_draft(conn, Draft(thread_id=m.thread_id, kind="reply", body="b"))
    repo.insert_decision(conn, Decision(draft_id=draft.id, label=label, feedback=text))


def test_model_prompt_carries_preferences_only_when_there_are_some(conn, account):
    first = add_message(conn, account, "t1", "m1", "inbound", ago(2), subject="Question")
    stub = StubModel()
    triage_message(conn, first.id, model=stub)
    assert "user_preferences" not in stub.calls[0].user
    assert stub.calls[0].prompt_version == "triage-v4"

    tell_the_agent(conn, account, "t-old", "bob@example.test", "ignore: bob newsletters")
    tell_the_agent(conn, account, "t-old2", "alice@example.test", "ignore: alice jokes")
    tell_the_agent(conn, account, "t-rule", "carol@example.test", "never draft for carol")
    second = add_message(conn, account, "t2", "m2", "inbound", ago(1), subject="Another question")
    triage_message(conn, second.id, model=stub)
    user = stub.calls[1].user
    assert "What the user has told the agent" in user
    assert PREFERENCES_NOTE in user
    # instruction first, then the sender's own item (Alice wrote message 2), then the rest
    assert user.index("never draft for carol") < user.index("ignore: alice jokes")
    assert user.index("ignore: alice jokes") < user.index("ignore: bob newsletters")


def test_rules_only_decisions_never_look_up_preferences(conn, account):
    tell_the_agent(conn, account, "t-old", "bob@example.test", "ignore: bob")
    msg = add_message(conn, account, "t1", "m1", "inbound", ago(1), labels=["CATEGORY_PROMOTIONS"])
    stub = StubModel()
    triage_message(conn, msg.id, model=stub)
    assert stub.calls == []


def test_promo_message_never_reaches_model(conn, account):
    msg = add_message(
        conn, account, "t1", "m1", "inbound", ago(1), labels=["INBOX", "CATEGORY_PROMOTIONS"]
    )
    stub = StubModel()
    decision = triage_message(conn, msg.id, model=stub)
    assert stub.calls == []
    assert decision.label == "ignore"
    assert decision.model == "rule:promo_label"
    assert decision.id is not None
    assert decision.trajectory["rule"] == "rule:promo_label"
    assert decision.trajectory["messages_read"] == [str(msg.id)]
    assert "CATEGORY_PROMOTIONS" in decision.reason


def test_known_sender_with_promo_label_goes_to_model_and_the_override_is_traced(conn, account):
    make_known(conn, "alice@example.test")
    msg = add_message(
        conn,
        account,
        "t1",
        "m1",
        "inbound",
        ago(1),
        labels=["INBOX", "CATEGORY_PROMOTIONS"],
        subject="Role at Acme",
    )
    stub = StubModel()
    decision = triage_message(conn, msg.id, model=stub)
    assert len(stub.calls) == 1
    assert (decision.label, decision.model) == ("draft_reply", "stub-model")
    assert decision.prompt_version != RULES_VERSION
    assert decision.trajectory["rule"] is None
    assert decision.trajectory["gate"] == "known sender overrides bulk label"


def test_unknown_sender_with_promo_label_is_still_ignored_without_override_trace(conn, account):
    msg = add_message(conn, account, "t1", "m1", "inbound", ago(1), labels=["CATEGORY_PROMOTIONS"])
    decision = triage_message(conn, msg.id, model=StubModel())
    assert decision.model == "rule:promo_label"
    assert decision.trajectory["gate"] is None


def test_automated_sender_without_action_phrase_is_a_free_notify(conn, account):
    msg = add_message(
        conn,
        account,
        "t1",
        "m1",
        "inbound",
        ago(1),
        from_email="noreply@shop.test",
        subject="Your receipt",
        body_text="Thanks for your order.",
    )
    stub = StubModel()
    decision = triage_message(conn, msg.id, model=stub)
    assert stub.calls == []
    assert (decision.label, decision.model) == ("notify", "rule:automated_sender")
    assert decision.prompt_version == RULES_VERSION
    assert decision.trajectory["gate"] is None


def test_action_gate_sends_automated_mail_to_the_model_and_is_traced(conn, account):
    msg = add_message(
        conn,
        account,
        "t1",
        "m1",
        "inbound",
        ago(1),
        from_email="notifications@app.bamboohr.test",
        subject="Online Interview Request",
        body_text="Please pick a time.",
    )
    stub = StubModel(label="draft_reply", reason="Asks the user to pick an interview time.")
    decision = triage_message(conn, msg.id, model=stub)
    assert len(stub.calls) == 1
    assert "Sender is an automated address" in stub.calls[0].user
    assert decision.label == "draft_reply"
    assert decision.trajectory["rule"] is None
    assert decision.trajectory["gate"] == "interview"
    stored = conn.execute(
        "select trajectory->>'gate' from triage_decisions where id = %s", (decision.id,)
    ).fetchone()
    assert stored[0] == "interview"


def test_updates_interview_request_from_unknown_sender_goes_to_the_model(conn, account):
    msg = add_message(
        conn,
        account,
        "t1",
        "m1",
        "inbound",
        ago(1),
        from_email="hr@acme.test",
        labels=["INBOX", "CATEGORY_UPDATES"],
        subject="Online Interview Request from Acme",
        body_text="Please pick a time.",
    )
    stub = StubModel(label="draft_reply")
    decision = triage_message(conn, msg.id, model=stub)
    assert len(stub.calls) == 1
    assert decision.model == "stub-model"
    assert decision.trajectory["rule"] is None
    assert decision.trajectory["gate"] == "interview"
    assert "policy" not in decision.trajectory


def test_updates_without_action_phrase_from_unknown_sender_is_a_free_notify(conn, account):
    msg = add_message(
        conn,
        account,
        "t1",
        "m1",
        "inbound",
        ago(1),
        from_email="hr@acme.test",
        labels=["INBOX", "CATEGORY_UPDATES"],
        subject="Weekly digest",
        body_text="Your digest is ready.",
    )
    stub = StubModel()
    decision = triage_message(conn, msg.id, model=stub)
    assert stub.calls == []
    assert (decision.label, decision.model) == ("notify", "rule:updates_unknown_sender")


def test_gate_phrase_is_traced_when_a_later_rule_fires(conn, account):
    msg = add_message(
        conn,
        account,
        "t1",
        "m1",
        "inbound",
        ago(1),
        from_email="noreply@cal.test",
        subject="Invitation: Interview with Sam",
    )
    stub = StubModel()
    decision = triage_message(conn, msg.id, model=stub)
    assert stub.calls == []
    assert decision.model == "rule:calendar"
    assert decision.trajectory["gate"] == "interview"
    assert 'action phrase "interview"' in decision.reason


def test_known_person_reaches_model_and_is_recorded(conn, account):
    make_known(conn, "alice@example.test")
    first = add_message(conn, account, "t1", "m1", "inbound", ago(3))
    reply = add_message(conn, account, "t1", "m2", "outbound", ago(2))
    msg = add_message(conn, account, "t1", "m3", "inbound", ago(1), body_text="Can you send it?")
    stub = StubModel(label="draft_reply")

    decision = triage_message(conn, msg.id, model=stub)

    assert len(stub.calls) == 1
    assert "Can you send it?" in stub.calls[0].user
    assert "sender_is_known_person: true" in stub.calls[0].user
    assert "prior_user_messages_in_thread: 1" in stub.calls[0].user
    assert decision.label == "draft_reply"
    assert decision.model == "stub-model"
    assert decision.prompt_version == PROMPT_VERSION
    assert decision.confidence == pytest.approx(0.8)
    assert decision.reason == "Alice asks a direct question."
    traj = decision.trajectory
    assert traj["rule"] is None
    assert traj["messages_read"] == [str(first.id), str(reply.id), str(msg.id)]
    assert traj["ctx"] == {
        "sender_known": True,
        "prior_outbound_in_thread": 1,
        "thread_has_known_inbound": True,
    }
    stored = conn.execute(
        "select label, model, trajectory from triage_decisions where id = %s", (decision.id,)
    ).fetchone()
    assert stored[0] == "draft_reply" and stored[1] == "stub-model"
    assert stored[2]["messages_read"] == traj["messages_read"]


def test_sender_is_known_after_user_emailed_them_earlier(conn, account):
    add_message(conn, account, "t0", "m0", "outbound", ago(10), to_emails=["alice@example.test"])
    msg = add_message(conn, account, "t1", "m1", "inbound", ago(1))
    stub = StubModel()
    decision = triage_message(conn, msg.id, model=stub)
    assert decision.trajectory["ctx"]["sender_known"] is True


def test_outbound_after_the_message_does_not_make_sender_known(conn, account):
    msg = add_message(conn, account, "t1", "m1", "inbound", ago(10))
    add_message(conn, account, "t1", "m2", "outbound", ago(9), to_emails=["alice@example.test"])
    decision = triage_message(conn, msg.id, model=StubModel(), dry_run=True)
    assert decision.trajectory["ctx"]["sender_known"] is False
    assert decision.trajectory["ctx"]["prior_outbound_in_thread"] == 0


def test_reactions_do_not_count_as_prior_user_messages_or_make_a_sender_known(conn, account):
    # The user reacted with a thumbs-up to an earlier mail from alice; that is not a reply.
    add_message(
        conn,
        account,
        "t1",
        "m0",
        "outbound",
        ago(10),
        body_text="\U0001f44d\n\nAtif reacted via Gmail <https://www.google.com/gmail/about/>",
    )
    add_message(conn, account, "t1", "m1", "outbound", ago(9), body_text="\U0001f44d")
    msg = add_message(conn, account, "t1", "m2", "inbound", ago(1))
    decision = triage_message(conn, msg.id, model=StubModel(), dry_run=True)
    assert decision.trajectory["ctx"]["prior_outbound_in_thread"] == 0
    assert decision.trajectory["ctx"]["sender_known"] is False


def test_later_messages_in_thread_are_not_read(conn, account):
    msg = add_message(conn, account, "t1", "m1", "inbound", ago(10))
    later = add_message(conn, account, "t1", "m2", "outbound", ago(9), body_text="LATER-SECRET")
    stub = StubModel()
    decision = triage_message(conn, msg.id, model=stub, dry_run=True)
    assert "LATER-SECRET" not in stub.calls[0].user
    assert str(later.id) not in decision.trajectory["messages_read"]


def test_prompt_truncates_body_and_shows_last_five_thread_messages(conn, account):
    for i in range(7):
        add_message(conn, account, "t1", f"old{i}", "inbound", ago(20 - i), snippet=f"OLD-{i}")
    msg = add_message(conn, account, "t1", "new", "inbound", ago(1), body_text="x" * 5000)
    stub = StubModel()
    triage_message(conn, msg.id, model=stub, dry_run=True)
    user = stub.calls[0].user
    assert "x" * 4000 in user and "x" * 4001 not in user
    assert "[body truncated]" in user
    shown = [i for i in range(7) if f"OLD-{i}" in user]
    assert shown == [2, 3, 4, 5, 6]


def test_dry_run_inserts_nothing(conn, account):
    promo = add_message(conn, account, "t1", "m1", "inbound", ago(1), labels=["CATEGORY_SOCIAL"])
    plain = add_message(conn, account, "t2", "m2", "inbound", ago(1))
    stub = StubModel(label="notify")
    d1 = triage_message(conn, promo.id, model=stub, dry_run=True)
    d2 = triage_message(conn, plain.id, model=stub, dry_run=True)
    assert (d1.label, d2.label) == ("ignore", "notify")
    assert d1.id is None and d2.id is None
    assert decisions(conn) == 0


def test_outbound_message_is_never_triaged(conn, account):
    out = add_message(conn, account, "t1", "m1", "outbound", ago(1))
    with pytest.raises(ValueError, match="outbound"):
        triage_message(conn, out.id, model=StubModel())
    assert decisions(conn) == 0


def test_unknown_message_id_raises(conn, account):
    from uuid import uuid4

    with pytest.raises(ValueError, match="unknown message"):
        triage_message(conn, uuid4(), model=StubModel())


def test_triage_pending_skips_already_triaged_and_old_and_outbound(conn, account):
    done = add_message(conn, account, "t1", "done", "inbound", ago(1))
    todo = add_message(conn, account, "t2", "todo", "inbound", ago(2))
    promo = add_message(conn, account, "t3", "promo", "inbound", ago(3), labels=["CATEGORY_FORUMS"])
    add_message(conn, account, "t4", "old", "inbound", ago(30))
    add_message(conn, account, "t5", "sent", "outbound", ago(1))
    stub = StubModel(label="notify")

    triage_message(conn, done.id, model=stub)
    stub.calls.clear()

    results = triage_pending(conn, account.email, since_days=7, model=stub)
    assert {r.message_id for r in results} == {todo.id, promo.id}
    assert len(stub.calls) == 1  # promo handled by rules
    assert decisions(conn) == 3

    # Everything in the window is triaged now.
    assert triage_pending(conn, account.email, since_days=7, model=stub) == []
    assert decisions(conn) == 3


def test_triage_pending_dry_run_logs_nothing(conn, account):
    add_message(conn, account, "t1", "m1", "inbound", ago(1))
    results = triage_pending(conn, account.email, dry_run=True, model=StubModel())
    assert len(results) == 1 and results[0].id is None
    assert decisions(conn) == 0


def test_triage_pending_skips_messages_whose_model_call_fails(conn, account):
    add_message(conn, account, "t1", "m1", "inbound", ago(1))
    assert triage_pending(conn, account.email, model=StubModel(fail=True)) == []
    assert decisions(conn) == 0  # stays pending for the next run


def test_triage_pending_unknown_account(conn):
    with pytest.raises(ValueError, match="unknown account"):
        triage_pending(conn, "nobody@example.test", model=StubModel())


def test_default_model_is_lazy_and_needs_no_api_key(conn, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    build_graph(conn)  # must not construct a client
    assert AnthropicTriageModel()._client is None


class _FakeMessages:
    def __init__(self, response):
        self.response = response
        self.kwargs = None

    def parse(self, **kwargs):
        self.kwargs = kwargs
        return self.response


class _FakeClient:
    def __init__(self, response):
        self.messages = _FakeMessages(response)


class _Resp:
    def __init__(self, parsed, stop_reason="end_turn"):
        self.parsed_output = parsed
        self.stop_reason = stop_reason


def test_anthropic_model_uses_haiku_structured_output_without_network():
    out = TriageOutput(label="notify", reason="Receipt from the shop.", confidence=0.9)
    client = _FakeClient(_Resp(out))
    model = AnthropicTriageModel(client=client)
    result = model.invoke(PromptPayload(system="sys", user="usr"))
    assert result is out
    kw = client.messages.kwargs
    assert kw["model"] == TRIAGE_MODEL == "claude-haiku-5-5"
    assert kw["output_format"] is TriageOutput
    assert kw["max_tokens"] == 4096  # thinking tokens count against it
    assert kw["system"] == "sys"
    assert kw["messages"] == [{"role": "user", "content": "usr"}]
    assert model.model_name == "claude-haiku-5-5"


def test_anthropic_model_raises_on_refusal_or_missing_output():
    refused = AnthropicTriageModel(client=_FakeClient(_Resp(None, "refusal")))
    with pytest.raises(TriageModelError):
        refused.invoke(PromptPayload(system="s", user="u"))
    empty = AnthropicTriageModel(client=_FakeClient(_Resp(None, "max_tokens")))
    with pytest.raises(TriageModelError):
        empty.invoke(PromptPayload(system="s", user="u"))


def test_triage_output_cannot_be_draft_followup():
    with pytest.raises(ValueError):
        TriageOutput(label="draft_followup", reason="x", confidence=1.0)


def test_api_error_from_model_is_skipped_in_pending(conn, account):
    class Exploding:
        model_name = "x"

        def invoke(self, payload):
            raise anthropic.APIConnectionError(request=None)  # type: ignore[arg-type]

    add_message(conn, account, "t1", "m1", "inbound", ago(1))
    assert triage_pending(conn, account.email, model=Exploding()) == []


# --- arrival-time labels only -------------------------------------------------


def test_prompt_shows_only_arrival_time_labels(conn, account):
    msg = add_message(
        conn,
        account,
        "t1",
        "m1",
        "inbound",
        ago(1),
        labels=["INBOX", "CATEGORY_PERSONAL", "IMPORTANT", "STARRED", "Label_9", "UNREAD"],
    )
    stub = StubModel()
    triage_message(conn, msg.id, model=stub, dry_run=True)
    assert "Gmail labels: INBOX, CATEGORY_PERSONAL\n" in stub.calls[0].user
    for later in ("IMPORTANT", "STARRED", "Label_9", "UNREAD"):
        assert later not in stub.calls[0].user


# --- model failures: refusal, truncation, API errors --------------------------


class _ScriptedSDKMessages:
    """Stands in for `client.messages`: `parse` consults a per-call script."""

    def __init__(self, script):
        self.script = script  # callable(kwargs) -> response, or raises
        self.calls = 0

    def parse(self, **kwargs):
        self.calls += 1
        return self.script(kwargs)


class _ScriptedSDKClient:
    def __init__(self, script):
        self.messages = _ScriptedSDKMessages(script)


def _validation_error() -> pydantic.ValidationError:
    try:
        TriageOutput.model_validate_json("I can't help with that.")
    except pydantic.ValidationError as exc:
        return exc
    raise AssertionError("expected a ValidationError")


def _truncated_json_error() -> pydantic.ValidationError:
    try:
        TriageOutput.model_validate_json('{"label": "notify", "reason": "Receipt fr')
    except pydantic.ValidationError as exc:
        return exc
    raise AssertionError("expected a ValidationError")


def test_refusal_text_that_fails_validation_becomes_triage_model_error():
    def refuse(kwargs):
        raise _validation_error()

    model = AnthropicTriageModel(client=_ScriptedSDKClient(refuse))
    with pytest.raises(TriageModelError, match="refusal or truncated"):
        model.invoke(PromptPayload(system="s", user="u"))


def test_output_cut_off_at_max_tokens_becomes_triage_model_error():
    def truncated(kwargs):
        raise _truncated_json_error()

    model = AnthropicTriageModel(client=_ScriptedSDKClient(truncated))
    with pytest.raises(TriageModelError):
        model.invoke(PromptPayload(system="s", user="u"))


def test_sdk_api_errors_become_triage_model_error():
    def boom(kwargs):
        raise anthropic.APIConnectionError(request=None)  # type: ignore[arg-type]

    model = AnthropicTriageModel(client=_ScriptedSDKClient(boom))
    with pytest.raises(TriageModelError, match="APIConnectionError"):
        model.invoke(PromptPayload(system="s", user="u"))


def _refuses_marker(marker):
    """SDK script that refuses prompts containing `marker` and classifies the rest."""

    def script(kwargs):
        if marker in kwargs["messages"][0]["content"]:
            raise _validation_error()
        return _Resp(TriageOutput(label="notify", reason="Fine.", confidence=0.9))

    return script


def test_triage_pending_skips_a_refused_message_and_continues(conn, account):
    refused = add_message(conn, account, "t1", "m1", "inbound", ago(3), body_text="REFUSE-ME")
    ok = add_message(conn, account, "t2", "m2", "inbound", ago(2), body_text="fine")
    client = _ScriptedSDKClient(_refuses_marker("REFUSE-ME"))

    results = triage_pending(conn, account.email, model=AnthropicTriageModel(client=client))

    assert [r.message_id for r in results] == [ok.id]
    assert client.messages.calls == 2
    assert decisions(conn) == 1
    # The refused message stays pending for the next run.
    assert pending_message_ids(conn, account.email) == [refused.id]


def test_evaluate_skips_a_refused_message_and_continues(conn, account):
    add_message(conn, account, "t1", "m1", "inbound", ago(30), body_text="REFUSE-ME")
    add_message(conn, account, "t2", "m2", "inbound", ago(31), body_text="fine")
    client = _ScriptedSDKClient(_refuses_marker("REFUSE-ME"))

    report = evaluate(conn, account.email, model=AnthropicTriageModel(client=client))

    assert (report.total, report.errors) == (1, 1)
    assert client.messages.calls == 2


# --- API key handling ---------------------------------------------------------


class _Settings:
    def __init__(self, key):
        self.anthropic_api_key = key


def test_client_is_built_with_the_key_from_settings_not_the_environment(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("relay.triage.model.get_settings", lambda: _Settings("sk-from-dotenv"))
    seen = {}

    class FakeAnthropic:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(anthropic, "Anthropic", FakeAnthropic)
    client = AnthropicTriageModel().client
    assert isinstance(client, FakeAnthropic)
    assert seen == {"api_key": "sk-from-dotenv", "timeout": 90.0, "max_retries": 2}


@pytest.mark.parametrize("key", [None, ""])
def test_missing_api_key_raises_a_clear_triage_model_error(monkeypatch, key):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("relay.triage.model.get_settings", lambda: _Settings(key))
    with pytest.raises(TriageModelError, match="ANTHROPIC_API_KEY"):
        AnthropicTriageModel().invoke(PromptPayload(system="s", user="u"))


def test_missing_api_key_skips_messages_instead_of_crashing_the_run(conn, account, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("relay.triage.model.get_settings", lambda: _Settings(None))
    add_message(conn, account, "t1", "m1", "inbound", ago(1))
    assert triage_pending(conn, account.email, model=AnthropicTriageModel()) == []


# --- messages without sent_at -------------------------------------------------


def test_pending_includes_messages_with_null_sent_at_last(conn, account):
    dated = add_message(conn, account, "t1", "m1", "inbound", ago(1))
    undated = add_message(conn, account, "t2", "m2", "inbound", None)
    old = add_message(conn, account, "t3", "m3", "inbound", ago(30))
    assert old.id is not None
    assert pending_message_ids(conn, account.email, since_days=7) == [dated.id, undated.id]
    results = triage_pending(conn, account.email, since_days=7, model=StubModel(label="notify"))
    assert [r.message_id for r in results] == [dated.id, undated.id]


def known_sender_message(conn, account, mid="m1"):
    make_known(conn, "alice@example.test")
    return add_message(conn, account, "t1", mid, "inbound", ago(1), body_text="FYI, no rush.")


@pytest.mark.parametrize("confidence", [0.7, 0.6, 0.0])
def test_known_sender_low_confidence_notify_becomes_draft_reply(conn, account, confidence):
    msg = known_sender_message(conn, account)
    stub = StubModel(label="notify", reason="Looks like an FYI.", confidence=confidence)
    decision = triage_message(conn, msg.id, model=stub)
    assert decision.label == "draft_reply"
    assert decision.reason == (
        "Policy: low-confidence notify from a known sender, drafting instead. Looks like an FYI."
    )
    assert decision.model == "stub-model"
    assert decision.prompt_version == PROMPT_VERSION
    assert decision.confidence == pytest.approx(confidence)
    assert decision.trajectory["policy"] == {
        "rule": "known_sender_low_confidence_notify",
        "model_label": "notify",
        "model_confidence": pytest.approx(confidence),
        "threshold": 0.7,
    }
    stored = conn.execute(
        "select label, trajectory->'policy'->>'rule' from triage_decisions where id = %s",
        (decision.id,),
    ).fetchone()
    assert stored == ("draft_reply", "known_sender_low_confidence_notify")


def test_known_sender_notify_above_threshold_is_left_alone(conn, account):
    msg = known_sender_message(conn, account)
    stub = StubModel(label="notify", reason="Looks like an FYI.", confidence=0.71)
    decision = triage_message(conn, msg.id, model=stub)
    assert decision.label == "notify"
    assert decision.reason == "Looks like an FYI."
    assert "policy" not in decision.trajectory


def test_known_sender_policy_does_not_touch_ignore_or_draft_reply(conn, account):
    msg = known_sender_message(conn, account)
    for label in ("ignore", "draft_reply"):
        stub = StubModel(label=label, confidence=0.3)
        decision = triage_message(conn, msg.id, model=stub, dry_run=True)
        assert decision.label == label
        assert "policy" not in decision.trajectory


def test_unknown_sender_low_confidence_notify_is_left_alone(conn, account):
    msg = add_message(conn, account, "t1", "m1", "inbound", ago(1), body_text="FYI, no rush.")
    stub = StubModel(label="notify", confidence=0.3)
    decision = triage_message(conn, msg.id, model=stub)
    assert decision.label == "notify"
    assert "policy" not in decision.trajectory


def test_known_sender_draft_threshold_is_overridable(conn, account):
    msg = known_sender_message(conn, account)
    stub = StubModel(label="notify", confidence=0.8)
    default = build_graph(conn, stub)
    assert default.invoke({"message_id": msg.id, "dry_run": True})["decision"].label == "notify"
    swept = build_graph(conn, stub, known_sender_draft_threshold=0.9)
    decision = swept.invoke({"message_id": msg.id, "dry_run": True})["decision"]
    assert decision.label == "draft_reply"
    assert decision.trajectory["policy"]["threshold"] == 0.9
    strict = build_graph(
        conn, StubModel(label="notify", confidence=0.1), known_sender_draft_threshold=0.0
    )
    assert strict.invoke({"message_id": msg.id, "dry_run": True})["decision"].label == "notify"
