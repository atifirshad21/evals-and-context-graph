"""Triage eval: binary needs_reply ground truth, draft_reply precision/recall, missed replies."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from relay import repo
from relay.models import Account, Message, Thread
from relay.triage.backfill import (
    NEEDS_REPLY,
    NO_REPLY,
    EvalReport,
    build_labeled_set,
    evaluate,
    ground_truth,
)
from relay.triage.model import TriageModelError
from relay.triage.prompts import TriageOutput

NOW = datetime.now(UTC)


def ago(days: float) -> datetime:
    return NOW - timedelta(days=days)


class ScriptedModel:
    """Predicts by a marker found in the prompt text."""

    model_name = "scripted"

    def __init__(self, script):
        self.script = script
        self.calls = 0

    def invoke(self, payload):
        self.calls += 1
        for marker, label in self.script.items():
            if marker in payload.user:
                return TriageOutput(label=label, reason=f"saw {marker}", confidence=0.7)
        raise AssertionError("no scripted answer for payload")


def add(conn, account, thread_key, mid, direction, sent_at, **kw):
    thread = repo.upsert_thread(
        conn, Thread(account_id=account.id, provider_thread_id=thread_key, subject="S")
    )
    return repo.upsert_message(
        conn,
        Message(
            thread_id=thread.id,
            account_id=account.id,
            provider_message_id=mid,
            direction=direction,
            from_email=kw.pop("from_email", "alice@example.test")
            if direction == "inbound"
            else account.email,
            to_emails=[account.email],
            sent_at=sent_at,
            labels=kw.pop("labels", ["INBOX"]),
            body_text=kw.pop("body_text", mid),
            **kw,
        ),
    )


@pytest.fixture
def history(conn):
    account = repo.upsert_account(conn, Account(email="me@example.test"))
    ids = {}
    # A: user replied 2 days later -> needs_reply
    ids["A"] = add(conn, account, "ta", "A-in", "inbound", ago(30), body_text="MARK-A").id
    add(conn, account, "ta", "A-out", "outbound", ago(28))
    # B: promotions label, no reply -> no_reply (decided by rule:promo_label)
    ids["B"] = add(
        conn, account, "tb", "B-in", "inbound", ago(30), labels=["INBOX", "CATEGORY_PROMOTIONS"]
    ).id
    # C: plain mail, no reply -> no_reply
    ids["C"] = add(conn, account, "tc", "C-in", "inbound", ago(29), body_text="MARK-C").id
    # D: user replied 16 days later: outside the 14 day window -> no_reply
    ids["D"] = add(conn, account, "td", "D-in", "inbound", ago(40), body_text="MARK-D").id
    add(conn, account, "td", "D-out", "outbound", ago(24))
    # E: too recent to evaluate; F: outbound mail is never a case.
    add(conn, account, "te", "E-in", "inbound", ago(5), body_text="MARK-E")
    add(conn, account, "tf", "F-out", "outbound", ago(40))
    return account, ids


def test_ground_truth_is_binary():
    assert ground_truth(True) == NEEDS_REPLY == "needs_reply"
    assert ground_truth(False) == NO_REPLY == "no_reply"


def test_labeled_set_is_binary_and_promo_label_does_not_change_truth(conn, history):
    account, ids = history
    cases = {c.message_id: c.truth for c in build_labeled_set(conn, account.email)}
    assert cases == {
        ids["A"]: NEEDS_REPLY,
        ids["B"]: NO_REPLY,  # promo label is no longer its own ground-truth class
        ids["C"]: NO_REPLY,
        ids["D"]: NO_REPLY,
    }


def test_a_promo_message_the_user_replied_to_needs_a_reply(conn):
    account = repo.upsert_account(conn, Account(email="me@example.test"))
    promo = add(conn, account, "tp", "P-in", "inbound", ago(30), labels=["CATEGORY_PROMOTIONS"])
    add(conn, account, "tp", "P-out", "outbound", ago(29))
    cases = {c.message_id: c.truth for c in build_labeled_set(conn, account.email)}
    assert cases == {promo.id: NEEDS_REPLY}


def test_only_the_latest_inbound_before_the_reply_needs_a_reply(conn):
    account = repo.upsert_account(conn, Account(email="me@example.test"))
    first = add(conn, account, "tx", "X-in1", "inbound", ago(30))
    second = add(conn, account, "tx", "X-in2", "inbound", ago(29))
    add(conn, account, "tx", "X-out", "outbound", ago(28))
    cases = {c.message_id: c.truth for c in build_labeled_set(conn, account.email)}
    assert cases == {first.id: NO_REPLY, second.id: NEEDS_REPLY}


def test_labeled_set_limit_keeps_most_recent(conn, history):
    account, ids = history
    cases = build_labeled_set(conn, account.email, limit=2)
    assert len(cases) == 2
    assert cases[0].message_id == ids["C"]  # newest eligible message comes first
    assert ids["D"] not in {c.message_id for c in cases}  # oldest is cut


def test_evaluate_reports_binary_confusion_precision_recall_and_missed_replies(conn, history):
    account, _ = history
    # A needs a reply and is drafted (TP); C and D need none, C notified (TN), D drafted (FP).
    model = ScriptedModel({"MARK-A": "draft_reply", "MARK-C": "notify", "MARK-D": "draft_reply"})

    report = evaluate(conn, account.email, model=model)

    assert isinstance(report, EvalReport)
    assert report.total == 4 and report.errors == 0
    assert report.matrix == {
        NEEDS_REPLY: {"draft_reply": 1},
        NO_REPLY: {"ignore": 1, "notify": 1, "draft_reply": 1},
    }
    assert (report.true_positives, report.false_positives) == (1, 1)
    assert (report.true_negatives, report.missed_replies) == (2, 0)
    assert report.precision == pytest.approx(0.5)
    assert report.recall == pytest.approx(1.0)
    assert report.predicted_counts() == {"ignore": 1, "notify": 1, "draft_reply": 2}
    # B was decided by a rule; the other three needed the model.
    assert (report.by_rule, report.by_model) == (1, 3)
    assert report.rule_counts == {"rule:promo_label": 1}
    assert model.calls == 3
    assert report.rule_share == pytest.approx(0.25)
    assert report.model_share == pytest.approx(0.75)


def test_missed_replies_are_counted_and_broken_down_by_prediction(conn, history):
    account, _ = history
    model = ScriptedModel({"MARK-A": "notify", "MARK-": "notify"})  # A is missed
    report = evaluate(conn, account.email, model=model)
    assert report.missed_replies == 1
    assert report.missed_replies_by_label() == {"notify": 1}
    assert report.recall == 0.0
    assert report.precision is None  # nothing was drafted
    text = report.as_text()
    assert "MISSED REPLIES: 1" in text
    assert "predicted notify: 1" in text


def test_evaluate_is_dry_run_only(conn, history):
    account, _ = history
    evaluate(conn, account.email, model=ScriptedModel({"MARK-": "notify"}))
    assert conn.execute("select count(*) from triage_decisions").fetchone()[0] == 0


def test_evaluate_limit(conn, history):
    account, _ = history
    report = evaluate(conn, account.email, limit=1, model=ScriptedModel({"MARK-": "notify"}))
    assert report.total == 1


def test_evaluate_does_not_leak_the_users_later_reply(conn, history):
    account, _ = history
    seen = []

    class Spy(ScriptedModel):
        def invoke(self, payload):
            seen.append(payload.user)
            return super().invoke(payload)

    evaluate(conn, account.email, model=Spy({"MARK-": "notify"}))
    # Case A's reply ("A-out") exists in the database but must not be in any prompt.
    assert all("A-out" not in text and "D-out" not in text for text in seen)
    assert all("prior_user_messages_in_thread: 0" in text for text in seen)


def test_evaluate_does_not_leak_later_labels_into_the_prompt(conn):
    account = repo.upsert_account(conn, Account(email="me@example.test"))
    add(
        conn,
        account,
        "tl",
        "L-in",
        "inbound",
        ago(30),
        body_text="MARK-L",
        labels=["INBOX", "CATEGORY_PERSONAL", "IMPORTANT", "STARRED", "Label_77", "UNREAD"],
    )
    seen = []

    class Spy(ScriptedModel):
        def invoke(self, payload):
            seen.append(payload.user)
            return super().invoke(payload)

    evaluate(conn, account.email, model=Spy({"MARK-L": "notify"}))
    assert len(seen) == 1
    assert "Gmail labels: INBOX, CATEGORY_PERSONAL" in seen[0]
    for later in ("IMPORTANT", "STARRED", "Label_77", "UNREAD"):
        assert later not in seen[0]


def test_as_text_renders_binary_confusion_missed_replies_and_shares(conn, history):
    account, _ = history
    model = ScriptedModel({"MARK-A": "draft_reply", "MARK-C": "notify", "MARK-D": "draft_reply"})
    text = evaluate(conn, account.email, model=model).as_text()
    assert "Confusion matrix" in text
    assert "needs_reply" in text and "no_reply" in text
    assert "draft_reply precision: 0.50" in text
    assert "draft_reply recall:    1.00" in text
    assert "MISSED REPLIES: 0" in text
    assert "decided by rules: 1 (25%), by model: 3 (75%)" in text
    assert "rule:promo_label" in text
    assert "no ground truth for ignore vs notify" in text
    for label in ("ignore", "notify", "draft_reply"):
        assert label in text


def test_empty_report_is_safe():
    report = EvalReport()
    assert report.precision is None and report.recall is None
    assert report.missed_replies == 0
    assert "0 messages" in report.as_text()


REACTION = (
    "\U0001f44d\n\nAtif Irshad reacted via Gmail "
    "<https://www.google.com/gmail/about/?utm_source=emojireactionemail>"
)


# --- reactions are not replies ---------------------------------------------------


@pytest.mark.parametrize("body", [REACTION, "\U0001f44d"])
def test_a_reaction_is_not_a_reply_in_the_ground_truth(conn, body):
    account = repo.upsert_account(conn, Account(email="me@example.test"))
    reacted = add(conn, account, "tr", "R-in", "inbound", ago(30))
    add(conn, account, "tr", "R-out", "outbound", ago(29), body_text=body)
    answered = add(conn, account, "ts", "S-in", "inbound", ago(30))
    add(conn, account, "ts", "S-out", "outbound", ago(29), body_text="Thanks, will do.")
    cases = {c.message_id: c.truth for c in build_labeled_set(conn, account.email)}
    assert cases == {reacted.id: NO_REPLY, answered.id: NEEDS_REPLY}


def test_a_reaction_then_a_real_reply_still_labels_the_message_needs_reply(conn):
    account = repo.upsert_account(conn, Account(email="me@example.test"))
    msg = add(conn, account, "tr", "R-in", "inbound", ago(30))
    add(conn, account, "tr", "R-react", "outbound", ago(29), body_text=REACTION)
    add(conn, account, "tr", "R-real", "outbound", ago(28), body_text="Here is my answer.")
    assert [(c.message_id, c.truth) for c in build_labeled_set(conn, account.email)] == [
        (msg.id, NEEDS_REPLY)
    ]


# --- --rules-only ----------------------------------------------------------------


def test_rules_only_never_calls_the_model_and_counts_undecided(conn, history):
    account, _ = history
    model = ScriptedModel({"MARK-": "draft_reply"})

    report = evaluate(conn, account.email, model=model, rules_only=True)

    assert model.calls == 0
    assert report.total == 4 and report.errors == 0
    assert (report.by_rule, report.by_model, report.undecided) == (1, 0, 3)
    # A needed a reply; C and D did not. They are undecided, not predicted.
    assert report.undecided_by_truth == {NEEDS_REPLY: 1, NO_REPLY: 2}
    assert report.matrix == {NO_REPLY: {"ignore": 1}}
    text = report.as_text()
    assert "Rules-only" in text and "3 message(s) undecided" in text
    assert "decided by rules: 1 (25%), undecided: 3 (75%)" in text
    assert "undecided needs_reply: 1" in text and "undecided no_reply: 2" in text


def test_rules_only_works_with_no_model_object_at_all(conn, history, monkeypatch):
    account, _ = history
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    report = evaluate(conn, account.email, rules_only=True)
    assert report.undecided == 3 and report.errors == 0


# --- --model-only ----------------------------------------------------------------


def test_model_only_skips_rule_decided_messages_after_counting_them(conn, history):
    account, _ = history
    model = ScriptedModel({"MARK-A": "draft_reply", "MARK-C": "notify", "MARK-D": "draft_reply"})

    report = evaluate(conn, account.email, model=model, model_only=True)

    assert report.rule_skipped == 1  # B, decided by rule:promo_label
    assert report.total == 3 and report.by_model == 3 and report.by_rule == 0
    assert report.matrix == {
        NEEDS_REPLY: {"draft_reply": 1},
        NO_REPLY: {"notify": 1, "draft_reply": 1},
    }
    assert report.precision == pytest.approx(0.5) and report.recall == pytest.approx(1.0)
    text = report.as_text()
    assert "Model-only: 1 rule-decided message(s) skipped" in text
    assert "decided by model: 3" in text
    assert "decided by rules" not in text


def test_model_only_and_rules_only_are_mutually_exclusive(conn, history):
    account, _ = history
    with pytest.raises(ValueError, match="mutually exclusive"):
        evaluate(conn, account.email, rules_only=True, model_only=True)


# --- --repeats -------------------------------------------------------------------


class FlippingModel:
    """Returns a scripted sequence of labels per marker, one per call."""

    model_name = "flipping"

    def __init__(self, sequences):
        self.sequences = {marker: list(labels) for marker, labels in sequences.items()}
        self.calls = 0

    def invoke(self, payload):
        self.calls += 1
        for marker, labels in self.sequences.items():
            if marker in payload.user:
                label = labels.pop(0) if len(labels) > 1 else labels[0]
                return TriageOutput(label=label, reason="r", confidence=0.7)
        raise AssertionError("no scripted answer for payload")


def test_repeats_reports_stability_and_flipped_messages(conn, history):
    account, ids = history
    model = FlippingModel(
        {
            "MARK-A": ["draft_reply", "notify", "draft_reply"],  # flips
            "MARK-C": ["notify"],  # stable
            "MARK-D": ["ignore"],  # stable
        }
    )

    report = evaluate(conn, account.email, model=model, repeats=3)

    # Three model-decided messages x 3 calls; the rule-decided one is never repeated.
    assert model.calls == 9
    assert report.total == 4 and (report.by_rule, report.by_model) == (1, 3)
    assert report.stability_measured == 3
    assert report.stability == pytest.approx(2 / 3)
    assert len(report.flips) == 1
    flip = report.flips[0]
    assert flip.message_id == ids["A"] and flip.truth == NEEDS_REPLY
    assert flip.labels == ("draft_reply", "notify", "draft_reply")
    # The matrix uses the first call's label.
    assert report.count(NEEDS_REPLY, "draft_reply") == 1
    text = report.as_text()
    assert "Decision stability (3 model calls per model-decided message)" in text
    assert "stability: 0.67" in text and "2 of 3" in text
    assert "flipped: 1" in text
    assert str(ids["A"]) in text and "draft_reply x2, notify x1" in text


def test_repeats_with_a_steady_model_reports_full_stability(conn, history):
    account, _ = history
    model = ScriptedModel({"MARK-": "notify"})
    report = evaluate(conn, account.email, model=model, repeats=2)
    assert model.calls == 6
    assert report.stability == 1.0 and report.flips == []
    assert "flipped: 0" in report.as_text()


def test_single_run_report_has_no_stability_section(conn, history):
    account, _ = history
    report = evaluate(conn, account.email, model=ScriptedModel({"MARK-": "notify"}))
    assert report.stability is None
    assert "stability" not in report.as_text().lower()


def test_repeats_is_validated(conn, history):
    account, _ = history
    with pytest.raises(ValueError, match="at least 1"):
        evaluate(conn, account.email, repeats=0)
    with pytest.raises(ValueError, match="needs the model"):
        evaluate(conn, account.email, repeats=2, rules_only=True)


def test_a_model_error_on_a_repeat_skips_the_message(conn, history):
    account, _ = history

    class FailsOnSecondCallForA(ScriptedModel):
        a_calls = 0

        def invoke(self, payload):
            if "MARK-A" in payload.user:
                self.a_calls += 1
                if self.a_calls == 2:
                    raise TriageModelError("boom")
            return super().invoke(payload)

    report = evaluate(
        conn, account.email, model=FailsOnSecondCallForA({"MARK-": "notify"}), repeats=2
    )

    # A is dropped as an error rather than half counted; B, C, D are all in.
    assert report.errors == 1 and report.total == 3
    assert report.count(NEEDS_REPLY, "notify") == 0 and report.stability_measured == 2


# --- --sample --------------------------------------------------------------------


@pytest.fixture
def lopsided(conn):
    """Eight recent no_reply newsletters; two older replied-to messages."""
    account = repo.upsert_account(conn, Account(email="me@example.test"))
    ids = {"neg": [], "pos": []}
    for i in range(8):
        ids["neg"].append(add(conn, account, f"n{i}", f"N{i}-in", "inbound", ago(20 + i * 0.1)).id)
    for i in range(2):
        ids["pos"].append(add(conn, account, f"p{i}", f"P{i}-in", "inbound", ago(60 + i)).id)
        add(conn, account, f"p{i}", f"P{i}-out", "outbound", ago(59 + i), body_text="Sure thing.")
    return account, ids


def test_recent_sample_is_dominated_by_the_newest_messages(conn, lopsided):
    account, ids = lopsided
    cases = build_labeled_set(conn, account.email, limit=4)
    assert {c.truth for c in cases} == {NO_REPLY}
    assert {c.message_id for c in cases} <= set(ids["neg"])


def test_stratified_sample_takes_half_from_replied_messages(conn, lopsided):
    account, ids = lopsided
    cases = build_labeled_set(conn, account.email, limit=4, sample="stratified")
    assert len(cases) == 4
    assert [c.truth for c in cases].count(NEEDS_REPLY) == 2
    assert {c.message_id for c in cases if c.truth == NEEDS_REPLY} == set(ids["pos"])
    # The no_reply half is the newest of the no_reply messages.
    newest_neg = [c.message_id for c in build_labeled_set(conn, account.email, limit=2)]
    assert {c.message_id for c in cases if c.truth == NO_REPLY} == set(newest_neg)
    # Still newest first overall.
    sent = {r[0]: r[1] for r in conn.execute("select id, sent_at from messages").fetchall()}
    times = [sent[c.message_id] for c in cases]
    assert times == sorted(times, reverse=True)


def test_stratified_sample_fills_from_no_reply_when_positives_run_short(conn, lopsided):
    account, _ = lopsided
    cases = build_labeled_set(conn, account.email, limit=8, sample="stratified")
    assert len(cases) == 8
    assert [c.truth for c in cases].count(NEEDS_REPLY) == 2  # only two exist, not 4


def test_stratified_sample_fills_from_replied_when_no_reply_runs_short(conn):
    account = repo.upsert_account(conn, Account(email="me@example.test"))
    for i in range(3):
        add(conn, account, f"p{i}", f"P{i}-in", "inbound", ago(40 + i))
        add(conn, account, f"p{i}", f"P{i}-out", "outbound", ago(39 + i), body_text="On it.")
    add(conn, account, "n0", "N0-in", "inbound", ago(20))
    cases = build_labeled_set(conn, account.email, limit=4, sample="stratified")
    assert sorted(c.truth for c in cases) == [NEEDS_REPLY] * 3 + [NO_REPLY]


def test_unknown_sample_is_rejected(conn, history):
    account, _ = history
    with pytest.raises(ValueError, match="unknown sample"):
        build_labeled_set(conn, account.email, sample="random")


def test_report_header_says_which_sampling_was_used(conn, lopsided):
    account, _ = lopsided
    recent = evaluate(conn, account.email, limit=4, rules_only=True).as_text()
    strat = evaluate(conn, account.email, limit=4, sample="stratified", rules_only=True).as_text()
    assert "Sampling: recent (the newest 4 messages" in recent
    assert "Sampling: stratified (up to half of 4 messages" in strat
