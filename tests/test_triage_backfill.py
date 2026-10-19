"""Triage eval: ground-truth labels, confusion matrix and cost signal."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from relay import repo
from relay.models import Account, Message, Thread
from relay.triage.backfill import EvalReport, build_labeled_set, evaluate, ground_truth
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
    # A: user replied 2 days later -> draft_reply
    ids["A"] = add(conn, account, "ta", "A-in", "inbound", ago(30), body_text="MARK-A").id
    add(conn, account, "ta", "A-out", "outbound", ago(28))
    # B: promotions label, no reply -> ignore (decided by a rule)
    ids["B"] = add(
        conn, account, "tb", "B-in", "inbound", ago(30), labels=["INBOX", "CATEGORY_PROMOTIONS"]
    ).id
    # C: plain mail, no reply -> notify
    ids["C"] = add(conn, account, "tc", "C-in", "inbound", ago(29), body_text="MARK-C").id
    # D: user replied 16 days later: outside the 14 day window -> notify
    ids["D"] = add(conn, account, "td", "D-in", "inbound", ago(40), body_text="MARK-D").id
    add(conn, account, "td", "D-out", "outbound", ago(24))
    # E: too recent to evaluate; F: outbound mail is never a case.
    add(conn, account, "te", "E-in", "inbound", ago(5), body_text="MARK-E")
    add(conn, account, "tf", "F-out", "outbound", ago(40))
    return account, ids


def test_ground_truth_rules():
    assert ground_truth(True, ["CATEGORY_PROMOTIONS"]) == "draft_reply"
    assert ground_truth(False, ["INBOX", "CATEGORY_SOCIAL"]) == "ignore"
    assert ground_truth(False, ["CATEGORY_FORUMS"]) == "ignore"
    assert ground_truth(False, ["INBOX"]) == "notify"
    assert ground_truth(False, None) == "notify"


def test_labeled_set_has_the_three_ground_truth_cases(conn, history):
    account, ids = history
    cases = {c.message_id: c.truth for c in build_labeled_set(conn, account.email)}
    assert cases == {
        ids["A"]: "draft_reply",
        ids["B"]: "ignore",
        ids["C"]: "notify",
        ids["D"]: "notify",
    }


def test_labeled_set_limit_keeps_most_recent(conn, history):
    account, ids = history
    cases = build_labeled_set(conn, account.email, limit=2)
    assert len(cases) == 2
    assert cases[0].message_id == ids["C"]  # newest eligible message comes first
    assert ids["D"] not in {c.message_id for c in cases}  # oldest is cut


def test_evaluate_builds_confusion_matrix_and_cost_signal(conn, history):
    account, _ = history
    model = ScriptedModel({"MARK-A": "draft_reply", "MARK-C": "notify", "MARK-D": "draft_reply"})

    report = evaluate(conn, account.email, model=model)

    assert isinstance(report, EvalReport)
    assert report.total == 4 and report.errors == 0
    assert report.matrix == {
        "draft_reply": {"draft_reply": 1},
        "ignore": {"ignore": 1},
        "notify": {"notify": 1, "draft_reply": 1},
    }
    # B was decided by a rule; the other three needed the model.
    assert (report.by_rule, report.by_model) == (1, 3)
    assert model.calls == 3
    assert report.rule_share == pytest.approx(0.25)
    assert report.model_share == pytest.approx(0.75)
    assert report.precision("draft_reply") == pytest.approx(0.5)
    assert report.recall("draft_reply") == pytest.approx(1.0)
    assert report.precision("notify") == pytest.approx(1.0)
    assert report.recall("notify") == pytest.approx(0.5)
    assert report.precision("ignore") == report.recall("ignore") == 1.0
    assert report.accuracy == pytest.approx(0.75)
    assert report.support("notify") == 2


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


def test_as_text_renders_matrix_and_shares(conn, history):
    account, _ = history
    model = ScriptedModel({"MARK-A": "draft_reply", "MARK-C": "notify", "MARK-D": "draft_reply"})
    text = evaluate(conn, account.email, model=model).as_text()
    assert "Confusion matrix" in text
    assert "precision" in text and "recall" in text
    assert "decided by rules: 1 (25%), by model: 3 (75%)" in text
    for label in ("ignore", "notify", "draft_reply"):
        assert label in text


def test_empty_report_is_safe():
    report = EvalReport()
    assert report.precision("notify") is None and report.accuracy is None
    assert "0 messages" in report.as_text()
