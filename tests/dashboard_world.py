"""A small seeded world for the dashboard tests (imported, not collected).

Dates are fixed around NOW (Wed 2026-10-21): weeks start Mon 2026-10-12 and Mon 2026-10-19.
The subject and addresses are sentinels the rendered page must never contain.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from helpers import at
from relay import repo
from relay.dashboard.store import insert_eval_run
from relay.models import (
    Account,
    Decision,
    Draft,
    Message,
    Outcome,
    Thread,
    TriageDecision,
    TriageMiss,
)

NOW = datetime(2026, 10, 21, 15, 0, tzinfo=UTC)
WK1, WK2 = "2026-10-12", "2026-10-19"
SUBJECT = "ZZ-secret-subject-budget"
ADDRESSES = ("me@example.test", "alice@example.test")
GAP_FREE_TEXT = "zz free text category from a model"


def seed_world(conn):
    account = repo.upsert_account(conn, Account(email=ADDRESSES[0], display_name="Me Myself"))
    thread = repo.upsert_thread(
        conn, Thread(account_id=account.id, provider_thread_id="t-1", subject=SUBJECT)
    )
    message = repo.upsert_message(
        conn,
        Message(
            thread_id=thread.id,
            account_id=account.id,
            provider_message_id="m-1",
            direction="inbound",
            from_email=ADDRESSES[1],
            to_emails=[ADDRESSES[0]],
            sent_at=at(WK1),
            body_text="ZZ body text",
        ),
    )

    def decide(when, predicted, label, category=None, source="inbox", feedback=None, kind="reply"):
        draft = repo.insert_draft(
            conn,
            Draft(
                thread_id=thread.id,
                kind=kind,
                body="ZZ draft body",
                predicted_decision=predicted,
                created_at=when,
            ),
        )
        decision = repo.insert_decision(
            conn,
            Decision(
                draft_id=draft.id,
                label=label,
                edit_category=category,
                source=source,
                feedback=feedback,
                created_at=when,
            ),
        )
        return draft, decision

    d1, _ = decide(at(WK1), "accept", "accept", source="backfill")
    d2, _ = decide(at(WK1, 1), "edit", "edit", "style_tone")
    d3, _ = decide(at(WK2), "rewrite", "edit", "style_tone")
    _, dec4 = decide(at(WK2, 1), "rewrite", "edit", "missing_context", source="backfill")
    decide(at(WK2, 1), None, "respond", feedback="answered in Gmail")
    decide(at(WK2, 2), "accept", "accept")
    decide(at(WK2, 2), "accept", "ignore", source="backfill")
    decide(at(WK1, 2), None, "ignore")  # inbox: an ignored reply
    decide(at(WK2, 3), None, "ignore", kind="followup")  # inbox: an ignored follow-up
    decide(at("2025-01-06"), None, "accept")  # outside the 12-week window

    for item, category, kind in (
        ("meeting time", "availability", "user_only"),
        ("zz fact", "prior_thread", "retrievable"),
        ("zz odd", GAP_FREE_TEXT, "other"),
    ):
        conn.execute(
            "insert into gap_labels (decision_id, item, category, kind) values (%s, %s, %s, %s)",
            (dec4.id, item, category, kind),
        )

    def triage(when, label, model):
        repo.insert_triage_decision(
            conn,
            TriageDecision(
                message_id=message.id,
                account_id=account.id,
                label=label,
                model=model,
                created_at=when,
            ),
        )

    day1, day2 = at("2026-10-20"), at("2026-10-21")
    for _ in range(3):
        triage(day1, "ignore", "rule:promo_label")
    triage(day1, "notify", "claude-haiku-5-5")
    triage(day1, "draft_reply", "claude-haiku-5-5")
    triage(day1, "draft_followup", "rule:silence")
    triage(day2, "draft_reply", "claude-haiku-5-5")
    triage(NOW - timedelta(days=40), "ignore", "rule:promo_label")  # outside 30 days
    repo.insert_triage_miss(
        conn, TriageMiss(message_id=message.id, detected_via="manual_reply", created_at=day1)
    )

    for draft, kind in ((d1, "replied"), (d2, "replied"), (d3, "no_reply_7d")):
        repo.insert_outcome(
            conn, Outcome(thread_id=thread.id, draft_id=draft.id, kind=kind, observed_at=NOW)
        )

    insert_eval_run(
        conn, "triage_eval", "rules-v4+prompt-v4", ADDRESSES[0],
        {"sample": "stratified", "limit": 500},
        {"precision": 1.0, "recall": 0.5, "missed": 52, "rules_share": 0.82},
    )  # fmt: skip
    insert_eval_run(
        conn, "triage_eval", "rules-v5+prompt-v4", ADDRESSES[0],
        {"sample": "stratified", "limit": 500},
        {"precision": 0.99, "recall": 0.67, "missed": 34, "rules_share": 0.75},
    )  # fmt: skip
    insert_eval_run(
        conn, "replay", "draft-v4", None,
        {"model": "claude-x", "effort": None, "source": None, "limit": 50},
        {"n": 20, "baseline_mean": 0.41, "candidate_mean": 0.52, "improved": 9, "regressed": 3},
    )  # fmt: skip
    return account, thread, message
