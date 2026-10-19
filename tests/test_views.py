from decimal import Decimal

from helpers import at
from relay import repo
from relay.models import Decision, Draft


def add(conn, thread, created_at, predicted, label, category=None):
    draft = repo.insert_draft(
        conn,
        Draft(
            thread_id=thread.id,
            kind="reply",
            body="draft",
            predicted_decision=predicted,
            created_at=created_at,
        ),
    )
    repo.insert_decision(
        conn,
        Decision(draft_id=draft.id, label=label, edit_category=category, created_at=created_at),
    )


def seed_four(conn, thread):
    wk1, wk2 = "2024-03-04", "2024-03-11"  # Mondays
    add(conn, thread, at(wk1), "accept", "accept")  # correct
    add(conn, thread, at(wk1, 2), "rewrite", "edit", "style_tone")  # wrong
    add(conn, thread, at(wk2), "rewrite", "edit", "missing_context")  # correct
    add(conn, thread, at(wk2, 3), "edit", "edit", "style_tone")  # correct


def test_accept_rate_weekly(conn, seed):
    _, thread, _ = seed
    seed_four(conn, thread)
    rows = conn.execute(
        "select week::text, decisions, accepted, accept_rate "
        "from v_accept_rate_weekly order by week"
    ).fetchall()
    assert rows == [
        ("2024-03-04", 2, 1, Decimal("0.5000")),
        ("2024-03-11", 2, 0, Decimal("0.0000")),
    ]


def test_prediction_accuracy(conn, seed):
    _, thread, _ = seed
    seed_four(conn, thread)
    rows = conn.execute(
        "select week::text, n, correct, accuracy from v_prediction_accuracy order by week"
    ).fetchall()
    assert rows == [
        ("2024-03-04", 2, 1, Decimal("0.5000")),
        ("2024-03-11", 2, 2, Decimal("1.0000")),
    ]


def test_prediction_accuracy_ignores_drafts_without_prediction_or_decision(conn, seed):
    _, thread, _ = seed
    seed_four(conn, thread)
    add(conn, thread, at("2024-03-11", 4), None, "ignore")  # no prediction
    repo.insert_draft(  # prediction but never decided
        conn,
        Draft(
            thread_id=thread.id,
            kind="reply",
            body="pending",
            predicted_decision="accept",
            created_at=at("2024-03-11", 5),
        ),
    )
    n, correct = conn.execute(
        "select n, correct from v_prediction_accuracy where week = '2024-03-11'"
    ).fetchone()
    assert (n, correct) == (2, 2)
    # ...but the prediction-less decision still counts toward the accept rate.
    (decisions,) = conn.execute(
        "select decisions from v_accept_rate_weekly where week = '2024-03-11'"
    ).fetchone()
    assert decisions == 3
