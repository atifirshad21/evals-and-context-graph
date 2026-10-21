import json
from uuid import UUID

import psycopg
import pytest

from dashboard_world import GAP_FREE_TEXT, NOW, SUBJECT, WK1, WK2, seed_world
from relay.dashboard import metrics
from relay.dashboard.store import insert_eval_run

KEYS = {
    "weeks", "totals", "decisions_weekly", "edit_categories", "prediction", "gaps",
    "triage_daily", "triage_evals", "replays", "outcomes", "inbox_weekly", "inbox_ratio",
}  # fmt: skip


def test_eval_runs_is_append_only_and_checks_kind(conn):
    assert "0007_eval_runs" in [r[0] for r in conn.execute("select version from schema_migrations")]
    run_id = insert_eval_run(conn, "replay", "p", None, {}, {})
    for statement in (
        "update eval_runs set name = 'x'",
        "delete from eval_runs",
        "truncate eval_runs",
    ):
        with pytest.raises(psycopg.errors.RestrictViolation, match="append-only"):
            conn.execute(statement)
    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute("insert into eval_runs (kind, name) values ('nope', 'x')")
    assert conn.execute("select id from eval_runs").fetchall() == [(run_id,)]


def test_insert_eval_run_round_trip(conn):
    config = {"limit": 5, "sample": "recent", "model": None}
    stats = {"precision": 0.5, "recall": None, "labels": {"ignore": 3}}
    run_id = insert_eval_run(conn, "triage_eval", "v5+v4", "me@example.test", config, stats)
    assert isinstance(run_id, UUID)
    row = conn.execute(
        "select kind, name, account_email, config, metrics, created_at from eval_runs"
    ).fetchone()
    assert row[:5] == ("triage_eval", "v5+v4", "me@example.test", config, stats)
    assert row[5] is not None
    with pytest.raises(ValueError):
        insert_eval_run(conn, "other", "x", None, {}, {})


def test_collect_keys_and_json_serialisable(conn):
    seed_world(conn)
    data = metrics.collect(conn, weeks=12, now=NOW)
    assert set(data) == KEYS
    json.dumps(data)  # no Decimal / datetime / UUID leaks


def test_collect_never_contains_seeded_content(conn):
    seed_world(conn)
    text = json.dumps(metrics.collect(conn, weeks=12, now=NOW))
    for secret in (SUBJECT, "example.test", "ZZ body", "ZZ draft", GAP_FREE_TEXT, "meeting time"):
        assert secret not in text


def test_totals(conn):
    seed_world(conn)
    totals = metrics.collect(conn, now=NOW)["totals"]
    assert totals == {
        "messages": 1, "threads": 1, "triage_decisions": 8, "decisions": 10, "drafts": 10,
        "outcomes": 3, "cards_resolved_in_gmail": 1,
    }  # fmt: skip


def test_decisions_weekly_counts_sources_and_rate(conn):
    seed_world(conn)
    weekly = metrics.collect(conn, weeks=12, now=NOW)["decisions_weekly"]
    assert len(weekly) == 12
    assert weekly[-1]["week"] == WK2 and weekly[-2]["week"] == WK1
    assert weekly[0]["week"] == "2026-08-03"
    w1, w2 = weekly[-2], weekly[-1]
    assert w1["counts"] == {"accept": 1, "edit": 1, "respond": 0, "ignore": 1}
    assert w1["by_source"]["backfill"]["accept"] == 1 and w1["by_source"]["inbox"]["edit"] == 1
    assert w1["accept_rate"] == 0.5
    assert w2["counts"] == {"accept": 1, "edit": 2, "respond": 1, "ignore": 2}
    assert w2["by_source"]["backfill"] == {"accept": 0, "edit": 1, "respond": 0, "ignore": 1}
    assert w2["accept_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert weekly[0]["accept_rate"] is None  # an empty week has no rate
    assert sum(w["counts"]["accept"] for w in weekly) == 2  # the 2025 decision is outside


def test_inbox_weekly_splits_ignores_by_kind_and_skips_backfill(conn):
    seed_world(conn)
    data = metrics.collect(conn, weeks=12, now=NOW)
    inbox = data["inbox_weekly"]
    assert len(inbox) == 12 and [w["week"] for w in inbox] == [
        w["week"] for w in data["decisions_weekly"]
    ]
    w1, w2 = inbox[-2], inbox[-1]
    assert w1 == {
        "week": WK1,
        "accept": 0,
        "edit": 1,
        "respond": 0,
        "ignore_reply": 1,
        "ignore_followup": 0,
    }  # fmt: skip  (the WK1 accept is backfill)
    assert w2 == {
        "week": WK2,
        "accept": 1,
        "edit": 1,
        "respond": 1,
        "ignore_reply": 0,
        "ignore_followup": 1,
    }  # fmt: skip  (the WK2 backfill edit and ignore are excluded)
    assert all(not any(v for k, v in w.items() if k != "week") for w in inbox[:-2])
    assert data["inbox_ratio"] == 2.0  # 2 ignores per 1 accept


def test_inbox_ratio_uses_last_four_weeks_and_is_none_without_accepts(conn):
    seed_world(conn)
    # a one-week window sees WK2 only: 1 ignore, 1 accept
    assert metrics.collect(conn, weeks=1, now=NOW)["inbox_ratio"] == 1.0
    assert metrics.inbox_ratio_for([]) is None
    weekly = [{"accept": 0, "ignore_reply": 3, "ignore_followup": 1}] * 4
    assert metrics.inbox_ratio_for(weekly) is None
    old = {"accept": 9, "ignore_reply": 0, "ignore_followup": 0}  # older than 4 weeks: ignored
    recent = [{"accept": 1, "ignore_reply": 1, "ignore_followup": 2}] * 4
    assert metrics.inbox_ratio_for([old, *recent]) == 3.0


def test_inbox_ratio_none_when_no_accepts(conn):
    assert metrics.collect(conn, now=NOW)["inbox_ratio"] is None


def test_window_shrinks_with_weeks(conn):
    seed_world(conn)
    weekly = metrics.collect(conn, weeks=1, now=NOW)["decisions_weekly"]
    assert [w["week"] for w in weekly] == [WK2]
    with pytest.raises(ValueError):
        metrics.collect(conn, weeks=0, now=NOW)


def test_edit_categories(conn):
    seed_world(conn)
    cats = metrics.collect(conn, now=NOW)["edit_categories"]
    assert cats["overall"] == {"style_tone": 2, "missing_context": 1}
    by_week = {w["week"]: w for w in cats["weekly"]}
    assert by_week[WK1]["style_tone"] == 1 and by_week[WK1]["missing_context"] == 0
    assert by_week[WK2]["style_tone"] == 1 and by_week[WK2]["missing_context"] == 1


def test_prediction_matches_the_view_mapping(conn):
    seed_world(conn)
    p = metrics.collect(conn, now=NOW)["prediction"]
    assert p["overall"] == {"n": 6, "correct": 4, "accuracy": pytest.approx(0.6667, abs=1e-4)}
    accept = p["by_class"]["accept"]
    assert (accept["right"], accept["total"]) == (2, 3)
    assert accept["accuracy"] == pytest.approx(0.6667, abs=1e-4)
    assert p["by_class"]["edit"]["right"] == 1 and p["by_class"]["edit"]["total"] == 1
    assert p["by_class"]["rewrite"]["right"] == 1 and p["by_class"]["rewrite"]["total"] == 2
    weekly = {w["week"]: w for w in p["weekly"]}
    assert (weekly[WK1]["n"], weekly[WK1]["correct"], weekly[WK1]["accuracy"]) == (2, 2, 1.0)
    assert (weekly[WK2]["n"], weekly[WK2]["correct"], weekly[WK2]["accuracy"]) == (4, 2, 0.5)
    view = conn.execute("select sum(n), sum(correct) from v_prediction_accuracy").fetchone()
    assert (p["overall"]["n"], p["overall"]["correct"]) == tuple(int(v) for v in view)


def test_gaps_fold_free_text_categories_into_other(conn):
    seed_world(conn)
    gaps = metrics.collect(conn, now=NOW)["gaps"]
    assert gaps["total"] == 3
    assert gaps["by_kind"] == {"user_only": 1, "retrievable": 1, "other": 1}
    assert gaps["by_category"] == {"availability": 1, "other": 1, "prior_thread": 1}
    assert gaps["user_only_share"] == pytest.approx(0.3333, abs=1e-4)


def test_triage_daily(conn):
    seed_world(conn)
    daily = metrics.collect(conn, now=NOW)["triage_daily"]
    assert len(daily) == 30 and daily[-1]["day"] == "2026-10-21"
    assert daily[0]["day"] == "2026-09-22"
    by_day = {d["day"]: d for d in daily}
    d20, d21 = by_day["2026-10-20"], by_day["2026-10-21"]
    assert d20["labels"] == {"ignore": 3, "notify": 1, "draft_reply": 1, "draft_followup": 1}
    assert (d20["total"], d20["rules"], d20["model"], d20["misses"]) == (6, 4, 2, 1)
    assert d20["rules_share"] == pytest.approx(0.6667, abs=1e-4)
    assert (d21["total"], d21["rules"], d21["rules_share"], d21["misses"]) == (1, 0, 0.0, 0)
    assert sum(d["total"] for d in daily) == 7  # the 40-day-old decision is outside
    assert by_day["2026-10-01"]["rules_share"] is None


def test_eval_histories(conn):
    seed_world(conn)
    data = metrics.collect(conn, now=NOW)
    first, second = data["triage_evals"]
    assert [first["name"], second["name"]] == ["rules-v4+prompt-v4", "rules-v5+prompt-v4"]
    assert (second["sample"], second["mode"], second["precision"], second["recall"]) == (
        "stratified", "full", 0.99, 0.67,
    )  # fmt: skip
    assert (second["missed"], second["rules_share"]) == (34, 0.75)
    (replay,) = data["replays"]
    assert replay["name"] == "draft-v4" and replay["model"] == "claude-x"
    assert (replay["baseline_mean"], replay["candidate_mean"]) == (0.41, 0.52)
    assert (replay["improved"], replay["regressed"]) == (9, 3)


def test_outcomes(conn):
    seed_world(conn)
    o = metrics.collect(conn, now=NOW)["outcomes"]
    assert o["by_label"]["accept"] == {"replied": 1, "linked": 1, "rate": 1.0}
    assert o["by_label"]["edit"] == {"replied": 1, "linked": 2, "rate": 0.5}
    assert o["by_edit_category"] == {"style_tone": {"replied": 1, "linked": 2, "rate": 0.5}}
    assert o["kinds"] == {"replied": 2, "meeting_booked": 0, "no_reply_7d": 1, "no_reply_14d": 0}


def test_empty_database(conn):
    data = metrics.collect(conn, weeks=4, now=NOW)
    assert set(data) == KEYS
    assert all(v == 0 for v in data["totals"].values())
    assert len(data["decisions_weekly"]) == 4 and len(data["triage_daily"]) == 30
    assert data["prediction"]["overall"]["accuracy"] is None
    assert data["gaps"]["total"] == 0 and data["gaps"]["user_only_share"] is None
    assert data["triage_evals"] == [] and data["replays"] == []
    assert data["outcomes"]["by_label"] == {}
