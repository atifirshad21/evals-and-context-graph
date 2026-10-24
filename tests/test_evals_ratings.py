"""Voice ratings and calibration: the table, the rating loop, Spearman, the trust gate, the CLI.

No test calls a model: the rubric is a stub that answers with a voice_match chosen per draft.
"""

from __future__ import annotations

import re

import psycopg
import pytest
from typer.testing import CliRunner

from relay import repo
from relay.dashboard import store
from relay.drafting.rubric import RUBRIC_PROMPT_VERSION, RubricError
from relay.evals import cli
from relay.evals import ratings as ratings_mod
from relay.evals.ratings import (
    calibration,
    heldout_pairs,
    insert_rating,
    list_ratings,
    spearman,
    unrated_drafts,
    voice_trusted,
)
from relay.models import Decision, Draft
from test_drafting_support import StubRubric, day, rubric_verdict, seed_world

ME = "me@example.test"
ALICE = "alice@example.test"
runner = CliRunner()


def make_draft(conn, w, body, *, created=3.5, source=None, final=None, label="edit"):
    draft = repo.insert_draft(
        conn,
        Draft(
            thread_id=w.thread.id, trigger_message_id=w.m3.id, kind="reply", body=body,
            predicted_decision="edit", prediction_confidence=0.5, created_at=day(created),
        ),
    )  # fmt: skip
    if source is not None:
        repo.insert_decision(
            conn,
            Decision(
                draft_id=draft.id,
                label=label,
                final_body=final,
                source=source,
                created_at=day(created + 0.1),
            ),
        )
    return draft


def judge_by_body(table: dict[str, int]):
    """A rubric that scores voice from a lookup keyed by the draft's body."""

    def verdict_for(payload):
        body = re.search(r"<draft[^>]*>\n(.*?)\n</draft>", payload.user, re.S).group(1)
        out = table[body]
        return out if isinstance(out, Exception) else rubric_verdict(voice_match=out)

    return StubRubric(verdict_for)


def rated_set(conn, pairs):
    """Draft per (user rating, judge voice_match); returns the judge's lookup table."""
    w = seed_world(conn)
    table = {}
    for i, (user, judge) in enumerate(pairs):
        d = make_draft(conn, w, f"draft-{i:02d}", created=3.5 + i / 100)
        insert_rating(conn, d.id, user)
        table[d.body] = judge
    return w, table


# --- the table ----------------------------------------------------------------------------


def test_ratings_table_is_append_only_and_checks_the_range(conn):
    w = seed_world(conn)
    d = make_draft(conn, w, "hello")
    rid = insert_rating(conn, d.id, 4, "  close  ")
    assert conn.execute("select rating, note, rater from draft_ratings").fetchall() == [
        (4, "close", "user")
    ]
    assert insert_rating(conn, d.id, 2) != rid  # a changed mind is a new row
    assert conn.execute("select note from draft_ratings where rating = 2").fetchone() == (None,)
    with pytest.raises(ValueError):
        insert_rating(conn, d.id, 6)
    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute("insert into draft_ratings (draft_id, rating) values (%s, 0)", (d.id,))
    with pytest.raises(psycopg.errors.RestrictViolation, match="append-only"):
        conn.execute("update draft_ratings set rating = 5")
    with pytest.raises(psycopg.errors.RestrictViolation, match="append-only"):
        conn.execute("delete from draft_ratings")
    assert (
        conn.execute(
            "select relrowsecurity from pg_class where relname = 'draft_ratings'"
        ).fetchone()[0]
        is True
    )


def test_eval_runs_accepts_the_calibration_kind(conn):
    run_id = store.insert_eval_run(conn, "calibration", "voice", ME, {"a": 1}, {"passed": True})
    assert conn.execute("select kind from eval_runs where id = %s", (run_id,)).fetchone() == (
        "calibration",
    )
    with pytest.raises(ValueError):
        store.insert_eval_run(conn, "nonsense", "x", None, {}, {})
    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute("insert into eval_runs (kind, name) values ('nonsense', 'x')")


# --- unrated_drafts -----------------------------------------------------------------------


def test_unrated_drafts_puts_live_first_newest_first_and_skips_rated(conn):
    w = seed_world(conn)
    old_live = make_draft(conn, w, "old live", created=3.1)
    new_live = make_draft(conn, w, "new live", created=3.6, source="inbox", final="what I sent")
    backfill = make_draft(conn, w, "backfilled", created=9, source="backfill", final="their reply")
    rated = make_draft(conn, w, "already rated", created=3.9)
    insert_rating(conn, rated.id, 3)

    got = unrated_drafts(conn, ME, 10)
    assert [g.draft_id for g in got] == [new_live.id, old_live.id, backfill.id]
    top = got[0]
    assert top.source == "inbox" and top.final_body == "what I sent"
    assert top.subject == "Planning sync" and top.counterpart == ALICE
    assert "Thursday at 3pm" in top.trigger and top.draft_body == "new live"
    assert got[1].final_body is None  # no decision yet: still shown, nothing sent
    assert got[2].source == "backfill"

    assert [g.draft_id for g in unrated_drafts(conn, ME, 10, include_backfill=False)] == [
        new_live.id,
        old_live.id,
    ]
    assert len(unrated_drafts(conn, ME, 1)) == 1
    assert unrated_drafts(conn, "someone-else@example.test", 10) == []


def test_the_trigger_text_is_stripped_of_quoted_history_and_cut(conn):
    w = seed_world(conn)
    conn.execute(
        "update messages set body_text = %s where id = %s",
        ("Short answer.\n\nOn Mon, Alice wrote:\n> old stuff\n", w.m3.id),
    )
    make_draft(conn, w, "d")
    (got,) = unrated_drafts(conn, ME, 5)
    assert got.trigger == "Short answer."
    conn.execute("update messages set body_text = %s where id = %s", ("x" * 3000, w.m3.id))
    (got,) = unrated_drafts(conn, ME, 5)
    assert len(got.trigger) < 1300 and got.trigger.endswith("[cut]")


# --- spearman and calibration -------------------------------------------------------------


def test_spearman_known_values():
    assert spearman([1, 2, 3, 4, 5], [2, 1, 3, 5, 4]) == pytest.approx(0.8)
    assert spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    # ties share the average rank: ranks 1, 2.5, 2.5, 4 against 1, 3.5, 2, 3.5 give 3.75 / 4.5
    assert spearman([1, 2, 2, 3], [1, 3, 2, 3]) == pytest.approx(3.75 / 4.5)
    assert spearman([3, 3, 3], [1, 2, 3]) is None  # constant side: undefined
    assert spearman([1], [1]) is None


def test_calibration_computes_the_agreement_on_a_small_hand_built_set(conn):
    _, table = rated_set(conn, [(1, 2), (2, 1), (3, 3), (4, 5), (5, 4)])
    report = calibration(conn, rubric_model=judge_by_body(table))
    assert report.n == 5 and report.rated == 5 and report.errors == 0
    assert report.spearman == pytest.approx(0.8)
    assert report.mean_abs_diff == pytest.approx(0.8)
    assert report.within_one == 1.0
    assert report.confusion == {
        "1": {"2": 1}, "2": {"1": 1}, "3": {"3": 1}, "4": {"5": 1}, "5": {"4": 1},
    }  # fmt: skip
    assert report.passed is False  # only 5 rated drafts
    text = report.as_text()
    assert "NOT trusted (needs n>=15, within-one>=0.7, spearman>=0.4)" in text
    assert "spearman" in text and "0.80" in text


def test_calibration_passes_with_enough_agreeing_ratings_and_stores_the_run(conn):
    pairs = [
        ((i % 5) + 1, min(5, max(1, (i % 5) + 1 + (1 if i % 4 == 0 else 0)))) for i in range(16)
    ]
    _, table = rated_set(conn, pairs)
    report = calibration(conn, rubric_model=judge_by_body(table), account_email=ME)
    assert report.n == 16 and report.within_one == 1.0 and report.spearman > 0.9
    assert report.passed is True and "voice dimension TRUSTED" in report.as_text()

    ((kind, name, email, config, metrics),) = conn.execute(
        "select kind, name, account_email, config, metrics from eval_runs"
    ).fetchall()
    assert (kind, email) == ("calibration", ME)
    assert config["rubric_prompt_version"] == RUBRIC_PROMPT_VERSION
    assert metrics["passed"] is True and metrics["n"] == 16
    assert metrics["spearman"] == pytest.approx(report.spearman)
    assert str(report.run_id)


def test_heldout_pairs_takes_every_third_in_rating_order_and_keeps_tied_order():
    rated_at = [5, 1, 1, 3, 2, 4]  # ratings 1 and 2 share a timestamp: their own order holds
    user = [10, 11, 12, 13, 14, 15]
    judged = [20, 21, 22, 23, 24, 25]
    # rating order: 1 (t=1), 2 (t=1), 4 (t=2), 3 (t=3), 5 (t=4), 0 (t=5); every third: 4, 0
    assert heldout_pairs(rated_at, user, judged) == [(14, 24), (10, 20)]
    assert heldout_pairs([1, 2], [1, 2], [1, 2]) == []


def test_calibration_reports_the_heldout_third_separately(conn):
    # 9 drafts, all rated in one transaction (same timestamp), so rating order is draft order:
    # the held-out third is drafts 3, 6 and 9, where the judge disagrees; the rest agree.
    pairs = [(1, 1), (2, 2), (3, 1), (4, 4), (5, 5), (1, 5), (2, 2), (3, 3), (4, 2)]
    _, table = rated_set(conn, pairs)
    report = calibration(conn, rubric_model=judge_by_body(table))
    assert report.n == 9 and report.heldout_n == 3
    assert report.heldout_spearman == pytest.approx(-0.5)  # (3,1), (1,5), (4,2)
    assert report.heldout_within_one == 0.0
    assert report.within_one == pytest.approx(6 / 9)
    metrics = report.metrics()
    assert metrics["heldout_n"] == 3 and metrics["heldout_within_one"] == 0.0
    assert metrics["heldout_spearman"] == pytest.approx(-0.5)
    assert "held-out (every 3rd rating by rating time): n=3, spearman -0.50, within one 0.00" in (
        report.as_text()
    )
    ((stored,),) = conn.execute("select metrics from eval_runs where kind = 'calibration'")
    assert stored["heldout_n"] == 3


def test_calibration_fails_when_the_judge_gives_no_signal(conn):
    # 15 drafts, the judge calls everything a 3: constant, so spearman is undefined
    _, table = rated_set(conn, [((i % 5) + 1, 3) for i in range(15)])
    flat = calibration(conn, rubric_model=judge_by_body(table))
    assert flat.n == 15 and flat.spearman is None and flat.passed is False


def test_calibration_rejects_a_judge_that_disagrees(fresh_db):
    from relay.db import run_migrations_on

    conn, _ = fresh_db
    run_migrations_on(conn)
    _, table = rated_set(conn, [((i % 5) + 1, 5 - (i % 5)) for i in range(15)])
    report = calibration(conn, rubric_model=judge_by_body(table))
    assert report.n == 15 and report.spearman == pytest.approx(-1.0)
    assert report.within_one < 0.7 and report.passed is False


def test_calibration_counts_rubric_errors_and_uses_the_latest_rating(conn):
    w = seed_world(conn)
    good = make_draft(conn, w, "good", created=3.5)
    broken = make_draft(conn, w, "broken", created=3.6)
    insert_rating(conn, good.id, 1)
    insert_rating(conn, good.id, 4)  # the later rating counts
    insert_rating(conn, broken.id, 2)
    report = calibration(
        conn, rubric_model=judge_by_body({"good": 5, "broken": RubricError("down")})
    )
    assert report.rated == 2 and report.n == 1 and report.errors == 1
    assert report.confusion == {"4": {"5": 1}}


def test_calibration_with_no_ratings_still_stores_a_failing_run(conn):
    seed_world(conn)
    report = calibration(conn, rubric_model=StubRubric())
    assert report.n == 0 and report.passed is False and report.spearman is None
    assert conn.execute("select count(*) from eval_runs where kind = 'calibration'").fetchone() == (
        1,
    )


# --- voice_trusted ------------------------------------------------------------------------


def record_run(conn, passed, version=RUBRIC_PROMPT_VERSION):
    store.insert_eval_run(
        conn, "calibration", "voice", None, {"rubric_prompt_version": version}, {"passed": passed}
    )


def test_voice_trusted_reads_the_latest_calibration(conn):
    assert voice_trusted(conn) is False  # never calibrated
    record_run(conn, True)
    assert voice_trusted(conn) is True
    record_run(conn, False)  # the newest run decides, even inside one transaction
    assert voice_trusted(conn) is False
    record_run(conn, True)
    assert voice_trusted(conn) is True
    store.insert_eval_run(conn, "replay", "x", None, {}, {"passed": False})  # other kinds ignored
    assert voice_trusted(conn) is True


def test_a_calibration_of_another_rubric_prompt_does_not_count(conn):
    record_run(conn, True, version="rubric-v1")
    assert voice_trusted(conn) is False


def test_the_env_override_wins_either_way(conn, monkeypatch):
    record_run(conn, True)
    monkeypatch.setenv("RELAY_VOICE_TRUST", "off")
    assert voice_trusted(conn) is False
    record_run(conn, False)
    monkeypatch.setenv("RELAY_VOICE_TRUST", "ON")
    assert voice_trusted(conn) is True
    monkeypatch.setenv("RELAY_VOICE_TRUST", "maybe")  # not on/off: fall back to the lookup
    assert voice_trusted(conn) is False


# --- the CLI ------------------------------------------------------------------------------


@pytest.fixture
def cli_db(fresh_db, monkeypatch):
    conn, url = fresh_db
    from relay.db import run_migrations_on

    run_migrations_on(conn)
    monkeypatch.setattr(cli.db, "connect", lambda: psycopg.connect(url, autocommit=True))
    return conn


def test_rate_stores_ratings_with_notes_and_skips_on_s(cli_db):
    w = seed_world(cli_db)
    first = make_draft(cli_db, w, "first draft", created=3.6, source="inbox", final="I sent this")
    second = make_draft(cli_db, w, "second draft", created=3.5)
    third = make_draft(cli_db, w, "third draft", created=3.4)
    result = runner.invoke(
        cli.app,
        ["rate", "--email", ME, "--n", "5"],
        input="4\nreads fine\n7\ns\n2\n\nq\n",
    )
    assert result.exit_code == 0, result.output
    out = result.output
    assert "1 of 3" in out and "2 of 3" in out and "3 of 3" in out
    assert "Planning sync" in out and ALICE in out
    assert "How about Thursday at 3pm" in out  # their message
    assert "first draft" in out and "I sent this" in out  # draft and what was actually sent
    assert "Does this read like you wrote it? 1-5 (s to skip, q to quit)" in out
    assert "Please answer" in out  # the 7 was refused
    rows = dict(
        cli_db.execute(
            "select d.body, r.rating from draft_ratings r join drafts d on d.id = r.draft_id"
        ).fetchall()
    )
    assert rows == {"first draft": 4, "third draft": 2}  # second was skipped; q ended it
    assert cli_db.execute("select note from draft_ratings where rating = 4").fetchone() == (
        "reads fine",
    )
    assert second.id and third.id and first.id


def test_rate_quits_without_storing_and_reports_when_nothing_is_left(cli_db):
    w = seed_world(cli_db)
    make_draft(cli_db, w, "only draft")
    result = runner.invoke(cli.app, ["rate", "--email", ME], input="q\n")
    assert result.exit_code == 0 and "Saved 0 ratings" in result.output
    assert cli_db.execute("select count(*) from draft_ratings").fetchone() == (0,)
    done = runner.invoke(cli.app, ["rate", "--email", "nobody@example.test"])
    assert done.exit_code == 0 and "No unrated drafts" in done.output


def test_rate_shows_backfill_drafts_only_with_the_flag(cli_db):
    w = seed_world(cli_db)
    make_draft(cli_db, w, "backfilled one", source="backfill", final="the real reply")
    without = runner.invoke(cli.app, ["rate", "--email", ME], input="q\n")
    assert "No unrated drafts" in without.output
    with_flag = runner.invoke(cli.app, ["rate", "--email", ME, "--include-backfill"], input="3\n\n")
    assert with_flag.exit_code == 0, with_flag.output
    assert "backfilled one" in with_flag.output and "the real reply" in with_flag.output
    assert cli_db.execute("select rating from draft_ratings").fetchall() == [(3,)]


def test_ratings_lists_what_was_stored(cli_db):
    result = runner.invoke(cli.app, ["ratings"])
    assert result.exit_code == 0 and "No ratings yet" in result.output
    w = seed_world(cli_db)
    d = make_draft(cli_db, w, "a draft")
    insert_rating(cli_db, d.id, 5, "spot on")
    result = runner.invoke(cli.app, ["ratings", "--email", ME])
    assert result.exit_code == 0, result.output
    assert "5" in result.output and "Planning sync" in result.output
    assert "spot on" in result.output and "1 rating" in result.output
    assert len(list_ratings(cli_db, "nobody@example.test")) == 0


def test_calibrate_prints_the_verdict_line(cli_db, monkeypatch):
    w = seed_world(cli_db)
    low = make_draft(cli_db, w, "low draft", created=3.5)
    high = make_draft(cli_db, w, "high draft", created=3.6)
    insert_rating(cli_db, low.id, 1)
    insert_rating(cli_db, high.id, 5)
    monkeypatch.setattr(
        cli, "AnthropicRubricModel", lambda: judge_by_body({"low draft": 1, "high draft": 5})
    )
    result = runner.invoke(cli.app, ["calibrate", "--email", ME])
    assert result.exit_code == 0, result.output
    assert "voice dimension NOT trusted (needs n>=15, within-one>=0.7, spearman>=0.4)" in (
        result.output
    )
    assert cli_db.execute(
        "select count(*) from eval_runs where kind = 'calibration'"
    ).fetchone() == (1,)

    monkeypatch.setattr(ratings_mod, "MIN_RATED", 2)  # the same agreement, with a lower bar
    result = runner.invoke(cli.app, ["calibrate"])
    assert result.exit_code == 0, result.output
    assert "voice dimension TRUSTED" in result.output


@pytest.mark.parametrize("command", ["rate", "ratings", "calibrate"])
def test_help_works(command):
    result = runner.invoke(cli.app, [command, "--help"])
    assert result.exit_code == 0 and "Usage" in result.output
