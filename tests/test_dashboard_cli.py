"""Dashboard CLI, and the eval commands that now record their results."""

import threading
import urllib.request
from datetime import UTC, datetime, timedelta
from http.server import ThreadingHTTPServer
from uuid import UUID

import psycopg
import pytest
from typer.testing import CliRunner

from dashboard_world import SUBJECT, seed_world
from relay import repo
from relay.dashboard import cli as dashboard_cli
from relay.db import run_migrations_on
from relay.evals import cli as evals_cli
from relay.evals import replay as replay_mod
from relay.evals.replay import CaseResult, ReplayReport
from relay.models import Account, Message, Thread
from relay.triage import cli as triage_cli

runner = CliRunner()


@pytest.fixture
def db_url(fresh_db, monkeypatch):
    conn, url = fresh_db
    run_migrations_on(conn)
    monkeypatch.setattr("relay.db.connect", lambda: psycopg.connect(url, autocommit=True))
    return conn


def test_build_writes_a_file_and_prints_the_path(db_url, tmp_path):
    seed_world(db_url)
    out = tmp_path / "nested" / "dash.html"
    result = runner.invoke(dashboard_cli.app, ["build", "--out", str(out), "--weeks", "6"])
    assert result.exit_code == 0, result.output
    assert result.output.strip() == str(out)
    html = out.read_text()
    assert html.startswith("<!doctype html>") and "Relay eval dashboard" in html
    assert SUBJECT not in html and "example.test" not in html


def test_build_on_an_empty_database(db_url, tmp_path):
    out = tmp_path / "dash.html"
    result = runner.invoke(dashboard_cli.app, ["build", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert "no data yet" in out.read_text()


def test_serve_handler_rebuilds_on_each_get_without_caching(db_url):
    server = ThreadingHTTPServer(("127.0.0.1", 0), dashboard_cli.make_handler(4))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/"
        with urllib.request.urlopen(url, timeout=10) as resp:
            assert resp.status == 200
            assert resp.headers["Cache-Control"] == "no-store"
            assert "Relay eval dashboard" in resp.read().decode()
        seed_world(db_url)  # new data shows up on the next request
        with urllib.request.urlopen(url, timeout=10) as resp:
            assert "draft-v4" in resp.read().decode()
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(url + "other", timeout=10)
        assert err.value.code == 404
    finally:
        server.shutdown()
        server.server_close()


# --- triage eval records a row ------------------------------------------------------------


@pytest.fixture
def triage_world(db_url):
    account = repo.upsert_account(db_url, Account(email="me@example.test"))
    thread = repo.upsert_thread(
        db_url, Thread(account_id=account.id, provider_thread_id="t", subject="Big sale")
    )
    repo.upsert_message(
        db_url,
        Message(
            thread_id=thread.id,
            account_id=account.id,
            provider_message_id="m",
            direction="inbound",
            from_email="deals@shop.test",
            sent_at=datetime.now(UTC) - timedelta(days=20),
            labels=["CATEGORY_PROMOTIONS"],
        ),
    )
    return db_url


def test_triage_eval_records_one_row(triage_world):
    conn = triage_world
    args = ["eval", "--email", "me@example.test", "--limit", "5", "--sample", "stratified"]
    result = runner.invoke(triage_cli.app, args)
    assert result.exit_code == 0, result.output
    assert "Confusion matrix" in result.output
    ((kind, name, email, config, stats),) = conn.execute(
        "select kind, name, account_email, config, metrics from eval_runs"
    ).fetchall()
    assert kind == "triage_eval" and email == "me@example.test"
    from relay.triage.prompts import PROMPT_VERSION
    from relay.triage.rules import RULES_VERSION

    assert name == f"{RULES_VERSION}+{PROMPT_VERSION}"
    assert config["limit"] == 5 and config["sample"] == "stratified"
    assert config["rules_version"] == RULES_VERSION and config["prompt_version"] == PROMPT_VERSION
    assert set(config) >= {"limit", "sample", "rules_version", "prompt_version", "model"}
    assert set(stats) == {
        "precision", "recall", "drafted", "needs_reply", "no_reply", "missed",
        "missed_by_label", "rules_share", "model_share", "labels",
    }  # fmt: skip
    assert stats["rules_share"] == 1.0 and stats["labels"]["ignore"] == 1
    assert stats["precision"] is None and stats["drafted"] == 0
    # the recorded row feeds the dashboard
    from relay.dashboard import metrics

    (run,) = metrics.collect(conn)["triage_evals"]
    assert run["name"] == name and run["sample"] == "stratified" and run["rules_share"] == 1.0


def test_triage_eval_no_record(triage_world):
    result = runner.invoke(
        triage_cli.app, ["eval", "--email", "me@example.test", "--limit", "5", "--no-record"]
    )
    assert result.exit_code == 0, result.output
    assert triage_world.execute("select count(*) from eval_runs").fetchone() == (0,)


# --- replay records a row -----------------------------------------------------------------


@pytest.fixture
def replay_env(db_url, monkeypatch):
    def case(delta):
        return CaseResult(
            decision_id=UUID(int=1), draft_id=UUID(int=2), thread_id=UUID(int=3),
            subject="Budget review", label="edit", source="backfill",
            baseline_similarity=0.4, candidate_similarity=0.4 + delta,
            baseline_category="style_tone", candidate_category=None, missing_items=[],
            candidate_body="b", trajectory_mismatch=[], stored_trajectory={},
            replay_trajectory={}, as_of=datetime(2026, 10, 1, tzinfo=UTC),
        )  # fmt: skip

    def fake_replay(conn, **kw):
        report = ReplayReport(candidate=kw["candidate"], draft_model="claude-x", judge_model="j")
        report.cases += [case(0.3), case(0.0), case(-0.2)]
        return report

    monkeypatch.setattr(replay_mod, "replay", fake_replay)
    return db_url


def test_replay_records_one_row(replay_env):
    result = runner.invoke(
        evals_cli.app,
        ["replay", "--prompt-version", "draft-v9", "--effort", "low", "--limit", "7",
         "--source", "backfill"],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    ((kind, name, config, stats),) = replay_env.execute(
        "select kind, name, config, metrics from eval_runs"
    ).fetchall()
    assert (kind, name) == ("replay", "draft-v9")
    assert config == {
        "model": "claude-x",
        "effort": "low",
        "source": "backfill",
        "limit": 7,
        "precedent": "on",
    }
    assert set(stats) == {
        "n", "baseline_mean", "candidate_mean", "baseline_median", "candidate_median",
        "improved", "regressed", "unchanged", "asked", "asked_about_known_fact",
        "baseline_sendable_rate", "candidate_sendable_rate",
        "baseline_rubric_mean", "candidate_rubric_mean",
        "baseline_correctness_mean", "candidate_correctness_mean",
        "baseline_voice_mean", "candidate_voice_mean",
        "baseline_prose_ok_rate", "candidate_prose_ok_rate",
        "repetition_rate", "baseline_repetition_rate",
        "precedent_citation_rate", "worked_precedent_citation_rate",
        "mean_precedents_shown", "precedent_copy_rate",
        "cost_total", "cost_per_case", "cost_drafter", "cost_judges",
        "drafter_tokens_in", "drafter_tokens_out",
    }  # fmt: skip
    assert stats["n"] == 3 and stats["improved"] == 1 and stats["regressed"] == 1
    assert stats["unchanged"] == 1 and stats["asked"] == 0
    assert stats["baseline_mean"] == pytest.approx(0.4)
    assert stats["candidate_mean"] == pytest.approx(0.4 + 0.1 / 3)


def test_replay_no_record(replay_env):
    result = runner.invoke(evals_cli.app, ["replay", "--prompt-version", "draft-v9", "--no-record"])
    assert result.exit_code == 0, result.output
    assert replay_env.execute("select count(*) from eval_runs").fetchone() == (0,)
