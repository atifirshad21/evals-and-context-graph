"""`relay graph` commands and the watch step."""

from __future__ import annotations

from datetime import timedelta

import pytest
from typer.testing import CliRunner

from graph_world import RAE, acme_world, vandelay_world
from relay import watch
from relay.cli import app as root_app
from relay.graph import cli as graph_cli
from relay.graph.link import OpportunityChoice, build, link_recent_threads
from test_drafting_support import T0, day
from test_triage_followups import _Borrowed
from test_watch_run_once import FakeHttp, isolated  # noqa: F401  (autouse stubs)

runner = CliRunner()
WIDE = "5000"  # --since-days wide enough for fixed 2026 dates


@pytest.fixture
def borrowed(conn, monkeypatch):
    monkeypatch.setattr(graph_cli.db, "connect", lambda: _Borrowed(conn))
    return conn


def counts(conn):
    return tuple(
        conn.execute(f"select count(*) from {t}").fetchone()[0]
        for t in ("graph_nodes", "graph_edges")
    )


def test_graph_help_lists_the_three_commands():
    result = runner.invoke(root_app, ["graph", "--help"])
    assert result.exit_code == 0, result.output
    for command in ("build", "show", "stats"):
        assert command in result.output


def test_build_dry_run_writes_nothing(borrowed):
    acme_world(borrowed)
    result = runner.invoke(
        graph_cli.app, ["build", "--dry-run", "--no-model", "--since-days", WIDE]
    )
    assert result.exit_code == 0, result.output
    assert counts(borrowed) == (0, 0)
    assert "threads linked=4" in result.output and "closures=1" in result.output
    assert "dry run, nothing written" in result.output


def test_build_writes_and_honours_the_mailbox(borrowed):
    w = acme_world(borrowed)
    result = runner.invoke(
        graph_cli.app, ["build", "--no-model", "--email", w.me2.email, "--since-days", WIDE]
    )
    assert result.exit_code == 0, result.output
    assert "threads linked=1" in result.output
    assert counts(borrowed)[0] == 2  # one organization, one opportunity


def test_build_uses_the_model_unless_told_not_to(borrowed, monkeypatch):
    w = vandelay_world(borrowed)

    class Stub:
        model_name = "stub-cli"
        calls = 0

        def invoke(self, payload):
            Stub.calls += 1
            return OpportunityChoice(
                opportunity_key="vandelay|application|expert operations", reason="r"
            )

    monkeypatch.setattr(graph_cli, "make_opportunity_model", lambda: Stub())
    result = runner.invoke(graph_cli.app, ["build", "--since-days", WIDE])
    assert result.exit_code == 0, result.output
    assert Stub.calls == 1 and "model_calls=1" in result.output
    assert w.t3  # the reminder thread is the one that asked


def test_no_model_never_builds_one(borrowed, monkeypatch):
    vandelay_world(borrowed)

    def boom():
        raise AssertionError("no model wanted")

    monkeypatch.setattr(graph_cli, "make_opportunity_model", boom)
    result = runner.invoke(graph_cli.app, ["build", "--no-model", "--since-days", WIDE])
    assert result.exit_code == 0, result.output
    assert "model_calls=0" in result.output


def test_show_prints_the_acme_neighbourhood_without_bodies(borrowed):
    w = acme_world(borrowed)
    pid = borrowed.execute(
        "insert into people (name) values ('Rae Stone') returning id"
    ).fetchone()[0]
    borrowed.execute("insert into person_emails (email, person_id) values (%s, %s)", (RAE, pid))
    build(borrowed, now=day(20))
    result = runner.invoke(graph_cli.app, ["show", "--company", "Acme"])
    assert result.exit_code == 0, result.output
    out = result.output
    assert out.startswith("Acme  [acme]")
    assert "domains: acme.co" in out
    assert (
        "application: Business Development Representative  "
        '(closed 2026-09-13: "decided not to move forward")' in out
    )
    assert f"2026-09-13  {w.me.email}  Acme Application Update" in out
    assert f"2026-09-11  {w.me2.email}  BDR (Hooli)" in out
    assert "Rae Stone <rae@acme.co>" in out
    assert "Thursday works for me" not in out and "After review we" not in out  # no bodies


def test_show_by_thread_substring_and_errors(borrowed):
    vandelay_world(borrowed)
    build(borrowed, now=day(20))
    result = runner.invoke(graph_cli.app, ["show", "--thread", "expert operations"])
    assert result.exit_code == 0, result.output
    assert result.output.startswith("Vandelay AI  [vandelay]")
    assert "application: Research Program Associate  (closed 2026-09-10" in result.output
    assert "application: Expert Operations  (open)" in result.output
    assert runner.invoke(graph_cli.app, ["show", "--company", "Nope"]).exit_code == 1
    assert runner.invoke(graph_cli.app, ["show"]).exit_code == 2
    both = runner.invoke(graph_cli.app, ["show", "--company", "a", "--thread", "b"])
    assert both.exit_code == 2


def test_stats(borrowed):
    acme_world(borrowed)
    vandelay_world(borrowed)
    build(borrowed, now=day(20))
    result = runner.invoke(graph_cli.app, ["stats"])
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[0] == "organizations: 2 (1 with more than one opportunity)"
    assert lines[1] == "opportunities: 4 (application 4); open 2, closed 2"
    assert lines[2] == "edges: ABOUT 8, AT 4, WORKS_AT 0, CLOSES 2"
    assert lines[3] == "threads linked: 8"


# --- the watch step ------------------------------------------------------------------------------


def run_cycle(conn, **kw):
    return watch.run_once(
        conn, accounts=["me@example.test"], http=FakeHttp(), submit=False,
        now=T0 + timedelta(days=20), **kw,
    )  # fmt: skip


def test_the_watch_cycle_links_before_the_followup_check_and_logs(borrowed, monkeypatch):
    acme_world(borrowed)
    order = []
    monkeypatch.setattr(
        watch, "link_recent_threads",
        lambda c, email, **kw: order.append(("graph", email, kw["model"])) or (3, 1),
    )  # fmt: skip
    monkeypatch.setattr(
        watch, "find_followup_candidates", lambda c, email, **kw: order.append(("followups",)) or []
    )
    model = object()
    report = run_cycle(borrowed, graph_model=model)
    assert order == [("graph", "me@example.test", model), ("followups",)]
    assert (report.graph_linked, report.graph_closures) == (3, 1)
    assert "  graph: linked 3, closures 1" in report.as_text().splitlines()
    assert report.errors == []


def test_the_real_step_links_the_threads_that_got_mail(borrowed, monkeypatch):
    w = acme_world(borrowed)
    monkeypatch.setattr(watch, "link_recent_threads", link_recent_threads)
    report = run_cycle(borrowed, since_days=30)
    assert (report.graph_linked, report.graph_closures) == (3, 1)  # the mailbox me, three threads
    again = run_cycle(borrowed, since_days=30)
    assert (again.graph_linked, again.graph_closures) == (0, 0)
    assert borrowed.execute("select count(*) from graph_edges where rel = 'CLOSES'").fetchone() == (
        1,
    )
    assert w.t3


def test_a_graph_failure_is_reported_and_does_not_stop_the_cycle(borrowed, monkeypatch):
    acme_world(borrowed)
    seen = []

    def boom(c, email, **kw):
        raise RuntimeError("graph down")

    monkeypatch.setattr(watch, "link_recent_threads", boom)
    monkeypatch.setattr(
        watch, "find_followup_candidates", lambda c, email, **kw: seen.append("followups") or []
    )
    monkeypatch.setattr(watch, "detect_misses", lambda c, email: seen.append("misses") or 0)
    report = run_cycle(borrowed)
    assert report.errors == ["graph me@example.test: RuntimeError: graph down"]
    assert seen == ["followups", "misses"]
    assert "  ! graph me@example.test: RuntimeError: graph down" in report.as_text()
    assert report.outcomes_inserted == 0  # the outcomes step still ran (stubbed)
