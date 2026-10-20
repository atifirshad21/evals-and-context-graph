"""`relay watch` CLI and loop."""

from __future__ import annotations

import psycopg
import pytest
from typer.testing import CliRunner

from relay import watch
from test_watch_run_once import isolated  # noqa: F401  (autouse stubs)

runner = CliRunner()


@pytest.fixture
def wired(conn, fresh_db, monkeypatch):
    _, url = fresh_db
    monkeypatch.setattr(watch.db, "connect", lambda: psycopg.connect(url, autocommit=True))


def test_once_prints_the_report_and_honours_flags(wired, monkeypatch):
    calls = []

    def fake_run_once(conn, **kw):
        calls.append(kw)
        return watch.WatchReport(
            at=watch.datetime(2026, 10, 20, tzinfo=watch.UTC), auth_failed=["a@x"]
        )

    monkeypatch.setattr(watch, "run_once", fake_run_once)
    result = runner.invoke(
        watch.app, ["once", "--server", "http://h:1", "--no-submit", "--since-days", "4"]
    )
    assert result.exit_code == 0, result.output
    assert calls == [{"server_url": "http://h:1", "since_days": 4, "submit": False}]
    assert "watch cycle" in result.output and "run `relay gmail auth` for a@x" in result.output


def test_once_defaults(wired, monkeypatch):
    calls = []
    monkeypatch.setattr(
        watch,
        "run_once",
        lambda conn, **kw: calls.append(kw) or watch.WatchReport(at=watch.datetime.now(watch.UTC)),
    )
    assert runner.invoke(watch.app, ["once"]).exit_code == 0
    assert calls == [{"server_url": "http://localhost:2024", "since_days": 2, "submit": True}]


def test_loop_runs_cycles_prints_auth_lines_and_stops_on_ctrl_c(wired, monkeypatch, capsys):
    reports = iter(
        [
            watch.WatchReport(at=watch.datetime.now(watch.UTC), auth_failed=["a@x"]),
            watch.WatchReport(at=watch.datetime.now(watch.UTC), auth_failed=["a@x"]),
        ]
    )
    monkeypatch.setattr(watch, "run_once", lambda conn, **kw: next(reports))
    sleeps = []

    def fake_sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(watch.time, "sleep", fake_sleep)
    watch.watch(interval_minutes=3)  # returns instead of raising
    out = capsys.readouterr()
    assert sleeps == [180, 180]
    assert out.out.count("watch cycle") == 2
    assert out.err.count("run `relay gmail auth` for a@x") == 2
    assert "watch stopped" in out.out


def test_loop_survives_a_failing_cycle(wired, monkeypatch, capsys):
    def boom(conn, **kw):
        raise RuntimeError("db hiccup")

    monkeypatch.setattr(watch, "run_once", boom)
    monkeypatch.setattr(watch.time, "sleep", lambda s: (_ for _ in ()).throw(KeyboardInterrupt))
    watch.watch(interval_minutes=1)
    assert "cycle failed: RuntimeError: db hiccup" in capsys.readouterr().err


def test_loop_command_passes_options(wired, monkeypatch):
    seen = {}
    monkeypatch.setattr(watch, "watch", lambda **kw: seen.update(kw))
    result = runner.invoke(watch.app, ["loop", "--interval", "5", "--server", "http://h:2"])
    assert result.exit_code == 0, result.output
    assert seen == {"interval_minutes": 5.0, "server_url": "http://h:2", "since_days": 2}


def test_urllib_client_roundtrip(monkeypatch):
    sent = {}

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"thread_id": "t1"}'

    def fake_urlopen(request, timeout):
        sent.update(url=request.full_url, method=request.get_method(), data=request.data)
        return Resp()

    monkeypatch.setattr(watch.urllib.request, "urlopen", fake_urlopen)
    client = watch.UrllibHttp()
    assert client.post("http://h/threads", {}) == {"thread_id": "t1"}
    assert sent == {"url": "http://h/threads", "method": "POST", "data": b"{}"}
    assert client.get("http://h/ok")["thread_id"] == "t1" and sent["method"] == "GET"
