"""`relay watch`: one cycle with stubbed sync / triage / outcomes and a fake HTTP client."""

from __future__ import annotations

import json
from datetime import timedelta
from types import SimpleNamespace

import pytest
from google.auth.exceptions import RefreshError

from relay import repo, watch
from relay.gmail.auth import AuthError
from relay.models import TriageDecision
from test_drafting_support import T0, add_message, add_thread, day, seed_world

NOW = T0 + timedelta(days=20)


class FakeHttp:
    def __init__(self, up: bool = True, fail_runs: bool = False):
        self.up = up
        self.fail_runs = fail_runs
        self.posts: list[tuple[str, dict]] = []
        self.gets: list[str] = []

    def get(self, url):
        self.gets.append(url)
        if not self.up:
            raise ConnectionRefusedError("[Errno 61] Connection refused")
        return {"ok": True}

    def post(self, url, json):
        self.posts.append((url, json))
        if url.endswith("/threads"):
            return {"thread_id": f"lg-{len(self.posts)}"}
        if self.fail_runs:
            raise OSError("boom")
        return {"run_id": f"run-{len(self.posts)}"}


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    """No shared state: fresh in-process set, state file in tmp_path, all steps stubbed."""
    monkeypatch.setattr(watch, "_SUBMITTED", set())
    monkeypatch.setenv("RELAY_WATCH_STATE", str(tmp_path / "state.json"))
    monkeypatch.setattr(watch, "sync_account", lambda conn, email, **kw: SimpleNamespace(
        messages_inserted=2, errors=[]))  # fmt: skip
    monkeypatch.setattr(watch, "triage_pending", lambda conn, email, **kw: [])
    monkeypatch.setattr(watch, "link_recent_threads", lambda conn, email, **kw: (0, 0))
    monkeypatch.setattr(watch, "find_followup_candidates", lambda conn, email, **kw: [])
    monkeypatch.setattr(watch, "detect_misses", lambda conn, email: 0)
    monkeypatch.setattr(
        watch, "link_outcomes", lambda conn, *a, **kw: SimpleNamespace(total_inserted=0)
    )


def triage(conn, w, message, label, created_at):
    repo.insert_triage_decision(
        conn,
        TriageDecision(message_id=message.id, account_id=w.me.id, label=label,
                       reason="r", created_at=created_at),
    )  # fmt: skip


def world_with_two_candidates(conn):
    w = seed_world(conn)
    t = add_thread(conn, w.me, "t-quiet", "Quiet proposal")
    # a different counterpart than the main thread, so mail to Alice does not answer it
    carol = "carol@example.test"
    add_message(conn, w.me, t, "q1", "inbound", day(0), "Hello?", from_email=carol)
    q2 = add_message(
        conn, w.me, t, "q2", "outbound", day(1), "Here is the proposal.", to_emails=[carol]
    )
    triage(conn, w, w.m3, "draft_reply", day(3.1))
    triage(conn, w, q2, "draft_followup", day(9))
    return w, t


def test_submits_the_right_payloads(conn):
    w, t = world_with_two_candidates(conn)
    http = FakeHttp()
    report = watch.run_once(conn, accounts=["me@example.test"], http=http, now=NOW)

    assert http.gets == ["http://localhost:2024/ok"]
    assert [p for p in http.posts if p[0].endswith("/threads")] == [
        ("http://localhost:2024/threads", {}),
        ("http://localhost:2024/threads", {}),
    ]
    runs = [p for p in http.posts if p[0].endswith("/runs")]
    assert len(runs) == 2
    by_thread = {body["input"]["thread_id"]: (url, body) for url, body in runs}
    url, body = by_thread[str(t.id)]  # newest decision first, so the followup went first
    assert body == {
        "assistant_id": "relay_draft",
        "input": {"thread_id": str(t.id), "kind": "followup", "skip_gmail": False},
    }
    assert url.startswith("http://localhost:2024/threads/lg-") and url.endswith("/runs")
    _, body = by_thread[str(w.thread.id)]
    assert body["input"] == {"thread_id": str(w.thread.id), "kind": "reply", "skip_gmail": False}

    assert [s.kind for s in report.submitted] == ["followup", "reply"]
    assert report.server_reachable is True and report.errors == []
    state = json.loads(open(watch.state_path()).read())
    assert set(state) == {str(t.id), str(w.thread.id)}
    assert state[str(t.id)]["langgraph_thread_id"].startswith("lg-")
    assert state[str(t.id)]["run_id"].startswith("run-")


def test_replied_thread_is_not_submitted(conn):
    w, t = world_with_two_candidates(conn)
    add_message(conn, w.me, w.thread, "m4", "outbound", day(3.5), "Thursday works.")
    http = FakeHttp()
    report = watch.run_once(conn, accounts=["me@example.test"], http=http, now=NOW)
    assert [s.relay_thread_id for s in report.submitted] == [str(t.id)]
    assert all(str(w.thread.id) not in json.dumps(body) for _, body in http.posts)


def test_second_run_does_not_resubmit(conn):
    world_with_two_candidates(conn)
    http = FakeHttp()
    first = watch.run_once(conn, accounts=["me@example.test"], http=http, now=NOW)
    assert len(first.submitted) == 2
    posts = len(http.posts)

    second = watch.run_once(conn, accounts=["me@example.test"], http=http, now=NOW)
    assert second.submitted == [] and second.already_submitted == 2
    assert len(http.posts) == posts


def test_a_restart_does_not_resubmit_within_24h_but_does_after(conn, monkeypatch):
    world_with_two_candidates(conn)
    http = FakeHttp()
    watch.run_once(conn, accounts=["me@example.test"], http=http, now=NOW)

    monkeypatch.setattr(watch, "_SUBMITTED", set())  # simulate a new process
    again = watch.run_once(
        conn, accounts=["me@example.test"], http=http, now=NOW + timedelta(hours=23)
    )
    assert again.submitted == [] and again.already_submitted == 2

    monkeypatch.setattr(watch, "_SUBMITTED", set())
    later = watch.run_once(
        conn, accounts=["me@example.test"], http=http, now=NOW + timedelta(hours=25)
    )
    assert len(later.submitted) == 2


def test_an_ignored_thread_is_not_resubmitted_after_the_window_expires(conn, tmp_path):
    from test_drafting_cli import ignored_thread_world

    w, t, _, _ = ignored_thread_world(conn)
    # the card was submitted 30h ago: the 24h window has expired
    state = tmp_path / "state.json"
    state.write_text(json.dumps({str(t.id): {
        "langgraph_thread_id": "lg-old", "run_id": "r", "kind": "reply",
        "submitted_at": (NOW - timedelta(hours=30)).isoformat(),
    }}))  # fmt: skip
    http = FakeHttp()
    report = watch.run_once(conn, accounts=["me@example.test"], http=http, now=NOW)
    assert report.submitted == [] and http.posts == []

    d = add_message(conn, w.me, t, "ig-d", "inbound", day(15), "Fourth")
    triage(conn, w, d, "draft_reply", day(15.1))
    report = watch.run_once(conn, accounts=["me@example.test"], http=http, now=NOW)
    assert [s.relay_thread_id for s in report.submitted] == [str(t.id)]


def test_a_resolved_state_entry_blocks_resubmission_until_new_inbound(conn, tmp_path):
    w, _ = world_with_two_candidates(conn)
    state = tmp_path / "state.json"
    state.write_text(json.dumps({str(w.thread.id): {
        "langgraph_thread_id": "lg-old", "run_id": "r", "kind": "reply",
        "message_id": str(w.m3.id),
        "submitted_at": (NOW - timedelta(hours=30)).isoformat(),
        "resolved_at": day(5).isoformat(), "resolved_label": "ignore",
    }}))  # fmt: skip
    http = FakeHttp()
    report = watch.run_once(conn, accounts=["me@example.test"], http=http, now=NOW)
    assert str(w.thread.id) not in [s.relay_thread_id for s in report.submitted]
    assert not any(str(w.thread.id) in json.dumps(b) for _, b in http.posts)

    # new inbound after resolved_at lets it through (m3 is the pending trigger; a newer
    # message D with a fresh triage is what the loop would see)
    d = add_message(conn, w.me, w.thread, "m5", "inbound", day(6), "Any news?")
    triage(conn, w, d, "draft_reply", day(6.1))
    report = watch.run_once(conn, accounts=["me@example.test"], http=http, now=NOW)
    assert str(w.thread.id) in [s.relay_thread_id for s in report.submitted]


def test_state_entries_older_than_seven_days_are_pruned(tmp_path):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({
        "old": {"submitted_at": (NOW - timedelta(days=8)).isoformat()},
        "new": {"submitted_at": (NOW - timedelta(days=1)).isoformat()},
        "junk": "x",
    }))  # fmt: skip
    assert set(watch.load_state(path, NOW)) == {"new"}
    assert watch.load_state(tmp_path / "missing.json", NOW) == {}
    path.write_text("not json")
    assert watch.load_state(path, NOW) == {}


def test_unreachable_server_is_reported_not_raised(conn):
    world_with_two_candidates(conn)
    http = FakeHttp(up=False)
    report = watch.run_once(conn, accounts=["me@example.test"], http=http, now=NOW)
    assert report.submitted == [] and report.server_reachable is False
    assert any("unreachable" in e for e in report.errors)
    assert http.posts == []
    assert "unreachable" in report.as_text()
    # nothing was recorded, so the next cycle with the server up submits them
    recovered = watch.run_once(conn, accounts=["me@example.test"], http=FakeHttp(), now=NOW)
    assert len(recovered.submitted) == 2


def test_a_failed_run_is_reported_and_retried_next_cycle(conn):
    world_with_two_candidates(conn)
    report = watch.run_once(
        conn, accounts=["me@example.test"], http=FakeHttp(fail_runs=True), now=NOW
    )
    assert report.submitted == [] and len(report.errors) == 2
    retry = watch.run_once(conn, accounts=["me@example.test"], http=FakeHttp(), now=NOW)
    assert len(retry.submitted) == 2


def test_no_submit_never_touches_the_server(conn):
    world_with_two_candidates(conn)
    http = FakeHttp()
    report = watch.run_once(conn, accounts=["me@example.test"], http=http, submit=False, now=NOW)
    assert http.gets == [] and http.posts == [] and report.submitted == []


def test_sync_auth_error_for_one_account_does_not_block_the_others(conn, monkeypatch):
    seed_world(conn)  # accounts me@ and me2@
    synced, triaged = [], []

    def fake_sync(c, email, **kw):
        if email == "me@example.test":
            raise AuthError("no token")
        synced.append(email)
        return SimpleNamespace(messages_inserted=5, errors=[])

    monkeypatch.setattr(watch, "sync_account", fake_sync)
    monkeypatch.setattr(watch, "triage_pending", lambda c, email, **kw: triaged.append(email) or [])
    report = watch.run_once(conn, http=FakeHttp(), now=NOW)  # accounts=None -> all accounts
    assert synced == ["me2@example.test"]
    assert report.synced == {"me2@example.test": 5}
    assert report.auth_failed == ["me@example.test"]
    assert sorted(triaged) == ["me2@example.test", "me@example.test"]  # triage still ran
    assert report.errors == []
    assert "me@example.test AUTH FAILED" in report.as_text()


def test_refresh_error_counts_as_auth_failure(conn, monkeypatch):
    seed_world(conn)

    def boom(c, email, **kw):
        raise RefreshError("revoked")

    monkeypatch.setattr(watch, "sync_account", boom)
    report = watch.run_once(conn, accounts=["me@example.test"], http=FakeHttp(), now=NOW)
    assert report.auth_failed == ["me@example.test"] and report.errors == []


def test_a_failing_step_does_not_stop_the_cycle(conn, monkeypatch):
    world_with_two_candidates(conn)

    def broken(*a, **kw):
        raise RuntimeError("model down")

    monkeypatch.setattr(watch, "triage_pending", broken)
    monkeypatch.setattr(watch, "detect_misses", broken)
    monkeypatch.setattr(
        watch, "link_outcomes", lambda c, *a, **kw: SimpleNamespace(total_inserted=3)
    )
    report = watch.run_once(conn, accounts=["me@example.test"], http=FakeHttp(), now=NOW)
    assert len(report.submitted) == 2 and report.outcomes_inserted == 3
    assert any("triage me@example.test" in e and "model down" in e for e in report.errors)
    assert any("misses me@example.test" in e for e in report.errors)


def test_report_counts_and_text(conn, monkeypatch):
    world_with_two_candidates(conn)
    decisions = [SimpleNamespace(label=lbl) for lbl in ("ignore", "ignore", "draft_reply")]
    monkeypatch.setattr(watch, "triage_pending", lambda c, email, **kw: decisions)
    monkeypatch.setattr(
        watch,
        "find_followup_candidates",
        lambda c, email, **kw: [
            SimpleNamespace(already_recorded=False),
            SimpleNamespace(already_recorded=True),
        ],
    )
    monkeypatch.setattr(watch, "detect_misses", lambda c, email: 2)
    report = watch.run_once(conn, accounts=["me@example.test"], http=FakeHttp(), now=NOW)
    assert report.triaged == {"ignore": 2, "draft_reply": 1}
    assert (report.followups, report.misses) == (1, 2)

    text = report.as_text()
    assert text.startswith(f"[{NOW:%Y-%m-%d %H:%M:%S} UTC] watch cycle")
    assert "me@example.test +2 msgs" in text
    assert "3 new (draft_reply=1 ignore=2)" in text
    assert 'reply "Planning sync"' in text and 'followup "Quiet proposal"' in text
    assert "submitted 2" in text and "misses: 2 new" in text


def test_report_counts_skipped_followups_by_reason(conn, monkeypatch):
    world_with_two_candidates(conn)
    monkeypatch.setattr(
        watch,
        "find_followup_candidates",
        lambda c, email, **kw: [
            SimpleNamespace(already_recorded=False, skip_reason=None),
            SimpleNamespace(already_recorded=False, skip_reason="closed"),
            SimpleNamespace(already_recorded=False, skip_reason="closed"),
            SimpleNamespace(already_recorded=True, skip_reason="capped"),
        ],
    )
    report = watch.run_once(conn, accounts=["me@example.test"], http=FakeHttp(), now=NOW)
    assert (report.followups, report.followups_closed, report.followups_capped) == (1, 2, 1)
    assert "followups: 1 new (closed 2, capped 1); misses: 0 new" in report.as_text()


def test_stub_arguments_are_passed_through(conn, monkeypatch):
    seen = {}
    monkeypatch.setattr(
        watch, "triage_pending", lambda c, email, **kw: seen.update(triage=kw) or []
    )
    monkeypatch.setattr(
        watch, "find_followup_candidates", lambda c, email, **kw: seen.update(follow=kw) or []
    )
    seed_world(conn)
    watch.run_once(
        conn, accounts=["me@example.test"], since_days=5, silence_days=9, http=FakeHttp()
    )
    assert seen == {"triage": {"since_days": 5}, "follow": {"silence_days": 9}}


# --- failed drafting runs -----------------------------------------------------------------


class RunStatusHttp(FakeHttp):
    """FakeHttp whose runs report `status`; deletes of server threads are recorded."""

    def __init__(self, status: str):
        super().__init__()
        self.status = status
        self.deletes: list[str] = []

    def get(self, url):
        if "/runs/" in url:
            self.gets.append(url)
            return {"status": self.status}
        return super().get(url)

    def delete(self, url):
        self.deletes.append(url)
        return {}


def _state(tmp_path):
    return json.loads((tmp_path / "state.json").read_text())


def test_a_run_that_failed_on_the_server_is_resubmitted_inside_the_window(conn, tmp_path):
    w, _ = world_with_two_candidates(conn)
    first = watch.run_once(conn, accounts=["me@example.test"], http=FakeHttp(), now=NOW)
    key = str(w.thread.id)
    old = next(s for s in first.submitted if s.relay_thread_id == key)

    failing = RunStatusHttp("error")
    again = watch.run_once(
        conn, accounts=["me@example.test"], http=failing, now=NOW + timedelta(hours=1)
    )
    assert len(again.submitted) == 2 and again.failed_resubmitted == 2
    assert "(2 after a failed run)" in again.as_text()
    assert f"http://localhost:2024/threads/{old.langgraph_thread_id}" in failing.deletes
    entry = _state(tmp_path)[key]
    assert entry["failed_runs"] == 1
    assert entry["submitted_at"] == (NOW + timedelta(hours=1)).isoformat()  # a new run


def test_a_healthy_or_unknown_run_is_not_resubmitted(conn):
    world_with_two_candidates(conn)
    watch.run_once(conn, accounts=["me@example.test"], http=FakeHttp(), now=NOW)
    for status in ("success", "running", "pending"):
        report = watch.run_once(
            conn, accounts=["me@example.test"], http=RunStatusHttp(status),
            now=NOW + timedelta(hours=1),
        )  # fmt: skip
        assert report.submitted == [] and report.already_submitted == 2, status
    down = watch.run_once(  # the server cannot be asked: leave the entries alone
        conn, accounts=["me@example.test"], http=FakeHttp(up=False), now=NOW + timedelta(hours=1)
    )
    assert down.submitted == [] and down.already_submitted == 2


def test_a_thread_whose_runs_keep_failing_is_given_up_after_two_resubmits(conn, tmp_path):
    w, _ = world_with_two_candidates(conn)
    watch.run_once(conn, accounts=["me@example.test"], http=FakeHttp(), now=NOW)
    failing = RunStatusHttp("error")
    for hour in (1, 2):
        r = watch.run_once(
            conn, accounts=["me@example.test"], http=failing, now=NOW + timedelta(hours=hour)
        )
        assert r.failed_resubmitted == 2
    third = watch.run_once(
        conn, accounts=["me@example.test"], http=failing, now=NOW + timedelta(hours=3)
    )
    assert third.submitted == [] and third.already_submitted == 2
    assert sum("not resubmitting" in e for e in third.errors) == 2
    assert _state(tmp_path)[str(w.thread.id)]["gave_up"] is True
    fourth = watch.run_once(  # the give-up is reported once, not every cycle
        conn, accounts=["me@example.test"], http=failing, now=NOW + timedelta(hours=4)
    )
    assert not any("not resubmitting" in e for e in fourth.errors)
