"""The watch hook: refresh stale person pages for the threads about to be submitted."""

from __future__ import annotations

from relay import repo, watch
from relay.models import Account, Meeting
from test_drafting_support import add_message, add_thread, day
from test_people_memory import StubPersonModel
from test_watch_run_once import NOW, FakeHttp, isolated, triage  # noqa: F401  (autouse stubs)


def candidates(conn, n):
    """n threads, each from a different resolved person who has a meeting (so is eligible)
    and is waiting for a reply."""
    me = repo.upsert_account(conn, Account(email="me@example.test", display_name="Pat Doe"))
    people = []
    for i in range(n):
        addr = f"p{i}@corp{i}.test"
        person = conn.execute(
            "insert into people (name) values (%s) returning id", (f"Person {i}",)
        ).fetchone()[0]
        conn.execute("insert into person_emails values (%s, %s)", (addr, person))
        repo.upsert_meeting(
            conn, Meeting(source_id=f"mg-{i}", title=f"Call {i}", meeting_at=day(i),
                          participant_emails=[addr]),
        )  # fmt: skip
        thread = add_thread(conn, me, f"t-{i}", f"Subject {i}")
        msg = add_message(conn, me, thread, f"in-{i}", "inbound", day(10 + i), "Can we talk?",
                          from_email=addr, to_emails=[me.email])  # fmt: skip
        triage(conn, type("W", (), {"me": me}), msg, "draft_reply", day(10.5 + i))
        people.append(person)
    return me, people


def run(conn, **kw):
    return watch.run_once(conn, accounts=["me@example.test"], http=FakeHttp(), now=NOW, **kw)


def test_refreshes_at_most_five_stale_people_and_reports(conn):
    _, people = candidates(conn, 7)
    model = StubPersonModel()
    report = run(conn, person_model=model)

    assert report.errors == [] and len(report.submitted) == 7
    assert report.people_refreshed == 5 and len(model.payloads) == 5
    assert "people pages refreshed: 5" in report.as_text()
    (count,) = conn.execute("select count(distinct person_id) from person_memory").fetchone()
    assert count == 5
    # pages are stamped with the cycle time
    assert {r[0] for r in conn.execute("select created_at from person_memory")} == {NOW}


def test_nothing_is_refreshed_without_a_model_or_when_not_submitting(conn):
    candidates(conn, 2)
    assert run(conn).people_refreshed == 0
    model = StubPersonModel()
    assert run(conn, person_model=model, submit=False).people_refreshed == 0
    assert model.payloads == []
    assert conn.execute("select count(*) from person_memory").fetchone()[0] == 0


def test_fresh_pages_are_not_refreshed_again_and_a_quiet_cycle_makes_no_call(conn):
    _, people = candidates(conn, 2)
    first = StubPersonModel()
    assert run(conn, person_model=first).people_refreshed == 2

    # the threads were submitted, so nothing is about to be submitted: no model call
    second = StubPersonModel()
    assert run(conn, person_model=second).people_refreshed == 0
    assert second.payloads == []


def test_only_counterparts_of_threads_to_submit_are_refreshed(conn):
    me, people = candidates(conn, 3)
    # a fourth person with a meeting but no pending thread
    quiet = conn.execute("insert into people (name) values ('Quiet') returning id").fetchone()[0]
    conn.execute("insert into person_emails values ('quiet@corp.test', %s)", (quiet,))
    repo.upsert_meeting(
        conn, Meeting(source_id="mg-q", title="Chat", meeting_at=day(1),
                      participant_emails=["quiet@corp.test"]),
    )  # fmt: skip
    run(conn, person_model=StubPersonModel())
    refreshed = {r[0] for r in conn.execute("select person_id from person_memory")}
    assert refreshed == set(people) and quiet not in refreshed


def test_a_model_failure_is_reported_and_the_cycle_continues(conn):
    candidates(conn, 2)
    report = run(conn, person_model=StubPersonModel(fail=True))
    assert report.people_refreshed == 0 and len(report.submitted) == 2
    assert len(report.errors) == 2 and all("people refresh" in e for e in report.errors)


def test_the_resolver_runs_before_the_refresh_when_people_are_on(conn):
    me, _ = candidates(conn, 0)
    addr = "newbie@fresh.test"  # not a person yet; the user met them, so resolve creates one
    repo.upsert_meeting(
        conn, Meeting(source_id="mg-new", title="Intro", meeting_at=day(1),
                      participant_emails=[addr],
                      raw={"participants": [{"name": "Nia Newbie", "email": addr}]}),
    )  # fmt: skip
    thread = add_thread(conn, me, "t-new", "Hello")
    msg = add_message(conn, me, thread, "in-new", "inbound", day(10), "Can we talk?",
                      from_email=addr, to_emails=[me.email])  # fmt: skip
    triage(conn, type("W", (), {"me": me}), msg, "draft_reply", day(10.5))

    assert run(conn, submit=False).people_refreshed == 0  # --no-submit: no resolve either
    assert conn.execute("select count(*) from people").fetchone()[0] == 0

    model = StubPersonModel()
    report = run(conn, person_model=model)
    assert report.errors == [] and report.people_refreshed == 1
    assert conn.execute("select name from people").fetchall() == [("Nia Newbie",)]
