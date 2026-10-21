"""Person memory: refresh with a stub model, staleness, the payload, and the CLI."""

from __future__ import annotations

from contextlib import nullcontext

import psycopg
import pytest
from typer.testing import CliRunner

from relay import repo
from relay.drafting.model import DraftModelError
from relay.models import Decision, Draft, Meeting, MeetingFact
from relay.people import cli, memory
from relay.people.memory import PersonPage, normalize_page, refresh_person, stale_people
from relay.people.resolve import resolve_people
from test_drafting_support import add_message, add_thread, day, seed_world

runner = CliRunner()

PAGE = """\
# Alice Smith
## Who they are
Head of ops at Acme.
## Relationship
Regular contact since September.
## Open items
- Send the renewal price (2026-09-12, mail)
## How Atif writes to them
Greets with "Hi Alice,", signs "Thanks,", about 8 words.
## Watch-outs
- none known
"""


class StubPersonModel:
    model_name = "stub-person-model"

    def __init__(self, page: str = PAGE, fail: bool = False):
        self.page, self.fail = page, fail
        self.payloads: list = []

    def invoke(self, payload):
        self.payloads.append(payload)
        if self.fail:
            raise DraftModelError("model down")
        return PersonPage(page_md=self.page)


def world(conn):
    """seed_world plus the user's mail to Alice and a resolved person (Alice)."""
    w = seed_world(conn)
    quoted = "\n\nOn Mon, Sep 1, 2026 at 9:00 AM Alice Smith <alice@example.test> wrote:\n> hidden"
    add_message(conn, w.me, w.thread, "o1", "outbound", day(1.2),
                "Hi Alice,\n\nThursday works, see you then.\n\nThanks,\nPat" + quoted)  # fmt: skip
    add_message(conn, w.me, w.thread, "o2", "outbound", day(1.3),
                "Hi Alice,\n\nSending the deck now.\n\nThanks,\nPat")  # fmt: skip
    return w


def test_refresh_inserts_version_1_then_2(conn):
    w = world(conn)
    model = StubPersonModel()
    assert refresh_person(conn, w.person, model=model, now=day(10)) == 1
    assert refresh_person(conn, w.person, model=model, now=day(11)) == 2

    rows = conn.execute(
        "select version, page_md, model, prompt_version, created_at from person_memory "
        "where person_id = %s order by version",
        (w.person,),
    ).fetchall()
    assert [r[0] for r in rows] == [1, 2]
    assert rows[0][2:4] == ("stub-person-model", "person-memory-v1")
    assert rows[0][4] == day(10) and rows[1][4] == day(11)
    assert rows[0][1].startswith("# Alice Smith\n\n## Who they are\nHead of ops at Acme.")
    assert repo.latest_person_memory(conn, w.person).version == 2
    assert repo.latest_person_memory(conn, w.person, day(10.5)).version == 1
    assert repo.latest_person_memory(conn, w.person, day(9)) is None

    # the second call saw the first page
    assert "write the first version" in model.payloads[0].user
    assert "Head of ops at Acme." in model.payloads[1].user


def test_sources_record_what_the_page_used(conn):
    w = world(conn)
    meeting_fact(conn, w.meeting)
    draft = repo.insert_draft(
        conn, Draft(thread_id=w.thread.id, kind="reply", body="b", created_at=day(2))
    )
    d = repo.insert_decision(
        conn, Decision(draft_id=draft.id, label="edit", edit_category="missing_context",
                       judge={"explanation": "Pat added the room number"}, created_at=day(2))
    )  # fmt: skip
    refresh_person(conn, w.person, model=StubPersonModel(), now=day(10))
    (sources,) = conn.execute("select sources from person_memory").fetchone()
    assert str(w.m3.id) in sources["messages"] and str(w.m1.id) in sources["messages"]
    assert str(w.draft_msg.id) not in sources["messages"]  # drafts are never evidence
    assert str(w.reaction.id) not in sources["messages"]
    assert sources["meetings"] == [str(w.meeting.id)]
    assert str(d.id) in sources["decisions"]
    assert sources["previous_version"] is None


def meeting_fact(conn, meeting):
    repo.insert_meeting_facts(
        conn,
        [
            MeetingFact(meeting_id=meeting.id, kind="commitment_user",
                        text="Pat will send the renewal price", due_hint="by Friday"),
            MeetingFact(meeting_id=meeting.id, kind="fact", text="Alice prefers calls on Thursday"),
        ],
    )  # fmt: skip


def test_payload_carries_messages_style_meetings_and_decisions(conn):
    w = world(conn)
    meeting_fact(conn, w.meeting)
    draft = repo.insert_draft(
        conn, Draft(thread_id=w.thread.id, kind="reply", body="b", created_at=day(2))
    )
    repo.insert_decision(
        conn, Decision(draft_id=draft.id, label="edit", edit_category="missing_context",
                       judge={"explanation": "Pat added the room number"},
                       feedback="too formal", created_at=day(2))
    )  # fmt: skip
    # a standing note about Alice
    note = repo.insert_draft(
        conn, Draft(thread_id=w.thread.id, kind="reply", body="b", created_at=day(2.5))
    )
    repo.insert_decision(
        conn, Decision(draft_id=note.id, label="respond",
                       feedback="never mention pricing to Alice before the call",
                       created_at=day(2.5))
    )  # fmt: skip

    model = StubPersonModel()
    refresh_person(conn, w.person, model=model, now=day(10))
    user = model.payloads[0].user

    assert "How about Thursday at 3pm for the sync?" in user  # a message from the other side
    assert "Sure, when are you free?" in user
    assert "hidden" not in user and "wrote:" not in user  # quoted history stripped
    assert "half-written draft" not in user
    assert "usual greeting: Hi Alice," in user and "usual sign-off: Thanks," in user
    assert "median length:" in user
    assert (
        'title="Q3 planning"' in user
        and "[commitment_user] Pat will send the renewal price" in user
    )
    assert "due: by Friday" in user and "[fact] Alice prefers calls on Thursday" in user
    assert "edit (missing_context) judge: Pat added the room number" in user
    assert 'feedback: "too formal"' in user
    assert "never mention pricing to Alice before the call" in user  # <user_notes>
    assert model.payloads[0].prompt_version == "person-memory-v1"
    assert "claude-haiku-5-5" == memory.PERSON_MODEL


def test_messages_are_capped_at_12_and_500_chars(conn):
    w = world(conn)
    for i in range(20):
        add_message(conn, w.me, w.thread, f"bulk{i}", "inbound", day(4 + i / 10), "z" * 900)
    model = StubPersonModel()
    refresh_person(conn, w.person, model=model, now=day(10))
    (sources,) = conn.execute("select sources from person_memory").fetchone()
    assert len(sources["messages"]) == 12
    longest = max(len(line) for line in model.payloads[0].user.splitlines())
    assert longest < 700  # 500 chars of body plus the date / subject prefix


def test_normalize_page_guarantees_the_skeleton():
    page = normalize_page("## who they are\nA friend.\n## Nonsense\nx\n", "Alice Smith")
    headings = [ln for ln in page.splitlines() if ln.startswith("#")]
    assert headings == ["# Alice Smith", *[f"## {s}" for s in memory.SECTIONS]]
    assert "A friend." in page and "x\n" not in page.replace("none known", "")
    assert page.count("- none known") == 4


def test_model_error_writes_nothing(conn):
    w = world(conn)
    with pytest.raises(DraftModelError):
        refresh_person(conn, w.person, model=StubPersonModel(fail=True), now=day(10))
    with pytest.raises(DraftModelError):
        refresh_person(conn, w.person, model=StubPersonModel(page="  "), now=day(10))
    assert conn.execute("select count(*) from person_memory").fetchone()[0] == 0


def test_stale_detection_before_and_after_new_mail(conn):
    w = world(conn)  # Alice: 6 real messages
    sparse = conn.execute("insert into people (name) values ('Sparse') returning id").fetchone()[0]
    conn.execute("insert into person_emails values ('sparse@example.test', %s)", (sparse,))
    t = add_thread(conn, w.me, "t-sparse", "One mail")
    add_message(conn, w.me, t, "sp1", "inbound", day(1), "hi", from_email="sparse@example.test")

    assert stale_people(conn) == [w.person]  # no page yet; Sparse has too little history
    assert set(stale_people(conn, min_messages=1)) == {w.person, sparse}

    refresh_person(conn, w.person, model=StubPersonModel(), now=day(10))
    assert stale_people(conn) == []

    # a draft and a reaction after the page do not make it stale
    add_message(conn, w.me, w.thread, "late-d", "outbound", day(11), "draft", labels=["DRAFT"])
    add_message(conn, w.me, w.thread, "late-r", "outbound", day(11), "\U0001f44d")
    assert stale_people(conn) == []

    add_message(conn, w.me, w.thread, "m-new", "inbound", day(12), "One more thing")
    assert stale_people(conn) == [w.person]
    refresh_person(conn, w.person, model=StubPersonModel(), now=day(13))
    assert stale_people(conn) == []


def test_a_meeting_alone_makes_a_person_eligible_and_a_new_one_stale(conn):
    w = seed_world(conn)
    carol = conn.execute("insert into people (name) values ('Carol') returning id").fetchone()[0]
    conn.execute("insert into person_emails values ('carol@example.test', %s)", (carol,))
    assert carol not in stale_people(conn)
    repo.upsert_meeting(
        conn, Meeting(source_id="c1", title="Intro", meeting_at=day(2),
                      participant_emails=["Carol@example.test"])
    )  # fmt: skip
    assert carol in stale_people(conn)
    refresh_person(conn, carol, model=StubPersonModel(), now=day(3))
    assert carol not in stale_people(conn)
    repo.upsert_meeting(
        conn, Meeting(source_id="c2", title="Follow-up", meeting_at=day(5),
                      participant_emails=["carol@example.test"])
    )  # fmt: skip
    assert carol in stale_people(conn)
    assert w.person in stale_people(conn)


def test_person_memory_is_append_only(conn):
    w = world(conn)
    refresh_person(conn, w.person, model=StubPersonModel(), now=day(10))
    for statement in (
        "update person_memory set page_md = 'x'",
        "delete from person_memory",
        "truncate person_memory",
    ):
        with pytest.raises(psycopg.errors.RestrictViolation, match="append-only"):
            conn.execute(statement)
    with pytest.raises(psycopg.errors.UniqueViolation):
        conn.execute(
            "insert into person_memory (person_id, version, page_md) values (%s, 1, 'again')",
            (w.person,),
        )


# --- CLI ---------------------------------------------------------------------------------


@pytest.fixture
def wired(conn, monkeypatch):
    monkeypatch.setattr(cli.db, "connect", lambda: nullcontext(conn))
    model = StubPersonModel()
    monkeypatch.setattr(cli, "make_person_model", lambda: model)
    return model


def test_refresh_and_show_cli(conn, wired):
    w = world(conn)
    dry = runner.invoke(cli.app, ["refresh", "--dry-run"])
    assert dry.exit_code == 0 and "would refresh=1" in dry.output
    assert wired.payloads == []

    result = runner.invoke(cli.app, ["refresh", "--stale-only"])
    assert result.exit_code == 0, result.output
    assert "refreshed=1 errors=0" in result.output and "version 1" in result.output
    assert runner.invoke(cli.app, ["refresh", "--stale-only"]).output.strip() == (
        "refreshed=0 errors=0"
    )
    again = runner.invoke(cli.app, ["refresh", "--email", "ALICE@example.test"])
    assert "version 2" in again.output

    shown = runner.invoke(cli.app, ["show", "alice@example.test"])
    assert shown.exit_code == 0 and shown.output.startswith("# Alice Smith")
    assert runner.invoke(cli.app, ["show", "nobody@example.test"]).exit_code == 1
    assert runner.invoke(cli.app, ["refresh", "--email", "nobody@example.test"]).exit_code == 1
    assert w.person


def test_refresh_cli_reports_model_errors(conn, wired):
    world(conn)
    wired.fail = True
    result = runner.invoke(cli.app, ["refresh"])
    assert result.exit_code == 1 and "refreshed=0 errors=1" in result.output


def test_resolve_then_refresh_end_to_end(conn, wired):
    w = seed_world(conn)
    conn.execute("delete from person_emails")
    conn.execute("delete from people")
    report = resolve_people(conn)
    assert report.people_created >= 1
    result = runner.invoke(cli.app, ["refresh", "--email", "alice@example.test"])
    assert result.exit_code == 0, result.output
    (count,) = conn.execute("select count(*) from person_memory").fetchone()
    assert count == 1 and w.person  # a page for the person that resolve just created
