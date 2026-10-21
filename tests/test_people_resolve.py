"""relay people resolve: people / person_emails from messages and meetings (synthetic data)."""

from __future__ import annotations

from contextlib import nullcontext

import pytest
from typer.testing import CliRunner

from relay import repo
from relay.models import Account, Meeting, Message
from relay.people import cli
from relay.people.resolve import (
    company_from_domain,
    normalize_name,
    person_addresses,
    resolve_people,
    resolve_person,
)
from test_drafting_support import add_thread, day

runner = CliRunner()
ME = "me@owner.test"


@pytest.fixture
def acct(conn):
    return repo.upsert_account(conn, Account(email=ME, display_name="Pat Doe"))


def hdr(name: str, value: str) -> dict:
    return {"name": name, "value": value}


def mail(conn, acct, thread, mid, direction, who, *, name=None, cc=None, at=1.0, body="Hello"):
    """One message between the owner and `who` (an address). `name` is the display name the
    headers carry; recipients are stored as 'Name <addr>' when a name is given."""
    shown = f"{name} <{who}>" if name else who
    inbound = direction == "inbound"
    return repo.upsert_message(
        conn,
        Message(
            thread_id=thread.id,
            account_id=acct.id,
            provider_message_id=mid,
            direction=direction,
            from_email=who if inbound else ME,
            to_emails=[ME] if inbound else [shown],
            cc_emails=cc,
            sent_at=day(at),
            body_text=body,
            raw={"headers": [hdr("From", shown if inbound else ME)]},
        ),
    )


def known(conn, acct, thread, who, name=None, at=0.5):
    """The user wrote to `who`: the only way (besides a meeting) to become a person."""
    return mail(conn, acct, thread, f"reply-{who}", "outbound", who, name=name, at=at)


def person_of(conn, email):
    return resolve_person(conn, email)


def test_helpers():
    assert normalize_name("  Alice  O'Smith, ") == "alice o smith"
    assert normalize_name("Alice") is None
    assert company_from_domain("a@acme.com") == "Acme"
    assert company_from_domain("a@mail.acme.co.uk") == "Acme"
    assert company_from_domain("a@gmail.com") is None


def test_one_person_per_address_with_name_company_and_counts(conn, acct):
    t = add_thread(conn, acct, "t1", "Hi")
    mail(conn, acct, t, "a1", "inbound", "alice@acme.test", name="Alice Smith", at=1)
    mail(conn, acct, t, "a2", "inbound", "alice@acme.test", name="Alice Smith", at=2)
    mail(conn, acct, t, "a3", "outbound", "alice@acme.test", name="Alice Smith", at=3)
    mail(conn, acct, t, "b1", "inbound", "bob@globex.test", at=4)  # never named
    known(conn, acct, t, "bob@globex.test")

    report = resolve_people(conn)
    assert (report.people_created, report.emails_linked, report.merges) == (2, 2, 0)

    alice = person_of(conn, "ALICE@acme.test")
    assert (alice.name, alice.company, alice.primary_email) == (
        "Alice Smith", "Acme", "alice@acme.test",
    )  # fmt: skip
    assert alice.raw == {"messages_in": 2, "messages_out": 1, "meetings": 0}
    bob = person_of(conn, "bob@globex.test")
    assert bob.name is None and bob.company == "Globex"
    assert person_of(conn, ME) is None  # the owner is not a person


def test_merge_same_work_domain(conn, acct):
    t = add_thread(conn, acct, "t1", "Hi")
    mail(conn, acct, t, "m1", "inbound", "alice@acme.test", name="Alice Smith", at=1)
    t2 = add_thread(conn, acct, "t2", "Other")
    mail(conn, acct, t2, "m2", "inbound", "a.smith@acme.test", name="Alice Smith", at=2)
    mail(conn, acct, t2, "m3", "inbound", "a.smith@acme.test", name="alice smith", at=3)
    known(conn, acct, t, "alice@acme.test")
    known(conn, acct, t2, "a.smith@acme.test")

    report = resolve_people(conn)
    assert (report.people_created, report.emails_linked, report.merges) == (1, 2, 1)
    assert person_of(conn, "alice@acme.test").id == person_of(conn, "a.smith@acme.test").id
    assert person_addresses(conn, "alice@acme.test") == ["a.smith@acme.test", "alice@acme.test"]
    assert person_of(conn, "alice@acme.test").primary_email == "a.smith@acme.test"  # most used


def test_merge_when_both_addresses_share_a_thread(conn, acct):
    t = add_thread(conn, acct, "t1", "Intro")
    mail(conn, acct, t, "m1", "inbound", "jane@gmail.com", name="Jane Roe",
         cc=["jane.roe@globex.test"], at=1)  # fmt: skip
    mail(conn, acct, t, "m2", "inbound", "jane.roe@globex.test", name="Jane Roe", at=2)
    known(conn, acct, t, "jane@gmail.com")
    known(conn, acct, t, "jane.roe@globex.test")
    report = resolve_people(conn)
    assert report.people_created == 1 and report.merges == 1
    assert person_of(conn, "jane@gmail.com").id == person_of(conn, "jane.roe@globex.test").id


def test_merge_webmail_and_work_via_meeting_participant_name(conn, acct):
    t1, t2 = add_thread(conn, acct, "t1", "A"), add_thread(conn, acct, "t2", "B")
    mail(conn, acct, t1, "m1", "inbound", "sam@gmail.com", name="Sam Lee", at=1)
    mail(conn, acct, t2, "m2", "inbound", "sam.lee@initech.test", name="Sam Lee", at=2)
    # Tom: same shape but no meeting evidence, so he stays two people
    mail(conn, acct, t1, "m3", "inbound", "tom@gmail.com", name="Tom Hale", at=3)
    mail(conn, acct, t2, "m4", "inbound", "tom.hale@initech.test", name="Tom Hale", at=4)
    for who in ("sam@gmail.com", "tom@gmail.com"):
        known(conn, acct, t1, who)
    for who in ("sam.lee@initech.test", "tom.hale@initech.test"):
        known(conn, acct, t2, who)
    repo.upsert_meeting(
        conn,
        Meeting(source_id="g1", title="Kickoff", meeting_at=day(5),
                participant_emails=["sam@gmail.com"],
                raw={"participants": [{"name": "Sam Lee", "company": "Initech",
                                       "email": "sam@gmail.com"}]}),
    )  # fmt: skip

    resolve_people(conn)
    sam = person_of(conn, "sam@gmail.com")
    assert sam.id == person_of(conn, "sam.lee@initech.test").id
    assert sam.company == "Initech" and sam.raw["meetings"] == 1  # company from Granola
    assert person_of(conn, "tom@gmail.com").id != person_of(conn, "tom.hale@initech.test").id


def test_two_different_people_with_the_same_name_stay_separate(conn, acct):
    t1, t2 = add_thread(conn, acct, "t1", "A"), add_thread(conn, acct, "t2", "B")
    mail(conn, acct, t1, "m1", "inbound", "john@acme.test", name="John Smith", at=1)
    mail(conn, acct, t2, "m2", "inbound", "john.smith@globex.test", name="John Smith", at=2)
    known(conn, acct, t1, "john@acme.test")
    known(conn, acct, t2, "john.smith@globex.test")
    report = resolve_people(conn)
    assert report.people_created == 2 and report.merges == 0
    a, b = person_of(conn, "john@acme.test"), person_of(conn, "john.smith@globex.test")
    assert a.id != b.id and (a.company, b.company) == ("Acme", "Globex")


def test_same_name_in_a_webmail_domain_alone_never_merges(conn, acct):
    t1, t2 = add_thread(conn, acct, "t1", "A"), add_thread(conn, acct, "t2", "B")
    mail(conn, acct, t1, "m1", "inbound", "john.s@gmail.com", name="John Smith", at=1)
    mail(conn, acct, t2, "m2", "inbound", "johnny@gmail.com", name="John Smith", at=2)
    known(conn, acct, t1, "john.s@gmail.com")
    known(conn, acct, t2, "johnny@gmail.com")
    assert resolve_people(conn).people_created == 2


def test_automated_senders_are_skipped(conn, acct):
    t = add_thread(conn, acct, "t1", "Hi")
    mail(conn, acct, t, "m1", "inbound", "noreply@service.test", name="Service", at=1)
    mail(conn, acct, t, "m2", "inbound", "news@deals.test", at=2)  # bulk-looking, never named
    mail(conn, acct, t, "m3", "inbound", "notifications@app.test", name="App", at=3)
    mail(conn, acct, t, "m4", "inbound", "news@writer.test", name="Nina Writer", at=4)  # named
    mail(conn, acct, t, "m5", "inbound", "carol@acme.test", name="Carol Diaz", at=5)
    for who in ("news@writer.test", "carol@acme.test"):
        known(conn, acct, t, who)

    report = resolve_people(conn)
    assert report.skipped_automated == 3  # never written to, so they would be skipped anyway
    assert report.people_created == 2
    assert person_of(conn, "noreply@service.test") is None
    assert person_of(conn, "news@deals.test") is None
    assert person_of(conn, "news@writer.test").name == "Nina Writer"


def test_recipient_formats_headers_and_other_account(conn, acct):
    other = repo.upsert_account(conn, Account(email="me2@owner.test"))
    t = add_thread(conn, other, "t9", "Hi")
    # bare recipient, name only known from the raw To header
    repo.upsert_message(
        conn,
        Message(thread_id=t.id, account_id=other.id, provider_message_id="x1",
                direction="outbound", from_email="me2@owner.test", to_emails=["dan@acme.test"],
                sent_at=day(1), body_text="Hello",
                raw={"headers": [hdr("To", '"Dan Fox" <dan@acme.test>')]}),
    )  # fmt: skip
    resolve_people(conn)
    dan = person_of(conn, "dan@acme.test")
    assert dan.name == "Dan Fox" and dan.raw["messages_out"] == 1
    assert person_of(conn, "me2@owner.test") is None  # every account address is an owner


def test_second_run_creates_nothing(conn, acct):
    t = add_thread(conn, acct, "t1", "Hi")
    mail(conn, acct, t, "m1", "inbound", "alice@acme.test", name="Alice Smith", at=1)
    mail(conn, acct, t, "m2", "inbound", "a.smith@acme.test", name="Alice Smith", at=2)
    mail(conn, acct, t, "m3", "inbound", "noreply@x.test", at=3)
    known(conn, acct, t, "alice@acme.test")
    known(conn, acct, t, "a.smith@acme.test")
    first = resolve_people(conn)
    assert first.people_created == 1
    again = resolve_people(conn)
    assert (again.people_created, again.emails_linked, again.merges, again.people_updated) == (
        0, 0, 0, 0,
    )  # fmt: skip
    assert again.skipped_automated == 1
    assert conn.execute("select count(*) from people").fetchone()[0] == 1


def test_new_address_extends_an_existing_person(conn, acct):
    t = add_thread(conn, acct, "t1", "Hi")
    mail(conn, acct, t, "m1", "inbound", "alice@acme.test", name="Alice Smith", at=1)
    known(conn, acct, t, "alice@acme.test")
    resolve_people(conn)
    first = person_of(conn, "alice@acme.test")
    mail(conn, acct, t, "m2", "inbound", "alice.s@acme.test", name="Alice Smith", at=2)
    known(conn, acct, t, "alice.s@acme.test")
    report = resolve_people(conn)
    assert (report.people_created, report.emails_linked, report.merges) == (0, 1, 1)
    assert person_of(conn, "alice.s@acme.test").id == first.id
    assert person_of(conn, "alice@acme.test").raw["messages_in"] == 2


def test_curated_name_and_company_are_kept(conn, acct):
    person = conn.execute(
        "insert into people (name, company) values ('Ally S.', 'ACME Corp') returning id"
    ).fetchone()[0]
    conn.execute("insert into person_emails values ('alice@acme.test', %s)", (person,))
    t = add_thread(conn, acct, "t1", "Hi")
    mail(conn, acct, t, "m1", "inbound", "alice@acme.test", name="Alice Smith", at=1)
    report = resolve_people(conn)
    assert report.people_created == 0 and report.people_updated == 1
    p = person_of(conn, "alice@acme.test")
    assert (p.name, p.company, p.primary_email) == ("Ally S.", "ACME Corp", "alice@acme.test")


def test_dry_run_reports_without_writing(conn, acct):
    t = add_thread(conn, acct, "t1", "Hi")
    mail(conn, acct, t, "m1", "inbound", "alice@acme.test", name="Alice Smith", at=1)
    known(conn, acct, t, "alice@acme.test")
    report = resolve_people(conn, dry_run=True)
    assert report.people_created == 1 and report.dry_run
    assert conn.execute("select count(*) from people").fetchone()[0] == 0
    assert conn.execute("select count(*) from person_emails").fetchone()[0] == 0


def test_lookups_for_unknown_addresses(conn):
    assert resolve_person(conn, None) is None
    assert resolve_person(conn, "nobody@x.test") is None
    assert person_addresses(conn, "Nobody <NoBody@x.test>") == ["nobody@x.test"]
    assert person_addresses(conn, None) == []


def test_resolve_cli(conn, acct, monkeypatch):
    t = add_thread(conn, acct, "t1", "Hi")
    mail(conn, acct, t, "m1", "inbound", "alice@acme.test", name="Alice Smith", at=1)
    known(conn, acct, t, "alice@acme.test")
    monkeypatch.setattr(cli.db, "connect", lambda: nullcontext(conn))
    dry = runner.invoke(cli.app, ["resolve", "--dry-run"])
    assert dry.exit_code == 0 and "people_created=1" in dry.output and "dry run" in dry.output
    out = runner.invoke(cli.app, ["resolve"])
    assert (
        "people_created=1 emails_linked=1 merges=0 skipped_automated=0 skipped_cold=0" in out.output
    )
    assert conn.execute("select count(*) from people").fetchone()[0] == 1


def test_cold_inbound_and_cc_only_addresses_create_nothing(conn, acct):
    t = add_thread(conn, acct, "t1", "Cold")
    mail(conn, acct, t, "c1", "inbound", "stranger@acme.test", name="Stan Ranger", at=1)
    mail(conn, acct, t, "c2", "inbound", "stranger@acme.test", name="Stan Ranger", at=2)
    # cc'd on mail from someone else: still nobody the user has written to
    mail(conn, acct, t, "c3", "inbound", "other@globex.test", name="Olga Other",
         cc=["bystander@initech.test"], at=3)  # fmt: skip
    report = resolve_people(conn)
    assert (report.people_created, report.emails_linked, report.skipped_cold) == (0, 0, 3)
    assert conn.execute("select count(*) from people").fetchone()[0] == 0
    assert conn.execute("select count(*) from person_emails").fetchone()[0] == 0

    # writing to one of them (or meeting one) turns only that address into a person
    known(conn, acct, t, "stranger@acme.test")
    repo.upsert_meeting(
        conn, Meeting(source_id="g9", title="Chat", meeting_at=day(5),
                      participant_emails=["other@globex.test"]),
    )  # fmt: skip
    report = resolve_people(conn)
    assert report.people_created == 2 and report.skipped_cold == 1  # bystander is still cold
    assert person_of(conn, "stranger@acme.test") and person_of(conn, "other@globex.test")
    assert person_of(conn, "bystander@initech.test") is None
