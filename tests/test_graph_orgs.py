"""Which organization is a thread with: names, keys, mailers, free mail, merging."""

from __future__ import annotations

import pytest

from graph_world import GREENHOUSE, accounts, headers
from relay import repo
from relay.graph import orgs
from relay.graph.link import link_thread
from relay.graph.orgs import resolve_org
from relay.models import PersonMemory
from test_drafting_support import add_message, add_thread, day

# --- pure helpers ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "key"),
    [
        ("Acme", "acme"),
        ("Vandelay AI", "vandelay"),
        ("Acme, Inc.", "acme"),
        ("Acme Corp LLC", "acme"),
        ("AI", "ai"),  # a suffix alone is the name
        ("Open  AI Ltd", "open"),
        ("hooli", "hooli"),
    ],
)
def test_org_key_drops_legal_suffixes_only_for_the_key(name, key):
    assert orgs.org_key(name) == key


def test_role_and_opportunity_keys():
    assert orgs.role_key("Business Development Representative (BDR)") == (
        "business development representative"
    )
    assert orgs.role_key(None) == "general"
    assert orgs.opportunity_key("acme", "application", None) == "acme|application|general"
    assert orgs.opportunity_key("vandelay", "application", "Expert Operations") == (
        "vandelay|application|expert operations"
    )


@pytest.mark.parametrize(
    ("domain", "registrable"),
    [
        ("mail.acme.co", "acme.co"),
        ("acme.co", "acme.co"),
        ("globex.au.teamtailor-mail.com", "teamtailor-mail.com"),
        ("jobs.x.co.uk", "x.co.uk"),
        ("hr.globex.com.au", "globex.com.au"),
        ("a.b.acme.co.in", "acme.co.in"),
        ("m.acme.com.br", "acme.com.br"),
        ("acme.co.jp", "acme.co.jp"),
        ("mail.acme.com.sg", "acme.com.sg"),
        ("mail.acme.co.nz", "acme.co.nz"),
    ],
)
def test_registrable_domain_handles_multi_part_suffixes(domain, registrable):
    assert orgs.registrable_domain(domain) == registrable


def test_mailers():
    for domain in ("us.greenhouse-mail.io", "jobs.lever.co", "app.ashbyhq.com", "e.read.ai",
                   "globex.au.teamtailor-mail.com", "calendly.com", "zoom.us",
                   "google.com", "acme.bamboohr.com"):  # fmt: skip
        assert orgs.is_mailer(domain), domain
    for domain in ("acme.co", "gmail.com", "greenhousefoods.com"):
        assert not orgs.is_mailer(domain), domain


@pytest.mark.parametrize(
    ("subject", "name"),
    [
        ("Interview Confirmation: Research Program Associate @ Vandelay AI", "Vandelay AI"),
        ("Acme - Business Development Representative (BDR) - Next Steps", "Acme"),
        ("Acme Application Update", "Acme"),
        ("Your application to Globex", "Globex"),
        ("Time confirmed: First steps with Globex", "Globex"),
        ("Software Engineer at Acme", "Acme"),
        ("Re: Hello | Initech", "Initech"),
    ],
)
def test_company_named_in_a_subject(subject, name):
    assert orgs.subject_companies(subject)[0] == name


def test_generic_subjects_name_no_company():
    for subject in (
        "Your application update",
        "Meeting tomorrow",
        "Re: quick question",
        "Invitation: Intro call @ Tue 3pm",
        "Lunch at 12:30",
        None,
    ):
        assert orgs.subject_companies(subject) == []


def test_existing_org_label_wins_in_a_subject():
    known = {"vandelay": "Vandelay AI"}
    assert orgs.subject_org(
        "Reminder for interview with Vandelay AI for the Research P...", known
    ) == (
        "vandelay",
        "Vandelay AI",
    )
    assert orgs.subject_org("Hello from vandelay ai", known) == ("vandelay", "Vandelay AI")


def test_display_name_cleaning():
    assert orgs.clean_display_name("Acme via Ashby", "ashbyhq.com") == "Acme"
    assert orgs.clean_display_name("Vandelay AI Hiring Team", "greenhouse.io") == "Vandelay AI"
    assert orgs.clean_display_name("Acme Careers", "lever.co") == "Acme"
    assert orgs.clean_display_name("Greenhouse", "us.greenhouse-mail.io") is None
    assert orgs.clean_display_name("Ashby", "ashbyhq.com") is None
    assert orgs.clean_display_name("no-reply", "ashbyhq.com") is None


def test_company_from_a_person_page():
    page = (
        "# Rae\n## Who they are\nRecruiter at **Acme**, based in Sydney.\n"
        "## Relationship\nfrom Acme"
    )
    assert orgs.company_from_page(page) == "Acme"
    assert orgs.company_from_page("# Rae\n## Relationship\nat Acme") is None
    assert orgs.company_from_page(None) is None


# --- resolving a thread ------------------------------------------------------------------


def thread_with(conn, account, key, subject, sender, *, raw=None, direction="inbound", to=None):
    thread = add_thread(conn, account, key, subject)
    kw = {"raw": raw} if raw else {}
    if direction == "inbound":
        add_message(conn, account, thread, f"{key}-m", "inbound", day(0), "hello",
                    from_email=sender, to_emails=[account.email], **kw)  # fmt: skip
    else:
        add_message(conn, account, thread, f"{key}-m", "outbound", day(0), "hello",
                    to_emails=to or [sender], **kw)  # fmt: skip
    return thread


def test_teamtailor_subdomain_names_the_company(conn):
    me, _ = accounts(conn)
    t = thread_with(conn, me, "f1", "Your application to Globex",
                    "jobs@globex.au.teamtailor-mail.com")  # fmt: skip
    ref = resolve_org(conn, t.id)
    assert (ref.key, ref.label) == ("globex", "Globex")


def test_ashby_display_name_and_subject_merge_with_the_domain(conn):
    me, _ = accounts(conn)
    by_name = thread_with(conn, me, "s1", "Acme Application Update", "no-reply@ashbyhq.com",
                          raw=headers("Acme via Ashby <no-reply@ashbyhq.com>"))  # fmt: skip
    by_subject = thread_with(conn, me, "s2", "Acme Application Update", "no-reply@ashbyhq.com")
    by_domain = thread_with(conn, me, "s3", "Chat", "rae@acme.co")
    refs = [resolve_org(conn, t.id) for t in (by_name, by_subject, by_domain)]
    assert {r.key for r in refs} == {"acme"}
    assert refs[2].domains == ("acme.co",)
    # one node once linked, however the organization was found
    for t in (by_name, by_subject, by_domain):
        link_thread(conn, t.id)
    assert conn.execute(
        "select count(*) from graph_nodes where kind = 'organization'"
    ).fetchone() == (1,)


def test_greenhouse_subject_merges_with_vandelay_domain(conn):
    me, _ = accounts(conn)
    first = thread_with(conn, me, "a1", "Interview with Vandelay AI", "hiring@vandelay.ai")
    link_thread(conn, first.id)  # creates the node from the domain
    ats = thread_with(
        conn, me, "a2", "Reminder for interview with Vandelay AI for the Research P...", GREENHOUSE
    )
    ref = resolve_org(conn, ats.id)
    assert (ref.key, ref.label) == ("vandelay", "Vandelay AI")
    link_thread(conn, ats.id)
    assert conn.execute(
        "select count(*) from graph_nodes where kind = 'organization'"
    ).fetchone() == (1,)


def test_a_new_domain_org_takes_the_subject_spelling(conn):
    me, _ = accounts(conn)
    t = thread_with(conn, me, "a3", "Interview with Vandelay AI", "hiring@vandelay.ai")
    assert resolve_org(conn, t.id).label == "Vandelay AI"
    plain = thread_with(conn, me, "a4", "Chat", "hiring@initech.com")
    assert resolve_org(conn, plain.id).label == "Initech"


def person(conn, email, name, company=None):
    pid = conn.execute(
        "insert into people (name, company) values (%s, %s) returning id", (name, company)
    ).fetchone()[0]
    conn.execute("insert into person_emails (email, person_id) values (%s, %s)", (email, pid))
    return pid


def test_freemail_recruiter_takes_the_company_from_the_person_page(conn):
    me, _ = accounts(conn)
    pid = person(conn, "rae.recruits@gmail.com", "Rae R", company="Wrong Co")
    repo.insert_person_memory(
        conn,
        PersonMemory(person_id=pid, page_md="# Rae R\n## Who they are\nTalent partner at Acme.\n"),
    )
    t = thread_with(conn, me, "g1", "Role", "rae.recruits@gmail.com")
    assert resolve_org(conn, t.id).key == "acme"  # the page beats people.company


def test_freemail_falls_back_to_people_company_then_the_subject_then_nothing(conn):
    me, _ = accounts(conn)
    person(conn, "dan@gmail.com", "Dan D", company="Initech")
    t1 = thread_with(conn, me, "g2", "Hello", "dan@gmail.com")
    assert resolve_org(conn, t1.id).key == "initech"
    t2 = thread_with(conn, me, "g3", "Your application to Globex", "someone@outlook.com")
    assert resolve_org(conn, t2.id).key == "globex"
    t3 = thread_with(conn, me, "g4", "Hello", "someone@yahoo.com")
    assert resolve_org(conn, t3.id) is None


def test_multi_part_suffix_gives_the_org(conn):
    me, _ = accounts(conn)
    t = thread_with(conn, me, "u1", "Hello", "jo@mail.x.co.uk")
    ref = resolve_org(conn, t.id)
    assert (ref.key, ref.label, ref.domains) == ("x", "X", ("x.co.uk",))


def test_majority_vote_and_ties_go_to_the_newest_message(conn):
    me, _ = accounts(conn)
    t = add_thread(conn, me, "v1", "Hello")
    add_message(conn, me, t, "v1-a", "inbound", day(0), "x", from_email="a@alpha.com",
                to_emails=[me.email])  # fmt: skip
    add_message(conn, me, t, "v1-b", "inbound", day(1), "x", from_email="b@beta.com",
                to_emails=[me.email])  # fmt: skip
    assert resolve_org(conn, t.id).key == "beta"  # a tie: the newest wins
    add_message(conn, me, t, "v1-c", "inbound", day(2), "x", from_email="c@alpha.com",
                to_emails=[me.email])  # fmt: skip
    add_message(conn, me, t, "v1-d", "inbound", day(3), "x", from_email="d@alpha.com",
                to_emails=[me.email])  # fmt: skip
    add_message(conn, me, t, "v1-e", "inbound", day(4), "x", from_email="e@beta.com",
                to_emails=[me.email])  # fmt: skip
    assert resolve_org(conn, t.id).key == "alpha"  # three votes to two


def test_outbound_recipients_are_the_fallback_when_nobody_wrote_in(conn):
    me, _ = accounts(conn)
    t = thread_with(conn, me, "o1", "Intro", "jo@acme.com", direction="outbound")
    assert resolve_org(conn, t.id).key == "acme"


def test_own_addresses_and_drafts_never_vote(conn):
    me, me2 = accounts(conn)
    t = add_thread(conn, me, "d1", "Note to self")
    add_message(conn, me, t, "d1-a", "inbound", day(0), "x", from_email=me2.email,
                to_emails=[me.email])  # fmt: skip
    add_message(conn, me, t, "d1-b", "outbound", day(1), "draft", labels=["DRAFT"],
                to_emails=["z@zed.com"])  # fmt: skip
    assert resolve_org(conn, t.id) is None
