"""Forwarded mail, role junk, merging inside an organization, and relinking.

Every company and person here is invented.
"""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from graph_world import accounts, stuut_world
from relay.graph import cli as graph_cli
from relay.graph.link import (
    Linker,
    _role_ok,
    build,
    extract_role,
    link_thread,
    opportunity_for_thread,
    opportunity_status,
)
from relay.graph.orgs import Forward, ThreadMail, forward_of, load_forwarders
from relay.graph.store import current_edges
from relay.triage import closed
from relay.triage.closed import closure
from relay.triage.followups import skip_reason
from test_drafting_support import add_message, add_thread, day
from test_triage_followups import _Borrowed

NOW = day(40)
runner = CliRunner()
FORWARDER = "pat.alt@forwardbox.example"


def count(conn, sql):
    return conn.execute(sql).fetchone()[0]


def mail(body, **kw):
    return ThreadMail(None, "inbound", "x@y.example", [], day(0), body, [], None, **kw)


# --- forwarded mail ---------------------------------------------------------------------


def forwarded(company: str, sender: str, text: str) -> str:
    return (
        "FYI, see below.\n\n---------- Forwarded message ---------\n"
        f"From: {company} Talent <{sender}>\nDate: Mon, 3 Aug 2026\n"
        f"Subject: Your application to {company}\nTo: Pat <pat@example.test>\n\n{text}"
    )


def forwarding_world(conn):
    """Three companies. In each, one thread the user took part in with the company's own
    recruiter, and one thread where the user's other mailbox forwarded the rejection."""
    me, _ = accounts(conn)
    person = conn.execute("insert into people (name) values ('Pat Alt') returning id").fetchone()[0]
    conn.execute(
        "insert into person_emails (email, person_id) values (%s, %s)", (FORWARDER, person)
    )
    companies = ["Zebrafield", "Quillmark", "Tarnwick"]
    for i, company in enumerate(companies):
        domain = f"{company.lower()}.example"
        sender = f"talent@{domain}"
        a = add_thread(conn, me, f"fa-{i}", f"Your application to {company}")
        add_message(conn, me, a, f"fa-{i}-a", "inbound", day(i), "Thanks for applying, next steps.",
                    from_email=sender, to_emails=[me.email])  # fmt: skip
        add_message(conn, me, a, f"fa-{i}-b", "outbound", day(i + 1), "Sounds good.",
                    to_emails=[sender])  # fmt: skip
        b = add_thread(conn, me, f"fb-{i}", f"Fwd: Your application to {company}")
        add_message(
            conn, me, b, f"fb-{i}-a", "inbound", day(10 + i),
            forwarded(company, sender, "We have decided to move forward with other candidates."),
            from_email=FORWARDER, to_emails=[me.email],
        )  # fmt: skip
    return me, companies


def test_forwarded_rejections_are_attributed_to_their_original_sender(conn):
    forwarding_world(conn)
    report = build(conn, now=NOW)
    labels = {r[0] for r in conn.execute("select label from graph_nodes where kind='organization'")}
    assert labels == {"Zebrafield", "Quillmark", "Tarnwick"}  # no forwarder organization
    assert report.orgs == 3 and report.threads_linked == 6
    opps = conn.execute("select id from graph_nodes where kind = 'opportunity'").fetchall()
    assert len(opps) == 3
    assert all(not opportunity_status(conn, o).open for (o,) in opps)
    assert count(conn, "select count(*) from graph_edges where rel = 'CLOSES'") == 3
    # the forwarder is not a person at any organization, though it has a person record
    assert current_edges(conn, rel="WORKS_AT") == []


def test_a_forwarded_rejection_blocks_the_follow_up_in_the_other_thread(conn):
    me, _ = forwarding_world(conn)
    build(conn, now=NOW)
    thread = conn.execute("select id from threads where subject = 'Your application to Quillmark'")
    reason = skip_reason(conn, thread.fetchone()[0])
    assert reason == (
        "closed",
        'closed in "Fwd: Your application to Quillmark": move forward with other candidates',
    )


def test_an_address_that_only_forwards_is_not_an_organization(conn):
    me, _ = accounts(conn)
    t = add_thread(conn, me, "fw-1", "Fwd: something")
    add_message(conn, me, t, "fw-1a", "inbound", day(0), "fyi", from_email=FORWARDER,
                to_emails=[me.email])  # fmt: skip
    assert load_forwarders(conn, [FORWARDER, "talent@other.example"]) == {FORWARDER}
    assert build(conn, now=NOW).threads_linked == 0  # no company anywhere in it
    # one ordinary message from the same address makes it an ordinary correspondent
    t2 = add_thread(conn, me, "fw-2", "Lunch?")
    add_message(conn, me, t2, "fw-2a", "inbound", day(1), "Lunch?", from_email=FORWARDER,
                to_emails=[me.email])  # fmt: skip
    assert load_forwarders(conn, [FORWARDER]) == set()


def test_forward_without_a_header_block_falls_back_to_the_subject_company(conn):
    me, _ = accounts(conn)
    known = add_thread(conn, me, "fs-0", "Your application to Quillmark")
    add_message(conn, me, known, "fs-0a", "inbound", day(0), "Thanks for applying.",
                from_email="talent@quillmark.example", to_emails=[me.email])  # fmt: skip
    add_message(conn, me, known, "fs-0b", "outbound", day(1), "Thanks.",
                to_emails=["talent@quillmark.example"])  # fmt: skip
    t = add_thread(conn, me, "fs-1", "Fwd: Your application to Quillmark")
    add_message(conn, me, t, "fs-1a", "inbound", day(5), "no header block, just words",
                from_email=FORWARDER, to_emails=[me.email])  # fmt: skip
    build(conn, now=NOW)
    assert opportunity_for_thread(conn, t.id).org_label == "Quillmark"


def test_forward_detection():
    body = forwarded("Zebrafield", "talent@zebrafield.example", "No.")
    assert forward_of("Fwd: x", mail(body), first=True) == Forward(
        "talent@zebrafield.example", "Zebrafield Talent"
    )
    assert forward_of("Hello", mail(body), first=False) is not None  # the marker decides
    apple = "Begin forwarded message:\n\n> From: Ada Roe <ada@mailer.example>\n> Subject: x"
    assert forward_of("Hello", mail(apple), first=True).address == "ada@mailer.example"
    assert forward_of("FW: x", mail("no block"), first=True) == Forward(None, None)
    assert (
        forward_of("FW: x", mail("no block"), first=False) is None
    )  # a reply in a forwarded thread
    assert forward_of("Hello", mail("From: someone@x.example"), first=True) is None


def test_a_forward_through_a_hiring_mailer_uses_the_mailer_rules(conn):
    me, _ = accounts(conn)
    t = add_thread(conn, me, "fm-1", "Fwd: Application update")
    body = (
        "---------- Forwarded message ---------\n"
        "From: Zebrafield via Ashby <no-reply@ashbyhq.com>\n\n"
        "We have decided to move forward with other candidates."
    )
    add_message(conn, me, t, "fm-1a", "inbound", day(0), body, from_email=FORWARDER,
                to_emails=[me.email])  # fmt: skip
    add_message(conn, me, t, "fm-1b", "outbound", day(1), "Understood.", to_emails=[FORWARDER])
    result = link_thread(conn, t.id)
    assert result.org_label == "Zebrafield"


# --- role junk --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "subject",
    [
        "\U0001f5d3 Interview with Quillmark on August 4, 2026 @ Quillmark",
        "Interview with Quillmark on August 4, 2026 @ Quillmark",
        "Call on Tuesday @ Quillmark",
        "Quillmark - Quillmark Interview - Reminder",
        "Account Executive 2026 @ Quillmark",
        "Head of the Very Long Winded Regional Partnerships and Alliances Team @ Quillmark",
        "Growth ✨ Lead @ Quillmark",
    ],
)
def test_junk_is_not_a_role(subject):
    assert extract_role(subject, "Quillmark") is None


@pytest.mark.parametrize(
    ("role", "ok"),
    [
        ("Business Development Representative", True),
        ("Senior Engineer, Platform", True),
        ("Sales / Partnerships Lead", True),
        ("Research & Insights Analyst", True),
        ("Interview with Quillmark", False),
        ("Product Manager 2", False),
        ("Account Executive, August", False),
        ("Friday Designer", False),
        ("Data Analyst (Quillmark)", True),  # parentheticals are stripped before the check
        ("Quillmark Operations Lead", False),
        ("Application Engineer", False),
        ("One Two Three Four Five Six Seven Eight Nine", False),
    ],
)
def test_role_ok(role, ok):
    from relay.graph.link import _clean_role

    assert _role_ok(_clean_role(role), "Quillmark") is ok


# --- merging inside an organization -----------------------------------------------------

HR = "hr@orbitly.example"


def orbitly_world(conn, *, role_mail_after_rejection=False, second_role=False):
    """A general application thread rejected on day 10, and a role thread whose mail stops on
    day 3 (or continues on day 12)."""
    me, _ = accounts(conn)
    general = add_thread(conn, me, "ob-g", "Orbitly Application Update")
    add_message(conn, me, general, "ob-g1", "inbound", day(0), "Thanks for your application.",
                from_email=HR, to_emails=[me.email])  # fmt: skip
    add_message(conn, me, general, "ob-g2", "outbound", day(1), "Thank you.", to_emails=[HR])
    add_message(conn, me, general, "ob-g3", "inbound", day(10),
                "We have decided to move forward with other candidates.",
                from_email=HR, to_emails=[me.email])  # fmt: skip
    role = add_thread(conn, me, "ob-r", "Orbitly - Data Analyst - Next Steps")
    add_message(conn, me, role, "ob-r1", "inbound", day(2), "Next steps for the role.",
                from_email=HR, to_emails=[me.email])  # fmt: skip
    add_message(conn, me, role, "ob-r2", "outbound", day(3), "Great.", to_emails=[HR])
    if role_mail_after_rejection:
        add_message(conn, me, role, "ob-r3", "inbound", day(12), "Can you talk Friday?",
                    from_email=HR, to_emails=[me.email])  # fmt: skip
    if second_role:
        other = add_thread(conn, me, "ob-o", "Orbitly - Designer - Next Steps")
        add_message(conn, me, other, "ob-o1", "inbound", day(2.5), "Next steps for the role.",
                    from_email=HR, to_emails=[me.email])  # fmt: skip
        add_message(conn, me, other, "ob-o2", "outbound", day(3.5), "Great.", to_emails=[HR])
    return me, general, role


def test_a_general_rejection_closes_the_role_opportunities_that_were_quiet(conn):
    _, general, role = orbitly_world(conn)
    build(conn, now=NOW)
    g, r = opportunity_for_thread(conn, general.id), opportunity_for_thread(conn, role.id)
    assert g.key == "orbitly|application|general" and r.key == "orbitly|application|data analyst"
    status = opportunity_status(conn, r.id)
    assert not status.open and status.closed_via_thread_id == general.id
    assert status.closed_by.matched == "move forward with other candidates"
    # the follow-up rule and the drafter's closure check read the same status
    assert closure(conn, role.id).via_thread_id == general.id
    assert skip_reason(conn, role.id)[0] == "closed"
    # the in-memory status the linker uses agrees
    linker = Linker(conn, [general.id, role.id])
    assert linker.is_open(r.id) is False and linker.is_open(g.id) is False


def test_a_role_with_mail_after_the_general_rejection_stays_open(conn):
    _, general, role = orbitly_world(conn, role_mail_after_rejection=True)
    build(conn, now=NOW)
    r = opportunity_for_thread(conn, role.id)
    assert opportunity_status(conn, r.id).open
    assert closure(conn, role.id) is None
    assert Linker(conn, [role.id]).is_open(r.id) is True
    # as of a time before that later mail it would have been closed
    assert not opportunity_status(conn, r.id, as_of=day(11)).open


def test_a_role_rejection_closes_only_that_role(conn):
    me, general, role = orbitly_world(conn, second_role=True)
    other = conn.execute("select id from threads where subject like '%Designer%'").fetchone()[0]
    add_message(conn, me, role, "ob-r9", "inbound", day(4), "We will not be moving forward.",
                from_email=HR, to_emails=[me.email])  # fmt: skip
    # rebuild the story without the general rejection reaching the second role: it is quiet
    # after day 3.5, so the general closure (day 10) covers it, but the role rejection on the
    # first role must not be what closes it
    build(conn, now=NOW)
    designer = opportunity_for_thread(conn, other)
    status = opportunity_status(conn, designer.id)
    assert status.closed_via_thread_id == general.id  # closed by the umbrella, not the role


def test_a_role_rejection_does_not_close_the_general_application(conn):
    me, general, role = orbitly_world(conn)
    conn.execute("delete from messages where provider_message_id = 'ob-g3'")
    add_message(conn, me, role, "ob-r9", "inbound", day(4), "We will not be moving forward.",
                from_email=HR, to_emails=[me.email])  # fmt: skip
    build(conn, now=NOW)
    assert not opportunity_status(conn, opportunity_for_thread(conn, role.id).id).open
    assert opportunity_status(conn, opportunity_for_thread(conn, general.id).id).open


def test_show_reflects_the_general_closure(conn, monkeypatch):
    orbitly_world(conn)
    build(conn, now=NOW)
    monkeypatch.setattr(graph_cli.db, "connect", lambda: _Borrowed(conn))
    out = runner.invoke(graph_cli.app, ["show", "--company", "Orbitly"]).output
    assert "application: Data Analyst  (closed 2026-09-11" in out
    assert "application: General application  (closed 2026-09-11" in out


# --- conversations that belong to an application ----------------------------------------


def scheduling_world(conn, *, extra_application=False):
    me, _ = accounts(conn)
    app = add_thread(conn, me, "sc-a", "Orbitly - Data Analyst - Next Steps")
    add_message(conn, me, app, "sc-a1", "inbound", day(0), "Next steps for the role.",
                from_email=HR, to_emails=[me.email])  # fmt: skip
    add_message(conn, me, app, "sc-a2", "outbound", day(5), "Great.", to_emails=[HR])
    if extra_application:
        other = add_thread(conn, me, "sc-b", "Orbitly - Designer - Next Steps")
        add_message(conn, me, other, "sc-b1", "inbound", day(1), "Next steps for the role.",
                    from_email=HR, to_emails=[me.email])  # fmt: skip
        add_message(conn, me, other, "sc-b2", "outbound", day(6), "Great.", to_emails=[HR])
    near = add_thread(conn, me, "sc-n", "Quick call tomorrow")
    add_message(conn, me, near, "sc-n1", "inbound", day(8), "Does 3pm work for a chat?",
                from_email=HR, to_emails=[me.email])  # fmt: skip
    add_message(conn, me, near, "sc-n2", "outbound", day(9), "Yes.", to_emails=[HR])
    far = add_thread(conn, me, "sc-f", "Coffee sometime")
    add_message(conn, me, far, "sc-f1", "inbound", day(40), "Want to catch up over coffee?",
                from_email=HR, to_emails=[me.email])  # fmt: skip
    add_message(conn, me, far, "sc-f2", "outbound", day(41), "Sure.", to_emails=[HR])
    return app, near, far


def test_a_scheduling_conversation_joins_the_only_application(conn):
    app, near, far = scheduling_world(conn)
    build(conn, now=day(60))
    app_opp = opportunity_for_thread(conn, app.id)
    assert opportunity_for_thread(conn, near.id).id == app_opp.id  # within 14 days of its last mail
    far_opp = opportunity_for_thread(conn, far.id)
    assert far_opp.kind == "conversation" and far_opp.key == "orbitly|conversation|general"


def test_a_conversation_stays_separate_when_there_are_two_applications(conn):
    _, near, _ = scheduling_world(conn, extra_application=True)
    build(conn, now=day(60))
    assert opportunity_for_thread(conn, near.id).key == "orbitly|conversation|general"


# --- relinking --------------------------------------------------------------------------


def test_relink_retracts_a_closes_edge_the_patterns_no_longer_match(conn, monkeypatch):
    w = stuut_world(conn)
    build(conn, now=NOW)
    assert closure(conn, w.t3.id) is not None
    monkeypatch.setattr(closed, "REJECTION_PATTERNS", ())
    report = build(conn, now=NOW, relink=True)
    assert (
        report.closures_retracted == 1
        and "relink: retracted links=0 closures=1" in report.as_text()
    )
    assert closure(conn, w.t3.id) is None
    assert current_edges(conn, rel="CLOSES") == []
    active = conn.execute("select active from graph_edges where rel = 'CLOSES' order by created_at")
    assert active.fetchall() == [(True,), (False,)]  # retracted by a new row, nothing edited
    monkeypatch.undo()
    assert build(conn, now=NOW, relink=True).closures == 1  # and written again when they match


def test_relink_moves_a_thread_off_a_stale_opportunity_and_show_hides_the_orphan(conn, monkeypatch):
    me, _ = accounts(conn)
    t = add_thread(conn, me, "rl-1", "Growth Marketer @ Quillmark")
    add_message(conn, me, t, "rl-1a", "inbound", day(0), "About the role.",
                from_email="talent@quillmark.example", to_emails=[me.email])  # fmt: skip
    add_message(
        conn, me, t, "rl-1b", "outbound", day(1), "Thanks.", to_emails=["talent@quillmark.example"]
    )
    build(conn, now=NOW)
    assert opportunity_for_thread(conn, t.id).key == "quillmark|application|growth marketer"
    conn.execute("update threads set subject = 'Quillmark - Next Steps' where id = %s", (t.id,))

    plain = build(conn, now=NOW)  # an ordinary build keeps the link
    assert plain.threads_changed == 0
    report = build(conn, now=NOW, relink=True)
    assert report.links_retracted == 1 and report.threads_changed == 1
    assert opportunity_for_thread(conn, t.id).key == "quillmark|application|general"

    monkeypatch.setattr(graph_cli.db, "connect", lambda: _Borrowed(conn))
    out = runner.invoke(graph_cli.app, ["show", "--company", "Quillmark"]).output
    assert "General application" in out and "Growth Marketer" not in out  # the orphan is hidden
    stats = runner.invoke(graph_cli.app, ["stats"]).output.splitlines()
    assert stats[0].startswith("organizations: 1") and stats[1].startswith("opportunities: 1 ")
    # the orphan node is still there: nodes are never deleted
    assert count(conn, "select count(*) from graph_nodes where kind = 'opportunity'") == 2


def test_relink_unlinks_a_thread_that_no_longer_belongs(conn):
    w = stuut_world(conn)
    build(conn, now=NOW)
    assert opportunity_for_thread(conn, w.t2.id) is not None
    conn.execute(
        "update messages set labels = array['INBOX', 'CATEGORY_PROMOTIONS'] "
        "where provider_message_id = 'st2-a'"
    )
    report = build(conn, now=NOW, relink=True)
    assert opportunity_for_thread(conn, w.t2.id) is None
    assert report.links_retracted == 1 and report.skipped["newsletter"] == 1
    assert opportunity_for_thread(conn, w.t1.id) is not None  # the others stay


def test_relink_cli_flag(conn, monkeypatch):
    stuut_world(conn)
    monkeypatch.setattr(graph_cli.db, "connect", lambda: _Borrowed(conn))
    runner.invoke(graph_cli.app, ["build", "--no-model", "--since-days", "5000"])
    result = runner.invoke(
        graph_cli.app, ["build", "--relink", "--dry-run", "--no-model", "--since-days", "5000"]
    )
    assert result.exit_code == 0, result.output
    assert "relink: retracted links=0 closures=0" in result.output
