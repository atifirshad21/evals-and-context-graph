"""Linking threads to opportunities, rejections, and an opportunity's status."""

from __future__ import annotations

import pytest

from graph_world import GREENHOUSE, RAE, acme_world, headers, vandelay_world
from relay import repo
from relay.graph.link import (
    OpportunityChoice,
    build,
    extract_role,
    link_recent_threads,
    link_thread,
    opportunity_for_thread,
    opportunity_status,
    sibling_threads,
    thread_kind,
)
from relay.graph.orgs import thread_mail
from relay.graph.store import current_edges
from relay.models import TriageDecision
from relay.triage.closed import closure
from test_drafting_support import add_message, add_thread, day

NOW = day(20)
ACME_KEY = "acme|application|business development representative"


class StubOpp:
    """OpportunityModel stub: returns `choice` (or a function of the payload), or raises."""

    model_name = "stub-opp"

    def __init__(self, choice=None, error: Exception | None = None):
        self.choice, self.error = choice, error
        self.calls: list = []

    def invoke(self, payload):
        self.calls.append(payload)
        if self.error:
            raise self.error
        return self.choice(payload) if callable(self.choice) else self.choice


def counts(conn):
    return tuple(
        conn.execute(f"select count(*) from {t}").fetchone()[0]
        for t in ("graph_nodes", "graph_edges")
    )


def about(conn, thread):
    (edge,) = current_edges(conn, src=("thread", thread.id), rel="ABOUT")
    return edge.dst_id


# --- Acme: four threads in two mailboxes, one application --------------------------------------


def test_the_four_acme_threads_land_on_one_opportunity(conn):
    w = acme_world(conn)
    report = build(conn, now=NOW)
    assert report.threads_linked == 4 and not report.skipped
    assert report.orgs == 1 and dict(report.opportunities) == {"application": 1}
    assert report.model_calls == 0
    opp = about(conn, w.t1)
    assert {about(conn, t) for t in (w.t1, w.t2, w.t3, w.t4)} == {opp}
    node = conn.execute("select key, label from graph_nodes where id = %s", (opp,)).fetchone()
    assert node == (ACME_KEY, "Business Development Representative")
    org = conn.execute(
        "select key, label, attrs from graph_nodes where kind='organization'"
    ).fetchone()
    assert org == ("acme", "Acme", {"domains": ["acme.co"]})


def test_the_rejection_only_ashby_thread_joins_in_pass_two(conn):
    w = acme_world(conn)
    # a thread the user never wrote in is not linked by itself, only the ones they took part in
    link_thread(conn, w.t1.id)
    link_thread(conn, w.t3.id)
    assert opportunity_for_thread(conn, w.t4.id) is None
    report = build(conn, now=NOW)
    assert opportunity_for_thread(conn, w.t4.id).key == ACME_KEY
    assert report.threads_linked == 4 and report.threads_changed == 2  # only t2 and t4 are new


def test_pass_two_ignores_threads_of_unknown_organizations(conn):
    w = acme_world(conn)
    stranger = add_thread(conn, w.me, "x-1", "Weekly digest")
    add_message(conn, w.me, stranger, "x-1a", "inbound", day(4), "news", from_email="a@unknown.io",
                to_emails=[w.me.email])  # fmt: skip
    report = build(conn, now=NOW)
    assert report.skipped["not_a_candidate"] == 1
    assert opportunity_for_thread(conn, stranger.id) is None


def test_a_closes_edge_carries_the_phrase_and_the_opportunity_is_closed(conn):
    w = acme_world(conn)
    report = build(conn, now=NOW)
    assert report.closures == 1
    opp = about(conn, w.t1)
    (edge,) = current_edges(conn, dst=("opportunity", opp), rel="CLOSES")
    assert edge.src == ("message", w.rejection.id)
    assert edge.evidence == "decided not to move forward" and edge.valid_from == day(12)
    assert edge.method == "rule"
    status = opportunity_status(conn, opp)
    assert not status.open and not status.reopened
    assert status.closed_via_thread_id == w.t4.id
    assert (
        status.closed_by.matched == "decided not to move forward"
        and status.closed_by.sent_at == day(12)
    )


def test_building_twice_writes_nothing_new(conn):
    acme_world(conn)
    build(conn, now=NOW)
    before = counts(conn)
    report = build(conn, now=NOW)
    assert counts(conn) == before
    assert report.threads_changed == 0 and report.closures == 0


def test_a_follow_up_on_the_hooli_thread_is_blocked_as_closed_via_a_sibling(conn):
    from relay.triage.followups import find_followup_candidates

    w = acme_world(conn)
    kw = {"now": NOW, "dry_run": True}
    before = find_followup_candidates(conn, w.me2.email, **kw)
    assert [c.skip_reason for c in before] == [None]  # the thread alone looks open
    build(conn, now=NOW)
    (cand,) = find_followup_candidates(conn, w.me2.email, **kw)
    assert cand.thread_id == w.t3.id
    assert cand.skip_reason == "closed"
    assert cand.skip_detail == 'closed in "Acme Application Update": decided not to move forward'
    found = closure(conn, w.t3.id)
    assert found.via_thread_id == w.t4.id and found.message_id == w.rejection.id


def test_a_later_inbound_message_on_any_acme_thread_reopens_it(conn):
    w = acme_world(conn)
    build(conn, now=NOW)
    opp = about(conn, w.t1)
    add_message(conn, w.me, w.t1, "st1-late", "inbound", day(15), "Actually, can we talk?",
                from_email=RAE, to_emails=[w.me.email])  # fmt: skip
    status = opportunity_status(conn, opp)
    assert status.open and status.reopened and status.closed_by is None
    assert closure(conn, w.t3.id) is None
    assert opportunity_status(conn, opp, as_of=day(14)).open is False  # as it stood before


def test_an_outbound_message_does_not_reopen(conn):
    w = acme_world(conn)
    build(conn, now=NOW)
    add_message(conn, w.me, w.t1, "st1-out", "outbound", day(15), "Sorry to hear that.",
                to_emails=[RAE])  # fmt: skip
    assert opportunity_status(conn, about(conn, w.t1)).open is False


def test_a_closure_after_the_as_of_time_does_not_count(conn):
    w = acme_world(conn)
    build(conn, now=NOW)
    assert closure(conn, w.t3.id, as_of=day(11)) is None  # the rejection came on day 12
    assert closure(conn, w.t3.id, as_of=day(13)).via_thread_id == w.t4.id
    opp = about(conn, w.t1)
    assert opportunity_status(conn, opp, as_of=day(11)).open
    assert [s.subject for s in sibling_threads(conn, w.t3.id, as_of=day(11))] == [
        "Acme Application Update",  # t2, day 5
        "Acme - Business Development Representative (BDR) - Next Steps",
    ]


def test_siblings_exclude_the_thread_and_are_newest_first_and_limited(conn):
    w = acme_world(conn)
    build(conn, now=NOW)
    siblings = sibling_threads(conn, w.t3.id)
    assert [s.thread_id for s in siblings] == [w.t4.id, w.t2.id, w.t1.id]
    first = siblings[0]
    assert first.account_email == w.me.email and first.last_direction == "inbound"
    assert first.last_message_at == day(12)
    assert len(sibling_threads(conn, w.t3.id, limit=2)) == 2
    assert sibling_threads(conn, w.t3.id)[2].last_direction == "outbound"  # t1: the user spoke last
    assert sibling_threads(conn, add_thread(conn, w.me, "lone", "x").id) == []


def test_people_at_the_organization_are_linked(conn):
    w = acme_world(conn)
    pid = conn.execute("insert into people (name) values ('Rae') returning id").fetchone()[0]
    conn.execute("insert into person_emails (email, person_id) values (%s, %s)", (RAE, pid))
    build(conn, now=NOW)
    (edge,) = current_edges(conn, rel="WORKS_AT")
    assert edge.src == ("person", pid)
    org = conn.execute("select id from graph_nodes where kind = 'organization'").fetchone()[0]
    assert edge.dst == ("organization", org)
    assert w.t1  # the mailer (Ashby) sender is not a person at the organization


# --- Vandelay: two roles at one company ----------------------------------------------------------


def test_two_roles_make_two_opportunities_and_one_rejection_closes_one(conn):
    w = vandelay_world(conn)
    report = build(conn, now=NOW)  # no model: the reminder falls back to general
    keys = {r[0] for r in conn.execute("select key from graph_nodes where kind = 'opportunity'")}
    assert keys == {
        "vandelay|application|research program associate",
        "vandelay|application|expert operations",
        "vandelay|application|general",
    }
    research, expert = about(conn, w.t1), about(conn, w.t2)
    assert research != expert and about(conn, w.t4) == research
    assert not opportunity_status(conn, research).open
    assert opportunity_status(conn, expert).open
    assert report.orgs == 1
    # the rejection closes the research thread and not the expert one
    assert closure(conn, w.t1.id).via_thread_id == w.t4.id
    assert closure(conn, w.t2.id) is None


def test_an_unclear_role_asks_the_model(conn):
    w = vandelay_world(conn)
    for t in (w.t1, w.t2):
        link_thread(conn, t.id)
    expert_key = "vandelay|application|expert operations"
    model = StubOpp(OpportunityChoice(opportunity_key=expert_key, reason="the expert role"))
    result = link_thread(conn, w.t3.id, model=model)
    assert len(model.calls) == 1 and result.model_calls == 1
    prompt = model.calls[0].user
    assert expert_key in prompt and "vandelay|application|research program associate" in prompt
    assert "This is a reminder about your interview." in prompt
    assert result.opportunity_key == expert_key
    (edge,) = current_edges(conn, src=("thread", w.t3.id), rel="ABOUT")
    assert (edge.method, edge.model, edge.prompt_version) == ("model", "stub-opp", "graph-link-v1")


def test_the_model_may_name_a_new_role(conn):
    w = vandelay_world(conn)
    for t in (w.t1, w.t2):
        link_thread(conn, t.id)
    model = StubOpp(OpportunityChoice(new_role="Data Annotator", reason="a third role"))
    result = link_thread(conn, w.t3.id, model=model)
    assert result.opportunity_key == "vandelay|application|data annotator"
    assert result.created_opportunity


def test_a_model_error_or_a_null_answer_falls_back_to_general(conn):
    w = vandelay_world(conn)
    for t in (w.t1, w.t2):
        link_thread(conn, t.id)
    failing = StubOpp(error=RuntimeError("model down"))
    result = link_thread(conn, w.t3.id, model=failing)
    assert result.opportunity_key == "vandelay|application|general" and len(failing.calls) == 1
    (edge,) = current_edges(conn, src=("thread", w.t3.id), rel="ABOUT")
    assert edge.method == "rule" and edge.model is None
    unsure = add_thread(conn, w.me, "ab-5", "Another reminder")
    add_message(conn, w.me, unsure, "ab5-a", "inbound", day(7), "Please confirm the interview.",
                from_email="no-reply@us.greenhouse-mail.io", to_emails=[w.me.email],
                raw=headers("Vandelay AI <" + GREENHOUSE + ">"))  # fmt: skip
    answer = StubOpp(OpportunityChoice(reason="cannot tell"))
    got = link_thread(conn, unsure.id, model=answer).opportunity_key
    assert got == "vandelay|application|general"


def test_no_model_means_no_call_and_a_thread_with_a_known_opportunity_is_not_asked_again(conn):
    w = vandelay_world(conn)
    for t in (w.t1, w.t2):
        link_thread(conn, t.id)
    assert link_thread(conn, w.t3.id).model_calls == 0
    model = StubOpp(OpportunityChoice(opportunity_key="vandelay|application|expert operations",
                                      reason="r"))  # fmt: skip
    again = link_thread(conn, w.t3.id, model=model)
    assert model.calls == [] and again.opportunity_key == "vandelay|application|general"
    assert again.new_link is False


# --- skipping, kinds, roles, re-linking ---------------------------------------------


def test_newsletters_and_unknown_orgs_are_skipped(conn):
    w = acme_world(conn)
    promo = add_thread(conn, w.me, "n-1", "Acme: 20% off")
    add_message(conn, w.me, promo, "n-1a", "inbound", day(4), "Sale!", from_email="hi@acme.co",
                to_emails=[w.me.email], labels=["INBOX", "CATEGORY_PROMOTIONS"])  # fmt: skip
    ruled = add_thread(conn, w.me, "n-2", "Acme news")
    news = add_message(conn, w.me, ruled, "n-2a", "inbound", day(4), "News",
                       from_email="hi@acme.co", to_emails=[w.me.email])  # fmt: skip
    repo.insert_triage_decision(
        conn,
        TriageDecision(message_id=news.id, account_id=w.me.id, label="ignore", reason="bulk",
                       model="rule:promo_label"),
    )  # fmt: skip
    unknown = add_thread(conn, w.me, "n-3", "Hello")
    add_message(conn, w.me, unknown, "n-3a", "inbound", day(4), "Hi", from_email="x@gmail.com",
                to_emails=[w.me.email])  # fmt: skip
    assert link_thread(conn, promo.id).reason == "newsletter"
    assert link_thread(conn, ruled.id).reason == "newsletter"
    assert link_thread(conn, unknown.id).reason == "no_org"
    assert counts(conn) == (0, 0)
    # the user's own reply makes it a conversation, whatever the label said
    add_message(conn, w.me, promo, "n-1b", "outbound", day(5), "Not interested, thanks.",
                to_emails=["hi@acme.co"])  # fmt: skip
    assert link_thread(conn, promo.id).linked


def test_dry_run_writes_nothing_but_reports_the_same(conn):
    acme_world(conn)
    dry = build(conn, now=NOW, dry_run=True)
    assert counts(conn) == (0, 0)
    assert dry.dry_run and "dry run" in dry.as_text()
    real = build(conn, now=NOW)
    assert (dry.threads_linked, dry.closures, dry.orgs) == (
        real.threads_linked, real.closures, real.orgs,
    )  # fmt: skip
    assert counts(conn)[0] == 2


def test_build_honours_the_account_and_the_window(conn):
    w = acme_world(conn)
    only_me2 = build(conn, account_email=w.me2.email, now=NOW)
    assert only_me2.threads_linked == 1 and opportunity_for_thread(conn, w.t3.id)
    assert opportunity_for_thread(conn, w.t1.id) is None
    stale = build(conn, since_days=3, now=day(60))
    assert stale.threads_linked == 0


def test_one_failing_thread_does_not_stop_the_build(conn, monkeypatch):
    w = acme_world(conn)
    from relay.graph.link import Linker

    real = Linker.link

    def flaky(self, thread_id):
        if thread_id == w.t2.id:
            raise RuntimeError("boom")
        return real(self, thread_id)

    monkeypatch.setattr(Linker, "link", flaky)
    report = build(conn, now=NOW)
    assert report.skipped["error"] == 1 and report.threads_linked == 3
    assert "boom" in report.as_text()


def test_kind_application_needs_hiring_words(conn):
    me = acme_world(conn).me
    chat = add_thread(conn, me, "c-1", "Lunch on Friday?")
    add_message(conn, me, chat, "c-1a", "inbound", day(1), "Want to grab lunch?",
                from_email="pal@initech.com", to_emails=[me.email])  # fmt: skip
    add_message(conn, me, chat, "c-1b", "outbound", day(2), "Sure.", to_emails=["pal@initech.com"])
    result = link_thread(conn, chat.id)
    assert (result.kind, result.opportunity_key) == ("conversation", "initech|conversation|general")
    assert thread_kind("Lunch", thread_mail(conn, chat.id)) == "conversation"
    assert thread_kind("Your interview", []) == "application"
    # hiring words in a quoted reply do not count
    quoted = add_thread(conn, me, "c-2", "Lunch")
    body = "Friday works.\n\n> about the role you applied for"
    add_message(conn, me, quoted, "c-2a", "inbound", day(1), body,
                from_email="pal@initech.com", to_emails=[me.email])  # fmt: skip
    assert thread_kind("Lunch", thread_mail(conn, quoted.id)) == "conversation"


@pytest.mark.parametrize(
    ("subject", "org", "role"),
    [
        ("Interview Confirmation: Research Program Associate @ Vandelay AI", "Vandelay AI",
         "Research Program Associate"),
        ("Expert Operations @ Vandelay AI", "Vandelay AI", "Expert Operations"),
        ("Update on Research Program Associate @ Vandelay AI", "Vandelay AI",
         "Research Program Associate"),
        ("Acme - Business Development Representative (BDR) - Next Steps", "Acme",
         "Business Development Representative"),
        ("Acme - Account Executive", "Acme", "Account Executive"),
        ("Re: Software Engineer at Acme", "Acme", "Software Engineer"),
        ("Your application for the Data Analyst position", "Acme", "Data Analyst"),
        ("Acme - Next Steps", "Acme", None),
        ("Acme Application Update", "Acme", None),
        ("Time confirmed: First steps with Globex", "Globex", None),
        ("Meeting @ Vandelay AI", "Vandelay AI", None),
        ("Lunch at 5pm", "Acme", None),
        (None, "Acme", None),
    ],
)  # fmt: skip
def test_role_extraction(subject, org, role):
    assert extract_role(subject, org) == role


def test_a_thread_moves_to_another_opportunity_when_its_role_appears(conn):
    w = acme_world(conn)
    build(conn, now=NOW)
    old = about(conn, w.t2)
    conn.execute(
        "update threads set subject = 'Acme - Account Executive - Next Steps' where id = %s",
        (w.t2.id,),
    )
    result = link_thread(conn, w.t2.id)
    new = about(conn, w.t2)
    assert result.new_link and new != old and result.role == "Account Executive"
    assert opportunity_for_thread(conn, w.t2.id).key == "acme|application|account executive"
    assert about(conn, w.t1) == old  # the others stay
    rows = conn.execute(
        "select active from graph_edges where src_id = %s and rel = 'ABOUT' order by created_at",
        (w.t2.id,),
    ).fetchall()
    assert rows == [(True,), (False,), (True,)]  # the old link was retracted, not edited


def test_a_rejection_moves_with_its_thread(conn):
    w = acme_world(conn)
    build(conn, now=NOW)
    old = about(conn, w.t4)
    conn.execute(
        "update threads set subject = 'Acme - Account Executive - Update' where id = %s",
        (w.t4.id,),
    )
    link_thread(conn, w.t4.id)
    assert opportunity_status(conn, old).open
    new = about(conn, w.t4)
    assert not opportunity_status(conn, new).open


def test_link_recent_threads_counts_new_links_and_closures(conn):
    w = acme_world(conn)
    assert link_recent_threads(conn, w.me.email, since_days=30, now=NOW) == (3, 1)
    assert link_recent_threads(conn, w.me.email, since_days=30, now=NOW) == (0, 0)
    assert link_recent_threads(conn, w.me2.email, since_days=30, now=NOW) == (1, 0)
