"""Decisions as graph nodes: derived read-only, with the situation and outcome as of a time."""

from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

from typer.testing import CliRunner

from graph_world import ASHBY, RAE, accounts, acme_world, headers, vandelay_world
from relay import repo
from relay.graph import cli as graph_cli
from relay.graph import decisions as dg
from relay.graph import link
from relay.graph.link import build
from relay.models import Decision, Draft, Outcome
from test_drafting_support import add_message, add_thread, day
from test_triage_followups import _Borrowed

NOW = day(20)
runner = CliRunner()


def _decide(conn, thread, *, at, label="accept", source="inbox", trajectory=None, **kw):
    draft = repo.insert_draft(
        conn,
        Draft(
            thread_id=thread.id,
            kind="reply",
            body="agent draft",
            trajectory=trajectory,
            created_at=at,
            **kw,
        ),
    )
    decision = repo.insert_decision(
        conn,
        Decision(
            draft_id=draft.id,
            label=label,
            source=source,
            created_at=at,
            edit_category="style_tone" if label == "edit" else None,
        ),
    )
    return draft, decision


def _outcome(conn, thread, draft, kind, at, message=None):
    repo.insert_outcome(
        conn,
        Outcome(
            thread_id=thread.id,
            draft_id=draft.id,
            kind=kind,
            observed_at=at,
            evidence={"message_id": str(message.id)} if message else None,
        ),
    )


def _world(conn):
    w = acme_world(conn)
    build(conn, now=NOW)
    return w


def _by_decision(nodes):
    return {n.decision_id: n for n in nodes}


def _node(conn, decision, **kw):
    return _by_decision(dg.decision_nodes(conn, **kw)).get(decision.id)


# --- edges and the situation as of the decision ---------------------------------------------


def test_node_is_on_its_thread_and_about_the_opportunity_linked_at_decision_time(conn):
    w = _world(conn)
    _, decision = _decide(conn, w.t1, at=day(1.5), label="edit")

    node = _node(conn, decision)

    assert node.thread_id == w.t1.id and node.account_email == w.me.email
    assert node.opportunity_id is not None and node.org_label == "Acme"
    edges = dg.decision_edges(node)
    assert ("ON", "thread", str(w.t1.id)) in edges
    assert ("ABOUT", "opportunity", str(node.opportunity_id)) in edges
    assert node.situation.opportunity_open is True
    assert node.situation.nudge_count == 1  # the user's day-1 message is the tail
    assert node.situation.quiet_days == 1.5  # since the day-0 inbound message
    assert (node.label, node.edit_category, node.agent_draft) == (
        "edit",
        "style_tone",
        "agent draft",
    )


def test_an_about_edge_created_after_the_decision_is_ignored(conn):
    w = _world(conn)
    # t2's first message (and so its ABOUT edge) is day 5: a day-3 decision has no opportunity
    _, early = _decide(conn, w.t2, at=day(3))
    _, late = _decide(conn, w.t2, at=day(6))

    early_node, late_node = _node(conn, early), _node(conn, late)

    assert early_node.opportunity_id is None
    assert early_node.situation.opportunity_open is None
    assert not any(rel == "ABOUT" for rel, _, _ in dg.decision_edges(early_node))
    assert late_node.opportunity_id is not None


def test_a_closed_opportunity_is_not_open_in_the_situation(conn):
    w = _world(conn)
    _, before = _decide(conn, w.t3, at=day(11))
    _, after = _decide(conn, w.t3, at=day(14))

    assert _node(conn, before).situation.opportunity_open is True
    assert _node(conn, after).situation.opportunity_open is False


# --- backfill time ----------------------------------------------------------------------------


def test_backfill_decided_at_is_the_real_reply_time_not_the_backfill_run(conn):
    w = _world(conn)
    ran = day(40)
    _, decision = _decide(
        conn, w.t3, at=ran, source="backfill", trajectory={"reply_message_id": str(w.last.id)}
    )

    node = _node(conn, decision)

    assert node.decided_at == day(10) != ran
    # the reply being judged is not part of its own situation
    assert node.situation.nudge_count == 0
    assert node.situation.quiet_days == 2.0  # since the day-8 inbound message
    assert _node(conn, decision, as_of=day(11)) is not None
    assert _node(conn, decision, as_of=day(9)) is None  # created later, happened later


def test_backfill_without_reply_id_anchors_on_the_latest_outbound_after_the_trigger(conn):
    w = _world(conn)
    draft, decision = _decide(conn, w.t3, at=day(40), source="backfill", trajectory={})
    assert _node(conn, decision).decided_at == day(10)


def test_a_backfill_whose_reply_cannot_be_found_is_left_out_under_as_of(conn):
    w = _world(conn)
    # t2 holds no message from the user, so the real reply cannot be found
    _, decision = _decide(conn, w.t2, at=day(40), source="backfill", trajectory={})

    assert _node(conn, decision) is not None  # no cut-off to respect: anchored on its own time
    assert _node(conn, decision, as_of=day(60)) is None  # its time is unknown
    # an inbox decision always has its time
    _, inbox = _decide(conn, w.t2, at=day(41))
    assert _node(conn, inbox, as_of=day(60)) is not None


def test_parse_used_unions_the_precedents_into_the_decisions():
    a, b, c = uuid4(), uuid4(), uuid4()
    used = dg.parse_used({"decisions": [str(a), str(b)], "precedents": [str(b), str(c), "junk"]})
    assert used.decisions == (a, b, c)
    assert dg.parse_used({"precedents": [str(c)]}).decisions == (c,)
    assert dg.parse_used({"decisions": [str(a)], "precedents": "oops"}).decisions == (a,)
    assert dg.parse_used({}).decisions == ()


# --- outcomes ---------------------------------------------------------------------------------


def test_a_reply_that_is_a_rejection_becomes_rejected(conn):
    w = _world(conn)
    draft, decision = _decide(conn, w.t3, at=day(14))
    _outcome(conn, w.t3, draft, "replied", w.rejection.sent_at, w.rejection)

    outcome = _node(conn, decision).outcome

    assert outcome.kind == "rejected" and outcome.via == "reply"
    assert outcome.message_id == w.rejection.id


def test_a_plain_reply_stays_replied(conn):
    w = _world(conn)
    draft, decision = _decide(conn, w.t3, at=day(14))
    (reply_id,) = conn.execute(
        "select id from messages where provider_message_id = 'st3-c'"
    ).fetchone()
    _outcome(conn, w.t3, draft, "replied", day(15), SimpleNamespace(id=reply_id))

    outcome = _node(conn, decision).outcome

    assert outcome.kind == "replied" and outcome.via is None and outcome.observed_at == day(15)
    assert outcome.message_id == reply_id


def test_an_open_opportunity_closed_within_14_days_makes_rejected(conn):
    w = _world(conn)
    draft, decision = _decide(conn, w.t1, at=day(1.5))  # open then, rejected on day 12
    _outcome(conn, w.t1, draft, "replied", day(3))

    outcome = _node(conn, decision).outcome

    assert outcome.kind == "rejected" and outcome.via == "window"
    assert outcome.observed_at == w.rejection.sent_at and outcome.message_id == w.rejection.id


def test_a_closure_beyond_14_days_does_not_count(conn):
    me, _ = accounts(conn)
    first = add_thread(conn, me, "late-1", "Acme - Business Development Representative (BDR)")
    add_message(conn, me, first, "late1-a", "inbound", day(0), "Thanks for applying to Acme.",
                from_email=RAE, to_emails=[me.email])  # fmt: skip
    add_message(conn, me, first, "late1-b", "outbound", day(1), "Thank you.", to_emails=[RAE])
    last = add_thread(conn, me, "late-2", "Acme Application Update")
    add_message(
        conn, me, last, "late2-a", "inbound", day(30),
        "After review we have decided not to move forward with your application.",
        from_email=ASHBY, to_emails=[me.email], raw=headers("Acme via Ashby <" + ASHBY + ">"),
    )  # fmt: skip
    build(conn, now=day(40))
    _, decision = _decide(conn, first, at=day(1.5))

    node = _node(conn, decision)

    assert node.opportunity_id is not None and node.situation.opportunity_open is True
    assert node.outcome is None  # closed on day 30, 28 days after the decision
    assert link.opportunity_status(conn, node.opportunity_id).open is False


def test_ignore_decisions_have_no_rejection_by_window(conn):
    w = _world(conn)
    _, decision = _decide(conn, w.t1, at=day(1.5), label="ignore")
    assert _node(conn, decision).outcome is None


def test_meeting_booked_wins_over_everything(conn):
    w = _world(conn)
    draft, decision = _decide(conn, w.t1, at=day(1.5))
    _outcome(conn, w.t1, draft, "replied", w.rejection.sent_at, w.rejection)
    _outcome(conn, w.t1, draft, "meeting_booked", day(4))
    _outcome(conn, w.t1, draft, "no_reply_7d", day(9))

    assert _node(conn, decision).outcome.kind == "meeting_booked"


def test_the_two_no_reply_windows_collapse_to_one_outcome(conn):
    w = _world(conn)
    draft, decision = _decide(conn, w.t3, at=day(14))
    _outcome(conn, w.t3, draft, "no_reply_14d", day(28))
    _outcome(conn, w.t3, draft, "no_reply_7d", day(21))

    outcome = _node(conn, decision).outcome

    assert outcome.kind == "no_reply" and outcome.observed_at == day(21)
    assert [e for e in dg.decision_edges(_node(conn, decision)) if e[0] == "RESULTED_IN"] == [
        ("RESULTED_IN", "outcome", "no_reply")
    ]


# --- as of ------------------------------------------------------------------------------------


def test_as_of_hides_later_decisions_and_later_outcomes(conn):
    w = _world(conn)
    draft, early = _decide(conn, w.t3, at=day(14))
    _, late = _decide(conn, w.t3, at=day(18))
    _outcome(conn, w.t3, draft, "no_reply_7d", day(21))

    nodes = dg.decision_nodes(conn, as_of=day(16))

    assert [n.decision_id for n in nodes] == [early.id]
    assert nodes[0].outcome is None  # observed on day 21
    assert _node(conn, early, as_of=day(22)).outcome.kind == "no_reply"
    assert {n.decision_id for n in dg.decision_nodes(conn)} == {early.id, late.id}


def test_the_rejection_window_does_not_look_past_as_of(conn):
    w = _world(conn)
    _, decision = _decide(conn, w.t1, at=day(1.5))  # rejected on day 12

    assert _node(conn, decision, as_of=day(11)).outcome is None
    assert _node(conn, decision, as_of=day(12)).outcome.kind == "rejected"
    assert _node(conn, decision).outcome.kind == "rejected"


def test_newest_first_and_limit_and_mailbox(conn):
    w = _world(conn)
    _, a = _decide(conn, w.t1, at=day(1.5))
    _, b = _decide(conn, w.t3, at=day(14))

    assert [n.decision_id for n in dg.decision_nodes(conn)] == [b.id, a.id]
    assert [n.decision_id for n in dg.decision_nodes(conn, limit=1)] == [b.id]
    only = dg.decision_nodes(conn, account_email=w.me2.email.upper())
    assert [n.decision_id for n in only] == [b.id]


# --- trajectory -------------------------------------------------------------------------------


def test_trajectory_with_missing_keys_and_junk_ids_parses(conn):
    w = _world(conn)
    good, other = uuid4(), uuid4()
    cases = [
        None,
        {},
        {"messages_read": ["x"]},
        {
            "related_threads": ["not-a-uuid", str(good), 7, None],
            "meetings": None,
            "decisions": "oops",
            "user_facts": [str(other)],
            "opportunity": "junk",
        },
        {"opportunity": [], "related_threads": [str(good), str(good)]},
        {"opportunity": [str(other), "nope"]},
    ]
    decisions = [
        _decide(conn, w.t1, at=day(2 + i / 100), trajectory=t)[1] for i, t in enumerate(cases)
    ]
    nodes = _by_decision(dg.decision_nodes(conn))
    used = [nodes[d.id].used for d in decisions]

    assert used[0] == used[1] == used[2] == dg.Used()
    assert used[3].threads == (good,) and used[3].user_facts == (other,)
    assert used[3].meetings == () and used[3].decisions == () and used[3].opportunity_id is None
    assert used[4].threads == (good,) and used[4].opportunity_id is None
    assert used[5].opportunity_id == other
    edges = dg.decision_edges(nodes[decisions[3].id])
    assert ("USED", "thread", str(good)) in edges and ("USED", "user_fact", str(other)) in edges


# --- read only --------------------------------------------------------------------------------


def _counts(conn):
    return tuple(
        conn.execute(f"select count(*) from {t}").fetchone()[0]
        for t in ("decisions", "drafts", "outcomes", "graph_edges", "graph_nodes")
    )


def test_nothing_is_written(conn):
    w = _world(conn)
    draft, _ = _decide(conn, w.t1, at=day(1.5))
    _outcome(conn, w.t1, draft, "replied", w.rejection.sent_at, w.rejection)
    _decide(
        conn, w.t3, at=day(40), source="backfill", trajectory={"reply_message_id": str(w.last.id)}
    )
    before = _counts(conn)

    nodes = dg.decision_nodes(conn)
    dg.decision_nodes(conn, as_of=day(5))

    assert len(nodes) == 2
    assert _counts(conn) == before


# --- the in-memory graph reads agree with link.py ---------------------------------------------


def test_the_loaded_graph_answers_like_link_py(conn):
    acme = acme_world(conn)
    vandelay = vandelay_world(conn)
    build(conn, now=NOW)
    threads = [
        acme.t1, acme.t2, acme.t3, acme.t4, vandelay.t1, vandelay.t2, vandelay.t3, vandelay.t4
    ]
    graph = dg._Graph.load(conn, {t.id for t in threads})
    opps = {r[0] for r in conn.execute("select id from graph_nodes where kind = 'opportunity'")}
    assert opps

    for as_of in (None, *(day(d) for d in (-1, 0, 2, 5, 9, 10, 12, 13, 30))):
        for t in threads:
            expected = link.opportunity_for_thread(conn, t.id, as_of=as_of)
            got = graph.opportunity_for_thread(t.id, as_of)
            assert (got and (got.id, got.label, got.org_label)) == (
                expected and (expected.id, expected.label, expected.org_label)
            )
        for opp in opps:
            want = link.opportunity_status(conn, opp, as_of=as_of)
            have = graph.status(opp, as_of)
            assert (have.open, have.reopened, have.closed_via_thread_id) == (
                want.open,
                want.reopened,
                want.closed_via_thread_id,
            )
            assert (have.closed_by and have.closed_by.message_id) == (
                want.closed_by and want.closed_by.message_id
            )


# --- the command ------------------------------------------------------------------------------


def test_cli_lists_and_counts(conn, monkeypatch):
    monkeypatch.setattr(graph_cli.db, "connect", lambda: _Borrowed(conn))
    w = _world(conn)
    draft, _ = _decide(conn, w.t3, at=day(14), label="edit")
    _outcome(conn, w.t3, draft, "replied", w.rejection.sent_at, w.rejection)
    _decide(conn, w.t1, at=day(1.5))
    before = _counts(conn)

    listing = runner.invoke(graph_cli.app, ["decisions"])
    stats = runner.invoke(graph_cli.app, ["decisions", "--stats"])
    early = runner.invoke(graph_cli.app, ["decisions", "--as-of", "2026-09-05", "--limit", "5"])
    bad = runner.invoke(graph_cli.app, ["decisions", "--as-of", "yesterday-ish"])

    assert listing.exit_code == 0, listing.output
    lines = listing.output.strip().splitlines()
    assert len(lines) == 2 and lines[0].startswith("2026-09-15")
    assert "Acme" in lines[0] and "edit" in lines[0] and "style_tone" in lines[0]
    assert lines[0].rstrip().endswith("rejected") and lines[1].rstrip().endswith("rejected")
    assert stats.exit_code == 0, stats.output
    assert "decisions: 2" in stats.output and "rejected 2" in stats.output
    assert (
        "relabelled rejected: 1" in stats.output and "linked to an opportunity: 2" in stats.output
    )
    assert "elapsed:" in stats.output
    assert early.exit_code == 0 and len(early.output.strip().splitlines()) == 1
    assert bad.exit_code == 2
    assert _counts(conn) == before
