"""The graph read by the follow-up policy, the drafting prompt, the self-check and the card."""

from __future__ import annotations

from graph_world import RAE, stuut_world
from relay import repo
from relay.drafting import cli as drafting_cli
from relay.drafting.context import gather
from relay.drafting.graph import build_interrupt
from relay.drafting.prompts import (
    CLOSED_LINKED_INSTRUCTION,
    DRAFT_PROMPT_VERSION,
    SYSTEM_PROMPT,
    DraftOutput,
    build_payload,
)
from relay.drafting.selfcheck import check_and_revise, profile_for
from relay.graph.link import build
from relay.models import Draft, TriageDecision
from relay.triage import followups
from relay.triage.followups import audit_followup_drafts, audit_text, skip_reason
from test_drafting_support import (
    StubDraftModel,
    add_message,
    add_thread,
    day,
    draft_output,
)

NOW = day(20)
CLOSED_DAY = "2026-09-13"  # day(12)


def built(conn):
    w = stuut_world(conn)
    build(conn, now=NOW)
    return w


# --- the follow-up policy ----------------------------------------------------------------------


def test_skip_reason_names_the_sibling_thread(conn):
    w = stuut_world(conn)
    assert skip_reason(conn, w.t3.id) is None
    build(conn, now=NOW)
    assert skip_reason(conn, w.t3.id) == (
        "closed",
        'closed in "Stuut Application Update": decided not to move forward',
    )
    # the thread that holds the rejection reports the bare phrase
    assert skip_reason(conn, w.t4.id) == ("closed", "decided not to move forward")
    # as of before the rejection nothing blocks the nudge
    assert skip_reason(conn, w.t3.id, as_of=day(11)) is None


def test_audit_splits_closed_this_thread_from_closed_via_a_linked_thread(conn):
    w = stuut_world(conn)
    own = add_thread(conn, w.me2, "own-closed", "Role at Initech")
    add_message(conn, w.me2, own, "oc-1", "inbound", day(1), "We regret to inform you.",
                from_email="hr@initech.com", to_emails=[w.me2.email])  # fmt: skip
    add_message(
        conn, w.me2, own, "oc-2", "outbound", day(2), "Thanks.", to_emails=["hr@initech.com"]
    )
    for thread, created in ((w.t3, day(10.5)), (w.t3, day(13)), (own, day(5))):
        repo.insert_draft(
            conn, Draft(thread_id=thread.id, kind="followup", body="x", created_at=created)
        )
    build(conn, now=NOW)

    rows = audit_followup_drafts(conn, w.me2.email)
    # the draft made on day 10.5 predates the rejection (day 12): allowed. The one on day 13
    # is blocked through the linked thread.
    assert [(r.verdict, r.linked) for r in rows] == [
        ("closed", False),  # day 5: the thread's own rejection
        ("allowed", False),  # day 10.5, before the rejection
        ("closed", True),  # day 13, through the linked thread
    ]
    text = audit_text(rows)
    assert 'closed in "Stuut Application Update": decided not to move forward' in text
    assert text.splitlines()[-1] == (
        "3 follow-up draft(s): closed (this thread) 1, closed (linked thread) 1, capped 0, "
        "allowed 1 under today's rules"
    )


def test_a_closure_after_the_draft_does_not_block_its_audit(conn):
    w = built(conn)
    repo.insert_draft(
        conn, Draft(thread_id=w.t3.id, kind="followup", body="x", created_at=day(10.5))
    )
    (row,) = audit_followup_drafts(conn, w.me2.email)
    assert row.verdict == "allowed"  # the rejection came on day 12


def test_pending_candidates_drops_a_followup_closed_through_a_sibling(conn):
    w = stuut_world(conn)
    repo.insert_triage_decision(
        conn,
        TriageDecision(message_id=w.last.id, account_id=w.me2.id, label="draft_followup",
                       reason="silent", created_at=day(10.2)),
    )  # fmt: skip
    assert len(drafting_cli.pending_candidates(conn, w.me2.email)) == 1
    build(conn, now=NOW)
    assert drafting_cli.pending_candidates(conn, w.me2.email) == []


def test_followups_module_exposes_the_closed_detail_helper(conn):
    w = built(conn)
    from relay.triage.closed import closure

    assert followups.closed_detail(conn, closure(conn, w.t3.id)).startswith("closed in ")


# --- the drafter's context ----------------------------------------------------------------------


def test_a_thread_outside_the_graph_has_no_opportunity_block(conn):
    w = stuut_world(conn)
    bundle = gather(conn, w.t3.id)
    assert bundle.opportunity is None
    payload = build_payload(bundle, "reply")
    assert "<opportunity" not in payload.user
    assert not [i for i in bundle.items() if i[0] == "opp-1"]


def test_the_bundle_carries_the_opportunity_with_siblings_and_status(conn):
    w = built(conn)
    bundle = gather(conn, w.t3.id, kind="followup", as_of=NOW)
    o = bundle.opportunity
    assert (o.label, o.org, o.kind) == (
        "Business Development Representative",
        "Stuut",
        "application",
    )
    assert (
        o.closed
        and o.closed_phrase == "decided not to move forward"
        and o.closed_in_subject == ("Stuut Application Update")
    )
    assert [s.thread_id for s in o.siblings] == [w.t4.id, w.t2.id, w.t1.id]  # not t3 itself
    assert o.status_text() == f'closed on {CLOSED_DAY}: "decided not to move forward"'
    tags = dict(bundle.items())
    assert "Business Development Representative" in tags["opp-1"] and "closed" in tags["opp-1"]
    assert bundle.trajectory()["opportunity"] == [
        str(o.opportunity_id), str(w.t4.id), str(w.t2.id), str(w.t1.id)
    ]  # fmt: skip
    # a sibling closure becomes the follow-up's closure, marked as coming from another thread
    assert bundle.followup.closure.via_thread_id == w.t4.id
    assert bundle.followup.closure.matched == "decided not to move forward"


def test_as_of_gathers_the_opportunity_as_it_stood(conn):
    w = built(conn)
    early = gather(conn, w.t3.id, kind="followup", as_of=day(11))
    assert early.opportunity.closed is False
    assert early.followup.closure is None
    assert [s.thread_id for s in early.opportunity.siblings] == [w.t2.id, w.t1.id]


def test_a_reply_on_a_closed_opportunity_keeps_the_status_but_no_closure(conn):
    w = built(conn)
    bundle = gather(conn, w.t1.id, kind="reply", as_of=NOW)
    assert bundle.opportunity.closed and bundle.followup is None


def test_prompt_has_the_opportunity_block_after_the_counterpart(conn):
    w = built(conn)
    bundle = gather(conn, w.t3.id, kind="followup", as_of=NOW)
    payload = build_payload(bundle, "followup")
    user = payload.user
    assert DRAFT_PROMPT_VERSION == "draft-v10" and payload.prompt_version == "draft-v10"
    block = user.split('<opportunity tag="opp-1"', 1)[1].split("</opportunity>")[0]
    assert "label: Business Development Representative" in block
    assert "organization: Stuut" in block
    assert (
        f'status: closed on {CLOSED_DAY}: "decided not to move forward" '
        '(in "Stuut Application Update")' in block
    )
    assert "other threads about it (3):" in block
    assert (
        f'"Stuut - Business Development Representative (BDR) - Next Steps" '
        f"({w.me.email}; last message from you)" in block
    )
    assert f'"Stuut Application Update" ({w.me.email}; last message from them)' in block
    assert user.index("</counterpart>") < user.index("<opportunity") < user.index("<thread ")
    assert (
        CLOSED_LINKED_INSTRUCTION.format(phrase="decided not to move forward")
        in user.split("</task>")[0]
    )


def test_system_prompt_explains_the_opportunity():
    flat = " ".join(SYSTEM_PROMPT.split())
    for phrase in (
        "<opportunity> groups every thread about the same application or relationship",
        "across both mailboxes",
        "cite them as `opp-1`",
        "If the opportunity is closed, do not write as if it were open",
        "for a follow-up, return an empty body and a question that explains why",
    ):
        assert phrase in flat, phrase


def test_an_open_opportunity_lists_siblings_without_a_closure(conn):
    w = built(conn)
    add_message(conn, w.me, w.t1, "st1-late", "inbound", day(15), "Can we talk?", from_email=RAE,
                to_emails=[w.me.email])  # fmt: skip
    bundle = gather(conn, w.t3.id, kind="followup", as_of=NOW)
    assert bundle.opportunity.closed is False and bundle.followup.closure is None
    payload = build_payload(bundle, "followup")
    assert "status: open" in payload.user and "closed by the counterpart" not in payload.user


def test_self_check_accepts_an_empty_body_for_a_sibling_closure(conn):
    w = built(conn)
    closed = gather(conn, w.t3.id, kind="followup", as_of=NOW)
    asking = draft_output(
        "", questions=["The application was rejected in another thread. Still send?"]
    )
    draft = StubDraftModel([draft_output("Hi Rae,\n\nAny news?\n\nPat")])
    final, record = check_and_revise(
        payload=build_payload(closed, "followup"),
        output=asking,
        draft_model=draft,
        rubric_model=None,
        bundle=closed,
        band=None,
        trigger_text="",
        profile_md=profile_for(closed),
    )
    assert final.body == "" and not record.revised and draft.calls == []
    assert record.violations_before == []

    # the same empty body before the rejection arrived is still a failed draft
    early = gather(conn, w.t3.id, kind="followup", as_of=day(11))
    draft = StubDraftModel([draft_output("Hi Rae,\n\nAny news?\n\nPat")])
    final, record = check_and_revise(
        payload=build_payload(early, "followup"), output=asking, draft_model=draft,
        rubric_model=None, bundle=early, band=None, trigger_text="", profile_md=profile_for(early),
    )  # fmt: skip
    assert record.revised and final.body


# --- the card -----------------------------------------------------------------------------------


def card(bundle, kind="reply"):
    draft = DraftOutput(
        body="Hi Rae,\n\nThanks.\n\nPat", rationale="r", context_used=["opp-1"],
        predicted_decision="edit", prediction_confidence=0.6,
    )  # fmt: skip
    state = {"bundle": bundle.to_state(), "draft": draft.model_dump(), "kind": kind, "round": 1}
    return build_interrupt(state)["description"]


def test_card_has_one_opportunity_line_under_the_round_header(conn):
    w = built(conn)
    desc = card(gather(conn, w.t3.id, as_of=NOW))
    lines = desc.splitlines()
    header = next(i for i, line in enumerate(lines) if "round 1 of" in line)
    assert lines[header + 2] == (
        "Opportunity: Business Development Representative (Stuut), "
        f'closed on {CLOSED_DAY}: "decided not to move forward", 3 other threads'
    )
    assert desc.count("Opportunity:") == 1


def test_card_line_for_an_open_opportunity_with_one_other_thread(conn):
    w = built(conn)
    add_message(conn, w.me, w.t1, "st1-late", "inbound", day(15), "Can we talk?", from_email=RAE,
                to_emails=[w.me.email])  # fmt: skip
    only = add_thread(conn, w.me, "st-solo", "Stuut - Business Development Representative - Intro")
    add_message(conn, w.me, only, "solo-a", "inbound", day(16), "Hello again, about your interview",
                from_email=RAE, to_emails=[w.me.email])  # fmt: skip
    from relay.graph.link import link_thread

    link_thread(conn, only.id)
    desc = card(gather(conn, only.id, as_of=NOW))
    assert "Opportunity: Business Development Representative (Stuut), open, 4 other threads" in desc


def test_card_without_a_linked_opportunity_is_unchanged(conn):
    w = stuut_world(conn)
    assert "Opportunity:" not in card(gather(conn, w.t3.id))
