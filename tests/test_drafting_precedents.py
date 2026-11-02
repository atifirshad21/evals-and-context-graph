"""Precedents: past decisions in a similar situation, shown to the drafter (draft-v11).

Selection is pure and tested on hand-built nodes; the database tests use the Stuut world of
the graph tests and check that nothing after the draft's `as_of` leaks into a precedent.
No test calls a model.
"""

from __future__ import annotations

from uuid import UUID, uuid4

import pytest

from graph_world import stuut_world
from relay import repo
from relay.drafting import context as ctx
from relay.drafting.context import gather
from relay.drafting.precedents import (
    NOT_SENT,
    Precedent,
    change_text,
    outcome_text,
    precedent_from,
    precedents_for,
    select_precedents,
    situation_text,
    worked,
)
from relay.drafting.prompts import DRAFT_PROMPT_VERSION, SYSTEM_PROMPT, build_payload
from relay.graph import decisions as dg
from relay.graph.link import build
from relay.models import Decision, Draft, Outcome
from test_drafting_support import day

THREAD = uuid4()
OPP = uuid4()


def node(**kw) -> dg.DecisionNode:
    """A decision node; the defaults are unrelated to the situation `ask` describes."""
    situation = kw.pop("situation", None) or dg.Situation("friend", None, 0, None)
    fields = {
        "decision_id": uuid4(),
        "draft_id": uuid4(),
        "thread_id": uuid4(),
        "account_email": "me@example.test",
        "label": "edit",
        "source": "backfill",
        "kind": "reply",
        "decided_at": day(1),
        "agent_draft": "agent words",
        "final_body": "user words",
        "edit_category": "style_tone",
        "feedback": None,
        "opportunity_id": None,
        "opportunity_label": None,
        "org_label": None,
        "situation": situation,
        "used": dg.Used(),
        "outcome": None,
    }
    return dg.DecisionNode(**{**fields, **kw})


def ask(nodes, **kw):
    """select_precedents for a recruiter follow-up on a Stuut application."""
    args = {
        "thread_id": THREAD,
        "kind": "followup",
        "counterpart_group": "recruiter",
        "opportunity_id": OPP,
        "org_label": "Stuut",
        "opportunity_open": True,
        "trigger_text": "",
    }
    return select_precedents(nodes, **{**args, **kw})


def recruiter(**kw):
    return node(
        kind=kw.pop("kind", "followup"),
        situation=dg.Situation("recruiter", kw.pop("open", True), 0, 5.0),
        **kw,
    )


# --- selection -----------------------------------------------------------------------------


def test_decisions_on_the_same_thread_are_excluded():
    same = node(thread_id=THREAD, opportunity_id=OPP, org_label="Stuut")
    other = node(opportunity_id=OPP, org_label="Stuut")
    assert ask([same, other]) == [other]


def test_only_accept_edit_and_respond_count():
    ignored = node(opportunity_id=OPP, label="ignore")
    kept = [node(opportunity_id=OPP, label=label) for label in ("accept", "edit", "respond")]
    assert {n.label for n in ask([ignored, *kept])} == {"accept", "edit", "respond"}


def test_a_decision_with_nothing_to_learn_from_is_excluded():
    empty_edit = node(opportunity_id=OPP, label="edit", final_body="  ", feedback=None)
    empty_accept = node(opportunity_id=OPP, label="accept", final_body=None, agent_draft=" ")
    note_only = node(opportunity_id=OPP, label="respond", final_body=None, feedback="shorter")
    assert ask([empty_edit, empty_accept, note_only]) == [note_only]


def test_the_relevance_gate_rejects_unrelated_decisions():
    unrelated = node(
        opportunity_id=uuid4(), org_label="Other Co", situation=dg.Situation("friend", True, 0, 1)
    )
    same_group_other_kind = node(kind="reply", situation=dg.Situation("recruiter", True, 0, 1))
    other_group_same_kind = node(kind="followup", situation=dg.Situation("friend", True, 0, 1))
    no_group_known = node(kind="followup", situation=dg.Situation(None, True, 0, 1))
    assert ask([unrelated, same_group_other_kind, other_group_same_kind, no_group_known]) == []
    # without a known counterpart group the group clause cannot match at all
    assert ask([recruiter()], counterpart_group=None, opportunity_id=None, org_label=None) == []


def test_same_group_and_same_kind_passes_the_gate_alone():
    similar = recruiter()
    assert ask([similar], opportunity_id=None, org_label=None) == [similar]


def test_company_match_ignores_case_and_a_missing_company_never_matches():
    assert ask([node(org_label="stuut ")], opportunity_id=None) != []
    assert ask([node(org_label=None)], opportunity_id=None, org_label=None) == []


def test_ranking_opportunity_first_then_the_weights_add_up():
    by_opp = node(opportunity_id=OPP)  # 4
    by_org = node(org_label="Stuut", opportunity_id=uuid4())  # 2
    by_situation = recruiter()  # group 1 + kind 1 + status 0.5 = 2.5
    assert ask([by_situation, by_org, by_opp]) == [by_opp, by_situation, by_org]
    # a company match outranks a situation match that is only half there
    half = recruiter(open=False)  # group 1 + kind 1 = 2, and decided earlier than by_org
    older = node(org_label="Stuut", opportunity_id=uuid4(), decided_at=day(5))
    assert ask([half, older])[0] == older


def test_status_and_known_outcome_add_half_a_point_each():
    plain = recruiter(open=False)
    same_status = recruiter(open=True)
    known = recruiter(
        open=False, outcome=dg.Outcome("replied", day(3)), decided_at=day(0)
    )  # older, but a known outcome
    assert ask([plain, same_status, known], opportunity_id=None, org_label=None)[:2] == [
        same_status,
        known,
    ]


def test_text_overlap_only_breaks_ties():
    a, b = recruiter(), recruiter()
    texts = {a.decision_id: "please send the budget deck", b.decision_id: "lunch on friday"}
    ranked = ask(
        [b, a],
        opportunity_id=None,
        org_label=None,
        trigger_text="budget deck?",
        node_texts=texts,
    )
    assert ranked == [a, b]
    # a full-overlap text does not outrank a half-point of real evidence
    known = recruiter(outcome=dg.Outcome("replied", day(3)))
    ranked = ask(
        [a, known], opportunity_id=None, org_label=None, trigger_text="budget deck",
        node_texts={a.decision_id: "budget deck"},
    )  # fmt: skip
    assert ranked[0] == known


def test_ties_go_to_the_more_recent_decision():
    old, new = recruiter(decided_at=day(1)), recruiter(decided_at=day(5))
    assert ask([old, new], opportunity_id=None, org_label=None) == [new, old]


def test_at_most_one_precedent_per_thread_the_best():
    thread = uuid4()
    weak = node(thread_id=thread, org_label="Stuut", decided_at=day(9))
    strong = node(thread_id=thread, opportunity_id=OPP, decided_at=day(2))
    other = node(org_label="Stuut", opportunity_id=uuid4())
    assert ask([weak, strong, other]) == [strong, other]


def test_k_caps_the_result_and_defaults_to_three():
    nodes = [node(opportunity_id=OPP, decided_at=day(i)) for i in range(6)]
    assert len(ask(nodes)) == 3
    assert len(ask(nodes, k=5)) == 5
    assert ask(nodes, k=0) == []
    assert [n.decided_at for n in ask(nodes)] == [day(5), day(4), day(3)]


# --- wording -------------------------------------------------------------------------------


def test_situation_text_is_one_short_line():
    n = node(kind="followup", situation=dg.Situation("recruiter", True, 2, 9.2))
    assert situation_text(n) == (
        "recruiter, follow-up, opportunity open, 2 nudges already sent, 9 days quiet"
    )
    bare = node(situation=dg.Situation(None, None, 0, None))
    assert situation_text(bare) == "unknown contact, reply"
    closed = node(situation=dg.Situation("founder", False, 1, 1.0))
    assert situation_text(closed) == (
        "founder, reply, opportunity closed, 1 nudge already sent, 1 day quiet"
    )


def test_outcome_text_and_worked():
    decided = day(2)
    cases = [
        (None, "outcome not known yet", None),
        (dg.Outcome("replied", day(5)), "they replied after 3 days", True),
        (dg.Outcome("replied", day(2.2)), "they replied the same day", True),
        (dg.Outcome("meeting_booked", day(4)), "meeting booked", True),
        (dg.Outcome("rejected", day(4), via="reply"), "rejected: they closed it", False),
        (dg.Outcome("no_reply", day(9)), "no reply", False),
    ]  # fmt: skip
    for outcome, text, ok in cases:
        n = node(decided_at=decided, outcome=outcome)
        assert (outcome_text(n), worked(n)) == (text, ok)


def test_change_text():
    assert change_text(node(label="accept")) == "sent as drafted"
    assert change_text(node(edit_category="missing_context")) == "missing context"
    both = node(edit_category="style_tone", feedback="too stiff")
    assert change_text(both) == 'style tone; note: "too stiff"'
    stale = node(edit_category="style_tone", feedback="backfill similarity=0.41")
    assert change_text(stale) == "style tone"  # the backfill's number is not a note
    assert change_text(node(label="respond", edit_category=None, feedback=None)) == (
        "sent back with a note"
    )


def test_precedent_from_trims_and_an_accept_sends_the_draft():
    long = "word " * 300
    p = precedent_from(
        node(label="accept", final_body=None, agent_draft=long, org_label="Stuut"),
        "prec-1",
        long,
    )
    assert p.atif_sent.startswith("word") and p.atif_sent.endswith("[truncated]")
    assert len(p.atif_sent) < 520 and len(p.agent_draft) < 520 and len(p.they_wrote) < 420
    assert (p.tag, p.org_label, p.change) == ("prec-1", "Stuut", "sent as drafted")
    assert p.worked is None and p.outcome_text == "outcome not known yet"


# --- from the database ---------------------------------------------------------------------

NOW = day(20)


def _message_id(conn, provider_id) -> UUID:
    (mid,) = conn.execute(
        "select id from messages where provider_message_id = %s", (provider_id,)
    ).fetchone()
    return mid


def _decide(conn, thread, trigger, *, at, label="edit", final="What I sent.", **kw):
    """A draft on `thread` answering the message `trigger` and the decision on it."""
    draft = repo.insert_draft(
        conn,
        Draft(
            thread_id=thread.id,
            kind=kw.pop("kind", "reply"),
            body=kw.pop("body", "What the agent wrote."),
            trigger_message_id=_message_id(conn, trigger),
            trajectory=kw.pop("trajectory", None),
            created_at=at,
        ),
    )
    decision = repo.insert_decision(
        conn,
        Decision(
            draft_id=draft.id,
            label=label,
            final_body=None if label == "accept" else final,
            source=kw.pop("source", "inbox"),
            created_at=at,
            edit_category="missing_context" if label == "edit" else None,
        ),
    )
    return draft, decision


def _outcome(conn, thread, draft, kind, at):
    repo.insert_outcome(
        conn,
        Outcome(thread_id=thread.id, draft_id=draft.id, kind=kind, observed_at=at),
    )


@pytest.fixture
def world(conn):
    w = stuut_world(conn)
    build(conn, now=NOW)
    return w


def _for_t2(conn, w, as_of, **kw):
    """The precedents for a reply on t2 (an Stuut application thread) at `as_of`."""
    return precedents_for(
        conn,
        w.t2.id,
        as_of=as_of,
        kind="reply",
        counterpart_group=None,
        opportunity_id=None,
        org_label="Stuut",
        opportunity_open=True,
        trigger_text="update on your application",
        **kw,
    )


def test_a_precedent_carries_the_trigger_both_texts_the_change_and_the_outcome(conn, world):
    w = world
    draft, decision = _decide(conn, w.t1, "st1-a", at=day(1.5))
    _outcome(conn, w.t1, draft, "replied", day(3))

    (p,) = _for_t2(conn, w, day(6))

    assert p.tag == "prec-1" and p.decision_id == decision.id and p.draft_id == draft.id
    assert p.org_label == "Stuut" and p.decided_at == day(1.5)
    assert "next steps for the role" in p.they_wrote
    assert (p.agent_draft, p.atif_sent) == ("What the agent wrote.", "What I sent.")
    assert p.change == "missing context"
    assert p.outcome_text == "they replied after 1 days" and p.worked is True
    assert p.situation_text.startswith("unknown contact, reply, opportunity open")


def test_the_drafted_thread_itself_is_never_a_precedent(conn, world):
    w = world
    _decide(conn, w.t2, "st2-a", at=day(5.5))
    assert _for_t2(conn, w, day(6)) == []


def test_a_decision_after_as_of_never_appears(conn, world):
    w = world
    _decide(conn, w.t1, "st1-a", at=day(1.5))
    _decide(conn, w.t3, "st3-c", at=day(10))

    early = _for_t2(conn, w, day(6))
    late = _for_t2(conn, w, day(11))

    assert [p.decided_at for p in early] == [day(1.5)]
    assert {p.decided_at for p in late} == {day(1.5), day(10)}
    assert "st3" not in " ".join(p.they_wrote for p in early)


def test_an_outcome_observed_after_as_of_is_not_known_yet(conn, world):
    w = world
    draft, _ = _decide(conn, w.t1, "st1-a", at=day(1.5))
    _outcome(conn, w.t1, draft, "replied", day(3))

    before = _for_t2(conn, w, day(2.5))[0]
    after = _for_t2(conn, w, day(6))[0]

    assert before.outcome_text == "outcome not known yet" and before.worked is None
    assert after.worked is True
    # the rejection arrives on day 12: a replay before it must not see the opportunity close
    assert "rejected" not in after.outcome_text
    # nor can it be seen by a draft before the rejection, even with the rows already stored
    assert _for_t2(conn, w, day(11.9))[0].worked is True


def test_a_rejection_after_the_decision_shows_once_it_is_known(conn, world):
    w = world
    draft, _ = _decide(conn, w.t1, "st1-a", at=day(1.5))
    _outcome(conn, w.t1, draft, "replied", day(3))

    (p,) = _for_t2(conn, w, day(13))

    assert p.outcome_text == "rejected: they closed it" and p.worked is False


def test_the_gather_fills_trajectory_items_and_the_prompt(conn, world):
    w = world
    _, decision = _decide(conn, w.t1, "st1-a", at=day(1.5))

    bundle = gather(conn, w.t2.id, as_of=day(6))

    assert [p.decision_id for p in bundle.precedents] == [decision.id]
    assert bundle.trajectory()["precedents"] == [str(decision.id)]
    tags = dict(bundle.items())
    assert "opportunity open" in tags["prec-1"]
    user = build_payload(bundle, "reply").user
    block = user.split("<precedents", 1)[1].split("</precedents>")[0]
    assert 'tag="prec-1"' in block and 'company="Stuut"' in block
    assert "<they_wrote>" in block and "next steps for the role" in block
    assert "<agent_draft>\nWhat the agent wrote.\n</agent_draft>" in block
    assert "<user_sent>\nWhat I sent.\n</user_sent>" in block
    assert "<change>missing context</change>" in block
    assert user.index("<opportunity") < user.index("<precedents") < user.index("<thread ")
    # round trip through the checkpointer's JSON form
    again = ctx.ContextBundle.from_state(bundle.to_state())
    assert again.precedents == bundle.precedents


def test_gather_can_leave_precedents_out(conn, world):
    w = world
    _decide(conn, w.t1, "st1-a", at=day(1.5))

    off = gather(conn, w.t2.id, as_of=day(6), precedents=False)

    assert off.precedents == [] and off.trajectory()["precedents"] == []
    assert "<precedents" in build_payload(off, "reply").user
    assert "(none)\n</precedents>" in build_payload(off, "reply").user


def test_gather_never_shows_a_later_decision(conn, world):
    w = world
    _decide(conn, w.t3, "st3-c", at=day(10))
    assert gather(conn, w.t2.id, as_of=day(6)).precedents == []
    assert len(gather(conn, w.t2.id, as_of=day(11)).precedents) == 1


def test_a_before_after_exemplar_shown_as_a_precedent_is_dropped_from_the_exemplars(conn, world):
    w = world
    draft, _ = _decide(
        conn, w.t1, "st1-a", at=day(40), source="backfill",
        trajectory={"reply_message_id": str(_message_id(conn, "st1-b"))},
    )  # fmt: skip

    off = gather(conn, w.t2.id, as_of=day(6), precedents=False)
    on = gather(conn, w.t2.id, as_of=day(6))

    pairs_off = [e for e in off.style_samples if e.kind == "before_after"]
    assert [e.source_id for e in pairs_off] == [draft.id]
    assert [p.draft_id for p in on.precedents] == [draft.id]
    assert [e for e in on.style_samples if e.kind == "before_after"] == []
    assert len(on.style_samples) == len(off.style_samples) - 1
    assert str(draft.id) not in on.trajectory()["exemplars"]


def _minimal_state() -> dict:
    return {
        "thread_id": str(uuid4()),
        "provider_thread_id": "p",
        "subject": "s",
        "account_id": str(uuid4()),
        "account_email": "me@example.test",
        "user_name": "Pat",
        "user_emails": [],
        "messages": [],
        "counterpart": {"email": None, "name": None, "person_id": None, "company": None},
    }


# --- the prompt ----------------------------------------------------------------------------


def _precedent(**kw) -> Precedent:
    fields = {
        "tag": "prec-1",
        "decision_id": uuid4(),
        "decided_at": day(2),
        "org_label": "Stuut",
        "opportunity_label": "BDR",
        "situation_text": "recruiter, follow-up, opportunity open, 9 days quiet",
        "they_wrote": "Can you send your availability?",
        "agent_draft": "Draft words.",
        "atif_sent": "Sent words.",
        "change": "style tone",
        "outcome_text": "they replied after 2 days",
        "worked": True,
    }
    return Precedent(**{**fields, **kw})


def _bundle(**kw) -> ctx.ContextBundle:
    return ctx.ContextBundle.from_state({**_minimal_state(), **kw})


def test_the_block_renders_each_precedent_and_none_otherwise():
    from relay.drafting.prompts import _precedent_xml, _precedents_block

    xml = _precedent_xml(_precedent())
    assert xml.startswith('<precedent tag="prec-1" date="2026-09-03"')
    assert 'company="Stuut"' in xml
    assert 'situation="recruiter, follow-up, opportunity open, 9 days quiet"' in xml
    assert 'outcome="they replied after 2 days"' in xml
    assert "<they_wrote>\nCan you send your availability?\n</they_wrote>" in xml
    assert "<user_sent>\nSent words.\n</user_sent>" in xml and "<change>style tone</change>" in xml
    assert "<you_wrote_last>" in _precedent_xml(_precedent(kind="followup"))
    assert NOT_SENT in _precedent_xml(_precedent(atif_sent=""))

    quoted = _precedent_xml(_precedent(org_label='Acme "Labs" <&>'))
    assert 'company="Acme &quot;Labs&quot; &lt;&amp;&gt;"' in quoted

    bundle = _bundle()
    assert "(none)" in _precedents_block(bundle)
    bundle.precedents = [_precedent(), _precedent(tag="prec-2")]
    block = _precedents_block(bundle)
    assert block.count("<precedent ") == 2 and "(none)" not in block


def test_prompt_version_and_system_guidance():
    assert DRAFT_PROMPT_VERSION == "draft-v11"
    assert build_payload(_bundle(), "reply").prompt_version == "draft-v11"
    flat = " ".join(SYSTEM_PROMPT.split())
    for phrase in (
        "Precedents:",
        "Lean toward what worked",
        "away from what did not",
        "recurring phrasing in a precedent is fine to reuse",
        "belong to that other thread and must not appear in this draft",
        "cite its tag (prec-1 ...) in `context_used`",
    ):
        assert phrase in flat, phrase


def test_items_list_the_precedents_after_the_opportunity():
    bundle = _bundle()
    bundle.precedents = [_precedent(), _precedent(tag="prec-2")]
    tags = [t for t, _ in bundle.items()]
    assert tags == ["prec-1", "prec-2"]
    assert dict(bundle.items())["prec-1"].endswith("they replied after 2 days")
    assert bundle.trajectory()["precedents"] == [str(p.decision_id) for p in bundle.precedents]


def test_an_item_description_is_one_line():
    line = dict(_bundle_with(_precedent()).items())["prec-1"]
    assert "\n" not in line


def _bundle_with(*precedents) -> ctx.ContextBundle:
    bundle = _bundle()
    bundle.precedents = list(precedents)
    return bundle
