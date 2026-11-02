"""drafting.context.gather against a real (throwaway) Postgres."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from relay import repo
from relay.drafting.context import (
    ALREADY_SAID_CHARS,
    ALREADY_SAID_MAX,
    EXEMPLAR_CHARS,
    EXEMPLAR_PAIR_CHARS,
    EXEMPLAR_SNIPPET_CHARS,
    SUMMARY_CHARS,
    ContextBundle,
    _recency_score,
    exemplars,
    gather,
    keyword_tokens,
    relevant_meetings,
)
from relay.drafting.prompts import build_payload
from relay.drafting.style import insert_style_profile
from relay.models import Decision, Draft, Meeting, MeetingFact, PersonMemory
from test_drafting_support import add_feedback, add_message, add_thread, day, seed_world


def test_gather_collects_each_kind_of_context(conn):
    w = seed_world(conn)
    b = gather(conn, w.thread.id)

    # messages: chronological, no draft, no reaction
    assert [m.provider_message_id for m in b.messages] == ["m1", "m2", "m3"]
    assert [m.direction for m in b.messages] == ["inbound", "outbound", "inbound"]

    assert b.user_name == "Pat Doe"
    assert b.counterpart.email == "alice@example.test"
    assert b.counterpart.name == "Alice Smith"
    assert b.counterpart.company == "Acme"

    # the related thread lives in the OTHER account
    assert [t.thread_id for t in b.related_threads] == [w.related.id]
    assert b.related_threads[0].last_direction == "inbound"
    assert b.related_threads[0].snippet == "Renewal terms attached."

    assert [m.meeting_id for m in b.meetings] == [w.meeting.id]
    assert len(b.meetings[0].summary) == SUMMARY_CHARS
    assert b.meetings[0].summary.startswith("Agreed to meet in the Orion room.")

    assert [d.decision_id for d in b.decisions] == [w.past_decision.id]
    assert (b.decisions[0].label, b.decisions[0].edit_category) == ("edit", "missing_context")

    # exemplars are the user's mail to Alice elsewhere or replies to similar mail; the only
    # mail to her here is in the thread being drafted (already in the prompt), and the sent
    # mail to Bob is not about this person or this situation
    assert b.style_samples == []
    assert b.style_profile is None and b.style_profile_version is None


def test_trajectory_lists_the_ids_read(conn):
    w = seed_world(conn)
    b = gather(conn, w.thread.id)
    t = b.trajectory()
    assert set(t) == {
        "messages_read",
        "related_threads",
        "meetings",
        "meeting_facts",
        "decisions",
        "exemplars",
        "preferences",
        "person_memory_version",
        "style_profile_version",
        "user_facts",
        "already_said",
        "opportunity",
        "precedents",
    }
    assert t["precedents"] == []
    assert t["opportunity"] == []  # the thread is not in the graph
    assert t["person_memory_version"] is None
    assert t["preferences"] == []
    assert t["messages_read"] == [str(w.m1.id), str(w.m2.id), str(w.m3.id)]
    assert t["related_threads"] == [str(w.related.id)]
    assert t["meetings"] == [str(w.meeting.id)]
    assert t["meeting_facts"] == [f"{w.meeting.id}:0"]
    assert t["decisions"] == [str(w.past_decision.id)]
    assert t["exemplars"] == [] and t["style_profile_version"] is None


def test_as_of_excludes_the_future(conn):
    w = seed_world(conn)
    # Later in time: another message, meeting and decision that must stay invisible.
    add_message(conn, w.me, w.thread, "m4", "inbound", day(5), "Actually, Friday.")
    repo.upsert_meeting(
        conn,
        Meeting(source_id="g-2", title="Later", meeting_at=day(6),
                participant_emails=["alice@example.test"], summary_md="later"),
    )  # fmt: skip
    late_draft = repo.insert_draft(
        conn, Draft(thread_id=w.related.id, kind="reply", body="b", created_at=day(7))
    )
    repo.insert_decision(
        conn, Decision(draft_id=late_draft.id, label="accept", final_body="b", created_at=day(7))
    )

    everything = gather(conn, w.thread.id)
    assert [m.provider_message_id for m in everything.messages][-1] == "m4"
    assert len(everything.meetings) == 2 and len(everything.decisions) == 2

    past = gather(conn, w.thread.id, as_of=day(3.5))
    assert [m.provider_message_id for m in past.messages] == ["m1", "m2", "m3"]
    assert [m.title for m in past.meetings] == ["Q3 planning"]
    assert [d.decision_id for d in past.decisions] == [w.past_decision.id]

    earliest = gather(conn, w.thread.id, as_of=day(0.5))
    assert [m.provider_message_id for m in earliest.messages] == ["m1"]
    assert earliest.counterpart.email == "alice@example.test"


def test_drafts_and_reactions_are_never_context(conn):
    w = seed_world(conn)
    b = gather(conn, w.thread.id)
    ids = {m.id for m in b.messages}
    assert w.draft_msg.id not in ids and w.reaction.id not in ids
    # nor as the user's voice
    assert {s.source_id for s in b.style_samples}.isdisjoint({w.draft_msg.id, w.reaction.id})

    # a related thread that holds only a draft and a reaction does not show up
    quiet = add_thread(conn, w.me, "t-quiet", "Only noise")
    add_message(conn, w.me, quiet, "q1", "outbound", day(2), "draft text", labels=["DRAFT"])
    add_message(conn, w.me, quiet, "q2", "outbound", day(2), "\U0001f44d")
    assert quiet.id not in {t.thread_id for t in gather(conn, w.thread.id).related_threads}


def test_limits_and_ordering(conn):
    w = seed_world(conn)
    for i in range(7):
        t = add_thread(conn, w.me2, f"t-extra-{i}", f"Extra {i}")
        add_message(conn, w.me2, t, f"x{i}", "inbound", day(-9 + i), f"extra {i}")
    for i in range(4):
        repo.upsert_meeting(
            conn,
            Meeting(source_id=f"gm-{i}", title=f"M{i}", meeting_at=day(-4 + i),
                    participant_emails=["ALICE@example.test"]),
        )  # fmt: skip
    b = gather(conn, w.thread.id)
    assert len(b.related_threads) == 5
    dates = [t.last_message_at for t in b.related_threads]
    assert dates == sorted(dates, reverse=True)
    assert len(b.meetings) == 3
    # case-insensitive match; the seeded "Q3 planning" shares keywords with the subject, so it
    # outranks the newer M-meetings, which then follow newest first
    assert [m.title for m in b.meetings] == ["Q3 planning", "M3", "M2"]


def test_followup_counterpart_comes_from_recipients(conn):
    w = seed_world(conn)
    t = add_thread(conn, w.me, "t-follow", "Any news?")
    last = add_message(conn, w.me, t, "f1", "outbound", day(2), "Checking in on this.",
                       to_emails=["Dana <dana@example.test>"])  # fmt: skip
    b = gather(conn, t.id)
    assert b.counterpart.email == "dana@example.test"
    assert b.counterpart.name is None
    assert b.trigger_message("followup").id == last.id
    assert b.reply_to("followup") == ["dana@example.test"]
    assert b.reply_subject() == "Re: Any news?"


def test_reply_recipient_is_who_wrote_last(conn):
    w = seed_world(conn)
    b = gather(conn, w.thread.id)
    assert b.reply_to("reply") == ["alice@example.test"]
    assert b.trigger_message("reply").id == w.m3.id
    assert b.trigger_message("followup").id == w.m2.id
    assert b.reply_subject() == "Re: Planning sync"
    assert b.provider_thread_id == "t-main"


def test_user_name_falls_back_to_the_address(conn):
    w = seed_world(conn)
    t = add_thread(conn, w.me2, "t-me2", "From the other account")
    add_message(conn, w.me2, t, "o1", "inbound", day(1), "hello", to_emails=[w.me2.email])
    assert gather(conn, t.id).user_name == "me2"


def test_unknown_thread_and_empty_thread(conn):
    import uuid

    w = seed_world(conn)
    with pytest.raises(ValueError, match="unknown thread"):
        gather(conn, uuid.uuid4())
    empty = add_thread(conn, w.me, "t-empty", None)
    b = gather(conn, empty.id)
    assert b.messages == [] and b.counterpart.email is None and b.related_threads == []
    assert b.reply_subject() == "Re:"


def test_items_are_tagged_for_the_prompt_and_judge(conn):
    w = seed_world(conn)
    b = gather(conn, w.thread.id)
    tags = [tag for tag, _ in b.items()]
    assert tags[:3] == ["msg-1", "msg-2", "msg-3"]
    assert "thread-1" in tags and "meeting-1" in tags and "decision-1" in tags
    assert not any(t.startswith("style-") for t in tags)  # no exemplars in the seed world
    assert any("Q3 planning" in line for line in b.context_items())
    assert isinstance(b.as_of, (type(None), datetime))
    assert datetime(2026, 9, 1, tzinfo=UTC) <= w.m1.sent_at


def test_gather_carries_preferences_and_lists_their_ids_in_the_trajectory(conn):
    w = seed_world(conn)
    d = add_feedback(conn, w.thread, "ignore", "ignore: family matter", day(-2))
    b = gather(conn, w.thread.id)
    assert [(p.kind, p.text, p.counterpart) for p in b.preferences] == [
        ("ignore_reason", "ignore: family matter", "alice@example.test")
    ]
    assert b.trajectory()["preferences"] == [str(d.id)]
    # survives the checkpointer round trip
    assert ContextBundle.from_state(b.to_state()).preferences == b.preferences
    # a later decision is invisible to a replay as of an earlier date
    assert gather(conn, w.thread.id, as_of=day(-3)).preferences == []


# --- ranked meeting context --------------------------------------------------


def _meet(conn, source_id, at, emails, title="Sync", summary="notes"):
    return repo.upsert_meeting(
        conn,
        Meeting(source_id=source_id, title=title, meeting_at=at, participant_emails=emails,
                summary_md=summary),
    )  # fmt: skip


def _facts(conn, meeting, *pairs):
    return repo.insert_meeting_facts(
        conn, [MeetingFact(meeting_id=meeting.id, kind=k, text=t) for k, t in pairs]
    )


def _rel(conn, *, emails=("alice@example.test",), subject="Planning sync", text="", as_of=None,
         limit=3):  # fmt: skip
    return relevant_meetings(
        conn, counterpart_emails=list(emails), subject=subject, latest_inbound_text=text,
        as_of=as_of or day(0), limit=limit,
    )  # fmt: skip


def test_keyword_tokens_and_recency_curve():
    assert keyword_tokens("The Planning sync, with Q3 budget: ACME-42!") == {
        "planning", "sync", "budget", "acme",
    }  # fmt: skip
    assert keyword_tokens(None) == set()
    assert _recency_score(day(0), day(0)) == 1.0
    assert _recency_score(day(-45), day(0)) == pytest.approx(0.6)
    assert _recency_score(day(-90), day(0)) == pytest.approx(0.2)
    assert _recency_score(day(-400), day(0)) == 0.2
    assert _recency_score(day(5), day(0)) == 1.0  # never above 1
    assert _recency_score(None, day(0)) == 0.2


def test_counterpart_meetings_rank_above_topic_only_and_are_flagged(conn):
    mine = _meet(conn, "r-1", day(-60), ["alice@example.test"], "Offsite logistics", "venue")
    topic = _meet(conn, "r-2", day(-1), ["bob@example.test"], "Planning sync thursday", "")
    _meet(conn, "r-3", day(-2), ["bob@example.test"], "Unrelated lunch", "sandwiches")
    out = _rel(conn, text="How about Thursday?")
    assert [(m.meeting_id, m.via) for m in out] == [
        (mine.id, "counterpart"),
        (topic.id, "topic"),
    ]


def test_topic_meetings_are_capped_and_best_overlap_first(conn):
    _meet(conn, "t-1", day(-1), ["x@example.test"], "Planning sync thursday", "")
    weaker = _meet(conn, "t-2", day(-1), ["x@example.test"], "Planning sync budget", "")
    _meet(conn, "t-3", day(-1), ["x@example.test"], "Planning sync thursday", "")
    out = _rel(conn, text="Thursday")
    assert len(out) == 2 and all(m.via == "topic" for m in out)
    assert weaker.id not in {m.meeting_id for m in out}


def test_keyword_overlap_breaks_recency_ties_and_can_beat_recency(conn):
    plain = _meet(conn, "k-1", day(-10), ["alice@example.test"], "Catch up", "general chat")
    on_topic = _meet(conn, "k-2", day(-10), ["alice@example.test"], "Planning sync", "thursday")
    out = _rel(conn, text="Thursday works", limit=1)
    assert [m.meeting_id for m in out] == [on_topic.id]
    # no keywords at all: a tie in score falls back to newest first
    assert [m.meeting_id for m in _rel(conn, subject="", text="")][0] in {plain.id, on_topic.id}


def test_strong_keyword_overlap_can_beat_recency(conn):
    newer = _meet(conn, "k-3", day(-1), ["alice@example.test"], "Hello", "nothing relevant")
    older = _meet(conn, "k-4", day(-30), ["alice@example.test"], "Planning sync thursday", "")
    out = _rel(conn, text="Thursday", limit=2)
    assert [m.meeting_id for m in out][:2] == [older.id, newer.id]


def test_as_of_excludes_later_meetings_from_both_pools(conn):
    early = _meet(conn, "a-1", day(-3), ["alice@example.test"], "Early")
    _meet(conn, "a-2", day(4), ["alice@example.test"], "Later")
    _meet(conn, "a-3", day(4), ["bob@example.test"], "Planning sync thursday", "")
    assert [m.meeting_id for m in _rel(conn, text="Thursday", as_of=day(0))] == [early.id]
    assert len(_rel(conn, text="Thursday", as_of=day(10))) == 3


def test_sibling_addresses_and_case_are_matched(conn):
    m = _meet(conn, "s-1", day(-1), ["Alice.Work@Example.test"])
    assert [
        x.meeting_id for x in _rel(conn, emails=["alice@example.test", "alice.work@example.test"])
    ] == [m.id]
    assert _rel(conn, emails=[], subject="") == []


def test_gather_uses_sibling_person_emails(conn):
    w = seed_world(conn)
    person_id = conn.execute("select person_id from person_emails").fetchone()[0]
    conn.execute(
        "insert into person_emails (email, person_id) values ('alice.home@example.test', %s)",
        (person_id,),
    )
    sibling = _meet(conn, "sib-1", day(-2), ["alice.home@example.test"], "Home call")
    assert sibling.id in {m.meeting_id for m in gather(conn, w.thread.id).meetings}


def test_bundle_carries_newest_extraction_and_drops_summary(conn):
    w = seed_world(conn)
    _facts(conn, w.meeting, ("fact", "old batch"))
    _facts(conn, w.meeting, ("open_question", "Which room?"), ("decision", "Meet Thursday"))
    b = gather(conn, w.thread.id)
    m = b.meetings[0]
    assert [(f.kind, f.text) for f in m.facts] == [
        ("open_question", "Which room?"),
        ("decision", "Meet Thursday"),
    ]
    assert m.summary == "" and m.via == "counterpart"
    assert b.trajectory()["meeting_facts"] == [f"{w.meeting.id}:2"]
    assert ContextBundle.from_state(b.to_state()).meetings == b.meetings


def test_payload_renders_facts_grouped_with_open_items_first(conn):
    w = seed_world(conn)
    _facts(
        conn, w.meeting,
        ("decision", "Meet Thursday"),
        ("fact", "Budget is 5k"),
        ("commitment_them", "Alice sends the quote"),
        ("commitment_user", "Pat shares the deck"),
        ("open_question", "Which room?"),
        ("next_step", "Book the Orion room"),
    )  # fmt: skip
    user = build_payload(gather(conn, w.thread.id), "reply", None).user
    block = user[
        user.index("<meetings_with_counterpart>") : user.index("</meetings_with_counterpart>")
    ]
    order = [
        "Open questions:\n- Which room?",
        "Commitments by the user:\n- Pat shares the deck",
        "Commitments by others:\n- Alice sends the quote",
        "Next steps:\n- Book the Orion room",
        "Decisions:\n- Meet Thursday",
        "Other facts:\n- Budget is 5k",
    ]
    positions = [block.index(x) for x in order]
    assert positions == sorted(positions)
    assert 'tag="meeting-1"' in block and "Q3 planning" in block
    assert "Orion room." not in block.replace("Book the Orion room", "")  # raw summary is gone


def test_payload_falls_back_to_summary_without_facts_and_flags_topic_meetings(conn):
    w = seed_world(conn)
    _meet(
        conn, "tp-1", day(-6), ["bob@example.test"], "Planning sync prep", "Prep notes on the sync"
    )
    user = build_payload(gather(conn, w.thread.id), "reply", None).user
    assert "Agreed to meet in the Orion room." in user  # no facts: the summary
    assert 'tag="meeting-2"' in user and 'relation="same topic' in user
    assert "Prep notes on the sync" in user


# --- person memory and related-thread messages ------------------------------------------


def _page(conn, w, version_text, created_at):
    return repo.insert_person_memory(
        conn, PersonMemory(person_id=w.person, page_md=version_text, created_at=created_at)
    )


def test_gather_includes_the_person_page_only_when_created_before_as_of(conn):
    w = seed_world(conn)
    assert gather(conn, w.thread.id).person_page is None

    _page(conn, w, "# Alice Smith\n## Who they are\nv1", day(2))
    _page(conn, w, "# Alice Smith\n## Who they are\nv2", day(4))

    latest = gather(conn, w.thread.id)
    assert latest.person_page.endswith("v2") and latest.person_memory_version == 2
    assert latest.trajectory()["person_memory_version"] == 2
    assert ("person-1", "memory page about Alice Smith") in latest.items()

    replay = gather(conn, w.thread.id, as_of=day(3))
    assert replay.person_page.endswith("v1") and replay.trajectory()["person_memory_version"] == 1
    assert gather(conn, w.thread.id, as_of=day(1.9)).person_page is None
    assert gather(conn, w.thread.id, as_of=day(1.9)).person_memory_version is None

    # the page survives the graph-state round trip
    assert ContextBundle.from_state(latest.to_state()).person_page == latest.person_page


def test_no_page_for_a_counterpart_without_a_person_record(conn):
    w = seed_world(conn)
    thread = add_thread(conn, w.me, "t-stranger", "Hello")
    add_message(conn, w.me, thread, "s1", "inbound", day(1), "Hi", from_email="x@other.test")
    b = gather(conn, thread.id)
    assert b.counterpart.person_id is None and b.person_page is None


def test_related_threads_carry_their_last_three_messages(conn):
    w = seed_world(conn)
    t = add_thread(conn, w.me2, "t-long", "Long running thing")
    bodies = ["first", "second", "third", "fourth"]
    for i, body in enumerate(bodies):
        direction = "inbound" if i % 2 == 0 else "outbound"
        add_message(conn, w.me2, t, f"L{i}", direction, day(1 + i / 10),
                    body + ("\n\nOn Mon, Sep 1, 2026 at 9:00 AM Alice wrote:\n> quoted history"
                            if i == 3 else "") + ("x" * 800 if i == 2 else ""))  # fmt: skip
    add_message(conn, w.me2, t, "L-draft", "outbound", day(1.25), "draft", labels=["DRAFT"])
    add_message(conn, w.me2, t, "L-react", "outbound", day(1.26), "\U0001f44d")

    b = gather(conn, w.thread.id)
    long = next(r for r in b.related_threads if r.thread_id == t.id)
    assert long.subject == "Long running thing" and long.last_direction == "outbound"
    assert [(m.direction, m.text[:5]) for m in long.messages] == [
        ("outbound", "secon"), ("inbound", "third"), ("outbound", "fourt"),
    ]  # fmt: skip
    assert all(len(m.text) <= 600 for m in long.messages)
    assert "quoted history" not in long.messages[-1].text
    assert [m.sent_at for m in long.messages] == sorted(m.sent_at for m in long.messages)

    # the older related thread still shows its single message
    old = next(r for r in b.related_threads if r.thread_id == w.related.id)
    assert [m.text for m in old.messages] == ["Renewal terms attached."]

    # as_of hides messages written later
    past = gather(conn, w.thread.id, as_of=day(1.15))
    long_then = next(r for r in past.related_threads if r.thread_id == t.id)
    assert [m.text for m in long_then.messages] == ["first", "second"]


def test_related_threads_match_every_address_of_the_person(conn):
    w = seed_world(conn)
    conn.execute("insert into person_emails values ('alice.home@example.test', %s)", (w.person,))
    t = add_thread(conn, w.me2, "t-home", "From her other address")
    add_message(
        conn, w.me2, t, "h1", "inbound", day(2), "Hello again",
        from_email="alice.home@example.test",
    )  # fmt: skip
    b = gather(conn, w.thread.id)
    assert t.id in {r.thread_id for r in b.related_threads}


def test_prompt_renders_the_person_page_and_related_messages(conn):
    w = seed_world(conn)
    plain = build_payload(gather(conn, w.thread.id), "reply")
    assert "<person_memory" not in plain.user

    page = "# Alice Smith\n\n## Who they are\nHead of ops.\n\n## Watch-outs\n- none known\n"
    _page(conn, w, page, day(2))
    bundle = gather(conn, w.thread.id)
    user = build_payload(bundle, "reply").user
    assert page.strip() in user  # verbatim
    assert user.index("</counterpart>") < user.index("<person_memory") < user.index("<thread ")
    assert "company: Acme\n</counterpart>\n\n<precedents" in user
    assert "(none)\n</precedents>\n\n<person_memory" in user

    tag = "other_threads_with_counterpart"
    related = user.split(f"<{tag}>")[1].split(f"</{tag}>")[0]
    assert '<related_thread tag="thread-1"' in related and 'subject="Contract renewal"' in related
    assert 'last_message_from="them"' in related
    assert '<message direction="inbound"' in related and "Renewal terms attached." in related


def test_prior_decisions_match_every_address_of_the_person(conn):
    w = seed_world(conn)
    conn.execute("insert into person_emails values ('alice.home@example.test', %s)", (w.person,))
    t = add_thread(conn, w.me2, "t-home-dec", "From her other address")
    add_message(
        conn, w.me2, t, "hd1", "inbound", day(2), "Hello",
        from_email="alice.home@example.test",
    )  # fmt: skip
    draft = repo.insert_draft(
        conn, Draft(thread_id=t.id, kind="reply", body="b", created_at=day(2.5))
    )
    d = repo.insert_decision(
        conn, Decision(draft_id=draft.id, label="accept", final_body="b", created_at=day(2.5))
    )
    b = gather(conn, w.thread.id)
    assert {x.decision_id for x in b.decisions} == {w.past_decision.id, d.id}


# --- exemplars --------------------------------------------------------------------------------


def _alice_world(conn):
    """The seed world plus a second address for Alice."""
    w = seed_world(conn)
    conn.execute(
        "insert into person_emails (email, person_id) values ('alice.work@example.test', %s)",
        (w.person,),
    )
    return w


def _sent(conn, w, key, when, body, to, subject="Misc", account=None):
    acct = account or w.me
    t = add_thread(conn, acct, f"t-{key}", subject)
    return t, add_message(conn, acct, t, key, "outbound", day(when), body, to_emails=[to])


def _exemplars(conn, w, trigger="Planning sync\nCan we sync?", as_of=None, **kw):
    kw.setdefault("exclude_thread_id", w.thread.id)  # the seed thread has Alice mail in it
    return exemplars(
        conn,
        account_email=w.me.email,
        counterpart_addresses=["alice@example.test", "alice.work@example.test"],
        trigger_text=trigger,
        as_of=as_of,
        **kw,
    )


def _backfill_triple(
    conn, w, key, when, sender, trigger_body, draft_body, final_body, label="edit"
):
    """An inbound trigger, the agent's draft, the user's real reply and the backfill decision."""
    t = add_thread(conn, w.me, f"t-{key}", f"Case {key}")
    trig = add_message(conn, w.me, t, f"{key}-in", "inbound", day(when), trigger_body,
                       from_email=sender)  # fmt: skip
    reply = add_message(conn, w.me, t, f"{key}-out", "outbound", day(when + 1), final_body,
                        to_emails=[sender])  # fmt: skip
    draft = repo.insert_draft(
        conn,
        Draft(thread_id=t.id, trigger_message_id=trig.id, kind="reply", body=draft_body,
              created_at=day(when + 30)),
    )  # fmt: skip
    repo.insert_decision(
        conn,
        Decision(draft_id=draft.id, label=label, final_body=final_body, source="backfill",
                 created_at=day(when + 30)),
    )  # fmt: skip
    return t, trig, reply, draft


def test_to_counterpart_matches_every_address_newest_first_and_caps_at_three(conn):
    w = _alice_world(conn)
    long_body = "Short answer. " + "z" * 900 + "\n\nOn Mon, Alice wrote:\n> old quoted text"
    _, a = _sent(conn, w, "a", -30, "Oldest to Alice", "alice@example.test")
    _, b = _sent(conn, w, "b", -20, long_body, "alice.work@example.test", account=w.me2)
    _, c = _sent(conn, w, "c", -15, "Middle to Alice", "alice@example.test")
    _, d = _sent(conn, w, "d", -10, "Newest to Alice", "alice@example.test")
    _sent(conn, w, "bob", -5, "To somebody else", "bob@example.test")

    found = _exemplars(conn, w)
    assert [e.kind for e in found] == ["to_counterpart"] * 3
    assert [e.source_id for e in found] == [d.id, c.id, b.id]  # newest first, both mailboxes
    assert found[0].counterpart == "alice@example.test"
    assert found[2].counterpart == "alice.work@example.test"
    assert len(found[2].text) == EXEMPLAR_CHARS and "old quoted text" not in found[2].text
    assert found[2].text.startswith("Short answer.")
    assert a.id not in {e.source_id for e in found}
    assert found[0]["text"] == "Newest to Alice" and found[0].sent_at == day(-10)


def test_to_counterpart_skips_drafts_and_reactions_and_the_drafted_thread(conn):
    w = _alice_world(conn)
    t = add_thread(conn, w.me, "t-noise", "Noise")
    add_message(conn, w.me, t, "n1", "outbound", day(-3), "draft text", labels=["DRAFT"])
    add_message(conn, w.me, t, "n2", "outbound", day(-2), "\U0001f44d")
    assert _exemplars(conn, w) == []
    # m2 is a real mail to Alice, but in the thread being drafted
    assert [e.source_id for e in _exemplars(conn, w, exclude_thread_id=None)] == [w.m2.id]


def test_similar_inbound_finds_the_users_reply_and_attaches_the_snippet(conn):
    w = _alice_world(conn)
    t = add_thread(conn, w.me, "t-inv", "Invoice")
    add_message(conn, w.me, t, "inv-in", "inbound", day(-40),
                "Please confirm the Orion pilot invoice before Friday.\n\nThanks, Carol",
                from_email="carol@example.test")  # fmt: skip
    reply = add_message(conn, w.me, t, "inv-out", "outbound", day(-39), "Confirmed, paying today.",
                        to_emails=["carol@example.test"])  # fmt: skip
    t2 = add_thread(conn, w.me, "t-other", "Lunch")
    add_message(conn, w.me, t2, "lu-in", "inbound", day(-38), "Lunch on Tuesday?",
                from_email="dan@example.test")  # fmt: skip
    add_message(conn, w.me, t2, "lu-out", "outbound", day(-37), "Tuesday works.",
                to_emails=["dan@example.test"])  # fmt: skip

    # full-text path: every query term appears in the earlier inbound
    found = _exemplars(conn, w, trigger="Orion pilot invoice")
    assert [(e.kind, e.source_id) for e in found] == [("similar_inbound", reply.id)]
    assert found[0].text == "Confirmed, paying today."
    assert found[0].prompt_snippet.startswith("Please confirm the Orion pilot invoice")
    assert len(found[0].prompt_snippet) <= EXEMPLAR_SNIPPET_CHARS
    assert found[0].counterpart == "carol@example.test"

    # keyword fallback: the full query has terms the earlier mail lacks, so the AND match
    # fails, but the top keywords (orion, pilot, invoice) still find it
    found = _exemplars(conn, w, trigger="Orion pilot invoice reminder about overdue payment terms")
    assert [e.source_id for e in found] == [reply.id]
    assert _exemplars(conn, w, trigger="quarterly roadmap offsite") == []


def test_similar_inbound_ignores_late_and_unanswered_mail(conn):
    w = _alice_world(conn)
    t = add_thread(conn, w.me, "t-late", "Invoice")
    add_message(conn, w.me, t, "late-in", "inbound", day(-40), "Orion pilot invoice please",
                from_email="carol@example.test")  # fmt: skip
    add_message(
        conn, w.me, t, "late-out", "outbound", day(-20), "Paid.", to_emails=["carol@example.test"]
    )  # a reply 20 days later: not a reply to it
    t2 = add_thread(conn, w.me, "t-unans", "Invoice again")
    add_message(conn, w.me, t2, "un-in", "inbound", day(-10), "Orion pilot invoice again",
                from_email="carol@example.test")  # fmt: skip
    assert _exemplars(conn, w, trigger="Orion pilot invoice") == []


def test_exemplars_dedupe_across_kinds(conn):
    w = _alice_world(conn)
    t = add_thread(conn, w.me, "t-dup", "Orion pilot invoice")
    add_message(conn, w.me, t, "dup-in", "inbound", day(-11), "Orion pilot invoice?")
    dup = add_message(conn, w.me, t, "dup-out", "outbound", day(-10), "Sent it.",
                      to_emails=["alice@example.test"])  # fmt: skip
    # a second, older similar case with someone else
    t2 = add_thread(conn, w.me, "t-dup2", "Invoice")
    add_message(conn, w.me, t2, "dup2-in", "inbound", day(-50), "Orion pilot invoice status",
                from_email="carol@example.test")  # fmt: skip
    older = add_message(conn, w.me, t2, "dup2-out", "outbound", day(-49), "Done.",
                        to_emails=["carol@example.test"])  # fmt: skip

    found = _exemplars(conn, w, trigger="Orion pilot invoice")
    ids = [e.source_id for e in found]
    assert len(ids) == len(set(ids))
    assert dup.id in ids and ids.count(dup.id) == 1
    assert next(e for e in found if e.source_id == dup.id).kind == "to_counterpart"
    assert next(e for e in found if e.source_id == older.id).kind == "similar_inbound"


def test_before_after_pulls_a_backfill_triple_for_the_same_counterpart(conn):
    w = _alice_world(conn)
    _backfill_triple(conn, w, "ba1", -60, "alice@example.test", "Can we move Thursday?",
                     "Dear Alice, I would be delighted to move our meeting. " + "d" * 400,
                     "Yes, Friday is fine. " + "f" * 400)  # fmt: skip
    # same-looking case for someone else, newer: the counterpart's wins
    _backfill_triple(conn, w, "ba2", -50, "carol@example.test", "Can we move Thursday?",
                     "Draft for Carol", "Final for Carol")  # fmt: skip
    # an accepted draft is not a before/after
    _backfill_triple(conn, w, "ba3", -40, "alice@example.test", "Thursday?", "same", "same",
                     label="accept")  # fmt: skip

    found = [e for e in _exemplars(conn, w, trigger="nothing alike") if e.kind == "before_after"]
    assert len(found) == 1
    e = found[0]
    assert e.counterpart == "alice@example.test"
    assert e.draft.startswith("Dear Alice") and len(e.draft) == EXEMPLAR_PAIR_CHARS
    assert e.final.startswith("Yes, Friday") and len(e.final) == EXEMPLAR_PAIR_CHARS
    assert e.text == e.final


def test_before_after_falls_back_to_the_most_similar_trigger(conn):
    w = _alice_world(conn)
    _backfill_triple(conn, w, "bs1", -60, "carol@example.test", "Lunch on Tuesday?",
                     "Draft lunch", "Final lunch")  # fmt: skip
    _, _, _, want = _backfill_triple(conn, w, "bs2", -70, "dan@example.test",
                                     "Please confirm the Orion pilot invoice",
                                     "Draft invoice", "Final invoice")  # fmt: skip
    found = [
        e for e in _exemplars(conn, w, trigger="Orion pilot invoice") if e.kind == "before_after"
    ]
    assert [(e.source_id, e.final) for e in found] == [(want.id, "Final invoice")]
    assert found[0].counterpart == "dan@example.test"


def test_exemplars_never_see_the_future(conn):
    w = _alice_world(conn)
    _sent(conn, w, "old", -30, "Old mail to Alice", "alice@example.test")
    _sent(conn, w, "new", -5, "New mail to Alice", "alice@example.test")
    # a backfill case whose real reply (day -4) is after the cut-off, though its trigger is before
    _backfill_triple(conn, w, "late", -5, "alice@example.test", "Orion pilot invoice",
                     "Draft late", "Final late")  # fmt: skip
    # a similar case answered after the cut-off
    t = add_thread(conn, w.me, "t-sim-late", "Invoice")
    add_message(conn, w.me, t, "sl-in", "inbound", day(-8), "Orion pilot invoice",
                from_email="carol@example.test")  # fmt: skip
    add_message(conn, w.me, t, "sl-out", "outbound", day(-6), "Replied late.",
                to_emails=["carol@example.test"])  # fmt: skip

    everything = _exemplars(conn, w, trigger="Orion pilot invoice")
    assert {"New mail to Alice", "Final late", "Replied late."} <= {e.text for e in everything}

    cut = day(-7)
    past = _exemplars(conn, w, trigger="Orion pilot invoice", as_of=cut)
    assert [e.text for e in past] == ["Old mail to Alice"]
    assert all(e.sent_at <= cut for e in past)


def test_gather_fills_the_bundle_with_exemplars_and_lists_their_ids(conn):
    w = _alice_world(conn)
    _, older = _sent(conn, w, "g1", -30, "Earlier note to Alice", "alice@example.test")
    b = gather(conn, w.thread.id)
    assert [(e.kind, e.source_id) for e in b.style_samples] == [("to_counterpart", older.id)]
    assert b.trajectory()["exemplars"] == [str(older.id)]
    assert ("style-1", "user's to_counterpart exemplar 2026-08-02") in b.items()
    assert ContextBundle.from_state(b.to_state()).style_samples == b.style_samples
    # the replay of an earlier moment sees the same past mail but nothing later
    assert gather(conn, w.thread.id, as_of=day(-40)).style_samples == []


def test_gather_carries_the_stored_style_profile_as_of(conn):
    w = _alice_world(conn)
    insert_style_profile(conn, w.me.email, "## Openers\nBe brief.", {"source": "manual"})
    b = gather(conn, w.thread.id)
    assert (b.style_profile_version, b.style_profile) == (1, "## Openers\nBe brief.")
    assert b.trajectory()["style_profile_version"] == 1
    assert gather(conn, w.thread.id, as_of=day(0)).style_profile is None  # written after day 0


# --- already said: the user's own earlier messages in the thread ---------------------------


def test_already_said_is_newest_first_stripped_capped_and_skips_reactions(conn):
    w = seed_world(conn)  # m2 (day 1) is the user's, plus a draft and a reaction
    quoted = "\n\nOn Mon, Alice <alice@example.test> wrote:\n> How about Thursday?"
    add_message(conn, w.me, w.thread, "o4", "outbound", day(4), "Thursday works for me." + quoted)
    add_message(conn, w.me, w.thread, "o5", "outbound", day(5), "z" * 1_200)
    add_message(conn, w.me, w.thread, "o6", "outbound", day(6), "> only a quote")
    o7 = add_message(conn, w.me, w.thread, "o7", "outbound", day(7), "See you then.")
    b = gather(conn, w.thread.id)

    assert ALREADY_SAID_MAX == 3 and ALREADY_SAID_CHARS == 900
    assert [a.tag for a in b.already_said] == ["said-1", "said-2", "said-3"]
    assert [a.text[:12] for a in b.already_said] == ["See you then", "z" * 12, "Thursday wor"]
    assert b.already_said[0].message_id == o7.id and b.already_said[0].sent_at == day(7)
    assert len(b.already_said[1].text) == ALREADY_SAID_CHARS
    assert b.already_said[2].text == "Thursday works for me."  # quoted history stripped
    # the day 1 reply fell off the cap; the draft and the reaction never count
    assert "half-written draft" not in "".join(a.text for a in b.already_said)
    assert "Sure, when are you free?" not in "".join(a.text for a in b.already_said)

    items = dict(b.items())
    assert items["said-1"].endswith("user (already sent): See you then.")
    assert [k for k in items if k.startswith("said-")] == ["said-1", "said-2", "said-3"]
    assert b.trajectory()["already_said"] == [str(a.message_id) for a in b.already_said]


def test_already_said_respects_as_of_and_survives_the_state_round_trip(conn):
    w = seed_world(conn)
    add_message(conn, w.me, w.thread, "o4", "outbound", day(4), "Thursday works for me.")
    early = gather(conn, w.thread.id, as_of=day(2))
    assert [a.text for a in early.already_said] == ["Sure, when are you free?"]
    full = gather(conn, w.thread.id)
    again = ContextBundle.from_state(full.to_state())
    assert again.already_said == full.already_said and len(again.already_said) == 2


def test_inbound_only_thread_has_nothing_already_said(conn):
    w = seed_world(conn)
    t = add_thread(conn, w.me, "t-only-in", "Only inbound")
    add_message(conn, w.me, t, "only-in", "inbound", day(1), "Hello there?")
    b = gather(conn, t.id)
    assert b.already_said == [] and b.trajectory()["already_said"] == []
