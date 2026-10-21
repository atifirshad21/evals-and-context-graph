"""drafting.context.gather against a real (throwaway) Postgres."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from relay import repo
from relay.drafting.context import (
    SUMMARY_CHARS,
    ContextBundle,
    _recency_score,
    gather,
    keyword_tokens,
    relevant_meetings,
)
from relay.drafting.prompts import build_payload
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

    # the user's last 5 outbound messages to anyone, newest first, 400 chars each
    assert len(b.style_samples) == 5
    assert [x.message_id for x in b.style_samples] == [w.m2.id] + [
        x.id for x in reversed(w.style[3:])
    ]
    assert all(len(s.text) <= 400 for s in b.style_samples)
    assert all(s.message_id != w.draft_msg.id and s.message_id != w.reaction.id
               for s in b.style_samples)  # fmt: skip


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
        "style_samples",
        "preferences",
        "person_memory_version",
    }
    assert t["person_memory_version"] is None
    assert t["preferences"] == []
    assert t["messages_read"] == [str(w.m1.id), str(w.m2.id), str(w.m3.id)]
    assert t["related_threads"] == [str(w.related.id)]
    assert t["meetings"] == [str(w.meeting.id)]
    assert t["meeting_facts"] == [f"{w.meeting.id}:0"]
    assert t["decisions"] == [str(w.past_decision.id)]
    assert t["style_samples"] == [str(w.m2.id)] + [str(s.id) for s in reversed(w.style[3:])]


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
    assert all(s.sent_at <= day(3.5) for s in past.style_samples)

    earliest = gather(conn, w.thread.id, as_of=day(0.5))
    assert [m.provider_message_id for m in earliest.messages] == ["m1"]
    assert earliest.counterpart.email == "alice@example.test"


def test_drafts_and_reactions_are_never_context(conn):
    w = seed_world(conn)
    b = gather(conn, w.thread.id)
    ids = {m.id for m in b.messages}
    assert w.draft_msg.id not in ids and w.reaction.id not in ids
    # nor as the user's voice
    assert {s.message_id for s in b.style_samples}.isdisjoint({w.draft_msg.id, w.reaction.id})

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
    assert tags.count("style-1") == 1 and "style-5" in tags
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
    assert "company: Acme\n</counterpart>\n\n<person_memory" in user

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
