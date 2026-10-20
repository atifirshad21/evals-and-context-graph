"""drafting.context.gather against a real (throwaway) Postgres."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from relay import repo
from relay.drafting.context import SUMMARY_CHARS, ContextBundle, gather
from relay.models import Decision, Draft, Meeting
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
        "decisions",
        "style_samples",
        "preferences",
    }
    assert t["preferences"] == []
    assert t["messages_read"] == [str(w.m1.id), str(w.m2.id), str(w.m3.id)]
    assert t["related_threads"] == [str(w.related.id)]
    assert t["meetings"] == [str(w.meeting.id)]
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
    assert [m.title for m in b.meetings] == ["M3", "M2", "M1"]  # newest first, case-insensitive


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
