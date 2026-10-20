"""Skipped-message digest and manual-reply miss detection."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import psycopg
import pytest

from relay import repo
from relay.models import Account, Message, Thread, TriageDecision, TriageMiss
from relay.triage.digest import detect_misses, skipped_digest

NOW = datetime.now(UTC)


def ago(days: float) -> datetime:
    return NOW - timedelta(days=days)


def add(conn, account, thread_key, mid, direction, sent_at, subject="Subject", **kw):
    thread = repo.upsert_thread(
        conn, Thread(account_id=account.id, provider_thread_id=thread_key, subject=subject)
    )
    return repo.upsert_message(
        conn,
        Message(
            thread_id=thread.id,
            account_id=account.id,
            provider_message_id=mid,
            direction=direction,
            from_email=kw.pop("from_email", "alice@example.test")
            if direction == "inbound"
            else account.email,
            to_emails=[account.email],
            sent_at=sent_at,
            **kw,
        ),
    )


def decide(
    conn, account, message, label, reason="because", created_at=None, model=None, known=False
):
    return repo.insert_triage_decision(
        conn,
        TriageDecision(
            message_id=message.id,
            account_id=account.id,
            label=label,
            reason=reason,
            created_at=created_at,
            model=model,
            trajectory={"ctx": {"sender_known": known}},
        ),
    )


def miss_rows(conn):
    return conn.execute("select message_id, detected_via from triage_misses").fetchall()


@pytest.fixture
def account(conn):
    return repo.upsert_account(conn, Account(email="me@example.test"))


def test_digest_lists_recent_skips_with_sender_subject_reason(conn, account):
    ignored = add(
        conn, account, "t1", "m1", "inbound", ago(0.5), subject="Big sale", from_email="a@shop.test"
    )
    notified = add(conn, account, "t2", "m2", "inbound", ago(0.4), subject="Invitation: Sync")
    needs_reply = add(conn, account, "t3", "m3", "inbound", ago(0.3), subject="Quick question")
    old = add(conn, account, "t4", "m4", "inbound", ago(5), subject="Ancient news")
    decide(conn, account, ignored, "ignore", "Bulk promo mail.")
    decide(conn, account, notified, "notify", "Calendar invitation.")
    decide(conn, account, needs_reply, "draft_reply")
    decide(conn, account, old, "ignore", created_at=ago(5))

    text = skipped_digest(conn, account.email, days=1, show_ignored=True)

    assert "2 message(s)" in text and "1 notify, 1 ignore" in text
    assert "a@shop.test" in text and "Big sale" in text and "Bulk promo mail." in text
    assert "Invitation: Sync" in text and "Calendar invitation." in text
    assert "[ignore]" in text and "[notify]" in text
    assert "Quick question" not in text and "Ancient news" not in text
    # newest message first
    assert text.index("Invitation: Sync") < text.index("Big sale")


def test_digest_uses_the_latest_decision_per_message(conn, account):
    msg = add(conn, account, "t1", "m1", "inbound", ago(0.5), subject="Flip-flop")
    decide(conn, account, msg, "ignore", created_at=ago(0.4))
    decide(conn, account, msg, "draft_reply", created_at=ago(0.2))
    assert "Flip-flop" not in skipped_digest(conn, account.email, show_ignored=True)


def test_digest_when_nothing_skipped(conn, account):
    assert "nothing skipped" in skipped_digest(conn, account.email)


def test_ignored_message_followed_by_user_reply_is_one_miss_and_idempotent(conn, account):
    msg = add(conn, account, "t1", "m1", "inbound", ago(3))
    add(conn, account, "t1", "m2", "outbound", ago(2))
    decide(conn, account, msg, "ignore")

    assert detect_misses(conn, account.email) == 1
    assert miss_rows(conn) == [(msg.id, "manual_reply")]
    assert detect_misses(conn, account.email) == 0
    assert len(miss_rows(conn)) == 1


@pytest.mark.parametrize(
    "body",
    ["\U0001f44d\n\nAtif reacted via Gmail <https://www.google.com/gmail/about/>", "\U0001f44d"],
)
def test_an_emoji_reaction_is_not_a_manual_reply(conn, account, body):
    msg = add(conn, account, "t1", "m1", "inbound", ago(3))
    add(conn, account, "t1", "m2", "outbound", ago(2), body_text=body)
    decide(conn, account, msg, "ignore")
    assert detect_misses(conn, account.email) == 0
    # A real reply after the reaction is still the miss.
    add(conn, account, "t1", "m3", "outbound", ago(1), body_text="Thanks, I will take a look.")
    assert detect_misses(conn, account.email) == 1


def test_notified_message_followed_by_reply_is_a_miss(conn, account):
    msg = add(conn, account, "t1", "m1", "inbound", ago(3))
    add(conn, account, "t1", "m2", "outbound", ago(2))
    decide(conn, account, msg, "notify")
    assert detect_misses(conn, account.email) == 1


def test_no_miss_without_a_later_user_reply(conn, account):
    skipped = add(conn, account, "t1", "m1", "inbound", ago(3))
    decide(conn, account, skipped, "ignore")
    # A reply that predates the skipped message is not a reply to it.
    earlier = add(conn, account, "t2", "m2", "outbound", ago(5))
    later_inbound = add(conn, account, "t2", "m3", "inbound", ago(3))
    decide(conn, account, later_inbound, "ignore")
    # Another inbound message after the skipped one is not the user's reply either.
    add(conn, account, "t1", "m4", "inbound", ago(2))
    assert earlier.id is not None
    assert detect_misses(conn, account.email) == 0
    assert miss_rows(conn) == []


def test_replied_messages_the_agent_did_not_skip_are_not_misses(conn, account):
    msg = add(conn, account, "t1", "m1", "inbound", ago(3))
    add(conn, account, "t1", "m2", "outbound", ago(2))
    decide(conn, account, msg, "draft_reply")
    assert detect_misses(conn, account.email) == 0


def test_a_later_reply_label_overrides_an_earlier_skip(conn, account):
    msg = add(conn, account, "t1", "m1", "inbound", ago(3))
    add(conn, account, "t1", "m2", "outbound", ago(2))
    decide(conn, account, msg, "ignore", created_at=ago(2.5))
    decide(conn, account, msg, "draft_reply", created_at=ago(2.4))
    assert detect_misses(conn, account.email) == 0


def test_existing_miss_row_is_not_duplicated(conn, account):
    msg = add(conn, account, "t1", "m1", "inbound", ago(3))
    add(conn, account, "t1", "m2", "outbound", ago(2))
    decide(conn, account, msg, "ignore")
    repo.insert_triage_miss(conn, TriageMiss(message_id=msg.id, detected_via="digest_flag"))
    assert detect_misses(conn, account.email) == 0
    assert len(miss_rows(conn)) == 1


def test_notified_thanks_then_new_question_then_reply_is_not_a_miss(conn, account):
    thanks = add(conn, account, "t1", "m1", "inbound", ago(5), body_text="thanks!")
    question = add(conn, account, "t1", "m2", "inbound", ago(4), body_text="Can you send it?")
    add(conn, account, "t1", "m3", "outbound", ago(3))
    decide(conn, account, thanks, "notify")
    decide(conn, account, question, "draft_reply")  # the agent handled the real ask

    assert detect_misses(conn, account.email) == 0
    assert miss_rows(conn) == []


def test_only_the_latest_inbound_before_the_reply_is_blamed(conn, account):
    thanks = add(conn, account, "t1", "m1", "inbound", ago(5))
    question = add(conn, account, "t1", "m2", "inbound", ago(4))
    add(conn, account, "t1", "m3", "outbound", ago(3))
    decide(conn, account, thanks, "notify")
    decide(conn, account, question, "ignore")  # this one was wrongly skipped

    assert detect_misses(conn, account.email) == 1
    assert miss_rows(conn) == [(question.id, "manual_reply")]


def test_each_reply_blames_the_inbound_it_answered(conn, account):
    first = add(conn, account, "t1", "m1", "inbound", ago(8))
    add(conn, account, "t1", "m2", "outbound", ago(7))
    second = add(conn, account, "t1", "m3", "inbound", ago(6))
    add(conn, account, "t1", "m4", "outbound", ago(5))
    decide(conn, account, first, "ignore")
    decide(conn, account, second, "notify")
    assert detect_misses(conn, account.email) == 2


def test_reply_must_come_within_fourteen_days(conn, account):
    late = add(conn, account, "t1", "m1", "inbound", ago(40))
    add(conn, account, "t1", "m2", "outbound", ago(40 - 15))
    timely = add(conn, account, "t2", "m3", "inbound", ago(40))
    add(conn, account, "t2", "m4", "outbound", ago(40 - 13))
    decide(conn, account, late, "ignore")
    decide(conn, account, timely, "ignore")

    assert detect_misses(conn, account.email) == 1
    assert miss_rows(conn) == [(timely.id, "manual_reply")]


def test_a_reply_to_a_later_message_can_still_blame_an_earlier_skip_if_nothing_intervenes(
    conn, account
):
    # The only inbound before the reply is the skipped one, however long ago it was
    # (within the window): it is the message the reply answered.
    msg = add(conn, account, "t1", "m1", "inbound", ago(13))
    add(conn, account, "t1", "m2", "outbound", ago(1))
    decide(conn, account, msg, "notify")
    assert detect_misses(conn, account.email) == 1


def test_concurrent_run_logging_the_same_miss_is_treated_as_already_exists(
    conn, fresh_db, account, monkeypatch
):
    msg = add(conn, account, "t1", "m1", "inbound", ago(3))
    add(conn, account, "t1", "m2", "outbound", ago(2))
    decide(conn, account, msg, "ignore")

    real_insert = repo.insert_triage_miss

    def racing_insert(c, event):
        # Another process commits the miss between our check and our insert.
        with psycopg.connect(fresh_db[1], autocommit=True) as other:
            real_insert(other, TriageMiss(message_id=event.message_id, detected_via="digest_flag"))
        return real_insert(c, event)

    monkeypatch.setattr("relay.triage.digest.repo.insert_triage_miss", racing_insert)

    with conn.transaction():  # an outer transaction must survive the violation
        assert detect_misses(conn, account.email) == 0
        assert conn.execute("select count(*) from triage_misses").fetchone()[0] == 1
    assert miss_rows(conn) == [(msg.id, "digest_flag")]


def lines_of(text):
    return text.splitlines()


def test_default_digest_hides_ignored_but_header_counts_them(conn, account):
    bulk = add(conn, account, "t1", "m1", "inbound", ago(0.5), subject="Big sale")
    seen = add(conn, account, "t2", "m2", "inbound", ago(0.4), subject="Invitation: Sync")
    decide(conn, account, bulk, "ignore", "Bulk promo mail.")
    decide(conn, account, seen, "notify", "Calendar invitation.")

    text = skipped_digest(conn, account.email)
    assert "2 message(s) (1 notify, 1 ignore)" in text
    assert "Invitation: Sync" in text
    assert "Big sale" not in text and "[ignore]" not in text

    shown = skipped_digest(conn, account.email, show_ignored=True)
    assert "Big sale" in shown and "[ignore]" in shown


def test_digest_with_only_ignored_mail_says_they_are_hidden(conn, account):
    bulk = add(conn, account, "t1", "m1", "inbound", ago(0.5), subject="Big sale")
    decide(conn, account, bulk, "ignore")
    text = skipped_digest(conn, account.email)
    assert "1 ignored message(s) hidden" in text and "--show-ignored" in text
    assert "Big sale" not in text


def test_digest_ranks_model_before_rule_then_known_then_newest(conn, account):
    # Distinct senders/subjects so the order is readable. All notify.
    spec = [
        # (subject, age in days, model, known)
        ("rule-unknown-new", 0.1, "rule:calendar", False),
        ("rule-known-old", 0.9, "rule:calendar", True),
        ("rule-known-new", 0.2, "rule:calendar", True),
        ("model-unknown-old", 0.8, "claude-haiku", False),
        ("model-known-old", 0.7, "claude-haiku", True),
        ("model-unknown-new", 0.3, "claude-haiku", False),
        ("model-known-new", 0.6, "claude-haiku", True),
    ]
    for i, (subject, age, model, known) in enumerate(spec):
        m = add(
            conn, account, f"t{i}", f"m{i}", "inbound", ago(age),
            subject=subject, from_email=f"p{i}@corp.test",
        )  # fmt: skip
        decide(conn, account, m, "notify", model=model, known=known)

    text = skipped_digest(conn, account.email)
    order = [s for s, *_ in spec]
    positions = {s: text.index(s) for s in order}
    ranked = sorted(order, key=positions.get)
    assert ranked == [
        "model-known-new",
        "model-known-old",
        "model-unknown-new",
        "model-unknown-old",
        "rule-known-new",
        "rule-known-old",
        "rule-unknown-new",
    ]


def test_application_receipts_collapse_into_one_grouped_line(conn, account):
    senders = (
        [("jobs-noreply@linkedin.com", "Your application was sent to Acme")] * 3
        + [("no-reply@us.greenhouse-mail.io", "Thank you for applying to Beta")] * 2
        + [("hello@random-startup.test", "We received your application")]  # subject only
        + [("recruiter@hibob.com", "Welcome to the team")]  # domain only
    )
    for i, (sender, subject) in enumerate(senders):
        m = add(
            conn, account, f"t{i}", f"m{i}", "inbound", ago(0.5), subject=subject, from_email=sender
        )
        decide(conn, account, m, "notify", model="rule:automated_sender")
    keep = add(
        conn,
        account,
        "tk",
        "mk",
        "inbound",
        ago(0.5),
        subject="Lunch?",
        from_email="bob@friends.test",
    )
    decide(conn, account, keep, "notify", model="claude-haiku")

    text = skipped_digest(conn, account.email)

    group = next(line for line in lines_of(text) if "application receipts" in line)
    assert group.startswith("7 application receipts (")
    assert "linkedin.com \u00d73" in group
    assert "greenhouse-mail.io \u00d72" in group
    assert "random-startup.test \u00d71" in group and "hibob.com \u00d71" in group
    assert group.index("linkedin.com") < group.index("greenhouse-mail.io")
    # Collapsed entries are not listed individually; everything else is.
    assert "Your application was sent to Acme" not in text
    assert "jobs-noreply@linkedin.com" not in text
    assert "Lunch?" in text and "bob@friends.test" in text


def test_model_decided_entries_from_automated_senders_are_never_collapsed(conn, account):
    rule = add(
        conn, account, "t1", "m1", "inbound", ago(0.5),
        subject="Your application was sent to Acme", from_email="jobs@linkedin.com",
    )  # fmt: skip
    model = add(
        conn, account, "t2", "m2", "inbound", ago(0.4),
        subject="Your application: interview slot", from_email="no-reply@greenhouse-mail.io",
    )  # fmt: skip
    decide(conn, account, rule, "notify", model="rule:automated_sender")
    decide(conn, account, model, "notify", model="claude-haiku")

    text = skipped_digest(conn, account.email)

    assert "interview slot" in text and "no-reply@greenhouse-mail.io" in text
    assert "1 application receipts (linkedin.com \u00d71)" in text
    assert "Your application was sent to Acme" not in text


def test_group_line_truncates_long_breakdowns(conn, account):
    domains = [f"d{i}.test" for i in range(8)]
    for i, d in enumerate(domains):
        m = add(
            conn, account, f"t{i}", f"m{i}", "inbound", ago(0.5),
            subject="Thank you for applying", from_email=f"x@{d}",
        )  # fmt: skip
        decide(conn, account, m, "notify", model="rule:automated_sender")
    group = next(
        line for line in lines_of(skipped_digest(conn, account.email)) if "receipts" in line
    )
    assert group.startswith("8 application receipts (") and group.endswith("\u2026)")


def test_subdomains_and_workday_style_domains_match_the_automated_set():
    from relay.triage.digest import automated_group_key

    assert automated_group_key("a@mail.linkedin.com", "Hi") == "linkedin.com"
    assert automated_group_key("a@acme.wd5.myworkday.com", "Hi") == "myworkday"
    assert automated_group_key("a@acme.workday.com", "Hi") == "workday"
    assert automated_group_key("a@calendar.google.com", "Hi") == "calendar.google.com"
    assert automated_group_key("a@notlinkedin.com", "Hi") is None
    assert automated_group_key("a@x.test", "Application was viewed by Acme") == "x.test"
    assert automated_group_key("a@x.test", "Lunch") is None
    assert automated_group_key(None, None) is None


def test_digest_appends_caught_misses_with_label_and_rule(conn, account):
    wrong = add(
        conn, account, "t1", "m1", "inbound", ago(3),
        subject="Role at Acme", from_email="rec@seq.test",
    )  # fmt: skip
    add(conn, account, "t1", "m2", "outbound", ago(2), subject="Role at Acme")
    decide(
        conn, account, wrong, "ignore", "Gmail labelled this CATEGORY_PROMOTIONS.",
        created_at=ago(3), model="rule:promo_label",
    )  # fmt: skip
    assert detect_misses(conn, account.email) == 1

    text = skipped_digest(conn, account.email, days=5)

    section = text[text.index("Caught misses") :]
    assert section.startswith("Caught misses: 1")
    assert "Role at Acme" in section and "rec@seq.test" in section
    assert "manual_reply" in section
    assert "wrongly labelled ignore by rule:promo_label" in section
    # The skip itself is an ignore (hidden by default), so only the misses section lists it.
    assert "Role at Acme" not in text[: text.index("Caught misses")]
    # The window is the miss's message sent_at: sent 3 days ago, so --days 1 omits it.
    assert "Caught misses: 0" in skipped_digest(conn, account.email, days=1)


def test_digest_misses_section_is_present_and_empty_when_no_misses(conn, account):
    text = skipped_digest(conn, account.email)
    assert text.rstrip().endswith("Caught misses: 0\n(none)")
    other = repo.upsert_account(conn, Account(email="other@example.test"))
    m = add(conn, other, "to", "mo", "inbound", ago(3))
    add(conn, other, "to", "mo2", "outbound", ago(2))
    decide(conn, other, m, "ignore")
    detect_misses(conn, other.email)
    # Another account's miss never leaks into this account's digest.
    assert "Caught misses: 0" in skipped_digest(conn, account.email)


def test_window_is_the_message_sent_at_not_the_decision_time(conn, account):
    old = add(conn, account, "t1", "m1", "inbound", ago(3), subject="Backfilled week-old")
    fresh = add(conn, account, "t2", "m2", "inbound", ago(0.5), subject="Fresh one")
    decide(conn, account, old, "notify", model="claude-haiku", created_at=ago(0.01))
    decide(conn, account, fresh, "notify", model="claude-haiku", created_at=ago(0.01))

    text = skipped_digest(conn, account.email, days=1)

    assert "1 message(s)" in text
    assert "Fresh one" in text and "Backfilled week-old" not in text
    assert "Backfilled week-old" in skipped_digest(conn, account.email, days=4)


def _notice(conn, account, i, sender, age=0.5, model="rule:automated_sender", gate=None, **kw):
    m = add(
        conn, account, f"n{i}", f"nm{i}", "inbound", ago(age),
        subject=kw.pop("subject", f"Notice {i}"), from_email=sender, **kw,
    )  # fmt: skip
    repo.insert_triage_decision(
        conn,
        TriageDecision(
            message_id=m.id,
            account_id=account.id,
            label="notify",
            reason="because",
            model=model,
            trajectory={"ctx": {"sender_known": False}, "gate": gate},
        ),
    )
    return m


def test_ungated_automated_notifies_collapse_per_sender_with_counts(conn, account):
    senders = ["noreply@skool.com"] * 3 + ["no-reply@adzuna.com"] * 2 + ["NoReply@Booking.com"]
    for i, s in enumerate(senders):
        _notice(conn, account, i, s, subject=f"Subj {i}")
    _notice(conn, account, 90, "info@news.test", model="rule:updates_unknown_sender", subject="U")

    text = skipped_digest(conn, account.email)

    line = next(x for x in lines_of(text) if x.startswith("automated notices:"))
    assert line == (
        "automated notices: noreply@skool.com \u00d73, no-reply@adzuna.com \u00d72, "
        "info@news.test \u00d71, noreply@booking.com \u00d71"
    )
    assert "Subj 0" not in text and "[notify]" not in text


def test_automated_notices_line_shows_top_eight_then_ellipsis(conn, account):
    for i in range(9):
        _notice(conn, account, i, f"noreply@s{i}.test")
    line = next(
        x for x in lines_of(skipped_digest(conn, account.email)) if x.startswith("automated")
    )
    assert line.count("\u00d7") == 8 and line.endswith(" \u2026")


def test_automated_sender_with_action_phrase_stays_in_full(conn, account):
    _notice(conn, account, 1, "noreply@bank.test", gate="verify", subject="Verify your account")
    _notice(conn, account, 2, "noreply@skool.com", subject="Weekly digest")

    text = skipped_digest(conn, account.email)

    assert "Verify your account" in text and "noreply@bank.test" in text
    assert "automated notices: noreply@skool.com \u00d71" in text
    assert "noreply@bank.test \u00d7" not in text


def test_calendar_and_model_notifies_stay_in_full_and_notices_follow_them(conn, account):
    _notice(conn, account, 1, "noreply@skool.com", subject="Skool post")
    _notice(conn, account, 2, "cal@corp.test", model="rule:calendar", subject="Invitation: Sync")
    _notice(conn, account, 3, "noreply@x.test", model="claude-haiku", subject="Model call")
    _notice(conn, account, 4, "jobs@linkedin.com", subject="Your application was sent to Acme")

    text = skipped_digest(conn, account.email)

    assert "Invitation: Sync" in text and "Model call" in text
    assert "Skool post" not in text
    assert (
        text.index("Invitation: Sync")
        < text.index("automated notices:")
        < text.index("application receipts")
    )


def test_receipts_grouping_takes_precedence_over_automated_notices(conn, account):
    _notice(conn, account, 1, "jobs-noreply@linkedin.com", subject="Your application was sent")
    text = skipped_digest(conn, account.email)
    assert "1 application receipts (linkedin.com \u00d71)" in text
    assert "automated notices" not in text
