"""Silence detector for draft_followup."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import psycopg
import pytest

from relay import repo
from relay.models import Account, Decision, Draft, Message, Thread, TriageDecision
from relay.triage.followups import find_followup_candidates

NOW = datetime.now(UTC)


def ago(days: float) -> datetime:
    return NOW - timedelta(days=days)


def add(conn, account, thread_key, mid, direction, sent_at, peer="alice@example.test", body=None):
    thread = repo.upsert_thread(
        conn,
        Thread(account_id=account.id, provider_thread_id=thread_key, subject=f"S {thread_key}"),
    )
    return repo.upsert_message(
        conn,
        Message(
            thread_id=thread.id,
            account_id=account.id,
            provider_message_id=mid,
            direction=direction,
            from_email=peer if direction == "inbound" else account.email,
            to_emails=[account.email] if direction == "inbound" else [peer],
            sent_at=sent_at,
            body_text=mid if body is None else body,
        ),
    )


def make_known(conn, email):
    person = conn.execute("insert into people (name) values ('P') returning id").fetchone()[0]
    conn.execute("insert into person_emails (email, person_id) values (%s, %s)", (email, person))


@pytest.fixture
def account(conn):
    return repo.upsert_account(conn, Account(email="me@example.test"))


def count_followups(conn):
    return conn.execute(
        "select count(*) from triage_decisions where label = 'draft_followup'"
    ).fetchone()[0]


def test_user_spoke_last_ten_days_ago_to_known_person_is_candidate(conn, account):
    make_known(conn, "alice@example.test")
    add(conn, account, "t1", "in1", "inbound", ago(12))
    last = add(conn, account, "t1", "out1", "outbound", ago(10))

    found = find_followup_candidates(conn, account.email, silence_days=7)

    assert [c.message_id for c in found] == [last.id]
    cand = found[0]
    assert cand.thread_id == last.thread_id and cand.days_silent == 10
    d = cand.decision
    assert d is not None and d.id is not None
    assert d.label == "draft_followup"
    assert d.model == "rule:silence"
    assert d.message_id == last.id
    assert "10 days" in d.reason
    assert d.trajectory["rule"] == "rule:silence"
    assert len(d.trajectory["messages_read"]) == 2
    assert count_followups(conn) == 1


def test_known_because_user_replied_to_them_earlier(conn, account):
    # alice is not in person_emails, but the user has emailed her in this thread.
    add(conn, account, "t1", "in1", "inbound", ago(12))
    add(conn, account, "t1", "out1", "outbound", ago(10))
    assert len(find_followup_candidates(conn, account.email)) == 1


def test_other_party_sent_last_is_not_a_candidate(conn, account):
    make_known(conn, "alice@example.test")
    add(conn, account, "t1", "out1", "outbound", ago(12))
    add(conn, account, "t1", "in1", "inbound", ago(10))
    assert find_followup_candidates(conn, account.email) == []
    assert count_followups(conn) == 0


def test_not_silent_long_enough(conn, account):
    make_known(conn, "alice@example.test")
    add(conn, account, "t1", "in1", "inbound", ago(5))
    add(conn, account, "t1", "out1", "outbound", ago(3))
    assert find_followup_candidates(conn, account.email, silence_days=7, dry_run=True) == []
    assert len(find_followup_candidates(conn, account.email, silence_days=2, dry_run=True)) == 1


def test_outbound_only_thread_with_no_inbound_is_not_a_candidate(conn, account):
    add(conn, account, "t1", "out1", "outbound", ago(10), peer="cold@example.test")
    assert find_followup_candidates(conn, account.email) == []


def test_inbound_from_unknown_sender_does_not_qualify(conn, account):
    # Unknown sender, and the user never wrote to them before this thread ended
    # with a message to someone else.
    add(conn, account, "t1", "in1", "inbound", ago(12), peer="stranger@example.test")
    add(conn, account, "t1", "out1", "outbound", ago(10), peer="someone-else@example.test")
    assert find_followup_candidates(conn, account.email) == []


def test_running_twice_does_not_duplicate(conn, account):
    make_known(conn, "alice@example.test")
    add(conn, account, "t1", "in1", "inbound", ago(12))
    add(conn, account, "t1", "out1", "outbound", ago(10))

    first = find_followup_candidates(conn, account.email)
    second = find_followup_candidates(conn, account.email)

    assert first[0].decision is not None and not first[0].already_recorded
    assert second[0].decision is None and second[0].already_recorded
    assert count_followups(conn) == 1


def test_new_outbound_after_a_followup_gets_its_own_decision(conn, account):
    make_known(conn, "alice@example.test")
    add(conn, account, "t1", "in1", "inbound", ago(30))
    add(conn, account, "t1", "out1", "outbound", ago(20))
    find_followup_candidates(conn, account.email)
    add(conn, account, "t1", "out2", "outbound", ago(10))
    find_followup_candidates(conn, account.email)
    assert count_followups(conn) == 2


def test_dry_run_inserts_nothing(conn, account):
    make_known(conn, "alice@example.test")
    add(conn, account, "t1", "in1", "inbound", ago(12))
    add(conn, account, "t1", "out1", "outbound", ago(10))
    found = find_followup_candidates(conn, account.email, dry_run=True)
    assert len(found) == 1 and found[0].decision is None
    assert count_followups(conn) == 0


def test_other_accounts_threads_are_ignored(conn, account):
    other = repo.upsert_account(conn, Account(email="other@example.test"))
    make_known(conn, "alice@example.test")
    add(conn, other, "t1", "in1", "inbound", ago(12))
    add(conn, other, "t1", "out1", "outbound", ago(10))
    assert find_followup_candidates(conn, account.email) == []


def test_concurrent_run_logging_the_same_followup_is_treated_as_already_recorded(
    conn, fresh_db, account, monkeypatch
):
    make_known(conn, "alice@example.test")
    add(conn, account, "t1", "in1", "inbound", ago(12))
    last = add(conn, account, "t1", "out1", "outbound", ago(10))

    real_insert = repo.insert_triage_decision

    def racing_insert(c, event):
        # Another process commits the same follow-up between our check and our insert.
        with psycopg.connect(fresh_db[1], autocommit=True) as other:
            real_insert(
                other,
                TriageDecision(
                    message_id=last.id,
                    account_id=account.id,
                    label="draft_followup",
                    reason="other process",
                ),
            )
        return real_insert(c, event)

    monkeypatch.setattr("relay.triage.followups.repo.insert_triage_decision", racing_insert)

    with conn.transaction():  # an outer transaction must survive the violation
        found = find_followup_candidates(conn, account.email)
        assert count_followups(conn) == 1
    assert len(found) == 1
    assert found[0].already_recorded and found[0].decision is None
    assert count_followups(conn) == 1


REACTION = "\U0001f44d\n\nAtif Irshad reacted via Gmail <https://www.google.com/gmail/about/>"


def test_a_reaction_is_not_the_users_last_word(conn, account):
    make_known(conn, "alice@example.test")
    # alice wrote, the user only reacted: the user did not "speak last".
    add(conn, account, "t1", "in1", "inbound", ago(12))
    add(conn, account, "t1", "react", "outbound", ago(10), body=REACTION)
    assert find_followup_candidates(conn, account.email, silence_days=7, dry_run=True) == []

    # A bare emoji is the same.
    add(conn, account, "t2", "in2", "inbound", ago(12))
    add(conn, account, "t2", "emoji", "outbound", ago(10), body="\U0001f44d")
    assert find_followup_candidates(conn, account.email, silence_days=7, dry_run=True) == []


def test_a_reaction_after_the_users_real_last_message_does_not_hide_it(conn, account):
    make_known(conn, "alice@example.test")
    add(conn, account, "t1", "in1", "inbound", ago(15))
    real = add(conn, account, "t1", "out1", "outbound", ago(12), body="Can you send the deck?")
    add(conn, account, "t1", "react", "outbound", ago(2), body=REACTION)

    found = find_followup_candidates(conn, account.email, silence_days=7, dry_run=True)

    assert [c.message_id for c in found] == [real.id]
    assert found[0].days_silent == 12


def test_thread_silent_beyond_max_silence_days_is_excluded(conn, account):
    make_known(conn, "alice@example.test")
    add(conn, account, "t1", "in1", "inbound", ago(50))
    last = add(conn, account, "t1", "out1", "outbound", ago(45))

    assert find_followup_candidates(conn, account.email, dry_run=True) == []

    found = find_followup_candidates(conn, account.email, max_silence_days=60, dry_run=True)
    assert [c.message_id for c in found] == [last.id]
    assert found[0].days_silent == 45


def test_thread_whose_last_inbound_was_ignored_is_excluded(conn, account):
    make_known(conn, "alice@example.test")
    inbound = add(conn, account, "t1", "in1", "inbound", ago(12))
    add(conn, account, "t1", "out1", "outbound", ago(10))
    repo.insert_triage_decision(
        conn,
        TriageDecision(
            message_id=inbound.id, account_id=account.id, label="ignore", reason="closed"
        ),
    )
    assert find_followup_candidates(conn, account.email, dry_run=True) == []

    # A different last-inbound decision (not ignore) leaves the thread a candidate.
    add(conn, account, "t2", "in2", "inbound", ago(12))
    add(conn, account, "t2", "out2", "outbound", ago(10))
    other = add(conn, account, "t2", "in2b", "inbound", ago(11))
    repo.insert_triage_decision(
        conn,
        TriageDecision(message_id=other.id, account_id=account.id, label="draft_reply", reason="r"),
    )
    found = find_followup_candidates(conn, account.email, dry_run=True)
    assert [c.subject for c in found] == ["S t2"]


# --- closed and capped threads -----------------------------------------------------------


def add_followup_draft(conn, message, created_at, decided=True, label="ignore"):
    draft = repo.insert_draft(
        conn,
        Draft(
            thread_id=message.thread_id,
            trigger_message_id=message.id,
            kind="followup",
            body="Any update?",
            created_at=created_at,
        ),
    )
    if decided:
        repo.insert_decision(conn, Decision(draft_id=draft.id, label=label))
    return draft


def test_a_closed_thread_is_skipped_with_the_phrase_and_no_row(conn, account):
    make_known(conn, "alice@example.test")
    add(conn, account, "t1", "in1", "inbound", ago(14), body="We have filled the role, sorry.")
    add(conn, account, "t1", "out1", "outbound", ago(10))

    found = find_followup_candidates(conn, account.email)

    assert [(c.skip_reason, c.skip_detail, c.skipped) for c in found] == [
        ("closed", "have filled the role", True)
    ]
    assert found[0].decision is None and found[0].subject == "S t1"
    assert count_followups(conn) == 0


def test_a_thread_with_two_nudges_already_sent_is_capped_but_one_nudge_is_not(conn, account):
    make_known(conn, "alice@example.test")
    add(conn, account, "t1", "in1", "inbound", ago(30))
    add(conn, account, "t1", "out1", "outbound", ago(25))
    add(conn, account, "t1", "out2", "outbound", ago(18))  # one nudge
    add(conn, account, "t2", "in2", "inbound", ago(30))
    add(conn, account, "t2", "out3", "outbound", ago(25))
    add(conn, account, "t2", "out4", "outbound", ago(18))
    add(conn, account, "t2", "out5", "outbound", ago(10))  # two nudges

    found = {c.subject: c for c in find_followup_candidates(conn, account.email)}

    assert found["S t1"].skip_reason is None and found["S t1"].decision is not None
    assert found["S t2"].skip_reason == "capped" and found["S t2"].decision is None
    assert found["S t2"].skip_detail == "2 nudges already sent"
    assert count_followups(conn) == 1


def test_the_agent_already_drafted_two_followups_since_the_last_inbound(conn, account):
    make_known(conn, "alice@example.test")
    add(conn, account, "t1", "in1", "inbound", ago(30))
    out = add(conn, account, "t1", "out1", "outbound", ago(10))
    add_followup_draft(conn, out, ago(9))
    # an undecided draft does not count
    add_followup_draft(conn, out, ago(8), decided=False)
    assert find_followup_candidates(conn, account.email, dry_run=True)[0].skip_reason is None

    add_followup_draft(conn, out, ago(7), label="respond")
    (cand,) = find_followup_candidates(conn, account.email)
    assert cand.skip_reason == "capped" and "2 follow-up drafts" in cand.skip_detail
    assert count_followups(conn) == 0


def test_agent_drafts_from_before_the_last_inbound_do_not_count(conn, account):
    make_known(conn, "alice@example.test")
    out0 = add(conn, account, "t1", "out0", "outbound", ago(40))
    add_followup_draft(conn, out0, ago(38))
    add_followup_draft(conn, out0, ago(37))
    add(conn, account, "t1", "in1", "inbound", ago(20))
    add(conn, account, "t1", "out1", "outbound", ago(10))
    (cand,) = find_followup_candidates(conn, account.email)
    assert cand.skip_reason is None


def test_written_decisions_carry_the_policy_context(conn, account):
    make_known(conn, "alice@example.test")
    add(conn, account, "t1", "in1", "inbound", ago(20))
    add(conn, account, "t1", "out1", "outbound", ago(14))
    add(conn, account, "t1", "out2", "outbound", ago(10))

    (cand,) = find_followup_candidates(conn, account.email)

    assert cand.decision.prompt_version == "triage-silence-v2"
    assert cand.decision.trajectory["ctx"] == {
        "silence_days": 7,
        "days_silent": 10,
        "nudges_sent": 1,
        "closure": None,
    }


def test_cli_prints_skips_with_reason_and_phrase_but_no_bodies(conn, account, monkeypatch):
    from typer.testing import CliRunner

    from relay.triage import cli as triage_cli

    make_known(conn, "alice@example.test")
    add(conn, account, "t1", "in1", "inbound", ago(14), body="We will not be moving forward.")
    add(conn, account, "t1", "out1", "outbound", ago(10))
    add(conn, account, "t2", "in2", "inbound", ago(30))
    add(conn, account, "t2", "out2", "outbound", ago(25))
    add(conn, account, "t2", "out3", "outbound", ago(18))
    add(conn, account, "t2", "out4", "outbound", ago(10))
    add(conn, account, "t3", "in3", "inbound", ago(12))
    add(conn, account, "t3", "out5", "outbound", ago(10))
    monkeypatch.setattr(triage_cli.db, "connect", lambda: _Borrowed(conn))

    result = CliRunner().invoke(
        triage_cli.app, ["followups", "--email", account.email, "--dry-run"]
    )

    assert result.exit_code == 0, result.output
    assert "[skipped, closed: not be moving forward]" in result.output
    assert "[skipped, capped: 2 nudges already sent]" in result.output
    assert "1 follow-up candidate(s) (closed 1, capped 1)" in result.output
    assert "the answer is no" not in result.output


class _Borrowed:
    """`db.connect()` stand-in that hands the test's connection to the CLI and keeps it open."""

    def __init__(self, conn):
        self.conn = conn

    def __enter__(self):
        return self.conn

    def __exit__(self, *exc):
        return False


def test_audit_reports_what_today_s_rules_would_have_blocked(conn, account, monkeypatch):
    from typer.testing import CliRunner

    from relay.triage import cli as triage_cli
    from relay.triage.followups import audit_followup_drafts

    make_known(conn, "alice@example.test")
    # closed: a rejection arrived before the draft
    add(conn, account, "c1", "cin", "inbound", ago(30), body="We regret to inform you.")
    c_out = add(conn, account, "c1", "cout", "outbound", ago(28))
    add_followup_draft(conn, c_out, ago(20))
    # capped: two nudges were already out when the draft was made
    add(conn, account, "k1", "kin", "inbound", ago(40))
    add(conn, account, "k1", "kout1", "outbound", ago(38))
    add(conn, account, "k1", "kout2", "outbound", ago(31))
    k_out = add(conn, account, "k1", "kout3", "outbound", ago(24))
    add_followup_draft(conn, k_out, ago(16))
    # allowed at creation: the rejection and the later nudges came after the draft
    add(conn, account, "a1", "ain", "inbound", ago(40))
    a_out = add(conn, account, "a1", "aout1", "outbound", ago(30))
    add_followup_draft(conn, a_out, ago(22))
    add(conn, account, "a1", "ain2", "inbound", ago(15), body="We will not be moving forward.")
    # a reply draft is not audited
    repo.insert_draft(
        conn, Draft(thread_id=a_out.thread_id, kind="reply", body="x", created_at=ago(14))
    )

    rows = audit_followup_drafts(conn, account.email)
    assert sorted(r.verdict for r in rows) == ["allowed", "capped", "closed"]

    monkeypatch.setattr(triage_cli.db, "connect", lambda: _Borrowed(conn))
    result = CliRunner().invoke(triage_cli.app, ["followups", "--email", account.email, "--audit"])
    assert result.exit_code == 0, result.output
    assert (
        "3 follow-up draft(s): closed (this thread) 1, closed (linked thread) 0, capped 1, "
        "allowed 1 under today's rules"
    ) in result.output
    assert "closed" in result.output and "[regret to inform]" in result.output
    assert count_followups(conn) == 0  # the audit logs nothing


def test_audit_flag_is_in_the_help():
    from typer.testing import CliRunner

    from relay.triage.cli import app

    out = CliRunner().invoke(app, ["followups", "--help"], env={"COLUMNS": "200"})
    assert "--audit" in out.output
