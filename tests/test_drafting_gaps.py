"""Context-gap report: clustering, counts, source stats, scoping, CLI (no model calls)."""

from __future__ import annotations

import psycopg
import pytest
from typer.testing import CliRunner

from relay import repo
from relay.drafting import cli
from relay.drafting.gaps import cluster_key, context_gap_report, normalise_item
from relay.models import Account, Decision, Draft
from test_drafting_support import add_thread, day

runner = CliRunner()
NOW = day(60)


def judge_json(category, items):
    return {
        "category": category,
        "explanation": "x",
        "missing_items": items,
        "model": "stub-judge",
        "prompt_version": "edit-judge-v1",
    }


def add_edit(
    conn, account, key, subject, category, items, *, meetings=0, related=0, past=0, at=None
):
    at = at or day(50)
    thread = add_thread(conn, account, key, subject)
    draft = repo.insert_draft(
        conn,
        Draft(
            thread_id=thread.id,
            kind="reply",
            body="b",
            trajectory={
                "meetings": [f"m{i}" for i in range(meetings)],
                "related_threads": [f"r{i}" for i in range(related)],
                "decisions": [f"d{i}" for i in range(past)],
            },
            created_at=at,
        ),
    )
    repo.insert_decision(
        conn,
        Decision(
            draft_id=draft.id,
            label="edit",
            final_body="f",
            edit_category=category,
            judge=judge_json(category, items) if items is not None else None,
            created_at=at,
        ),
    )


@pytest.fixture
def world(conn):
    me = repo.upsert_account(conn, Account(email="me@example.test"))
    other = repo.upsert_account(conn, Account(email="other@example.test"))
    mc = "missing_context"
    add_edit(conn, me, "t1", "Planning sync", mc, ["Meeting time!"])
    add_edit(conn, me, "t2", "Q3 review", mc, ["scheduling", "Attached file"], meetings=1)
    add_edit(conn, me, "t3", "Contract", mc, ["attachment", "price"], related=2, past=1)
    add_edit(conn, me, "t4", "Intro call", mc, ["meeting time", "Meeting-time"])
    add_edit(conn, me, "t5", "Thanks", "style_tone", [], meetings=2)
    add_edit(conn, me, "t6", "Legacy", None, None)  # edit logged before 0003: no judge
    add_edit(conn, me, "t7", "Too old", mc, ["scheduling"], at=day(-100))
    add_edit(conn, other, "o1", "Other account", mc, ["scheduling"])
    # an accept in the window must not be counted
    t = add_thread(conn, me, "t8", "Accepted")
    d = repo.insert_draft(conn, Draft(thread_id=t.id, kind="reply", body="b", created_at=day(50)))
    repo.insert_decision(conn, Decision(draft_id=d.id, label="accept", created_at=day(50)))
    return me, other


def test_normalise_and_synonyms():
    assert normalise_item("  Meeting-Time! ") == "meeting time"
    assert normalise_item("attached_file.") == "attached file"
    assert cluster_key("Meeting time") == cluster_key("scheduling") == "scheduling"
    assert cluster_key("attachment") == cluster_key("Attached file") == "attachment"
    assert cluster_key("budget owner") == "budget owner"  # no synonym: kept as normalised
    assert cluster_key("?!") is None


def test_report_counts_and_clusters_all_accounts(conn, world):
    r = context_gap_report(conn, since_days=90, now=NOW)

    assert r.edit_total == 7  # t1-t6 and o1; t7 is too old, the accept is not an edit
    assert r.categories == {"missing_context": 5, "style_tone": 1, "unjudged": 1}
    assert r.judged == 6
    top = {i.label: i for i in r.top_items}
    # t1, t2, t4, o1 -> scheduling (t4 lists it twice but counts once)
    assert top["scheduling"].count == 4
    assert top["attachment"].count == 2  # t2 ("Attached file") and t3
    assert top["pricing"].count == 1
    assert [i.label for i in r.top_items][:2] == ["scheduling", "attachment"]
    assert set(top["scheduling"].subjects) <= {"Planning sync", "Q3 review", "Intro call",
                                               "Other account"}  # fmt: skip
    assert len(top["scheduling"].subjects) == 3  # capped


def test_report_scopes_to_account_and_window(conn, world):
    r = context_gap_report(conn, "me@example.test", since_days=90, now=NOW)
    assert r.edit_total == 6
    assert {i.label: i.count for i in r.top_items}["scheduling"] == 3
    assert "Other account" not in {s for i in r.top_items for s in i.subjects}

    wide = context_gap_report(conn, "me@example.test", since_days=400, now=NOW)
    assert {i.label: i.count for i in wide.top_items}["scheduling"] == 4  # t7 now included

    with pytest.raises(ValueError, match="unknown account"):
        context_gap_report(conn, "nobody@example.test", now=NOW)


def test_report_source_stats(conn, world):
    r = context_gap_report(conn, "me@example.test", since_days=90, now=NOW)
    mc = r.sources_missing_context
    assert mc.total == 4
    assert (mc.no_meetings, mc.no_related_threads, mc.no_prior_decisions) == (3, 3, 3)
    assert (mc.meetings, mc.related_threads, mc.prior_decisions) == (1, 2, 1)
    assert r.sources_style_tone.total == 1 and r.sources_style_tone.no_meetings == 0

    text = r.as_text()
    assert "3 of 4 (75%) had no meeting note" in text
    assert "most missing-context edits happened on threads with no meeting note" in text
    assert "scheduling  x3" in text and "e.g. Planning sync" in text


def test_empty_report_renders(conn):
    r = context_gap_report(conn, now=NOW)
    text = r.as_text()
    assert r.edit_total == 0 and r.top_items == []
    assert "none recorded" in text and "no missing_context edits" in text


def test_gaps_command(conn, fresh_db, world, monkeypatch):
    _, url = fresh_db
    monkeypatch.setattr(cli.db, "connect", lambda: psycopg.connect(url, autocommit=True))
    real = cli.context_gap_report
    monkeypatch.setattr(
        cli, "context_gap_report", lambda c, email, since: real(c, email, since, now=NOW)
    )

    result = runner.invoke(cli.app, ["gaps", "--email", "me@example.test", "--since-days", "90"])
    assert result.exit_code == 0, result.output
    assert "Context gap report: me@example.test, last 90 days" in result.output
    assert "scheduling  x3" in result.output

    everything = runner.invoke(cli.app, ["gaps"])
    assert everything.exit_code == 0 and "all accounts" in everything.output

    missing = runner.invoke(cli.app, ["gaps", "--email", "nobody@example.test"])
    assert missing.exit_code == 1
