"""Context-gap report: clustering, counts, source stats, scoping, CLI (no model calls)."""

from __future__ import annotations

from types import SimpleNamespace

import psycopg
import pytest
from typer.testing import CliRunner

from relay import repo
from relay.drafting import cli, gaps
from relay.drafting.gaps import (
    BATCH_SIZE,
    GAP_TAXONOMY,
    PROMPT_VERSION,
    TAXONOMY_BY_ID,
    AnthropicGapModel,
    GapItemLabel,
    GapLabels,
    classify_gaps,
    cluster_key,
    context_gap_report,
    normalise_item,
)
from relay.drafting.model import DraftModelError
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


# --- taxonomy, classification, labelled report (stub model: no network) -------------------


class StubGapModel:
    """Labels each item by a keyword rule; `overrides` maps item text -> category id."""

    model_name = "stub-gap-model"

    def __init__(self, overrides=None, omit=()):
        self.overrides, self.omit, self.calls = overrides or {}, set(omit), []

    def invoke(self, payload):
        self.calls.append(payload)
        labels = []
        for line in payload.user.splitlines():
            if line.startswith("["):
                index, rest = line[1:].split("] item: ", 1)
                if rest in self.omit:
                    continue
                labels.append(
                    GapItemLabel(
                        item_index=int(index), category=self.overrides.get(rest, "availability")
                    )
                )
        return GapLabels(labels=labels)


def test_taxonomy_ids_unique_and_kinds_valid():
    ids = [c.id for c in GAP_TAXONOMY]
    assert len(ids) == len(set(ids))
    assert {c.kind for c in GAP_TAXONOMY} <= {"user_only", "retrievable", "other"}
    assert {c.id for c in GAP_TAXONOMY if c.kind == "user_only"} == {
        "availability", "user_decision", "user_status", "user_preference", "user_opinion",
    }  # fmt: skip
    assert {c.id for c in GAP_TAXONOMY if c.kind == "retrievable"} == {
        "attachment", "prior_thread", "meeting_note", "external_fact", "contact_details",
    }  # fmt: skip
    assert TAXONOMY_BY_ID["other"].kind == "other"
    assert all(c.name and c.description for c in GAP_TAXONOMY)


def labels(conn):
    return {
        (item, category, kind)
        for item, category, kind in conn.execute("select item, category, kind from gap_labels")
    }


def test_classify_inserts_is_idempotent_and_maps_unknown_to_other(conn, world):
    model = StubGapModel(
        {"price": "external_fact", "Attached file": "attachment", "Meeting time!": "bogus_id"}
    )
    n = classify_gaps(conn, None, 90, model, now=NOW)
    # t1 1 item, t2 2, t3 2, t4 2 ("meeting time", "Meeting-time"), o1 1; t7 too old; t5/t6 none
    assert n == 8
    assert len(model.calls) == 1  # one batch
    assert "Planning sync" in model.calls[0].user and "<missing_items>" in model.calls[0].user
    got = labels(conn)
    assert ("price", "external_fact", "retrievable") in got
    assert ("Attached file", "attachment", "retrievable") in got
    assert ("Meeting time!", "other", "other") in got  # unknown id -> other
    assert ("scheduling", "availability", "user_only") in got
    stored = conn.execute("select distinct model, prompt_version from gap_labels").fetchall()
    assert stored == [("stub-gap-model", "gaps-v1")] and PROMPT_VERSION == "gaps-v1"

    # second run: nothing left to label, so the model is not even called
    again = StubGapModel()
    assert classify_gaps(conn, None, 90, again, now=NOW) == 0
    assert again.calls == []
    assert conn.execute("select count(*) from gap_labels").fetchone() == (8,)


def test_classify_scopes_batches_dry_run_and_omissions(conn, world):
    # dry run: reports the count, calls nothing, writes nothing
    spy = StubGapModel()
    assert classify_gaps(conn, "me@example.test", 90, spy, dry_run=True, now=NOW) == 7
    assert spy.calls == [] and conn.execute("select count(*) from gap_labels").fetchone() == (0,)

    # a model that skips an item leaves it unlabelled for the next run
    skipper = StubGapModel(omit={"price"})
    assert classify_gaps(conn, "me@example.test", 90, skipper, now=NOW) == 6
    assert classify_gaps(conn, "me@example.test", 90, StubGapModel(), now=NOW) == 1
    # the other account is untouched until asked for
    assert classify_gaps(conn, None, 90, StubGapModel(), now=NOW) == 1

    with pytest.raises(ValueError, match="unknown account"):
        classify_gaps(conn, "nobody@example.test", model=StubGapModel(), now=NOW)


def test_classify_batches_of_forty(conn):
    me = repo.upsert_account(conn, Account(email="me@example.test"))
    add_edit(
        conn, me, "big", "Big", "missing_context", [f"item {i}" for i in range(BATCH_SIZE + 5)]
    )
    model = StubGapModel()
    assert classify_gaps(conn, None, 90, model, now=NOW) == BATCH_SIZE + 5
    assert len(model.calls) == 2
    assert model.calls[1].user.count("] item: ") == 5


def test_anthropic_gap_model_is_lazy_and_structured():
    answer = GapLabels(labels=[GapItemLabel(item_index=0, category="availability")])

    class FakeMessages:
        def parse(self, **kwargs):
            self.kwargs = kwargs
            return SimpleNamespace(parsed_output=answer, stop_reason="end_turn")

    fake = SimpleNamespace(messages=FakeMessages())
    model = AnthropicGapModel(client=fake)  # no API key needed when a client is injected
    out = model.invoke(gaps.build_gap_payload([gaps.PendingItem(None, "x", "s", "e")]))
    assert out == answer
    assert fake.messages.kwargs["model"] == "claude-haiku-5-5"
    assert fake.messages.kwargs["output_format"] is GapLabels

    empty = SimpleNamespace(messages=SimpleNamespace(
        parse=lambda **k: SimpleNamespace(parsed_output=None, stop_reason="refusal")))  # fmt: skip
    with pytest.raises(DraftModelError):
        AnthropicGapModel(client=empty).invoke(gaps.build_gap_payload([]))


def test_report_label_section_and_verdict(conn, world):
    unclassified = context_gap_report(conn, "me@example.test", since_days=90, now=NOW)
    assert unclassified.labels.labelled == 0 and unclassified.labels.unlabelled == 7
    text = unclassified.as_text()
    assert "7 missing item(s) not classified yet" in text and "--classify" in text
    assert "of missing context is knowledge only the user has" not in text  # nothing to say yet

    model = StubGapModel({
        "price": "external_fact", "attachment": "attachment", "Attached file": "attachment",
        "Meeting time!": "other",
    })  # fmt: skip
    classify_gaps(conn, "me@example.test", 90, model, now=NOW)
    r = context_gap_report(conn, "me@example.test", since_days=90, now=NOW)
    # me: Meeting time!(other); scheduling, Attached file; attachment, price; meeting time,
    # Meeting-time -> 1 other, 4 user_only (scheduling, meeting time, Meeting-time + ... see below)
    assert r.labels.unlabelled == 0
    assert r.labels.by_kind == {"other": 1, "user_only": 3, "retrievable": 3}
    cats = {c.category: c for c in r.labels.categories}
    assert cats["availability"].count == 3 and cats["attachment"].count == 2
    assert len(cats["availability"].examples) == 3
    assert cats["external_fact"].examples == ["price"]
    assert r.labels.categories[0].category == "availability"  # most frequent first

    text = r.as_text()
    assert (
        "user_only: 3 (43%)" in text and "retrievable: 3 (43%)" in text and "other: 1 (14%)" in text
    )
    assert (
        "43% of missing context is knowledge only the user has; "
        "the agent should ask instead of guess for these"
    ) in text
    assert "43% could have been supplied by a source: attachment, external_fact" in text
    assert "not classified yet" not in text
    assert "attachment [retrievable]  x2" in text and "e.g. price" in text
    assert "Top missing items" in text and "Sources available on missing_context edits" in text


def test_report_label_section_scopes_labels_to_the_window(conn, world):
    classify_gaps(conn, None, 400, StubGapModel(), now=NOW)  # labels t7 as well
    r = context_gap_report(conn, "me@example.test", since_days=90, now=NOW)
    assert r.labels.labelled == 7  # t7's label is outside the window


def test_gaps_command_classify_flag(conn, fresh_db, world, monkeypatch):
    _, url = fresh_db
    monkeypatch.setattr(cli.db, "connect", lambda: psycopg.connect(url, autocommit=True))
    real_report, real_classify = cli.context_gap_report, cli.classify_gaps
    monkeypatch.setattr(
        cli, "context_gap_report", lambda c, email, since: real_report(c, email, since, now=NOW)
    )
    stub = StubGapModel({"price": "external_fact"})
    monkeypatch.setattr(
        cli, "classify_gaps", lambda c, email, since: real_classify(c, email, since, stub, now=NOW)
    )

    plain = runner.invoke(cli.app, ["gaps", "--email", "me@example.test"])
    assert plain.exit_code == 0 and "not classified yet" in plain.output and stub.calls == []

    result = runner.invoke(cli.app, ["gaps", "--email", "me@example.test", "--classify"])
    assert result.exit_code == 0, result.output
    assert "Classified 7 missing item(s)." in result.output
    assert "of missing context is knowledge only the user has" in result.output

    def boom(c, email, since):
        raise DraftModelError("ANTHROPIC_API_KEY is not set")

    monkeypatch.setattr(cli, "classify_gaps", boom)
    failed = runner.invoke(cli.app, ["gaps", "--classify"])
    assert failed.exit_code == 1

    help_text = runner.invoke(cli.app, ["gaps", "--help"]).output
    assert "--classify" in help_text and "credits" in help_text
