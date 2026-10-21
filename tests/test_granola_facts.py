"""Meeting fact extraction with a stub model. No network, no model calls."""

from __future__ import annotations

from contextlib import nullcontext

import psycopg
import pytest
from typer.testing import CliRunner

from relay import repo
from relay.drafting.model import DraftModelError
from relay.granola import cli, facts
from relay.granola.facts import ExtractedFact, ExtractedFacts, extract_facts
from relay.models import Account, Meeting

runner = CliRunner()


class StubFactsModel:
    model_name = "stub-facts-model"

    def __init__(self, result=None, fail_on=None):
        self.payloads: list[facts.FactsPayload] = []
        self.result = result or ExtractedFacts(
            facts=[
                ExtractedFact(
                    kind="commitment_user", text="Pat sends the deck.", due_hint="Friday"
                ),
                ExtractedFact(kind="open_question", text="Who signs?", attributed_to=" Dana "),
                ExtractedFact(kind="fact", text="  "),
            ]
        )
        self.fail_on = fail_on

    def invoke(self, payload):
        self.payloads.append(payload)
        if self.fail_on and self.fail_on in payload.user:
            raise DraftModelError("boom")
        return self.result


@pytest.fixture
def world(conn):
    repo.upsert_account(conn, Account(email="pat@example.test"))
    repo.upsert_account(conn, Account(email="pat2@example.test"))
    a = repo.upsert_meeting(
        conn,
        Meeting(
            source_id="f-1",
            title="Kickoff",
            participant_emails=["dana@example.test"],
            summary_md="Dana will send the quote. Who signs?",
            raw={
                "participants": [
                    {
                        "name": "Dana Reyes",
                        "company": "Example Widgets",
                        "email": "dana@example.test",
                    }
                ]
            },
        ),
    )
    b = repo.upsert_meeting(
        conn,
        Meeting(
            source_id="f-2",
            title="Chat",
            summary_md="Second",
            participant_emails=["x@example.test"],
        ),
    )
    repo.upsert_meeting(conn, Meeting(source_id="f-3", title="Empty", summary_md="  "))
    return conn, a, b


def _count(conn):
    return conn.execute("select count(*) from meeting_facts").fetchone()[0]


def test_extract_inserts_facts_with_provenance(world):
    conn, a, b = world
    model = StubFactsModel()
    report = extract_facts(conn, model)
    assert (report.candidates, report.extracted, report.facts, report.errors) == (2, 2, 4, [])
    rows = conn.execute(
        "select kind, text, attributed_to, due_hint, model, prompt_version "
        "from meeting_facts where meeting_id = %s order by kind",
        (a.id,),
    ).fetchall()
    assert rows == [
        (
            "commitment_user",
            "Pat sends the deck.",
            None,
            "Friday",
            "stub-facts-model",
            "meeting-facts-v1",
        ),
        ("open_question", "Who signs?", "Dana", None, "stub-facts-model", "meeting-facts-v1"),
    ]


def test_prompt_carries_summary_participants_and_user_emails(world):
    conn, a, b = world
    model = StubFactsModel()
    extract_facts(conn, model)
    first = next(p for p in model.payloads if "Kickoff" in p.user)
    assert "pat2@example.test, pat@example.test" in first.user
    assert "Dana Reyes from Example Widgets <dana@example.test>" in first.user
    assert "Dana will send the quote." in first.user
    # no participant detail in raw: falls back to the stored addresses
    other = next(p for p in model.payloads if "Second" in p.user)
    assert "x@example.test" in other.user
    assert "commitment_user" in first.system and first.prompt_version == "meeting-facts-v1"


def test_rerun_skips_meetings_with_facts_and_all_reextracts(world):
    conn, a, b = world
    extract_facts(conn, StubFactsModel())
    again = StubFactsModel()
    report = extract_facts(conn, again)
    assert (report.candidates, report.extracted, report.skipped_existing) == (0, 0, 2)
    assert again.payloads == [] and _count(conn) == 4

    report = extract_facts(conn, again, all_meetings=True)
    assert (report.candidates, report.extracted) == (2, 2)
    assert _count(conn) == 8  # append-only: a second batch, the first stays


def test_limit_and_dry_run(world):
    conn, a, b = world
    dry = StubFactsModel()
    report = extract_facts(conn, dry, dry_run=True)
    assert (report.candidates, report.extracted, report.dry_run) == (2, 0, True)
    assert dry.payloads == [] and _count(conn) == 0
    assert extract_facts(conn, None, dry_run=True).candidates == 2

    limited = extract_facts(conn, StubFactsModel(), limit=1)
    assert (limited.candidates, limited.extracted) == (1, 1)


def test_model_error_is_reported_and_other_meetings_continue(world):
    conn, a, b = world
    report = extract_facts(conn, StubFactsModel(fail_on="Kickoff"))
    assert report.extracted == 1 and [m for m, _ in report.errors] == [a.id]


def test_meeting_facts_is_append_only(world):
    conn, a, b = world
    extract_facts(conn, StubFactsModel())
    with pytest.raises(psycopg.errors.RestrictViolation):
        conn.execute("update meeting_facts set text = 'x'")
    with pytest.raises(psycopg.errors.RestrictViolation):
        conn.execute("delete from meeting_facts")
    with pytest.raises(psycopg.errors.RestrictViolation):
        conn.execute("truncate meeting_facts")
    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute(
            "insert into meeting_facts (meeting_id, kind, text) values (%s, 'bogus', 't')", (a.id,)
        )


def test_batch_shares_one_timestamp(world):
    conn, a, b = world
    extract_facts(conn, StubFactsModel())
    stamps = conn.execute(
        "select count(distinct created_at) from meeting_facts where meeting_id = %s", (a.id,)
    ).fetchone()[0]
    assert stamps == 1


@pytest.fixture
def wired(world, monkeypatch):
    conn = world[0]
    monkeypatch.setattr(cli.db, "connect", lambda: nullcontext(conn))
    monkeypatch.setattr(cli, "make_facts_model", lambda: StubFactsModel())
    return conn


def test_extract_cli(wired):
    dry = runner.invoke(cli.app, ["extract", "--dry-run"])
    assert dry.exit_code == 0, dry.output
    assert "would extract=2" in dry.output and _count(wired) == 0

    result = runner.invoke(cli.app, ["extract", "--limit", "1"])
    assert result.exit_code == 0, result.output
    assert "extracted=1 facts=2 skipped_existing=0 errors=0" in result.output

    result = runner.invoke(cli.app, ["extract"])
    assert "extracted=1 facts=2 skipped_existing=1" in result.output
    assert "extracted=0" in runner.invoke(cli.app, ["extract"]).output
    assert "extracted=2 facts=4" in runner.invoke(cli.app, ["extract", "--all"]).output
