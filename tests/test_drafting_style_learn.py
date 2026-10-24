"""Learning the style profile from edits: collect, derive, compose, verify, store, CLI.

No model is called: the rule model, draft model and replay are stubs.
"""

from __future__ import annotations

from datetime import UTC, datetime

import psycopg
import pytest
from typer.testing import CliRunner

from relay import repo
from relay.drafting import cli
from relay.drafting import style_learn as sl
from relay.drafting.style import DEFAULT_STYLE_PROFILE, insert_style_profile, latest_style_profile
from relay.evals.replay import CaseResult, ReplayReport, replay
from relay.models import Account
from test_evals_replay import ScriptedDraft, backfill_case

ME = "me@example.test"
NOW = datetime(2026, 10, 1, tzinfo=UTC)
STYLE = {"category": "style_tone", "explanation": "Only the greeting changed.", "missing_items": []}
FACT = {"category": "missing_context", "explanation": "Added a date.", "missing_items": ["date"]}


@pytest.fixture
def me(conn):
    return repo.upsert_account(conn, Account(email=ME, display_name="Pat Doe"))


class StubRules:
    model_name = "stub-rules"

    def __init__(self, rules=()):
        self.rules = list(rules)
        self.calls: list = []

    def invoke(self, payload):
        self.calls.append(payload)
        return sl.RuleSet(rules=self.rules)


def rule(ids, text="Drop the opening pleasantry; start with the point", section="Openers"):
    return sl.Rule(section=section, rule=text, evidence_decision_ids=list(ids), confidence=0.8)


def edit(i: int) -> sl.StyleEdit:
    return sl.StyleEdit(
        decision_id=f"d{i}", source="backfill", counterpart="alice@example.test",
        draft_body="Hope you are well. Thursday works.", final_body="Thursday works.",
        diff=["-x", "+y"], explanation="greeting",
    )  # fmt: skip


def seed_edits(conn, me, n=5, judge=STYLE):
    return [
        backfill_case(conn, me, subject=f"S{i}", draft_body=f"Hope you are well. Option {i}.",
                      final=f"Option {i}. Best,", judge=judge, label="edit")
        for i in range(n)
    ]  # fmt: skip


def case_result(
    sim: float, score: float | None, sendable: bool = True, voice: int | None = None
) -> CaseResult:
    rubric = None if score is None else {"score": score, "sendable": sendable, "failed": []}
    if rubric is not None and voice is not None:
        rubric["voice_match"] = voice
    return CaseResult(
        decision_id=None, draft_id=None, thread_id=None, subject=None, label="edit",  # type: ignore[arg-type]
        source="backfill", baseline_similarity=0.5, candidate_similarity=sim,
        baseline_category=None, candidate_category=None, missing_items=[], candidate_body="b",
        trajectory_mismatch=[], stored_trajectory={}, replay_trajectory={}, as_of=NOW,
        candidate_rubric=rubric,
    )  # fmt: skip


def report_of(sim, score=0.8, unsendable=0, n=4, voice=None) -> ReplayReport:
    cases = [case_result(sim, score, sendable=i >= unsendable, voice=voice) for i in range(n)]
    return ReplayReport(candidate=sl.Candidate(prompt_version="x"), cases=cases)


class StubReplay:
    """Replay stub: the current profile gets `before`, the proposed one `after`."""

    def __init__(self, before: ReplayReport, after: ReplayReport):
        self.before, self.after = before, after
        self.calls: list[dict] = []

    def __call__(self, conn, **kw):
        self.calls.append(kw)
        return self.after if kw["candidate"].prompt_version == "style-proposed" else self.before


# --- collecting ---------------------------------------------------------------------------


def test_collect_takes_only_style_tone_edits_of_the_mailbox(conn, me):
    seed_edits(conn, me, 2)
    backfill_case(conn, me, judge=FACT, label="edit")  # missing_context: not a style edit
    backfill_case(conn, me, judge=None, label="accept", final="same")
    other = repo.upsert_account(conn, Account(email="other@example.test"))
    backfill_case(conn, other, judge=STYLE, label="edit")  # another mailbox
    edits = sl.collect_style_edits(conn, ME)
    assert len(edits) == 2
    e = edits[0]
    assert e.source == "backfill" and e.counterpart == "alice@example.test"
    assert e.explanation == "Only the greeting changed." and e.diff  # recomputed from bodies
    assert "Hope you are well" in e.draft_body and e.final_body.startswith("Option")
    assert len(sl.collect_style_edits(conn, ME, limit=1)) == 1


# --- deriving -----------------------------------------------------------------------------


def test_rules_with_one_supporting_decision_or_invented_ids_are_dropped():
    edits = [edit(i) for i in range(4)]
    model = StubRules(
        [
            rule(["d0", "d1"]),  # kept
            rule(["d2"], "Sign off 'Best,' not 'Best regards,'", "Sign-off"),  # one decision
            rule(["d2", "d2"], "Never use exclamation marks anywhere"),  # same id twice
            rule(["d1", "ghost"], "Cut length by about a third for recruiters", "Length"),
            rule(["d0", "d3"], "Be concise"),  # vague: under three words
            rule(["d0", "d3"], "Drop the opening pleasantry; start with the point!"),  # dup
        ]
    )
    kept = sl.derive_rules(edits, model=model)
    assert [r.rule for r in kept] == ["Drop the opening pleasantry; start with the point"]
    assert len(model.calls) == 1


def test_payload_truncates_each_side_and_carries_the_ids():
    long = sl.StyleEdit("d9", "inbox", None, "a" * 900, "b" * 900, [], "note")
    payload = sl.build_payload([long])
    assert payload.prompt_version == "style-learn-v1" and 'id="d9"' in payload.user
    assert "a" * sl.SIDE_CHARS in payload.user and "a" * (sl.SIDE_CHARS + 1) not in payload.user
    assert "b" * (sl.SIDE_CHARS + 1) not in payload.user


# --- composing ----------------------------------------------------------------------------


def test_compose_merges_into_sections_and_dedupes():
    rules = [
        rule(["a", "b"], "Sign off 'Best,' not 'Best regards,'", "Sign-off"),
        rule(["a", "b"], "Start with the answer or the ask no filler openers", "Openers"),
        rule(["a", "b"], "Start with the answer or the ask. No filler openers.", "Openers"),
        rule(["a", "b"], "Cut length by about a third for recruiters", "Length"),
        rule(["a", "b"], "Keep the subject line untouched", "Other"),
    ]
    out = sl.compose_profile(DEFAULT_STYLE_PROFILE, rules)
    sections = {s.split("\n", 1)[0]: s for s in out.split("## ")[1:]}
    assert "- Sign off 'Best,' not 'Best regards,'" in sections["Sign-off"]
    assert "- Cut length by about a third for recruiters" in sections["Length"]
    assert "Keep the subject line untouched" in sections["Other"]
    assert out.count("Start with the answer or the ask") == 1  # both rules match the default line
    for heading in ("Openers", "Length", "Structure", "Sign-off", "Never"):
        assert f"## {heading}" in out
    assert out.startswith("# How the user writes") and out.endswith("\n")
    # Existing bullets survive and new ones come after them, inside their own section.
    assert sections["Length"].index("Short and plain") < sections["Length"].index("Cut length")
    assert sl.compose_profile(DEFAULT_STYLE_PROFILE, []) == DEFAULT_STYLE_PROFILE
    assert sl.compose_profile(out, rules) == out  # nothing new the second time


def test_compose_adds_the_missing_skeleton_sections():
    out = sl.compose_profile("## Openers\nJust start.\n", [rule(["a", "b"])])
    for heading in ("Openers", "Length", "Structure", "Sign-off", "Never"):
        assert f"## {heading}" in out
    assert "- Drop the opening pleasantry; start with the point" in out.split("## Length")[0]


# --- learn --------------------------------------------------------------------------------


def test_fewer_than_min_edits_makes_no_model_call(conn, me):
    seed_edits(conn, me, 4)
    model, rep = StubRules([rule(["x", "y"])]), StubReplay(report_of(0.5), report_of(0.5))
    report = sl.learn(conn, ME, model=model, replay_fn=rep)
    assert report.status == "not_enough_edits" and "not enough edits" in report.as_text()
    assert report.edits_used == 4 and model.calls == [] and rep.calls == []
    assert latest_style_profile(conn, ME) is None


def learned(conn, me, before, after, **kw):
    cases = seed_edits(conn, me)
    ids = [str(c.d.id) for c in cases]
    signoff = rule(ids[2:], "Sign off 'Best,' not 'Best regards,'", "Sign-off")
    model = StubRules([rule(ids[:3]), signoff, rule(ids[:1], "Only one edit shows this")])
    rep = StubReplay(before, after)
    report = sl.learn(conn, ME, model=model, replay_fn=rep, **kw)
    return report, rep, model, ids


def test_a_proposal_that_holds_is_stored_with_learned_provenance(conn, me):
    insert_style_profile(conn, ME, "## Openers\nJust start.\n", {"source": "manual"})
    report, rep, model, ids = learned(conn, me, report_of(0.50, 0.80), report_of(0.49, 0.85))
    assert report.status == "stored" and report.stored_version == 2 and report.verified
    assert (report.rules_proposed, report.rules_supported, report.rules_kept) == (3, 2, 2)
    # Two replays, same cases, differing only in the profile.
    assert [c["candidate"].prompt_version for c in rep.calls] == ["style-current", "style-proposed"]
    assert rep.calls[0]["candidate"].style_profile_override == "## Openers\nJust start.\n"
    assert "Sign off 'Best,'" in rep.calls[1]["candidate"].style_profile_override
    assert all(c["limit"] == 20 and c["source"] == "backfill" for c in rep.calls)

    version, md = latest_style_profile(conn, ME)
    assert version == 2 and "- Drop the opening pleasantry; start with the point" in md
    (prov,) = conn.execute(
        "select provenance from style_profiles where account_email = %s and version = 2", (ME,)
    ).fetchone()
    assert prov["source"] == "learned" and prov["from_version"] == 1
    assert [r["rule"] for r in prov["rules"]] == [r.rule for r in report.rules]
    assert prov["evidence"] == sorted(set(ids))
    assert prov["replay"]["before"]["similarity_mean"] == 0.5
    assert prov["replay"]["after"]["rubric_mean"] == pytest.approx(0.85)
    assert "stored style profile v2" in report.as_text()


def test_the_default_profile_is_the_base_when_nothing_is_stored(conn, me):
    report, rep, *_ = learned(conn, me, report_of(0.5), report_of(0.5))
    assert report.status == "stored" and report.stored_version == 1
    assert rep.calls[0]["candidate"].style_profile_override == DEFAULT_STYLE_PROFILE


@pytest.mark.parametrize(
    ("after", "reason"),
    [
        (report_of(0.47), "similarity mean fell"),
        (report_of(0.50, 0.70), "rubric mean score fell"),
        (report_of(0.50, 0.80, unsendable=1), "unsendable drafts rose"),
        (report_of(0.50, n=3), "lost cases"),
    ],
)
def test_a_proposal_that_makes_drafts_worse_is_rejected(conn, me, after, reason):
    report, *_ = learned(conn, me, report_of(0.50, 0.80), after)
    assert report.status == "rejected" and reason in report.reason
    assert report.stored_version is None and latest_style_profile(conn, ME) is None
    assert report.before and report.after and "rejected:" in report.as_text()


def test_a_voice_drop_beyond_the_limit_is_rejected(conn, me):
    report, *_ = learned(conn, me, report_of(0.50, voice=4), report_of(0.50, voice=3))
    assert report.status == "rejected" and "voice mean fell from 4.00 to 3.00" in report.reason
    assert latest_style_profile(conn, ME) is None


def test_a_small_voice_drop_or_missing_voice_is_not_a_reason_to_reject(conn, me):
    report, *_ = learned(conn, me, report_of(0.50, voice=4.0), report_of(0.50, voice=3.8))
    assert report.status == "stored"
    assert report.after["voice_mean"] == pytest.approx(3.8)
    assert "voice mean" in report.as_text()
    assert sl.compare(report_of_metrics(voice=4), report_of_metrics(voice=None)) is None
    assert sl.compare(report_of_metrics(voice=3), report_of_metrics(voice=4.5)) is None


def report_of_metrics(voice):
    return sl.replay_metrics(report_of(0.5, voice=voice))


def test_a_small_similarity_drop_within_the_limit_is_kept(conn, me):
    report, *_ = learned(conn, me, report_of(0.50), report_of(0.485))
    assert report.status == "stored"


def test_no_cases_to_replay_means_no_verification_and_no_store(conn, me):
    empty = ReplayReport(candidate=sl.Candidate(prompt_version="x"))
    report, rep, *_ = learned(conn, me, empty, empty)
    assert report.status == "rejected" and "cannot be verified" in report.reason
    assert [c["source"] for c in rep.calls] == ["backfill", None, None]  # fell back to all
    assert latest_style_profile(conn, ME) is None


def test_dry_run_style_path_stores_nothing_and_runs_no_replay(conn, me):
    report, rep, model, _ = learned(conn, me, report_of(0.5), report_of(0.5),
                                    store=False, verify=False)  # fmt: skip
    assert report.status == "proposed" and report.proposed_profile and not report.verified
    assert rep.calls == [] and len(model.calls) == 1
    assert latest_style_profile(conn, ME) is None


def test_no_verify_stores_without_a_replay(conn, me):
    report, rep, *_ = learned(conn, me, report_of(0.5), report_of(0.1), verify=False)
    assert report.status == "stored" and rep.calls == []
    (prov,) = conn.execute("select provenance from style_profiles").fetchone()
    assert prov["source"] == "learned" and prov["replay"] is None and prov["verified"] is False


def test_rules_already_in_the_profile_leave_nothing_to_propose(conn, me):
    cases = seed_edits(conn, me)
    ids = [str(c.d.id) for c in cases]
    dup = rule(ids[:2], "Short and plain. Say what needs saying and stop.", "Length")
    report = sl.learn(
        conn, ME, model=StubRules([dup]), replay_fn=StubReplay(report_of(1), report_of(1))
    )
    assert report.status == "no_rules" and "already in the current profile" in report.reason


# --- the replay override ------------------------------------------------------------------


def test_the_candidate_profile_reaches_the_drafting_payload(conn, me):
    backfill_case(conn, me)
    insert_style_profile(conn, ME, "STORED-PROFILE-MARKER")
    marker = "## Openers\n- OVERRIDE-PROFILE-MARKER"
    draft = ScriptedDraft(lambda _p: "Thursday.")
    plain = replay(conn, candidate=sl.Candidate(prompt_version="a"), draft_model=draft,
                   judge_model=None, now=datetime(2026, 9, 30, tzinfo=UTC))  # fmt: skip
    over = replay(
        conn, candidate=sl.Candidate(prompt_version="b", style_profile_override=marker),
        draft_model=draft, judge_model=None, now=datetime(2026, 9, 30, tzinfo=UTC),
    )  # fmt: skip
    assert plain.n == over.n == 1
    stored_payload, override_payload = draft.payloads
    assert "OVERRIDE-PROFILE-MARKER" not in stored_payload.user
    assert "<style_profile>\n## Openers\n- OVERRIDE-PROFILE-MARKER\n</style_profile>" in (
        override_payload.user
    )
    assert "custom style profile" in over.as_text()
    assert conn.execute("select count(*) from style_profiles").fetchone()[0] == 1  # not stored


# --- CLI ----------------------------------------------------------------------------------


@pytest.fixture
def cli_db(conn, fresh_db, monkeypatch):
    _, url = fresh_db
    monkeypatch.setattr(cli.db, "connect", lambda: psycopg.connect(url, autocommit=True))
    return conn


def test_cli_passes_the_flags_through(cli_db, monkeypatch):
    seen = []

    def fake_learn(conn, email, **kw):
        seen.append((email, kw))
        return sl.LearnReport(account_email=email, status="proposed", proposed_profile="## P\n")

    monkeypatch.setattr(sl, "learn", fake_learn)
    runner = CliRunner()
    r = runner.invoke(cli.app, ["style", "learn", "--email", ME, "--dry-run"])
    assert r.exit_code == 0 and "Proposed profile (not stored)" in r.output
    assert seen[-1][1] == {"since_days": 90, "store": False, "verify": False}

    r = runner.invoke(
        cli.app, ["style", "learn", "--email", ME, "--no-verify", "--since-days", "30"]
    )
    assert "Warning" in r.output and seen[-1][1] == {
        "since_days": 30,
        "store": True,
        "verify": False,
    }

    runner.invoke(cli.app, ["style", "learn", "--email", ME])
    assert seen[-1][1] == {"since_days": 90, "store": True, "verify": True}


def test_cli_unknown_mailbox_is_an_error(cli_db):
    r = CliRunner().invoke(cli.app, ["style", "learn", "--email", "nobody@example.test"])
    assert r.exit_code == 1 and "unknown account" in r.output
