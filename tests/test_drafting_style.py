"""The style profile: default, versions as of a date, append-only, and the CLI commands."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import psycopg
import pytest
from typer.testing import CliRunner

from relay.drafting import cli
from relay.drafting.style import (
    DEFAULT_STYLE_PROFILE,
    counterpart_group,
    insert_style_profile,
    latest_style_profile,
    profile_for_group,
    style_profile_or_default,
)

ME = "me@example.test"


def test_default_profile_has_the_sections_and_the_moved_rules():
    for heading in ("## Openers", "## Length", "## Structure", "## Sign-off", "## Never"):
        assert heading in DEFAULT_STYLE_PROFILE
    for rule in ("No filler openers", "I hope this finds you well", "No bullet lists unless"):
        assert rule in DEFAULT_STYLE_PROFILE
    assert "Short and plain" in DEFAULT_STYLE_PROFILE


def test_no_stored_profile_means_the_default(conn):
    assert latest_style_profile(conn, ME) is None
    assert style_profile_or_default(conn, ME) == (None, DEFAULT_STYLE_PROFILE)


def test_versions_increase_per_mailbox_and_latest_wins(conn):
    assert insert_style_profile(conn, ME, "v1 text", {"source": "manual"}) == 1
    assert insert_style_profile(conn, "ME@example.test", "v2 text") == 2  # case-insensitive
    assert insert_style_profile(conn, "me2@example.test", "other mailbox") == 1
    assert latest_style_profile(conn, ME) == (2, "v2 text")
    assert latest_style_profile(conn, "me2@example.test") == (1, "other mailbox")
    prov = conn.execute("select provenance from style_profiles where version = 1 limit 1")
    assert prov.fetchone()[0] == {"source": "manual"}


def test_latest_as_of_ignores_later_versions(conn):
    insert_style_profile(conn, ME, "first")
    mid = datetime.now(UTC) + timedelta(milliseconds=1)
    conn.execute("select pg_sleep(0.05)")
    insert_style_profile(conn, ME, "second")
    assert latest_style_profile(conn, ME, as_of=mid) == (1, "first")
    assert latest_style_profile(conn, ME, as_of=datetime(2000, 1, 1, tzinfo=UTC)) is None
    assert latest_style_profile(conn, ME) == (2, "second")


def test_style_profiles_are_append_only_and_unique_per_version(conn):
    insert_style_profile(conn, ME, "keep me")
    for sql in (
        "update style_profiles set profile_md = 'x'",
        "delete from style_profiles",
        "truncate style_profiles",
    ):
        with pytest.raises(psycopg.errors.RestrictViolation, match="append-only"):
            conn.execute(sql)
    with pytest.raises(psycopg.errors.UniqueViolation):
        conn.execute(
            "insert into style_profiles (account_email, version, profile_md) values (%s, 1, 'dup')",
            (ME,),
        )
    assert latest_style_profile(conn, ME) == (1, "keep me")


def test_row_level_security_is_on(conn):
    (enabled,) = conn.execute(
        "select relrowsecurity from pg_class where relname = 'style_profiles'"
    ).fetchone()
    assert enabled


# --- relationship groups ------------------------------------------------------------------

SEEDED = """\
# How the user writes

## Openers
- Starts with the answer [msg-1, msg-2]

## Never
- Never "Dear Sir" [msg-1, msg-2]

## By relationship

### Recruiters
- Length: typically 20-60 words
- Greetings:
  - "Hi Sam," (x4) [msg-3, msg-4]

### Friends and family
- Length: typically 5-15 words
"""


def test_profile_for_group_keeps_general_sections_and_only_the_matching_subsection():
    out = profile_for_group(SEEDED, "recruiters")
    assert "## Openers" in out and "## Never" in out and 'Never "Dear Sir"' in out
    assert "## By relationship" in out and "### Recruiters" in out and "Hi Sam," in out
    assert "Friends and family" not in out and "5-15" not in out
    assert out.index("## Never") < out.index("## By relationship")
    assert "5-15" in profile_for_group(SEEDED, "friends_family")
    assert "Hi Sam," not in profile_for_group(SEEDED, "friends_family")


@pytest.mark.parametrize("group", [None, "nonsense", "colleagues"])
def test_profile_for_group_without_a_matching_group_drops_the_relationship_section(group):
    out = profile_for_group(SEEDED, group)
    assert "By relationship" not in out and "Recruiters" not in out
    assert "## Openers" in out and "## Never" in out


def test_profile_for_group_leaves_a_profile_without_the_section_alone():
    assert profile_for_group(DEFAULT_STYLE_PROFILE, "recruiters") == DEFAULT_STYLE_PROFILE
    assert profile_for_group("## Openers\nJust start.", None) == "## Openers\nJust start."


def test_counterpart_group_reads_the_stored_mapping_then_falls_back_to_rules(conn):
    assert counterpart_group(conn, ME, ["noreply@x.test"]) == "vendors_support"  # rules, no row
    assert counterpart_group(conn, ME, ["lee@acme.test"]) is None
    assert counterpart_group(conn, ME, []) is None
    groups = {
        "lee@acme.test": {"group": "colleagues", "method": "model", "confidence": 0.8},
        "pat@gmail.com": {"group": "other", "method": "model", "confidence": 0.1},
    }
    insert_style_profile(conn, ME, "p1", {"source": "seed", "groups": groups})
    assert counterpart_group(conn, ME, ["Lee@Acme.test"]) == "colleagues"
    assert counterpart_group(conn, ME, ["x@unknown.test", "lee@acme.test"]) == "colleagues"
    assert counterpart_group(conn, ME, ["pat@gmail.com"]) == "other"  # the mapping beats the rule
    assert counterpart_group(conn, ME, ["sam@talentco.test"]) == "recruiters"  # unmapped: rule
    assert counterpart_group(conn, "other@example.test", ["lee@acme.test"]) is None
    # a later version without a mapping (learned or written by hand) keeps the mapping alive
    insert_style_profile(conn, ME, "p2", {"source": "manual"})
    assert counterpart_group(conn, ME, ["lee@acme.test"]) == "colleagues"


# --- CLI ----------------------------------------------------------------------------------


@pytest.fixture
def cli_db(conn, fresh_db, monkeypatch):
    _, url = fresh_db
    monkeypatch.setattr(cli.db, "connect", lambda: psycopg.connect(url, autocommit=True))
    return conn


def test_cli_show_prints_the_default_then_set_stores_v2_and_show_prints_it(cli_db, tmp_path):
    runner = CliRunner()
    shown = runner.invoke(cli.app, ["style", "show"])
    assert (
        shown.exit_code == 0 and "## Openers" in shown.output and "built-in default" in shown.output
    )

    shown = runner.invoke(cli.app, ["style", "show", "--email", ME])
    assert "built-in default" in shown.output  # nothing stored for the mailbox yet

    f = tmp_path / "profile.md"
    f.write_text("## Openers\nJust start.\n")
    first = runner.invoke(cli.app, ["style", "set", "--email", ME, str(f)])
    assert first.exit_code == 0 and "v1" in first.output
    f.write_text("## Openers\nJust start, always.\n")
    second = runner.invoke(cli.app, ["style", "set", "--email", ME, str(f)])
    assert second.exit_code == 0 and "v2" in second.output

    shown = runner.invoke(cli.app, ["style", "show", "--email", ME])
    assert "v2" in shown.output and "Just start, always." in shown.output
    assert latest_style_profile(cli_db, ME) == (2, "## Openers\nJust start, always.")
    rows = cli_db.execute("select version, provenance from style_profiles order by version")
    assert rows.fetchall() == [(1, {"source": "manual"}), (2, {"source": "manual"})]

    empty = tmp_path / "empty.md"
    empty.write_text("  \n")
    bad = runner.invoke(cli.app, ["style", "set", "--email", ME, str(empty)])
    assert bad.exit_code == 1
