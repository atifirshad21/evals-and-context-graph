"""`relay draft ...` sub-app. The orchestrator mounts `app` in the main CLI.

`run` drives the drafting graph in the terminal: it shows the draft and rationale,
asks accept / edit / respond / ignore, and feeds the answer back as the same
HumanResponse list Agent Inbox would send. State lives in an in-memory checkpointer,
so a run cannot be resumed after the process exits.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any
from uuid import UUID

import psycopg
import typer
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from psycopg.rows import dict_row

from relay import db
from relay import preferences as prefs_mod
from relay.drafting.answered import counterpart_emails, user_replied_after
from relay.drafting.backfill import backfill_drafts
from relay.drafting.gaps import classify_gaps, context_gap_report
from relay.drafting.graph import build_graph, split_questions
from relay.drafting.model import DraftModelError
from relay.drafting.rubric import AnthropicRubricModel
from relay.triage.context import account_id_for, not_draft_sql, not_reaction_sql
from relay.triage.followups import skip_reason as followup_skip_reason

app = typer.Typer(help="Drafting: write a reply or follow-up and log the human decision.")


class Kind(StrEnum):
    reply = "reply"
    followup = "followup"


@dataclass
class Candidate:
    message_id: UUID
    thread_id: UUID
    kind: str  # reply | followup
    subject: str | None
    from_email: str | None
    sent_at: datetime | None
    reason: str | None
    decided_at: datetime


def pending_candidates(conn: psycopg.Connection, account_email: str) -> list[Candidate]:
    """Threads that still want a draft. Newest decision first, one entry per thread.

    A message qualifies when its latest triage decision is draft_reply / draft_followup,
    the user has sent nothing in that thread after it (drafts and reactions are not sent
    mail), and no draft exists for it: none triggered by that message, and for a
    followup none on the thread created after the decision. Of a thread's qualifying
    messages the one with the latest decision is returned. A thread is also dropped when
    any of these hold:
      - for a reply, any draft on the thread was created after the triggering message was
        sent, whatever message the draft was keyed to (the graph keys drafts to the latest
        inbound, which can differ from the message triage labelled);
      - the latest human decision on any draft of the thread is ignore or respond and no
        inbound message arrived after it (the user told the agent to drop the thread; a
        new inbound makes it eligible again);
      - the user mailed its counterpart after the triggering message from any account or
        thread (see `user_replied_after`);
      - for a followup, the thread now holds a rejection from the counterpart or the user has
        already nudged it twice (see `triage.followups.skip_reason`).
    """
    account_id_for(conn, account_email)  # unknown account -> ValueError
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            f"""
            with latest as (
                select distinct on (td.message_id)
                       td.message_id, td.label, td.reason, td.created_at
                from triage_decisions td
                join accounts a on a.id = td.account_id
                where a.email = %s
                order by td.message_id, td.created_at desc, td.id
            )
            select distinct on (m.thread_id)
                   l.message_id, m.thread_id, t.subject, m.from_email, m.sent_at,
                   l.label, l.reason, l.created_at
            from latest l
            join messages m on m.id = l.message_id
            join threads t on t.id = m.thread_id
            where l.label in ('draft_reply', 'draft_followup')
              and not exists (select 1 from drafts d where d.trigger_message_id = l.message_id)
              and not (
                  l.label = 'draft_followup'
                  and exists (
                      select 1 from drafts d
                      where d.thread_id = m.thread_id and d.created_at > l.created_at
                  )
              )
              and not (
                  l.label = 'draft_reply'
                  and exists (
                      select 1 from drafts d
                      where d.thread_id = m.thread_id and d.created_at > m.sent_at
                  )
              )
              and not exists (
                  select 1
                  from (
                      select dc.label, dc.created_at
                      from decisions dc
                      join drafts d on d.id = dc.draft_id
                      where d.thread_id = m.thread_id
                      order by dc.created_at desc, dc.id desc
                      limit 1
                  ) last
                  where last.label in ('ignore', 'respond')
                    and not exists (
                        select 1 from messages i
                        where i.thread_id = m.thread_id
                          and i.direction = 'inbound'
                          and {not_draft_sql("i")}
                          and {not_reaction_sql("i")}
                          and i.sent_at > last.created_at
                    )
              )
              and not exists (
                  select 1 from messages o
                  where o.thread_id = m.thread_id
                    and o.direction = 'outbound'
                    and {not_draft_sql("o")}
                    and {not_reaction_sql("o")}
                    and o.sent_at > m.sent_at
              )
            order by m.thread_id, l.created_at desc, l.message_id
            """,
            (account_email,),
        )
        rows = sorted(
            cur.fetchall(), key=lambda r: (r["created_at"], r["message_id"]), reverse=True
        )
        rows = [r for r in rows if not _answered_elsewhere(conn, r["thread_id"], r["sent_at"])]
        # a follow-up on a thread the counterpart closed, or one already nudged to the cap,
        # is dropped here too (the detector skips them, but a decision may predate the rule)
        rows = [
            r
            for r in rows
            if r["label"] != "draft_followup" or followup_skip_reason(conn, r["thread_id"]) is None
        ]
        return [
            Candidate(
                message_id=r["message_id"],
                thread_id=r["thread_id"],
                kind="reply" if r["label"] == "draft_reply" else "followup",
                subject=r["subject"],
                from_email=r["from_email"],
                sent_at=r["sent_at"],
                reason=r["reason"],
                decided_at=r["created_at"],
            )
            for r in rows
        ]


def _answered_elsewhere(
    conn: psycopg.Connection, thread_id: UUID, sent_at: datetime | None
) -> bool:
    """True when the user mailed this thread's counterpart after `sent_at` in any account."""
    if sent_at is None:
        return False
    addrs = counterpart_emails(conn, thread_id)
    if not addrs:
        return False
    return user_replied_after(conn, counterpart_emails=addrs, after=sent_at) is not None


def _make_graph(conn: psycopg.Connection):
    """Build the graph with the default models. Tests replace this."""
    from relay.drafting.model import AnthropicFactsModel

    return build_graph(
        conn,
        checkpointer=InMemorySaver(),
        rubric_model=AnthropicRubricModel(),
        facts_model=AnthropicFactsModel(),
    )


def _edit_body(text: str) -> str:
    """Edit in $VISUAL / $EDITOR on a temp file; with no editor, read stdin to EOF
    (or a line holding only a dot)."""
    editor = os.environ.get("VISUAL") or os.environ.get("EDITOR")
    if editor:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "draft.txt"
            path.write_text(text)
            subprocess.run([*shlex.split(editor), str(path)], check=True)
            return path.read_text().rstrip("\n")
    typer.echo("No $EDITOR set. Type the new body; finish with a line holding only '.' or Ctrl-D.")
    lines: list[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line == ".":
            break
        lines.append(line)
    return "\n".join(lines).rstrip("\n")


def _ask(request: dict[str, Any]) -> dict[str, Any]:
    """Show a HumanInterrupt and return the HumanResponse the user picks."""
    action = request["action_request"]
    args, config = action["args"], request["config"]
    questions, description = split_questions(request.get("description", ""), args.get("body"))
    typer.echo("")
    if questions:
        typer.echo("The agent needs from you:")
        for q in questions:
            typer.echo(f"  - {q}")
        typer.echo("")
    typer.echo(f"To:      {args['to']}")
    typer.echo(f"Subject: {args['subject']}")
    typer.echo("-" * 60)
    typer.echo(args["body"])
    typer.echo("-" * 60)
    typer.echo(description)
    typer.echo("")

    options = {
        "a": ("accept", config["allow_accept"]),
        "e": ("edit", config["allow_edit"]),
        "r": ("respond", config["allow_respond"]),
        "i": ("ignore", config["allow_ignore"]),
    }
    menu = " / ".join(f"[{key}]{name[1:]}" for key, (name, ok) in options.items() if ok)
    while True:
        choice = typer.prompt(menu, default="", show_default=False).strip().lower()[:1]
        if choice not in options or not options[choice][1]:
            typer.echo("Pick one of the letters shown.")
            continue
        if choice == "a":
            return {"type": "accept", "args": action}
        if choice == "e":
            body = _edit_body(args["body"])
            if not body.strip():
                typer.echo("Empty body, edit discarded.")
                continue
            return {"type": "edit", "args": {**action, "args": {**args, "body": body}}}
        if choice == "r":
            note = typer.prompt("Your answers" if questions else "What should change").strip()
            if not note:
                continue
            return {"type": "response", "args": note}
        return {"type": "ignore", "args": None}


def _invoke(graph, inp: Any, config: dict[str, Any]) -> dict[str, Any]:
    """Invoke, and on failure offer to retry from the last checkpoint (nothing is lost:
    decisions are written before the Gmail step, and a failed model call writes nothing)."""
    while True:
        try:
            return graph.invoke(inp, config)
        except Exception as exc:  # noqa: BLE001 - shown to the user, who decides
            typer.echo(f"Error: {type(exc).__name__}: {exc}", err=True)
            if not typer.confirm("Retry from the last checkpoint?", default=False):
                raise typer.Exit(1) from exc
            inp = None


@app.command()
def run(
    thread_id: Annotated[UUID, typer.Option("--thread-id", help="Thread to draft for.")],
    kind: Annotated[Kind, typer.Option("--kind", help="reply or followup.")] = Kind.reply,
    no_gmail: Annotated[
        bool, typer.Option("--no-gmail", help="Log decisions but never touch Gmail drafts.")
    ] = False,
) -> None:
    """Draft, review in the terminal and log the decision. The draft is saved in Gmail right
    away (edit updates it, ignore removes it) unless --no-gmail is given."""
    with db.connect() as conn:
        graph = _make_graph(conn)
        config = {"configurable": {"thread_id": f"draft-{thread_id}"}}
        state = {"thread_id": thread_id, "kind": kind.value, "skip_gmail": no_gmail}
        result = _invoke(graph, state, config)
        while result.get("__interrupt__"):
            response = _ask(result["__interrupt__"][0].value)
            result = _invoke(graph, Command(resume=[response]), config)

    decision = result.get("decision")
    if decision is None:
        typer.echo("No decision was recorded.")
        raise typer.Exit(1)
    typer.echo(f"decision {decision['id']}  {decision['label']}")
    if decision.get("edit_category"):
        typer.echo(f"edit category: {decision['edit_category']}")
    if decision["label"] in ("accept", "edit"):
        if no_gmail:
            typer.echo("gmail draft: skipped (--no-gmail)")
        else:
            typer.echo(f"gmail draft: {result.get('gmail_draft_id')}")
    elif decision["label"] == "respond":
        typer.echo("Round limit reached; feedback logged, no further draft.")
    elif decision["label"] == "ignore" and decision.get("feedback"):
        typer.echo("Reason logged; no further draft.")


style_app = typer.Typer(help="The style profile: the voice document the drafter follows.")
app.add_typer(style_app, name="style")


@style_app.command("show")
def style_show(
    email: Annotated[
        str | None, typer.Option("--email", help="Mailbox (default: the built-in profile).")
    ] = None,
) -> None:
    """Print the latest stored style profile of the mailbox, or the built-in default."""
    from relay.drafting.style import DEFAULT_STYLE_PROFILE, latest_style_profile

    found = None
    if email:
        with db.connect() as conn:
            found = latest_style_profile(conn, email)
    if found:
        typer.echo(f"# {email} style profile v{found[0]}\n")
        typer.echo(found[1])
    else:
        typer.echo("# built-in default style profile (none stored)\n")
        typer.echo(DEFAULT_STYLE_PROFILE)


@style_app.command("set")
def style_set(
    path: Annotated[Path, typer.Argument(help="Markdown file with the new profile.")],
    email: Annotated[str, typer.Option("--email", help="Mailbox the profile is for.")],
) -> None:
    """Store the file as the next version of the mailbox's style profile (append-only)."""
    from relay.drafting.style import insert_style_profile

    text = path.read_text().strip()
    if not text:
        typer.echo("Error: the profile file is empty.", err=True)
        raise typer.Exit(1)
    with db.connect() as conn:
        version = insert_style_profile(conn, email, text, {"source": "manual"})
    typer.echo(f"stored style profile v{version} for {email}")


@style_app.command("learn")
def style_learn(
    email: Annotated[str, typer.Option("--email", help="Mailbox to learn the voice of.")],
    since_days: Annotated[
        int, typer.Option("--since-days", min=1, help="Use style edits from this many days.")
    ] = 90,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Derive and print rules only: no replay, no store.")
    ] = False,
    no_verify: Annotated[
        bool, typer.Option("--no-verify", help="Store the proposal without the replay check.")
    ] = False,
) -> None:
    """Learn voice rules from style_tone edits and store them as the next profile version.

    Calls Haiku once to derive rules, then (unless --no-verify) runs two replays of up to
    20 past decisions, current profile against proposed (a Sonnet draft plus Sonnet rubric
    calls per case), and stores the proposal only if it does not make drafts worse. This
    costs credits; --dry-run costs one Haiku call.
    """
    from relay.drafting.style_learn import learn

    if no_verify and not dry_run:
        typer.echo("Warning: --no-verify stores the rules without checking them by replay.")
    with db.connect() as conn:
        try:
            report = learn(
                conn,
                email,
                since_days=since_days,
                store=not dry_run,
                verify=not (dry_run or no_verify),
            )
        except (ValueError, DraftModelError) as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(1) from exc
    typer.echo(report.as_text())
    if report.proposed_profile and dry_run:
        typer.echo("\nProposed profile (not stored):\n")
        typer.echo(report.proposed_profile)


@app.command("gmail-sync")
def gmail_sync_cmd(
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Report what would change; touch nothing.")
    ] = False,
) -> None:
    """Reconcile Gmail drafts with the decision log (one-off backfill for waiting cards).

    Creates the Gmail draft for every draft whose Agent Inbox card is still waiting and
    has none, and deletes the Gmail draft of anything ignored or answered by hand. Only
    drafts are created or deleted; nothing is sent.
    """
    from relay.drafting import gmail_sync

    typer.echo(gmail_sync.run(dry_run=dry_run).as_text())


@app.command("prefs")
def prefs_cmd(
    email: Annotated[
        str | None, typer.Option("--email", help="Limit to one account (default: all).")
    ] = None,
    counterpart: Annotated[
        str | None,
        typer.Option("--counterpart", help="Put this person's items ahead of the rest."),
    ] = None,
) -> None:
    """Show what you have told the agent: ignore reasons, standing rules and answers.

    This is the block the drafting and triage prompts include. Each line starts with what the
    note was taken to mean (answer, ignore_reason, instruction). Notes without a stored label
    yet are classified and labelled now: this may call the model (Haiku) once per note, and
    needs ANTHROPIC_API_KEY for notes the prefix rules do not recognise.
    """
    with db.connect() as conn:
        found = prefs_mod.collect(conn, email, counterpart)
    typer.echo(
        prefs_mod.render(found) or "Nothing yet. Reasons and rules you type on a card show up here."
    )


@app.command()
def pending(
    email: Annotated[str, typer.Option("--email", help="Account email address.")],
) -> None:
    """List triaged threads that want a draft and do not have one yet."""
    with db.connect() as conn:
        found = pending_candidates(conn, email)
    for c in found:
        day = c.sent_at.strftime("%Y-%m-%d") if c.sent_at else "?"
        typer.echo(f"{c.kind:<8} {c.thread_id}  {day}  {c.subject or '(no subject)'}")
        if c.reason:
            typer.echo(f"         {c.reason}")
    typer.echo(f"{len(found)} thread(s) waiting for a draft")


@app.command("backfill")
def backfill_cmd(
    email: Annotated[str, typer.Option("--email", help="Account email address.")],
    limit: Annotated[
        int, typer.Option("--limit", min=1, help="Most reply pairs to draft this run.")
    ] = 50,
    since_days: Annotated[
        int, typer.Option("--since-days", min=1, help="Only replies sent in the last D days.")
    ] = 180,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run", help="Draft and compare as usual, but write no drafts or decisions."
        ),
    ] = False,
    no_rubric: Annotated[
        bool,
        typer.Option("--no-rubric", help="Skip the rubric judge (one extra Sonnet call per pair)."),
    ] = False,
) -> None:
    """Label past sent mail: draft what the agent would have written for each inbound
    message you replied to, and log your real reply as the human's edit.

    Calls Sonnet once per pair (plus one cheap judge call when the draft differs from
    your reply, and one cheap rubric call unless --no-rubric), so it costs API
    credits; --limit caps the spend and --dry-run does not avoid it. Re-running skips
    pairs already backfilled. Nothing is sent to Gmail.
    """
    with db.connect() as conn:
        try:
            report = backfill_drafts(
                conn,
                email,
                limit=limit,
                since_days=since_days,
                dry_run=dry_run,
                rubric_model=None if no_rubric else AnthropicRubricModel(),
            )
        except ValueError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(1) from exc
    typer.echo(report.as_text())


@app.command("gaps")
def gaps_cmd(
    email: Annotated[
        str | None, typer.Option("--email", help="Limit to one account (default: all).")
    ] = None,
    since_days: Annotated[
        int, typer.Option("--since-days", min=1, help="Only edits logged in the last D days.")
    ] = 90,
    classify: Annotated[
        bool,
        typer.Option(
            "--classify",
            help="First label unclassified missing items as user-only vs retrievable. "
            "Calls Haiku (claude-haiku-5-5) once per 40 items and costs API credits.",
        ),
    ] = False,
) -> None:
    """Report which facts the agent keeps missing, from the edit judge's verdicts.

    Clusters the judge's missing items, lists the top 20 with example thread subjects, and
    shows which sources (meeting notes, related threads, past decisions) the agent had on
    those drafts. With labels (see --classify) it also splits missing context into what only
    the user knows and what a source could have supplied. Without --classify it reads the
    database only; no model calls.
    """
    with db.connect() as conn:
        try:
            if classify:
                n = classify_gaps(conn, email, since_days)
                typer.echo(f"Classified {n} missing item(s).")
            report = context_gap_report(conn, email, since_days)
        except (ValueError, DraftModelError) as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(1) from exc
    typer.echo(report.as_text())


@style_app.command("seed")
def style_seed(
    email: Annotated[
        list[str] | None,
        typer.Option("--email", help="Mailbox to read and store a profile for (repeatable)."),
    ] = None,
    all_accounts: Annotated[
        bool, typer.Option("--all-accounts", help="Use every mailbox in the database.")
    ] = False,
    model: Annotated[
        str, typer.Option("--model", help="Model that derives the style (one call).")
    ] = "claude-opus-5-5",
    group_model: Annotated[
        str, typer.Option("--group-model", help="Model that groups ambiguous counterparts.")
    ] = "claude-haiku-5-5",
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Make the model calls but store nothing.")
    ] = False,
    out: Annotated[
        Path | None, typer.Option("--out", help="Also write the composed profile here.")
    ] = None,
) -> None:
    """Derive the style profile from the whole sent-mail corpus and store it per mailbox.

    One-off. Sorts counterparts into relationship groups (a Haiku call for each ambiguous
    counterpart), then makes one Opus call over up to ~150K characters of sent mail. The
    result is stored as the next append-only profile version of each mailbox with the id of
    every message it was derived from. This costs credits; --dry-run still makes the calls.
    """
    from relay.drafting.style_seed import AnthropicGroupModel, AnthropicStyleSeedModel, seed

    if not email and not all_accounts:
        typer.echo("Error: give --email (repeatable) or --all-accounts.", err=True)
        raise typer.Exit(1)
    with db.connect() as conn:
        emails = list(email or [])
        if all_accounts:
            emails += [r[0] for r in conn.execute("select email from accounts order by email")]
        try:
            report = seed(
                conn,
                emails,
                model=AnthropicStyleSeedModel(model),
                group_model=AnthropicGroupModel(group_model),
                store=not dry_run,
            )
        except (ValueError, DraftModelError) as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(1) from exc
    typer.echo(report.as_text())
    if out is not None:
        out.write_text(report.profile_md)
        typer.echo(f"profile written to {out}")


facts_app = typer.Typer(help="User facts: what you have told the agent about yourself.")
app.add_typer(facts_app, name="facts")

_FactsEmail = Annotated[str, typer.Option("--email", help="Mailbox the facts belong to.")]


def _facts_model():
    """The Haiku fact extractor (lazy: no API key until it is called). Tests replace this."""
    from relay.drafting.model import AnthropicFactsModel

    return AnthropicFactsModel()


def _fact_line(f) -> str:
    until = f.valid_to.strftime("%Y-%m-%d") if f.valid_to else "-"
    value = f.value if f.value != "" else "(forgotten)"
    return (
        f"{f.key}\t{value}\t{f.kind}\tstable={str(f.stable).lower()}\tvalid_to={until}\t"
        f"{f.source_kind}\t{f.created_at:%Y-%m-%d %H:%M}"
    )


@facts_app.command("list")
def facts_list(
    email: _FactsEmail,
    all_rows: Annotated[
        bool, typer.Option("--all", help="Every stored row, newest first, not just the current.")
    ] = False,
) -> None:
    """Print the facts in force for the mailbox (or, with --all, every row)."""
    from relay.drafting.facts import all_facts, current_facts

    with db.connect() as conn:
        facts = all_facts(conn, email) if all_rows else current_facts(conn, email)
    if not facts:
        typer.echo("no facts stored" if all_rows else "no facts in force")
        return
    for f in facts:
        typer.echo(_fact_line(f))


@facts_app.command("add")
def facts_add(
    key: Annotated[str, typer.Argument(help="Short snake_case name, e.g. notice_period.")],
    value: Annotated[str, typer.Argument(help="The fact, e.g. 'two weeks'.")],
    email: _FactsEmail,
    kind: Annotated[str, typer.Option("--kind", help="Gap kind of the fact.")] = "user_status",
    volatile: Annotated[
        bool, typer.Option("--volatile", help="True only for a while: needs --expires-days.")
    ] = False,
    expires_days: Annotated[
        int | None, typer.Option("--expires-days", min=1, help="Days a volatile fact stays true.")
    ] = None,
) -> None:
    """Store a fact by hand (source manual). A newer row for the same key supersedes."""
    from datetime import UTC, timedelta

    from relay.drafting.facts import FACT_KINDS, MAX_VALUE_CHARS, Fact, insert_facts, normalize_key

    norm = normalize_key(key)
    clean = value.strip()
    if not norm:
        raise typer.BadParameter("must contain letters or digits", param_hint="KEY")
    if not clean or len(clean) > MAX_VALUE_CHARS:
        raise typer.BadParameter(f"must be 1 to {MAX_VALUE_CHARS} characters", param_hint="VALUE")
    if kind not in FACT_KINDS:
        raise typer.BadParameter(f"must be one of {', '.join(FACT_KINDS)}", param_hint="--kind")
    if volatile and expires_days is None:
        raise typer.BadParameter("a volatile fact needs --expires-days", param_hint="--volatile")
    if expires_days is not None and not volatile:
        raise typer.BadParameter("only a volatile fact expires", param_hint="--expires-days")
    now = datetime.now(UTC)
    valid_to = now + timedelta(days=expires_days) if volatile and expires_days else None
    with db.connect() as conn:
        (stored,) = insert_facts(
            conn,
            [
                Fact(
                    account_email=email,
                    kind=kind,
                    key=norm,
                    value=clean,
                    stable=not volatile,
                    valid_from=now,
                    valid_to=valid_to,
                    source_kind="manual",
                )
            ],
        )
    typer.echo(f"stored {_fact_line(stored)}")


@facts_app.command("forget")
def facts_forget(
    key: Annotated[str, typer.Argument(help="The fact to retract.")],
    email: _FactsEmail,
) -> None:
    """Retract a fact: appends a row with an empty value (nothing is deleted)."""
    from relay.drafting.facts import Fact, current_facts, insert_facts, normalize_key

    norm = normalize_key(key)
    with db.connect() as conn:
        current = {f.key: f for f in current_facts(conn, email)}
        if norm not in current:
            typer.echo(f"Error: no current fact {norm!r} for {email}.", err=True)
            raise typer.Exit(1)
        old = current[norm]
        insert_facts(
            conn,
            [
                Fact(
                    account_email=email,
                    kind=old.kind,
                    key=norm,
                    value="",
                    stable=old.stable,
                    source_kind="manual",
                )
            ],
        )
    typer.echo(f"forgot {norm} for {email}")


@facts_app.command("backfill")
def facts_backfill(
    email: Annotated[
        str | None, typer.Option("--email", help="Limit to one mailbox (default: all).")
    ] = None,
    since_days: Annotated[
        int, typer.Option("--since-days", min=1, help="Read decisions from this many days.")
    ] = 90,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Call the model and print facts; store nothing.")
    ] = False,
) -> None:
    """Extract facts from past Agent Inbox edits and responses (one Haiku call each).

    Only edits of drafts that had placeholders or questions, and responses to drafts that had
    questions, are read; the rest make no call. Decisions are processed oldest first, so a
    later answer supersedes an earlier one for the same key. Costs credits; start with
    --dry-run.
    """
    from relay.drafting.facts import extract_from_decision

    model = _facts_model()
    found = total = 0
    with db.connect() as conn:
        rows = conn.execute(
            """
            select d.id, d.label, t.subject, d.created_at
            from decisions d
            join drafts dr on dr.id = d.draft_id
            join threads t on t.id = dr.thread_id
            join accounts a on a.id = t.account_id
            where d.source = 'inbox' and d.label in ('edit', 'respond')
              and d.created_at >= now() - make_interval(days => %(days)s)
              and (%(email)s::text is null or a.email = lower(%(email)s::text))
            order by d.created_at asc, d.id
            """,
            {"days": since_days, "email": email},
        ).fetchall()
        for decision_id, label, subject, created_at in rows:
            facts = extract_from_decision(
                conn, decision_id, model=model, dry_run=dry_run, source_kind="backfill"
            )
            total += len(facts)
            found += bool(facts)
            shown = ", ".join(f"{f.key}={f.value!r}" for f in facts) or "no facts"
            typer.echo(f"{created_at:%Y-%m-%d} {label:7} {subject or '(no subject)'}: {shown}")
    verb = "would store" if dry_run else "stored"
    typer.echo(f"{len(rows)} decision(s) read, {found} with facts, {verb} {total} fact(s)")
