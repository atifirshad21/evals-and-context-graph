"""`relay gmail ...` commands. Mounted into the main CLI by the orchestrator."""

from __future__ import annotations

from typing import Annotated

import typer
from google.auth.exceptions import RefreshError

from relay import db
from relay.gmail import auth, sync
from relay.gmail import prune as prune_mod

app = typer.Typer(
    help="Gmail ingestion: authorize accounts and sync threads.", no_args_is_help=True
)


def _print_report(report: sync.SyncReport) -> None:
    typer.echo(
        f"{report.email}: query={report.query!r} threads_seen={report.threads_seen} "
        f"threads_synced={report.threads_synced} "
        f"messages_inserted={report.messages_inserted} "
        f"messages_updated={report.messages_updated} errors={len(report.errors)} "
        f"api_calls={report.api_calls}"
    )
    for note in report.notes:
        typer.echo(f"  note: {note}")
    for thread_id, message in report.errors:
        typer.echo(f"  thread {thread_id} failed: {message}", err=True)


def _auth_failure_message(email: str, exc: Exception) -> str:
    return f"{email}: needs re-authorization, run `relay gmail auth` ({exc})"


@app.command("auth")
def auth_command() -> None:
    """Authorize a Gmail account in the browser and store its token.

    Note: the `gmail.compose` scope requested here permits sending as well as
    drafting. No code in this repo may call `users.messages.send`; the no-send
    guarantee is a code rule enforced in review, not by the scope.
    """
    with db.connect() as conn:
        try:
            account = auth.authorize(conn)
        except auth.AuthError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(1) from exc
    typer.echo(f"authorized {account.email}")


@app.command()
def accounts() -> None:
    """List account rows with message counts."""
    with db.connect() as conn:
        rows = conn.execute(
            """
            select a.email, a.provider, a.display_name, count(m.id), max(m.sent_at),
                   a.sync_watermark, a.retention_days
            from accounts a left join messages m on m.account_id = a.id
            group by a.id order by a.email
            """
        ).fetchall()
    if not rows:
        typer.echo("no accounts; run `relay gmail auth`")
    for email, provider, name, count, newest, watermark, retention in rows:
        typer.echo(
            f"{email}  {provider}  name={name or '-'}  messages={count}  newest={newest}  "
            f"synced_through={watermark or '-'}  retention_days={retention or 'all'}"
        )


@app.command("sync")
def sync_command(
    email: Annotated[str, typer.Option("--email", help="Account to sync.")],
    days: Annotated[int | None, typer.Option("--days", help="Search window in days.")] = None,
    full: Annotated[
        bool,
        typer.Option("--full", help="Skip the history cursor; search 180 days and re-seed it."),
    ] = False,
    query: Annotated[str, typer.Option("--query", help="Extra Gmail search terms.")] = "",
) -> None:
    """Sync one account: only changes since the last sync, unless --full/--days/--query."""
    with db.connect() as conn:
        try:
            report = sync.sync_account(conn, email, since_days=days, full=full, query=query)
        except (auth.AuthError, RefreshError) as exc:
            typer.echo(_auth_failure_message(email, exc), err=True)
            raise typer.Exit(1) from exc
    _print_report(report)
    if report.errors:
        raise typer.Exit(1)


@app.command("sync-all")
def sync_all(
    days: Annotated[int | None, typer.Option("--days", help="Search window in days.")] = None,
    full: Annotated[
        bool,
        typer.Option(
            "--full", help="Search 180 days for every account and re-seed the history cursor."
        ),
    ] = False,
    query: Annotated[str, typer.Option("--query", help="Extra Gmail search terms.")] = "",
) -> None:
    """Sync every account in the accounts table.

    An account whose credentials are missing, expired or revoked is reported and
    skipped; the others still sync. Exits 1 if any account failed.
    """
    failed = False
    with db.connect() as conn:
        emails = [r[0] for r in conn.execute("select email from accounts order by email")]
        if not emails:
            typer.echo("no accounts; run `relay gmail auth`")
        for email in emails:
            try:
                report = sync.sync_account(conn, email, since_days=days, full=full, query=query)
            except (auth.AuthError, RefreshError) as exc:
                typer.echo(_auth_failure_message(email, exc), err=True)
                failed = True
                continue
            _print_report(report)
            failed = failed or bool(report.errors)
    if failed:
        raise typer.Exit(1)


@app.command("prune")
def prune_command(
    email: Annotated[str | None, typer.Option("--email", help="One account; default all.")] = None,
    category: Annotated[
        list[str] | None,
        typer.Option("--category", help="Gmail category labels to remove (repeatable)."),
    ] = None,
    strip_raw_days: Annotated[
        int,
        typer.Option(
            "--strip-raw-days",
            help="Blank the raw Gmail envelope on inbound mail older than this; 0 disables.",
        ),
    ] = prune_mod.DEFAULT_STRIP_RAW_DAYS,
    apply: Annotated[
        bool, typer.Option("--apply", help="Actually delete. Without it, dry run.")
    ] = False,
    vacuum: Annotated[
        str | None,
        typer.Option(
            "--vacuum",
            help="After --apply: 'plain' marks space reusable, 'full' returns it to the OS"
            " (locks the tables briefly).",
        ),
    ] = None,
) -> None:
    """Remove stored mail no decision depends on: promotional categories, mail past an
    account's retention, and old raw envelopes. Dry run unless --apply is given."""
    cats = tuple(category) if category else prune_mod.DEFAULT_CATEGORIES
    with db.connect() as conn:
        report = prune_mod.prune(
            conn,
            account_email=email,
            categories=cats,
            strip_raw_days=strip_raw_days,
            dry_run=not apply,
        )
        typer.echo(report.as_text())
        if apply and vacuum:
            conn.autocommit = True
            prune_mod.vacuum(conn, full=vacuum == "full")
            typer.echo(f"vacuum {vacuum} done")


@app.command("retention")
def retention_command(
    email: Annotated[str, typer.Argument(help="Account email.")],
    days: Annotated[
        int, typer.Argument(help="Keep inbound mail this many days; 0 keeps everything.")
    ],
) -> None:
    """Set how long `relay gmail prune` keeps an account's inbound mail."""
    with db.connect() as conn:
        try:
            value = prune_mod.set_retention(conn, email, days)
        except LookupError as exc:
            raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"{email}: retention_days={value if value is not None else 'keep everything'}")
