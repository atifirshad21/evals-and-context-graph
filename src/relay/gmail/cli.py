"""`relay gmail ...` commands. Mounted into the main CLI by the orchestrator."""

from __future__ import annotations

from typing import Annotated

import typer

from relay import db
from relay.gmail import auth, sync

app = typer.Typer(
    help="Gmail ingestion: authorize accounts and sync threads.", no_args_is_help=True
)


def _print_report(report: sync.SyncReport) -> None:
    typer.echo(
        f"{report.email}: query={report.query!r} threads_seen={report.threads_seen} "
        f"threads_synced={report.threads_synced} "
        f"messages_inserted={report.messages_inserted} "
        f"messages_updated={report.messages_updated} errors={len(report.errors)}"
    )
    for thread_id, message in report.errors:
        typer.echo(f"  thread {thread_id} failed: {message}", err=True)


@app.command("auth")
def auth_command() -> None:
    """Authorize a Gmail account in the browser and store its token."""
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
            select a.email, a.provider, a.display_name, count(m.id), max(m.sent_at)
            from accounts a left join messages m on m.account_id = a.id
            group by a.id order by a.email
            """
        ).fetchall()
    if not rows:
        typer.echo("no accounts; run `relay gmail auth`")
    for email, provider, name, count, newest in rows:
        typer.echo(f"{email}  {provider}  name={name or '-'}  messages={count}  newest={newest}")


@app.command("sync")
def sync_command(
    email: Annotated[str, typer.Option("--email", help="Account to sync.")],
    days: Annotated[int | None, typer.Option("--days", help="Search window in days.")] = None,
    full: Annotated[
        bool, typer.Option("--full", help="Ignore incremental mode; use 180 days.")
    ] = False,
    query: Annotated[str, typer.Option("--query", help="Extra Gmail search terms.")] = "",
) -> None:
    """Sync one account (incremental when it already has mail)."""
    with db.connect() as conn:
        try:
            report = sync.sync_account(conn, email, since_days=days, full=full, query=query)
        except auth.AuthError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(1) from exc
    _print_report(report)
    if report.errors:
        raise typer.Exit(1)


@app.command("sync-all")
def sync_all(
    days: Annotated[int | None, typer.Option("--days", help="Search window in days.")] = None,
    full: Annotated[bool, typer.Option("--full", help="Use 180 days for every account.")] = False,
    query: Annotated[str, typer.Option("--query", help="Extra Gmail search terms.")] = "",
) -> None:
    """Sync every account in the accounts table."""
    failed = False
    with db.connect() as conn:
        emails = [r[0] for r in conn.execute("select email from accounts order by email")]
        if not emails:
            typer.echo("no accounts; run `relay gmail auth`")
        for email in emails:
            try:
                report = sync.sync_account(conn, email, since_days=days, full=full, query=query)
            except auth.AuthError as exc:
                typer.echo(f"{email}: {exc}", err=True)
                failed = True
                continue
            _print_report(report)
            failed = failed or bool(report.errors)
    if failed:
        raise typer.Exit(1)
