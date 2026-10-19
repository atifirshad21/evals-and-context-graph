"""`relay triage ...` sub-app. The main CLI mounts `app`."""

from __future__ import annotations

import typer

from relay import db
from relay.triage import backfill, digest, followups, graph

app = typer.Typer(help="Triage: decide ignore / notify / draft reply / draft follow-up.")

EmailOption = typer.Option(..., "--email", help="Account email address.")


@app.command()
def run(
    email: str = EmailOption,
    days: int = typer.Option(7, "--days", help="Look back this many days."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Decide but do not log."),
) -> None:
    """Triage untriaged inbound messages. Calls the model for anything the rules skip."""
    with db.connect() as conn:
        decisions = graph.triage_pending(conn, email, since_days=days, dry_run=dry_run)
    for d in decisions:
        by = (d.model or "?").removeprefix("rule:")
        typer.echo(f"{d.label:<14} {by:<22} {d.reason}")
    suffix = " (dry run, nothing logged)" if dry_run else ""
    typer.echo(f"{len(decisions)} message(s) triaged{suffix}")


@app.command("followups")
def followups_cmd(
    email: str = EmailOption,
    silence_days: int = typer.Option(7, "--silence-days"),
    dry_run: bool = typer.Option(False, "--dry-run"),
) -> None:
    """Find threads where the user spoke last and nobody has answered."""
    with db.connect() as conn:
        found = followups.find_followup_candidates(
            conn, email, silence_days=silence_days, dry_run=dry_run
        )
    for c in found:
        state = "already logged" if c.already_recorded else ("dry run" if dry_run else "logged")
        typer.echo(f"{c.days_silent:>3}d silent  {c.subject or '(no subject)'}  [{state}]")
    typer.echo(f"{len(found)} follow-up candidate(s)")


@app.command("eval")
def eval_cmd(
    email: str = EmailOption,
    limit: int | None = typer.Option(None, "--limit", help="Evaluate at most N messages."),
) -> None:
    """Score triage against history (nothing is logged). Messages the rules do not
    decide are sent to the model, which costs API credits."""
    with db.connect() as conn:
        report = backfill.evaluate(conn, email, limit=limit)
    typer.echo(report.as_text())


@app.command("digest")
def digest_cmd(
    email: str = EmailOption,
    days: int = typer.Option(1, "--days"),
) -> None:
    """List what triage skipped recently, so wrong skips can be spotted."""
    with db.connect() as conn:
        typer.echo(digest.skipped_digest(conn, email, days=days))


@app.command()
def misses(email: str = EmailOption) -> None:
    """Log skipped messages the user replied to by hand."""
    with db.connect() as conn:
        count = digest.detect_misses(conn, email)
    typer.echo(f"{count} new miss(es) logged")
