"""`relay evals ...` sub-app. The main CLI mounts `app`."""

from __future__ import annotations

import typer

from relay import db
from relay.evals import outcomes, scoring

app = typer.Typer(help="Evals: link outcomes to decisions and score drafts by results.")

EmailOption = typer.Option(None, "--email", help="Limit to one account email address.")


@app.command()
def link(
    email: str | None = EmailOption,
    dry_run: bool = typer.Option(False, "--dry-run", help="Report what would be logged."),
) -> None:
    """Record replied / meeting_booked / no_reply outcomes for sent drafts."""
    with db.connect() as conn:
        report = outcomes.link_outcomes(conn, email, dry_run=dry_run)
    typer.echo(report.as_text())


@app.command()
def summary(email: str | None = EmailOption) -> None:
    """Reply rates by decision label, edit category and prompt version."""
    with db.connect() as conn:
        rows = scoring.decision_outcomes(conn, email)
    typer.echo(scoring.outcome_summary(rows))
