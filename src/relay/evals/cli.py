"""`relay evals ...` sub-app. The main CLI mounts `app`."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from relay import db
from relay.evals import outcomes, scoring
from relay.evals import replay as replay_mod

app = typer.Typer(help="Evals: link outcomes to decisions and score drafts by results.")

EmailOption = typer.Option(None, "--email", help="Limit to one account email address.")
EFFORTS = ("low", "medium", "high")
SOURCES = ("backfill", "inbox")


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


@app.command("replay")
def replay_cmd(
    prompt_version: str = typer.Option(
        ..., "--prompt-version", help="Name for this candidate, e.g. draft-v2."
    ),
    system_prompt_file: Annotated[
        Path | None,
        typer.Option(
            "--system-prompt-file",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Text file with the candidate system prompt. Default: the current prompt.",
        ),
    ] = None,
    model: str | None = typer.Option(None, "--model", help="Candidate draft model name."),
    effort: str | None = typer.Option(
        None, "--effort", help="Candidate effort: low, medium or high."
    ),
    email: str | None = EmailOption,
    limit: int = typer.Option(50, "--limit", min=1, help="Most decisions to replay."),
    source: str | None = typer.Option(
        None, "--source", help="Only decisions from this source: backfill or inbox."
    ),
    out: Annotated[
        Path | None, typer.Option("--out", help="Also write the report as JSON here.")
    ] = None,
) -> None:
    """Redraft past decisions with a candidate prompt/model and compare to the human's text.

    Calls the draft model once per case, plus the judge for each draft that is not
    near-identical to the human's text. Both cost credits; start with a small --limit.
    Nothing is written to the decision log.
    """
    if effort is not None and effort not in EFFORTS:
        raise typer.BadParameter(f"must be one of {', '.join(EFFORTS)}", param_hint="--effort")
    if source is not None and source not in SOURCES:
        raise typer.BadParameter(f"must be one of {', '.join(SOURCES)}", param_hint="--source")
    system_prompt = system_prompt_file.read_text() if system_prompt_file else None
    if system_prompt is not None and not system_prompt.strip():
        raise typer.BadParameter("file is empty", param_hint="--system-prompt-file")
    candidate = replay_mod.Candidate(
        prompt_version=prompt_version,
        system_prompt=system_prompt,
        model_name=model,
        effort=effort,
    )
    with db.connect() as conn:
        report = replay_mod.replay(
            conn, candidate=candidate, account_email=email, limit=limit, source=source
        )
    typer.echo(report.as_text())
    if out is not None:
        typer.echo(f"report written to {report.write_json(out)}")
