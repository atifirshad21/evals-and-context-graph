"""`relay granola ...` commands. Mounted into the main CLI by the orchestrator."""

from __future__ import annotations

from datetime import UTC
from pathlib import Path
from typing import Annotated

import typer

from relay import db
from relay.granola import csv_import, facts, mcp_import

app = typer.Typer(
    help="Granola ingestion: import the CSV or saved MCP output, extract facts.",
    no_args_is_help=True,
)


def _print_report(report: csv_import.ImportReport) -> None:
    typer.echo("columns: " + ", ".join(f"{k}={v or '-'}" for k, v in report.mapping.items()))
    verb = "would import" if report.dry_run else "imported"
    typer.echo(
        f"rows={report.rows} {verb}={report.imported} skipped={report.skipped} "
        f"errors={len(report.errors)}" + (" (dry run, nothing written)" if report.dry_run else "")
    )
    for note in report.notes:
        typer.echo(f"note: {note}")
    for row, reason in report.skipped_reasons:
        typer.echo(f"  row {row} skipped: {reason}")
    for row, message in report.errors:
        typer.echo(f"  row {row} failed: {message}", err=True)


@app.command("import-csv")
def import_csv_command(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Parse and report only.")] = False,
) -> None:
    """Import a Granola CSV export (Profile > Generate CSV) into meetings."""
    with db.connect() as conn:
        try:
            report = csv_import.import_csv(conn, path, dry_run=dry_run)
        except csv_import.ColumnMappingError as exc:
            typer.echo(f"cannot import {path}: {exc}", err=True)
            raise typer.Exit(1) from exc
    _print_report(report)
    if report.errors:
        raise typer.Exit(1)


def make_facts_model() -> facts.FactsModel:
    """The Haiku model used by `extract`. A seam so tests can inject a stub."""
    return facts.AnthropicFactsModel()


@app.command("import-mcp")
def import_mcp_command(
    paths: Annotated[list[Path], typer.Argument(exists=True, dir_okay=False, readable=True)],
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Parse and report only.")] = False,
) -> None:
    """Import meetings from saved Granola MCP output (the Claude desktop connector)."""
    with db.connect() as conn:
        report = mcp_import.import_mcp(conn, list(paths), dry_run=dry_run)
    verb = "would import" if report.dry_run else "imported"
    typer.echo(
        f"meetings={report.meetings} {verb}={report.imported} skipped={report.skipped} "
        f"errors={len(report.errors)}" + (" (dry run, nothing written)" if report.dry_run else "")
    )
    for label, reason in report.skipped_reasons:
        typer.echo(f"  {label} skipped: {reason}")
    for label, message in report.errors:
        typer.echo(f"  {label} failed: {message}", err=True)
    if report.errors:
        raise typer.Exit(1)


@app.command("extract")
def extract_command(
    all_meetings: Annotated[
        bool, typer.Option("--all", help="Re-extract meetings that already have facts.")
    ] = False,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Count what would be extracted; no model call.")
    ] = False,
    limit: Annotated[int | None, typer.Option("--limit", min=1, help="Max meetings.")] = None,
) -> None:
    """Extract decisions, commitments and open questions from meeting notes with Haiku."""
    with db.connect() as conn:
        model = None if dry_run else make_facts_model()
        report = facts.extract_facts(
            conn, model, all_meetings=all_meetings, dry_run=dry_run, limit=limit
        )
    if report.dry_run:
        typer.echo(
            f"would extract={report.candidates} skipped_existing={report.skipped_existing} "
            "(dry run, nothing written)"
        )
    else:
        typer.echo(
            f"extracted={report.extracted} facts={report.facts} "
            f"skipped_existing={report.skipped_existing} errors={len(report.errors)}"
        )
    for meeting_id, message in report.errors:
        typer.echo(f"  meeting {meeting_id} failed: {message}", err=True)
    if report.errors:
        raise typer.Exit(1)


@app.command("list")
def list_command(
    limit: Annotated[int, typer.Option("--limit", "-n", min=1, help="Max meetings.")] = 20,
) -> None:
    """Show stored Granola meetings: date, title, participant count."""
    with db.connect() as conn:
        rows = conn.execute(
            """
            select meeting_at, title, coalesce(cardinality(participant_emails), 0)
            from meetings where source = 'granola'
            order by meeting_at desc nulls last, id limit %s
            """,
            (limit,),
        ).fetchall()
    if not rows:
        typer.echo("no granola meetings")
        return
    for meeting_at, title, count in rows:
        stamp = meeting_at.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC") if meeting_at else None
        when = stamp or "unknown date"
        typer.echo(f"{when}  {title or '(untitled)'}  participants={count}")
