"""`relay people ...` commands: resolve people, refresh and show their memory pages."""

from __future__ import annotations

from typing import Annotated

import typer

from relay import db, repo
from relay.drafting.model import DraftModelError
from relay.people import memory
from relay.people.resolve import resolve_people, resolve_person

app = typer.Typer(
    help="People: resolve addresses into people, keep a memory page per person.",
    no_args_is_help=True,
)


def make_person_model() -> memory.PersonModel:
    """The Haiku model used by `refresh`. A seam so tests can inject a stub."""
    return memory.AnthropicPersonModel()


@app.command("resolve")
def resolve_command(
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Report what would change; write nothing.")
    ] = False,
) -> None:
    """Build or extend people and their addresses from every message and meeting."""
    with db.connect() as conn:
        report = resolve_people(conn, dry_run=dry_run)
    typer.echo(report.as_text())


@app.command("refresh")
def refresh_command(
    email: Annotated[str | None, typer.Option("--email", help="Refresh one person.")] = None,
    stale_only: Annotated[
        bool,
        typer.Option("--stale-only", help="Only people with no page or newer mail / meetings."),
    ] = False,
    limit: Annotated[int | None, typer.Option("--limit", min=1, help="Max people.")] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="List who would be refreshed; no model call.")
    ] = False,
) -> None:
    """Write a new memory page version per person. Calls Haiku once per person."""
    with db.connect() as conn:
        if email:
            person = resolve_person(conn, email)
            if person is None or person.id is None:
                typer.echo(f"no person for {email}: run `relay people resolve` first", err=True)
                raise typer.Exit(1)
            ids = [person.id]
        elif stale_only:
            ids = memory.stale_people(conn)
        else:
            ids = memory.eligible_people(conn)
        if limit is not None:
            ids = ids[:limit]
        if dry_run:
            typer.echo(f"would refresh={len(ids)} (dry run, no model call, nothing written)")
            return
        model = make_person_model()
        refreshed = errors = 0
        for person_id in ids:
            try:
                version = memory.refresh_person(conn, person_id, model=model)
            except DraftModelError as exc:
                errors += 1
                typer.echo(f"  {person_id} failed: {exc}", err=True)
                continue
            refreshed += 1
            typer.echo(f"  {person_id} -> version {version}")
    typer.echo(f"refreshed={refreshed} errors={errors}")
    if errors:
        raise typer.Exit(1)


@app.command("show")
def show_command(
    address: Annotated[str, typer.Argument(help="Any address of the person.")],
) -> None:
    """Print the latest memory page of the person this address belongs to."""
    with db.connect() as conn:
        person = resolve_person(conn, address)
        if person is None or person.id is None:
            typer.echo(f"no person for {address}", err=True)
            raise typer.Exit(1)
        page = repo.latest_person_memory(conn, person.id)
    if page is None:
        typer.echo(
            f"no page yet for {person.name or address}: run `relay people refresh`", err=True
        )
        raise typer.Exit(1)
    typer.echo(page.page_md)
