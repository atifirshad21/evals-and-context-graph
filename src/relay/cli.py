"""`relay` command line interface."""

from __future__ import annotations

import typer
from psycopg import sql

from relay import db
from relay.dashboard.cli import app as dashboard_app
from relay.drafting.cli import app as draft_app
from relay.evals.cli import app as evals_app
from relay.gmail.cli import app as gmail_app
from relay.granola.cli import app as granola_app
from relay.graph.cli import app as graph_app
from relay.people.cli import app as people_app
from relay.triage.cli import app as triage_app
from relay.watch import app as watch_app

app = typer.Typer(help="Relay: email triage and drafting with an append-only context graph.")
app.add_typer(gmail_app, name="gmail", help="Gmail accounts and sync.")
app.add_typer(triage_app, name="triage", help="Triage inbound mail, detect silences, evaluate.")
app.add_typer(granola_app, name="granola", help="Import Granola meeting notes.")
app.add_typer(people_app, name="people", help="Resolve people and keep a memory page per person.")
app.add_typer(draft_app, name="draft", help="Draft replies and follow-ups with human review.")
app.add_typer(evals_app, name="evals", help="Link decisions to outcomes and score them.")
app.add_typer(
    graph_app, name="graph", help="Link threads about the same application or conversation."
)
app.add_typer(dashboard_app, name="dashboard", help="Build or serve the eval dashboard.")
app.add_typer(
    watch_app,
    name="watch",
    help="Keep the system live: sync, triage, submit drafts to Agent Inbox, link outcomes.",
)


@app.command()
def migrate() -> None:
    """Apply pending SQL migrations from migrations/."""
    applied = db.migrate()
    if applied:
        for version in applied:
            typer.echo(f"applied {version}")
    else:
        typer.echo("already up to date")


@app.command("db-check")
def db_check() -> None:
    """Print migration status and row counts for every table."""
    with db.connect() as conn:
        done = db.applied_versions(conn)
        typer.echo("migrations:")
        for path in db.migration_files():
            mark = "applied" if path.stem in done else "PENDING"
            typer.echo(f"  {path.stem}  {mark}")

        tables = [
            r[0]
            for r in conn.execute(
                "select table_name from information_schema.tables "
                "where table_schema = 'public' and table_type = 'BASE TABLE' "
                "order by table_name"
            ).fetchall()
        ]
        typer.echo("row counts:")
        for table in tables:
            row = conn.execute(
                sql.SQL("select count(*) from {}").format(sql.Identifier(table))
            ).fetchone()
            typer.echo(f"  {table:<20} {row[0] if row else 0}")


if __name__ == "__main__":
    app()
