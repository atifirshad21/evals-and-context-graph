"""`relay graph ...` commands: build the graph, look at one organization, count what is there."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime
from typing import Annotated

import psycopg
import typer

from relay import db
from relay.graph import decisions as decision_graph
from relay.graph import link, orgs
from relay.graph.store import Node, current_edges

app = typer.Typer(
    help="Graph: link threads about the same application or conversation.",
    no_args_is_help=True,
)


def make_opportunity_model() -> link.OpportunityModel:
    """The Haiku model used by `build` for threads whose role is unclear. A seam so tests can
    inject a stub; the client is built on first use, so no key is needed until a call."""
    return link.AnthropicOpportunityModel()


@app.command("build")
def build_command(
    email: Annotated[str | None, typer.Option("--email", help="Only this mailbox.")] = None,
    since_days: Annotated[
        int, typer.Option("--since-days", min=1, help="Threads with mail in this many days.")
    ] = 180,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Report what would be linked; write nothing.")
    ] = False,
    relink: Annotated[
        bool,
        typer.Option(
            "--relink",
            help="Decide every candidate thread afresh and retract links and closures that no "
            "longer hold (after a rule change).",
        ),
    ] = False,
    no_model: Annotated[
        bool,
        typer.Option(
            "--no-model", help="Never call the model: unclear roles fall back to general."
        ),
    ] = False,
) -> None:
    """Link threads to organizations and opportunities, and record rejections."""
    model = None if no_model else make_opportunity_model()

    def progress(name: str, done: int, total: int) -> None:
        typer.echo(f"{name}: {done}/{total} threads", err=True)

    with db.connect() as conn:
        report = link.build(
            conn,
            account_email=email,
            since_days=since_days,
            dry_run=dry_run,
            model=model,
            progress=progress,
            relink=relink,
        )
    typer.echo(report.as_text())


def _find_orgs(conn: psycopg.Connection, company: str | None, thread: str | None) -> list[Node]:
    all_orgs, _ = link.live_graph(conn)  # orphans (left by a relink) are hidden
    if company:
        key = orgs.org_key(company)
        needle = company.strip().lower()
        return [n for n in all_orgs if n.key == key or needle in n.label.lower()]
    ids = set()
    for (tid,) in conn.execute(
        "select id from threads where subject ilike %s", (f"%{thread}%",)
    ).fetchall():
        opportunity = link.opportunity_for_thread(conn, tid)
        if opportunity is not None and opportunity.org_id is not None:
            ids.add(opportunity.org_id)
    return [n for n in all_orgs if n.id in ids]


def _status_text(status: link.OppStatus) -> str:
    if status.closed_by is not None:
        when = status.closed_by.sent_at.strftime("%Y-%m-%d") if status.closed_by.sent_at else "?"
        return f'closed {when}: "{status.closed_by.matched}"'
    return "reopened by a later message" if status.reopened else "open"


def show_org(conn: psycopg.Connection, org: Node) -> list[str]:
    """The neighbourhood of one organization as lines (no message bodies)."""
    lines = [f"{org.label}  [{org.key}]"]
    domains = link.org_domains(conn, org.id)
    lines.append("  domains: " + (", ".join(domains) if domains else "none"))
    for opp in link.org_opportunities(conn, org.id):
        status = link.opportunity_status(conn, opp.id)
        lines.append(f"  {opp.kind}: {opp.label}  ({_status_text(status)})")
        thread_ids = link.opportunity_threads(conn, opp.id)
        rows = conn.execute(
            """
            select t.subject, a.email, (
                select max(m.sent_at) from messages m where m.thread_id = t.id
            ) as last
            from threads t join accounts a on a.id = t.account_id
            where t.id = any(%s)
            order by last nulls last, t.id
            """,
            (thread_ids,),
        ).fetchall()
        for subject, account, last in rows:
            when = last.strftime("%Y-%m-%d") if last else "????-??-??"
            lines.append(f"    {when}  {account}  {subject or '(no subject)'}")
    people = conn.execute(
        """
        select distinct p.name, coalesce(
            p.primary_email, (select min(pe.email) from person_emails pe where pe.person_id = p.id)
        )
        from people p
        where p.id = any(%s)
        order by p.name nulls last
        """,
        ([e.src_id for e in current_edges(conn, dst=("organization", org.id), rel="WORKS_AT")],),
    ).fetchall()
    lines.append("  people: " + ("; ".join(f"{n or '?'} <{e}>" for n, e in people) or "none"))
    return lines


@app.command("show")
def show_command(
    company: Annotated[str | None, typer.Option("--company", help="Organization name.")] = None,
    thread: Annotated[
        str | None, typer.Option("--thread", help="Part of a thread subject.")
    ] = None,
) -> None:
    """Print an organization, its opportunities and their threads, and the people at it."""
    if bool(company) == bool(thread):
        typer.echo("give exactly one of --company or --thread", err=True)
        raise typer.Exit(2)
    with db.connect() as conn:
        found = _find_orgs(conn, company, thread)
        if not found:
            typer.echo("nothing in the graph matches", err=True)
            raise typer.Exit(1)
        for org in found:
            typer.echo("\n".join(show_org(conn, org)))


def stats_lines(conn: psycopg.Connection) -> list[str]:
    org_nodes, opp_nodes = link.live_graph(conn)
    by_kind: dict[str, int] = {}
    open_count = closed_count = 0
    for node in opp_nodes:
        kind = (node.attrs or {}).get("kind") or node.key.split("|")[1]
        by_kind[kind] = by_kind.get(kind, 0) + 1
        if link.opportunity_status(conn, node.id).open:
            open_count += 1
        else:
            closed_count += 1
    edges = {
        rel: len(current_edges(conn, rel=rel)) for rel in ("ABOUT", "AT", "WORKS_AT", "CLOSES")
    }
    multi = sum(1 for org in org_nodes if len(link.org_opportunities(conn, org.id)) > 1)
    kinds = ", ".join(f"{k} {v}" for k, v in sorted(by_kind.items())) or "none"
    return [
        f"organizations: {len(org_nodes)} ({multi} with more than one opportunity)",
        f"opportunities: {len(opp_nodes)} ({kinds}); open {open_count}, closed {closed_count}",
        "edges: " + ", ".join(f"{rel} {n}" for rel, n in edges.items()),
        f"threads linked: {edges['ABOUT']}",
    ]


@app.command("stats")
def stats_command() -> None:
    """Count organizations, opportunities (open and closed) and edges."""
    with db.connect() as conn:
        typer.echo("\n".join(stats_lines(conn)))


def _parse_as_of(value: str | None) -> datetime | None:
    if value is None:
        return None
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        typer.echo(f"--as-of is not an ISO date or time: {value}", err=True)
        raise typer.Exit(2) from None
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def decision_line(node: decision_graph.DecisionNode) -> str:
    where = node.org_label or node.opportunity_label or "-"
    if node.org_label and node.opportunity_label:
        where = f"{node.org_label} / {node.opportunity_label}"
    outcome = node.outcome.kind if node.outcome else "-"
    return (
        f"{node.decided_at:%Y-%m-%d}  {where[:40]:<40}  {node.kind:<8}  "
        f"{node.situation.counterpart_group or '-':<14}  {node.label:<7}  "
        f"{node.edit_category or '-':<15}  {outcome}"
    )


def decision_stats_lines(nodes: list[decision_graph.DecisionNode], elapsed: float) -> list[str]:
    by_outcome = Counter(n.outcome.kind if n.outcome else "none" for n in nodes)
    kinds = ", ".join(f"{k} {v}" for k, v in sorted(by_outcome.items())) or "none"
    by_reply = sum(1 for n in nodes if n.outcome and n.outcome.via == "reply")
    by_window = sum(1 for n in nodes if n.outcome and n.outcome.via == "window")
    linked = sum(1 for n in nodes if n.opportunity_id is not None)
    return [
        f"decisions: {len(nodes)}",
        f"outcomes: {kinds}",
        f"replied relabelled rejected: {by_reply} (plus {by_window} rejected within 14 days "
        "of the decision through the opportunity)",
        f"linked to an opportunity: {linked}",
        f"elapsed: {elapsed:.1f} s",
    ]


@app.command("decisions")
def decisions_command(
    email: Annotated[str | None, typer.Option("--email", help="Only this mailbox.")] = None,
    as_of: Annotated[
        str | None,
        typer.Option("--as-of", help="ISO time: only decisions and outcomes known by then."),
    ] = None,
    limit: Annotated[
        int | None, typer.Option("--limit", min=1, help="Only the newest N decisions.")
    ] = None,
    stats: Annotated[
        bool, typer.Option("--stats", help="Count by outcome instead of listing nodes.")
    ] = False,
) -> None:
    """List decisions as graph nodes (read only): date, opportunity, kind, group, label,
    edit category and outcome, newest first."""
    moment = _parse_as_of(as_of)
    with db.connect() as conn:
        nodes, elapsed = decision_graph.timed_decision_nodes(
            conn, as_of=moment, account_email=email, limit=limit
        )
    if stats:
        typer.echo("\n".join(decision_stats_lines(nodes, elapsed)))
        return
    for node in nodes:
        typer.echo(decision_line(node))
