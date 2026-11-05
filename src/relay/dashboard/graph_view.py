"""The context graph as JSON for the dashboard's /graph page.

Built only from the live graph (orphans left by a relink are hidden, exactly as `relay graph
show` and `stats` do) and reusing their status rules: `link.opportunity_status` decides open or
closed, `link.org_domains` the domains. The payload carries thread subjects and people's names
(the page is local only) but never a message body and never a full email address.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import psycopg

from relay.graph import link, orgs
from relay.graph.store import Edge, Node, current_edges, nodes_of_kind
from relay.triage.closed import Closure
from relay.triage.context import normalize_email, not_draft_sql, not_reaction_sql

SUBJECT_CHARS = 70
NO_SUBJECT = "(no subject)"
EMAIL = re.compile(r"[\w.+'-]+@[\w-]+(?:\.[\w-]+)+")
REDACTED = "[address]"


def _clean(text: str | None) -> str:
    return EMAIL.sub(REDACTED, text or "").strip()


def _subject_label(subject: str | None) -> str:
    text = _clean(subject) or NO_SUBJECT
    return text if len(text) <= SUBJECT_CHARS else text[: SUBJECT_CHARS - 1].rstrip() + "…"


def account_tag(email: str) -> str:
    """The short name of a mailbox: the trailing digits of the local part (`name0710` -> `0710`),
    or the local part itself when it has none. Never the domain."""
    local = email.partition("@")[0]
    match = re.search(r"\d+$", local)
    return match.group(0) if match else local


def _iso(moment: datetime | None) -> str | None:
    return moment.astimezone(UTC).isoformat(timespec="seconds") if moment else None


def _day(moment: datetime | None) -> str | None:
    return moment.astimezone(UTC).date().isoformat() if moment else None


def _thread_rows(conn: psycopg.Connection, ids: list[UUID]) -> dict[UUID, dict[str, Any]]:
    if not ids:
        return {}
    rows = conn.execute(
        f"""
        select t.id, t.subject, a.email,
               (select min(m.sent_at) from messages m
                 where m.thread_id = t.id and {not_draft_sql("m")}),
               last.sent_at, last.direction,
               exists (select 1 from drafts d where d.thread_id = t.id)
        from threads t
        join accounts a on a.id = t.account_id
        left join lateral (
            select m.sent_at, m.direction from messages m
            where m.thread_id = t.id and {not_draft_sql("m")} and {not_reaction_sql("m")}
            order by m.sent_at desc nulls last, m.id desc
            limit 1
        ) last on true
        where t.id = any(%s)
        """,
        (ids,),
    ).fetchall()
    return {
        r[0]: {
            "id": str(r[0]),
            "type": "thread",
            "label": _subject_label(r[1]),
            "account": account_tag(r[2]),
            "first_at": _iso(r[3]),
            "last_at": _iso(r[4]),
            "last_direction": r[5],
            "has_draft": bool(r[6]),
        }
        for r in rows
    }


def _people_rows(conn: psycopg.Connection, ids: list[UUID]) -> dict[UUID, str]:
    if not ids:
        return {}
    rows = conn.execute(
        """
        select p.id, p.name, (select min(pe.email) from person_emails pe where pe.person_id = p.id)
        from people p where p.id = any(%s)
        """,
        (ids,),
    ).fetchall()
    out = {}
    for pid, name, email in rows:
        label = _clean(name) or (email or "").partition("@")[0] or "?"
        out[pid] = label
    return out


def _matches(org: Node, domains: list[str], needle: str) -> bool:
    return needle in org.label.lower() or any(needle in d.lower() for d in domains)


def _latest(edges: list[Edge]) -> dict[UUID, Edge]:
    """One edge per source, the newest (an opportunity has one AT edge)."""
    out: dict[UUID, Edge] = {}
    for edge in edges:
        out[edge.src_id] = edge
    return out


def _bulk_status_and_domains(
    conn: psycopg.Connection, about: list[Edge]
) -> tuple[dict[UUID, link.OppStatus], dict[UUID, list[str]]]:
    """Every opportunity's status and every organization's domains from a fixed handful of
    queries. Same rules as `link.opportunity_status` and `link.org_domains` (a test pins the
    two together); those issue a round trip per node, which over the Supabase pooler made the
    page take 90 s for 330 nodes."""
    threads_of: dict[UUID, list[UUID]] = {}
    for e in about:
        threads_of.setdefault(e.dst_id, []).append(e.src_id)
    closes = current_edges(conn, rel="CLOSES")
    at = {e.src_id: e.dst_id for e in current_edges(conn, rel="AT")}
    opp_by_key = {n.key: n for n in nodes_of_kind(conn, "opportunity")}
    org_nodes = {n.id: n for n in nodes_of_kind(conn, "organization")}

    thread_ids = list({e.src_id for e in about})
    last_any: dict[UUID, datetime | None] = {}
    last_inbound: dict[UUID, datetime | None] = {}
    senders: dict[UUID, list[str]] = {}
    if thread_ids:
        for tid, any_at, inbound_at, froms in conn.execute(
            f"""
            select m.thread_id,
                   max(m.sent_at) filter (where {not_draft_sql("m")}),
                   max(m.sent_at) filter (where m.direction = 'inbound' and {not_draft_sql("m")}),
                   array_agg(distinct m.from_email)
                       filter (where m.direction = 'inbound' and m.from_email is not null)
            from messages m where m.thread_id = any(%s) group by m.thread_id
            """,
            (thread_ids,),
        ).fetchall():
            last_any[tid], last_inbound[tid], senders[tid] = any_at, inbound_at, froms or []
    message_ids = list({e.src_id for e in closes})
    msg_thread = (
        dict(conn.execute("select id, thread_id from messages where id = any(%s)", (message_ids,)))
        if message_ids
        else {}
    )

    closing_of: dict[UUID, list[Edge]] = {}
    for e in closes:
        closing_of.setdefault(e.dst_id, []).append(e)

    def latest(values):
        values = [v for v in values if v is not None]
        return max(values) if values else None

    def own(opp_id: UUID) -> link.OppStatus:
        closing = closing_of.get(opp_id)
        if not closing:
            return link.OppStatus(open=True)
        last = max(closing, key=lambda e: (e.valid_from, e.created_at, e.id))
        newest_inbound = latest(last_inbound.get(t) for t in threads_of.get(opp_id, []))
        if newest_inbound is not None and newest_inbound > last.valid_from:
            return link.OppStatus(open=True, reopened=True)
        via = msg_thread.get(last.src_id)
        closure = Closure(
            message_id=last.src_id, sent_at=last.valid_from, matched=last.evidence or "",
            via_thread_id=via,
        )  # fmt: skip
        return link.OppStatus(open=False, closed_by=closure, closed_via_thread_id=via)

    statuses: dict[UUID, link.OppStatus] = {}
    for key, node in opp_by_key.items():
        status = own(node.id)
        general_key = link.general_application_key(key) if status.closed_by is None else None
        general = opp_by_key.get(general_key) if general_key else None
        if general is not None:
            umbrella = own(general.id)
            if umbrella.closed_by is not None:
                activity = latest(last_any.get(t) for t in threads_of.get(node.id, []))
                if activity is None or activity <= umbrella.closed_by.sent_at:
                    status = umbrella
        statuses[node.id] = status

    domains: dict[UUID, set[str]] = {
        org_id: set((n.attrs or {}).get("domains", [])) for org_id, n in org_nodes.items()
    }
    for opp_id, org_id in at.items():
        for tid in threads_of.get(opp_id, []):
            for sender in senders.get(tid, []):
                domain = normalize_email(sender).rpartition("@")[2]
                if domain and not orgs.is_mailer(domain) and not orgs.is_freemail(domain):
                    domains.setdefault(org_id, set()).add(orgs.registrable_domain(domain))
    return statuses, {k: sorted(v) for k, v in domains.items()}


def _letters(i: int) -> str:
    """0 -> A, 25 -> Z, 26 -> AA, 27 -> AB ..."""
    out = ""
    i += 1
    while i:
        i, rem = divmod(i - 1, 26)
        out = chr(65 + rem) + out
    return out


def redact_payload(payload: dict[str, Any], opp_keys: dict[str, str]) -> dict[str, Any]:
    """Replace every piece of real text in a payload with a stable placeholder. `opp_keys` maps
    an opportunity node id to its graph key (`org|kind|role`), used only to tell a general
    application from a role. Orgs are lettered in the order of their real labels, threads
    numbered by first message then id, so the output does not shuffle between loads. Ids are
    random UUIDs and stay. Everything not rewritten here is a number, a date, a status, a kind
    or a relation name."""
    nodes = payload["nodes"]
    orgs = sorted(
        (n for n in nodes if n["type"] == "organization"), key=lambda n: (n["label"], n["id"])
    )
    org_name = {n["id"]: f"Company {_letters(i)}" for i, n in enumerate(orgs)}
    org_of = {e["source"]: e["target"] for e in payload["edges"] if e["rel"] == "AT"}

    threads = sorted(
        (n for n in nodes if n["type"] == "thread"),
        key=lambda n: (n["first_at"] or "~", n["id"]),
    )
    thread_name = {n["id"]: f"Thread {i + 1}" for i, n in enumerate(threads)}
    inboxes = {a: f"Inbox {i + 1}" for i, a in enumerate(sorted({n["account"] for n in threads}))}

    opps = sorted(
        (n for n in nodes if n["type"] == "opportunity"),
        key=lambda n: (opp_keys.get(n["id"], ""), n["id"]),
    )
    roles: dict[str, int] = {}
    opp_name: dict[str, str] = {}
    for n in opps:
        company = org_name.get(org_of.get(n["id"], ""), "Company ?")
        if n["kind"] != link.KIND_APPLICATION:
            what = "conversation"
        elif opp_keys.get(n["id"], "").rpartition("|")[2] in ("", link.GENERAL):
            what = "application"
        else:
            roles[company] = roles.get(company, 0) + 1
            what = f"role {roles[company]}"
        opp_name[n["id"]] = f"{company} · {what}"

    people = sorted(
        (n for n in nodes if n["type"] == "person"), key=lambda n: (n["label"], n["id"])
    )
    person_name = {n["id"]: f"Person {i + 1}" for i, n in enumerate(people)}

    out_nodes = []
    for n in nodes:
        n = dict(n)
        if n["type"] == "organization":
            n["label"], n["domains"] = org_name[n["id"]], []
        elif n["type"] == "opportunity":
            n["label"] = opp_name[n["id"]]
            if n["closed_phrase"] is not None:
                n["closed_phrase"] = "rejection"
            if n["closed_via_subject"] is not None:
                n["closed_via_subject"] = "a rejection thread"
        elif n["type"] == "thread":
            n["label"], n["account"] = thread_name[n["id"]], inboxes[n["account"]]
        elif n["type"] == "person":
            n["label"] = person_name[n["id"]]
        out_nodes.append(n)
    out_edges = [
        {**e, "phrase": "rejection"} if e["rel"] == "CLOSES" else dict(e) for e in payload["edges"]
    ]
    return {**payload, "nodes": out_nodes, "edges": out_edges}


def graph_payload(
    conn: psycopg.Connection,
    *,
    company: str | None = None,
    include_people: bool = True,
    redact: bool = False,
) -> dict[str, Any]:
    """Nodes, edges and stats of the live graph, optionally narrowed to one organization's
    neighbourhood (`company`: case-insensitive substring of its label or a domain)."""
    org_nodes, opp_nodes = link.live_graph(conn)
    at = _latest(current_edges(conn, rel="AT"))
    about = [e for e in current_edges(conn, rel="ABOUT")]
    works_at = current_edges(conn, rel="WORKS_AT")

    all_statuses, all_domains = _bulk_status_and_domains(conn, about)
    domains = {org.id: all_domains.get(org.id, []) for org in org_nodes}
    needle = "" if redact else (company or "").strip().lower()  # redacted: no real-name search
    if needle:
        org_nodes = [o for o in org_nodes if _matches(o, domains[o.id], needle)]
    org_ids = {o.id for o in org_nodes}
    opp_nodes = [o for o in opp_nodes if o.id in at and at[o.id].dst_id in org_ids]
    opp_ids = {o.id for o in opp_nodes}

    about = [e for e in about if e.dst_id in opp_ids]
    threads_of: dict[UUID, list[UUID]] = {}
    for e in about:
        threads_of.setdefault(e.dst_id, []).append(e.src_id)

    statuses = {o.id: all_statuses[o.id] for o in opp_nodes}
    closing_threads = {
        s.closed_via_thread_id for s in statuses.values() if s.closed_via_thread_id is not None
    }
    thread_ids = list({e.src_id for e in about} | closing_threads)
    thread_info = _thread_rows(conn, thread_ids)

    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    for org in org_nodes:
        mine = [o for o in opp_nodes if at[o.id].dst_id == org.id]
        nodes.append(
            {
                "id": str(org.id),
                "type": "organization",
                "label": _clean(org.label),
                "domains": domains[org.id],
                "n_opportunities": len(mine),
                "n_closed": sum(1 for o in mine if not statuses[o.id].open),
            }
        )

    for opp in opp_nodes:
        attrs = opp.attrs or {}
        kind = attrs.get("kind") or opp.key.split("|")[1]
        status = statuses[opp.id]
        ts = [thread_info[t] for t in threads_of.get(opp.id, []) if t in thread_info]
        last = max((t["last_at"] for t in ts if t["last_at"]), default=None)
        node: dict[str, Any] = {
            "id": str(opp.id),
            "type": "opportunity",
            "label": _clean(opp.label)
            or ("General application" if kind == link.KIND_APPLICATION else "General conversation"),
            "kind": kind,
            "status": "open" if status.open else "closed",
            "closed_on": None,
            "closed_phrase": None,
            "closed_via_subject": None,
            "reopened": status.reopened,
            "n_threads": len(threads_of.get(opp.id, [])),
            "last_activity": last,
        }
        if status.closed_by is not None:
            node["closed_on"] = _day(status.closed_by.sent_at)
            node["closed_phrase"] = status.closed_by.matched
            via = status.closed_via_thread_id
            if via is not None and via not in threads_of.get(opp.id, []) and via in thread_info:
                node["closed_via_subject"] = thread_info[via]["label"]
            if via is not None and via in thread_info:
                edges.append(
                    {
                        "source": str(via),
                        "target": str(opp.id),
                        "rel": "CLOSES",
                        "phrase": status.closed_by.matched,
                    }
                )
        nodes.append(node)
        edges.append({"source": str(opp.id), "target": str(at[opp.id].dst_id), "rel": "AT"})

    for tid in thread_ids:
        if tid in thread_info:
            nodes.append(thread_info[tid])
    for e in about:
        if e.src_id in thread_info:
            edges.append({"source": str(e.src_id), "target": str(e.dst_id), "rel": "ABOUT"})

    n_people = 0
    if include_people:
        links = [e for e in works_at if e.dst_id in org_ids]
        labels = _people_rows(conn, list({e.src_id for e in links}))
        for pid, label in labels.items():
            nodes.append({"id": str(pid), "type": "person", "label": label})
        n_people = len(labels)
        for e in links:
            if e.src_id in labels:
                edges.append({"source": str(e.src_id), "target": str(e.dst_id), "rel": "WORKS_AT"})

    # Closing threads that are not linked to any opportunity are in `thread_info` and were added
    # above; stats count linked threads (those with an ABOUT edge) only.
    by_kind: dict[str, dict[str, int]] = {}
    for n in nodes:
        if n["type"] == "opportunity":
            by_kind.setdefault(n["kind"], {"open": 0, "closed": 0})[n["status"]] += 1
    stats = {
        "organizations": len(org_nodes),
        "opportunities": len(opp_nodes),
        "open": sum(k["open"] for k in by_kind.values()),
        "closed": sum(k["closed"] for k in by_kind.values()),
        "by_kind": by_kind,
        "threads": len({e.src_id for e in about}),
        "people": n_people,
        "closures": sum(1 for e in edges if e["rel"] == "CLOSES"),
    }
    payload = {
        "nodes": nodes,
        "edges": edges,
        "stats": stats,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    if redact:
        payload = redact_payload(payload, {str(o.id): o.key for o in opp_nodes})
    return payload
