"""Storage for the graph: nodes and edges, both append-only (migration 0016).

A node never changes. An edge's current state is its latest row per
(src_kind, src_id, rel, dst_kind, dst_id); a row with `active = false` retracts it.
`as_of` reads the graph as the mail knew it: only edges whose `valid_from` is at or before
it count (the rejection's `sent_at`, the thread's first message), not when the row was
written, so a graph built today can still be read as of an old draft.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

NodeRef = tuple[str, UUID]  # (kind, id)

_EDGE_COLUMNS = (
    "id, src_kind, src_id, rel, dst_kind, dst_id, valid_from, active, method, evidence, "
    "model, prompt_version, created_at"
)


@dataclass
class Node:
    id: UUID
    kind: str
    key: str
    label: str
    attrs: dict[str, Any]


@dataclass
class Edge:
    id: UUID
    src_kind: str
    src_id: UUID
    rel: str
    dst_kind: str
    dst_id: UUID
    valid_from: datetime
    active: bool
    method: str
    evidence: str | None
    model: str | None
    prompt_version: str | None
    created_at: datetime

    @property
    def src(self) -> NodeRef:
        return (self.src_kind, self.src_id)

    @property
    def dst(self) -> NodeRef:
        return (self.dst_kind, self.dst_id)


def upsert_node(
    conn: psycopg.Connection,
    kind: str,
    key: str,
    label: str,
    attrs: dict[str, Any] | None = None,
) -> UUID:
    """Insert the node, or return the id of the existing one with the same (kind, key).
    An existing node is never modified."""
    row = conn.execute(
        """
        insert into graph_nodes (kind, key, label, attrs) values (%s, %s, %s, %s)
        on conflict (kind, key) do nothing
        returning id
        """,
        (kind, key, label, Jsonb(attrs or {})),
    ).fetchone()
    if row is not None:
        return row[0]
    return conn.execute(
        "select id from graph_nodes where kind = %s and key = %s", (kind, key)
    ).fetchone()[0]


def get_node(conn: psycopg.Connection, node_id: UUID) -> Node | None:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("select id, kind, key, label, attrs from graph_nodes where id = %s", (node_id,))
        row = cur.fetchone()
    return Node(**row) if row else None


def find_node(conn: psycopg.Connection, kind: str, key: str) -> Node | None:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            "select id, kind, key, label, attrs from graph_nodes where kind = %s and key = %s",
            (kind, key),
        )
        row = cur.fetchone()
    return Node(**row) if row else None


def nodes_of_kind(conn: psycopg.Connection, kind: str) -> list[Node]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            "select id, kind, key, label, attrs from graph_nodes where kind = %s "
            "order by created_at, id",
            (kind,),
        )
        return [Node(**r) for r in cur.fetchall()]


def add_edge(
    conn: psycopg.Connection,
    src: NodeRef,
    rel: str,
    dst: NodeRef,
    *,
    valid_from: datetime,
    method: str = "rule",
    active: bool = True,
    evidence: str | None = None,
    model: str | None = None,
    prompt_version: str | None = None,
) -> UUID:
    """Append one edge row (no check against the current state: see `ensure_edge`)."""
    return conn.execute(
        """
        insert into graph_edges (src_kind, src_id, rel, dst_kind, dst_id, valid_from, active,
                                 method, evidence, model, prompt_version)
        values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        returning id
        """,
        (
            src[0], src[1], rel, dst[0], dst[1], valid_from, active, method, evidence, model,
            prompt_version,
        ),
    ).fetchone()[0]  # fmt: skip


def ensure_edge(
    conn: psycopg.Connection,
    src: NodeRef,
    rel: str,
    dst: NodeRef,
    *,
    valid_from: datetime,
    method: str = "rule",
    active: bool = True,
    evidence: str | None = None,
    model: str | None = None,
    prompt_version: str | None = None,
) -> bool:
    """Append the edge only when its current state differs: True when a row was written.
    This is what makes linking idempotent."""
    row = conn.execute(
        """
        select active from graph_edges
        where src_kind = %s and src_id = %s and rel = %s and dst_kind = %s and dst_id = %s
        order by created_at desc, id desc
        limit 1
        """,
        (src[0], src[1], rel, dst[0], dst[1]),
    ).fetchone()
    if (row is not None and row[0] == active) or (row is None and not active):
        return False
    add_edge(
        conn, src, rel, dst, valid_from=valid_from, method=method, active=active,
        evidence=evidence, model=model, prompt_version=prompt_version,
    )  # fmt: skip
    return True


def current_edges(
    conn: psycopg.Connection,
    *,
    src: NodeRef | None = None,
    dst: NodeRef | None = None,
    rel: str | None = None,
    as_of: datetime | None = None,
    touching: UUID | None = None,
    src_ids: Sequence[UUID] | None = None,
) -> list[Edge]:
    """The active edges matching the filters, latest row per edge wins, oldest `valid_from`
    first. With `as_of`, edges that became valid after it are ignored. `touching` matches
    edges that start or end at that node id; `src_ids` edges whose source is any of them."""
    where, params = ["true"], []
    if touching is not None:
        where.append("(src_id = %s or dst_id = %s)")
        params += [touching, touching]
    if src_ids is not None:
        where.append("src_id = any(%s)")
        params.append(list(src_ids))
    if src is not None:
        where.append("src_kind = %s and src_id = %s")
        params += [src[0], src[1]]
    if dst is not None:
        where.append("dst_kind = %s and dst_id = %s")
        params += [dst[0], dst[1]]
    if rel is not None:
        where.append("rel = %s")
        params.append(rel)
    if as_of is not None:
        where.append("valid_from <= %s")
        params.append(as_of)
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            f"""
            select * from (
                select distinct on (src_kind, src_id, rel, dst_kind, dst_id) {_EDGE_COLUMNS}
                from graph_edges
                where {" and ".join(where)}
                order by src_kind, src_id, rel, dst_kind, dst_id, created_at desc, id desc
            ) latest
            where active
            order by valid_from, created_at, id
            """,
            params,
        )
        return [Edge(**r) for r in cur.fetchall()]


def neighbours(
    conn: psycopg.Connection, node_id: UUID, *, as_of: datetime | None = None
) -> list[Edge]:
    """Every current edge that starts or ends at the node."""
    return current_edges(conn, touching=node_id, as_of=as_of)
