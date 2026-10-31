"""Graph tables: append-only, latest row wins, retraction, as_of."""

from __future__ import annotations

from uuid import uuid4

import psycopg
import pytest

from relay.graph.store import (
    add_edge,
    current_edges,
    ensure_edge,
    find_node,
    neighbours,
    upsert_node,
)
from test_drafting_support import day


def test_migration_creates_both_tables_with_rls(conn):
    rows = dict(
        conn.execute(
            "select relname, relrowsecurity from pg_class "
            "where relname in ('graph_nodes', 'graph_edges')"
        ).fetchall()
    )
    assert rows == {"graph_nodes": True, "graph_edges": True}


def test_nodes_are_append_only_and_unique_per_kind_and_key(conn):
    first = upsert_node(conn, "organization", "stuut", "Stuut", {"domains": ["stuut.co"]})
    again = upsert_node(conn, "organization", "stuut", "STUUT INC", {"domains": []})
    assert first == again  # the existing node is returned, not changed
    node = find_node(conn, "organization", "stuut")
    assert node.label == "Stuut" and node.attrs == {"domains": ["stuut.co"]}
    for statement in (
        "update graph_nodes set label = 'x'",
        "delete from graph_nodes",
        "truncate graph_nodes",
    ):
        with pytest.raises(psycopg.errors.RestrictViolation, match="append-only"):
            conn.execute(statement)
    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute("insert into graph_nodes (kind, key, label) values ('person', 'k', 'l')")


def test_edges_are_append_only(conn):
    add_edge(conn, ("thread", uuid4()), "ABOUT", ("opportunity", uuid4()), valid_from=day(0))
    for statement in (
        "update graph_edges set active = false",
        "delete from graph_edges",
        "truncate graph_edges",
    ):
        with pytest.raises(psycopg.errors.RestrictViolation, match="append-only"):
            conn.execute(statement)
    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute(
            "insert into graph_edges (src_kind, src_id, rel, dst_kind, dst_id, valid_from, method)"
            " values ('thread', gen_random_uuid(), 'LIKES', 'opportunity', gen_random_uuid(),"
            " now(), 'rule')"
        )


def test_latest_row_wins_and_inactive_retracts(conn):
    thread, opp = ("thread", uuid4()), ("opportunity", uuid4())
    add_edge(conn, thread, "ABOUT", opp, valid_from=day(0), evidence="first")
    add_edge(conn, thread, "ABOUT", opp, valid_from=day(0), evidence="second")
    (edge,) = current_edges(conn, src=thread, rel="ABOUT")
    assert edge.evidence == "second"  # one current edge, the newest row
    add_edge(conn, thread, "ABOUT", opp, valid_from=day(0), active=False)
    assert current_edges(conn, src=thread) == []
    add_edge(conn, thread, "ABOUT", opp, valid_from=day(0), evidence="back")
    assert [e.evidence for e in current_edges(conn, dst=opp)] == ["back"]
    count = conn.execute("select count(*) from graph_edges").fetchone()[0]
    assert count == 4  # nothing was edited or removed


def test_ensure_edge_writes_only_when_the_state_changes(conn):
    thread, opp = ("thread", uuid4()), ("opportunity", uuid4())
    assert ensure_edge(conn, thread, "ABOUT", opp, valid_from=day(0)) is True
    assert ensure_edge(conn, thread, "ABOUT", opp, valid_from=day(0)) is False
    assert ensure_edge(conn, thread, "ABOUT", opp, valid_from=day(0), active=False) is True
    assert ensure_edge(conn, thread, "ABOUT", opp, valid_from=day(0), active=False) is False
    other = ("opportunity", uuid4())
    assert ensure_edge(conn, thread, "ABOUT", other, valid_from=day(0), active=False) is False
    assert conn.execute("select count(*) from graph_edges").fetchone()[0] == 2


def test_as_of_ignores_edges_that_became_valid_later(conn):
    opp = ("opportunity", uuid4())
    early, late = ("message", uuid4()), ("message", uuid4())
    add_edge(conn, early, "CLOSES", opp, valid_from=day(2))
    add_edge(conn, late, "CLOSES", opp, valid_from=day(8))
    assert len(current_edges(conn, dst=opp, rel="CLOSES")) == 2
    assert [e.src for e in current_edges(conn, dst=opp, rel="CLOSES", as_of=day(5))] == [early]
    assert current_edges(conn, dst=opp, rel="CLOSES", as_of=day(1)) == []


def test_filters_and_neighbours(conn):
    org = ("organization", uuid4())
    opp = ("opportunity", uuid4())
    t1, t2 = ("thread", uuid4()), ("thread", uuid4())
    add_edge(conn, opp, "AT", org, valid_from=day(0))
    add_edge(conn, t1, "ABOUT", opp, valid_from=day(1))
    add_edge(conn, t2, "ABOUT", opp, valid_from=day(2))
    assert [e.rel for e in current_edges(conn, dst=org)] == ["AT"]
    assert {e.src_id for e in current_edges(conn, dst=opp, rel="ABOUT")} == {t1[1], t2[1]}
    assert {(e.rel, e.src_id) for e in neighbours(conn, opp[1])} == {
        ("AT", opp[1]),
        ("ABOUT", t1[1]),
        ("ABOUT", t2[1]),
    }
    assert len(current_edges(conn, src_ids=[t1[1], t2[1]])) == 2
