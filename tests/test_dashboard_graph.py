"""The /graph page and /graph.json: the payload, the routes, the local-only binding."""

import json
import re
import threading
import urllib.error
import urllib.request

import psycopg
import pytest

from graph_world import RAE, acme_world, vandelay_world
from relay.dashboard import cli as dashboard_cli
from relay.dashboard import graph_page
from relay.dashboard.graph_view import account_tag, graph_payload
from relay.db import run_migrations_on
from relay.graph import link
from relay.graph.link import build
from relay.graph.store import upsert_node
from test_drafting_support import day

EMAIL = re.compile(r"\S+@\S+\.\S+")


@pytest.fixture
def worlds(conn):
    w = acme_world(conn)
    vandelay_world(conn)
    pid = conn.execute("insert into people (name) values ('Rae Stone') returning id").fetchone()[0]
    conn.execute("insert into person_emails (email, person_id) values (%s, %s)", (RAE, pid))
    nameless = conn.execute("insert into people (name) values (null) returning id").fetchone()[0]
    conn.execute(
        "insert into person_emails (email, person_id) values ('hiring@vandelay.ai', %s)",
        (nameless,),
    )
    build(conn, now=day(20))
    return w


def by_type(payload, kind):
    return [n for n in payload["nodes"] if n["type"] == kind]


def by_label(payload, kind, label):
    (node,) = [n for n in by_type(payload, kind) if n["label"] == label]
    return node


def test_every_node_and_edge_type_is_present(worlds, conn):
    p = graph_payload(conn)
    assert {n["type"] for n in p["nodes"]} == {"organization", "opportunity", "thread", "person"}
    assert {e["rel"] for e in p["edges"]} == {"ABOUT", "AT", "WORKS_AT", "CLOSES"}
    assert sorted(n["label"] for n in by_type(p, "organization")) == ["Acme", "Vandelay AI"]
    assert len(by_type(p, "opportunity")) == 4 and len(by_type(p, "thread")) == 8
    ids = {n["id"] for n in p["nodes"]}
    assert all(e["source"] in ids and e["target"] in ids for e in p["edges"])
    assert len(ids) == len(p["nodes"])  # no id used twice
    acme = by_label(p, "organization", "Acme")
    assert acme["domains"] == ["acme.co"]
    assert (acme["n_opportunities"], acme["n_closed"]) == (1, 1)
    assert p["generated_at"]


def test_closes_is_drawn_from_the_thread_with_the_phrase(worlds, conn):
    p = graph_payload(conn)
    acme_opp = by_label(p, "opportunity", "Business Development Representative")
    (closes,) = [e for e in p["edges"] if e["rel"] == "CLOSES" and e["target"] == acme_opp["id"]]
    assert closes["source"] == str(worlds.t4.id)  # the thread that holds the rejection
    assert "decided not to move forward" in closes["phrase"]
    assert closes["source"] in {n["id"] for n in by_type(p, "thread")}
    assert all(n["type"] != "message" for n in p["nodes"])
    assert acme_opp["closed_phrase"] == closes["phrase"]
    assert acme_opp["closed_on"] == "2026-09-13"
    assert acme_opp["kind"] == "application" and acme_opp["n_threads"] == 4
    assert acme_opp["closed_via_subject"] is None  # the rejection is one of its own threads


def test_status_matches_opportunity_status(worlds, conn):
    p = graph_payload(conn)
    _, opps = link.live_graph(conn)
    assert len(opps) == len(by_type(p, "opportunity"))
    for node in opps:
        shown = next(n for n in p["nodes"] if n["id"] == str(node.id))
        status = link.opportunity_status(conn, node.id)
        assert shown["status"] == ("open" if status.open else "closed")
        if status.closed_by is not None:
            assert shown["closed_phrase"] == status.closed_by.matched
    assert by_label(p, "opportunity", "Expert Operations")["status"] == "open"
    assert by_label(p, "opportunity", "Research Program Associate")["status"] == "closed"
    s = p["stats"]
    assert (s["organizations"], s["opportunities"], s["open"], s["closed"]) == (2, 4, 2, 2)
    assert s["by_kind"] == {"application": {"open": 2, "closed": 2}}
    assert (s["threads"], s["closures"]) == (8, 2)


def test_thread_nodes_carry_account_dates_and_no_full_address(worlds, conn):
    p = graph_payload(conn)
    t3 = next(n for n in by_type(p, "thread") if n["id"] == str(worlds.t3.id))
    assert t3["label"] == "BDR (Hooli)" and t3["account"] == "2"
    assert t3["first_at"].startswith("2026-09-03") and t3["last_at"].startswith("2026-09-11")
    assert t3["last_direction"] == "outbound" and t3["has_draft"] is False
    assert {n["account"] for n in by_type(p, "thread")} == {"me", "2"}  # tags, never addresses
    assert account_tag("someone0710@example.test") == "0710"
    assert account_tag("someone21@example.test") == "21"


def test_no_body_text_and_no_email_addresses_in_the_payload(worlds, conn):
    p = graph_payload(conn)
    text = json.dumps(p)
    for body in ("Thursday works for me", "After review we", "send your availability"):
        assert body not in text
    assert "example.test" not in text  # not even the mailbox domain
    for n in by_type(p, "thread") + by_type(p, "person"):
        assert EMAIL.search(n["label"]) is None
    # The Acme subjects have no "@" at all; one Vandelay subject has " @ Vandelay AI", which is a
    # place, not an address, and stays.
    acme_threads = {str(t.id) for t in (worlds.t1, worlds.t2, worlds.t3, worlds.t4)}
    for n in by_type(p, "thread"):
        if n["id"] in acme_threads:
            assert "@" not in n["label"]
    for n in by_type(p, "person"):
        assert "@" not in n["label"]


def test_people_are_named_or_fall_back_to_the_local_part(worlds, conn):
    p = graph_payload(conn)
    assert sorted(n["label"] for n in by_type(p, "person")) == ["Rae Stone", "hiring"]
    assert p["stats"]["people"] == 2


def test_people_can_be_left_out(worlds, conn):
    p = graph_payload(conn, include_people=False)
    assert by_type(p, "person") == []
    assert all(e["rel"] != "WORKS_AT" for e in p["edges"])
    assert p["stats"]["people"] == 0 and len(by_type(p, "organization")) == 2


def test_subject_is_cut_to_70_characters_and_addresses_in_it_are_hidden(conn):
    acme_world(conn)
    long = "Acme - " + "Business Development Representative " * 4
    conn.execute("update threads set subject = %s where provider_thread_id = 'st-1'", (long,))
    conn.execute(
        "update threads set subject = 'Acme: write to rae@acme.co' "
        "where provider_thread_id = 'st-2'"
    )
    build(conn, now=day(20))
    labels = [n["label"] for n in graph_payload(conn)["nodes"] if n["type"] == "thread"]
    assert max(len(label) for label in labels) == 70 and any(x.endswith("…") for x in labels)
    assert "Acme: write to [address]" in labels


def test_company_filter_returns_only_that_neighbourhood(worlds, conn):
    p = graph_payload(conn, company="ACME")
    assert [n["label"] for n in by_type(p, "organization")] == ["Acme"]
    assert len(by_type(p, "opportunity")) == 1 and len(by_type(p, "thread")) == 4
    assert [n["label"] for n in by_type(p, "person")] == ["Rae Stone"]
    ids = {n["id"] for n in p["nodes"]}
    assert all(e["source"] in ids and e["target"] in ids for e in p["edges"])
    assert (p["stats"]["organizations"], p["stats"]["threads"]) == (1, 4)
    by_domain = graph_payload(conn, company="vandelay.ai")
    assert [n["label"] for n in by_type(by_domain, "organization")] == ["Vandelay AI"]
    assert graph_payload(conn, company="nobody")["nodes"] == []


def test_an_orphan_opportunity_is_hidden(worlds, conn):
    from relay.graph.store import ensure_edge

    org = upsert_node(conn, "organization", "ghostco", "Ghostco")
    opp = upsert_node(conn, "opportunity", "ghostco|application|general", "General application")
    ensure_edge(conn, ("opportunity", opp), "AT", ("organization", org), valid_from=day(1))
    p = graph_payload(conn)
    assert "Ghostco" not in {n["label"] for n in by_type(p, "organization")}
    assert len(by_type(p, "organization")) == 2 and len(by_type(p, "opportunity")) == 4
    assert str(opp) not in {n["id"] for n in p["nodes"]}


def test_a_rejection_in_another_thread_is_named_on_the_opportunity(conn):
    acme_world(conn)
    build(conn, now=day(20))
    # Retract the rejection thread's link: the closure now comes through a thread that is no
    # longer about the opportunity.
    opp = conn.execute("select id from graph_nodes where kind = 'opportunity'").fetchone()[0]
    t4 = conn.execute("select id from threads where provider_thread_id = 'st-4'").fetchone()[0]
    conn.execute(
        "insert into graph_edges (src_kind, src_id, rel, dst_kind, dst_id, valid_from, active, "
        "method) values ('thread', %s, 'ABOUT', 'opportunity', %s, now(), false, 'manual')",
        (t4, opp),
    )
    p = graph_payload(conn)
    node = by_type(p, "opportunity")[0]
    assert node["status"] == "closed"
    assert node["closed_via_subject"] == "Acme Application Update"
    assert [e["source"] for e in p["edges"] if e["rel"] == "CLOSES"] == [str(t4)]
    assert str(t4) in {n["id"] for n in p["nodes"]}  # the closing thread is still drawn


def test_an_empty_graph_gives_an_empty_payload(conn):
    p = graph_payload(conn)
    assert p["nodes"] == [] and p["edges"] == [] and p["stats"]["organizations"] == 0


# --- the page --------------------------------------------------------------------------------


def test_the_page_pins_cytoscape_and_fetches_the_json():
    html = graph_page.render_graph_page()
    assert html.startswith("<!doctype html>") and "<title>Context graph</title>" in html
    assert (
        '<script src="https://cdnjs.cloudflare.com/ajax/libs/cytoscape/3.30.2/cytoscape.min.js">'
        in html
    )
    assert '"/graph.json?"' in html and 'name: "cose"' in html
    assert "Local only. Shows names and thread subjects from your mail." in html
    for control in ('id="search"', 'id="people"', 'id="apps"', 'id="closed"', 'id="showall"'):
        assert control in html
    assert "prefers-color-scheme: dark" in html and "max-width: 800px" in html
    assert "innerHTML" not in html  # data is only ever set as text
    assert "__CSS__" not in html and "__JS__" not in html and "__NOTE__" not in html


# --- the routes ------------------------------------------------------------------------------


@pytest.fixture
def served(fresh_db, monkeypatch):
    conn, url = fresh_db
    run_migrations_on(conn)
    monkeypatch.setattr("relay.db.connect", lambda: psycopg.connect(url, autocommit=True))
    acme_world(conn)
    vandelay_world(conn)
    build(conn, now=day(20))
    server = dashboard_cli.make_server(0, 4)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def get(url, headers=None):
    request = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(request, timeout=20) as resp:
        return resp.status, resp.headers, resp.read().decode()


def test_graph_route_serves_the_page(served):
    status, headers, body = get(served + "/graph")
    assert status == 200 and headers["Content-Type"].startswith("text/html")
    assert headers["Cache-Control"] == "no-store"
    assert "cytoscape/3.30.2/cytoscape.min.js" in body and "/graph.json" in body
    _, _, home = get(served + "/")
    assert 'href="/graph"' in home


def test_graph_json_route_returns_the_payload_and_honours_the_query(served):
    status, headers, body = get(served + "/graph.json")
    assert status == 200 and headers["Content-Type"] == "application/json"
    data = json.loads(body)
    assert data["stats"]["organizations"] == 2 and len(data["nodes"]) > 10
    narrowed = json.loads(get(served + "/graph.json?company=vandelay&people=0")[2])
    assert [n["label"] for n in narrowed["nodes"] if n["type"] == "organization"] == ["Vandelay AI"]
    assert not [n for n in narrowed["nodes"] if n["type"] == "person"]
    with pytest.raises(urllib.error.HTTPError) as err:
        get(served + "/graph.jsonx")
    assert err.value.code == 404


def test_requests_for_another_host_name_are_refused(served):
    with pytest.raises(urllib.error.HTTPError) as err:
        get(served + "/graph.json", headers={"Host": "evil.example:8765"})
    assert err.value.code == 403
    assert get(served + "/graph.json", headers={"Host": "localhost:8765"})[0] == 200


def test_the_server_binds_to_loopback_only(fresh_db):
    server = dashboard_cli.make_server(0, 4)
    try:
        assert server.server_address[0] == "127.0.0.1"
        assert dashboard_cli.HOST == "127.0.0.1"
    finally:
        server.server_close()


def test_bulk_status_and_domains_agree_with_the_per_node_functions(conn):
    """The page batches the status rules; they must stay identical to `link.opportunity_status`
    and `link.org_domains`, which the follow-up check and `relay graph show` use."""
    from relay.dashboard.graph_view import _bulk_status_and_domains
    from relay.graph import link
    from relay.graph.store import current_edges

    acme_world(conn)
    vandelay_world(conn)
    link.build(conn, since_days=3650, model=None)
    statuses, domains = _bulk_status_and_domains(conn, current_edges(conn, rel="ABOUT"))
    orgs_, opps = link.live_graph(conn)
    assert opps, "the worlds produce opportunities"
    for opp in opps:
        assert statuses[opp.id] == link.opportunity_status(conn, opp.id), opp.label
    for org in orgs_:
        assert domains.get(org.id, []) == link.org_domains(conn, org.id), org.label


# --- redacted mode ---------------------------------------------------------------------------


def _real_strings(conn, plain):
    """Everything in the database that must not survive redaction."""
    words = {n["label"] for n in plain["nodes"]} | {
        d for n in plain["nodes"] for d in n.get("domains", [])
    }
    words |= {e["phrase"] for e in plain["edges"] if e.get("phrase")}
    words |= {n["closed_phrase"] for n in plain["nodes"] if n.get("closed_phrase")}
    words |= {r[0] for r in conn.execute("select subject from threads") if r[0]}
    words |= {r[0] for r in conn.execute("select name from people") if r[0]}
    for (addr,) in conn.execute("select email from accounts union select email from person_emails"):
        words |= {addr, addr.partition("@")[0], addr.partition("@")[2]}
    for (addr,) in conn.execute(
        "select distinct from_email from messages where from_email is not null"
    ):
        words |= {addr, addr.partition("@")[2]}
    return {w for w in words if w and len(w) > 2}


def test_redacted_payload_leaks_no_real_text(worlds, conn):
    plain = graph_payload(conn)
    red = graph_payload(conn, redact=True)
    text = json.dumps(red).lower()
    assert plain["edges"] and any(e.get("phrase") for e in plain["edges"])
    leaks = [w for w in _real_strings(conn, plain) if w.lower() in text]
    assert not leaks and "@" not in text
    # the structure is the plain one
    assert [n["id"] for n in red["nodes"]] == [n["id"] for n in plain["nodes"]]
    assert red["stats"] == plain["stats"]
    assert [(e["source"], e["target"], e["rel"]) for e in red["edges"]] == [
        (e["source"], e["target"], e["rel"]) for e in plain["edges"]
    ]


def test_redacted_labels_are_placeholders_in_a_stable_order(worlds, conn):
    red = graph_payload(conn, redact=True)
    org = {n["id"]: n["label"] for n in by_type(red, "organization")}
    assert sorted(org.values()) == ["Company A", "Company B"]
    plain = graph_payload(conn)
    real = {n["id"]: n["label"] for n in by_type(plain, "organization")}
    assert org[next(i for i, v in real.items() if v == "Vandelay AI")] == "Company B"
    opp = {n["label"] for n in by_type(red, "opportunity")}
    assert all(re.fullmatch(r"Company [AB] · (application|role \d+|conversation)", x) for x in opp)
    assert sorted(n["label"] for n in by_type(red, "thread")) == sorted(
        f"Thread {i}" for i in range(1, len(by_type(red, "thread")) + 1)
    )
    assert {n["account"] for n in by_type(red, "thread")} <= {"Inbox 1", "Inbox 2"}
    assert all(n["domains"] == [] for n in by_type(red, "organization"))
    assert {e["phrase"] for e in red["edges"] if e["rel"] == "CLOSES"} == {"rejection"}
    assert re.fullmatch(r"Person \d+", by_type(red, "person")[0]["label"])
    # same labels on a second load, and the company filter cannot probe real names
    again = graph_payload(conn, redact=True, company="vandelay")
    assert {n["label"] for n in again["nodes"]} == {n["label"] for n in red["nodes"]}


def test_letters_run_past_z():
    from relay.dashboard.graph_view import _letters

    assert [_letters(i) for i in (0, 25, 26, 27, 51, 52)] == ["A", "Z", "AA", "AB", "AZ", "BA"]


def test_redacted_and_film_flags_on_the_page():
    plain = graph_page.render_graph_page()
    assert "const REDACT = false, FILM = false;" in plain
    page = graph_page.render_graph_page(redact=True, film=True)
    assert "const REDACT = true, FILM = true;" in page
    assert "window.relayGraph = cy" in page and "relayGraphReady" in page
    assert "Shows names and thread subjects" not in page


def test_redact_routes(served):
    _, _, page = get(served + "/graph?redact=1&film=1")
    assert "const REDACT = true, FILM = true;" in page
    body = get(served + "/graph.json?redact=1&company=vandelay")[2]
    data = json.loads(body)
    assert data["stats"]["organizations"] == 2  # company filter ignored when redacted
    assert "Vandelay" not in body and "Acme" not in body and "@" not in body
    with pytest.raises(urllib.error.HTTPError) as err:
        get(served + "/graph.json?redact=1", headers={"Host": "evil.example"})
    assert err.value.code == 403
