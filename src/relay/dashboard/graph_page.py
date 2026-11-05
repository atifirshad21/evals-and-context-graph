"""The /graph page: one self-contained HTML document (no build step) that fetches
/graph.json and draws it with cytoscape.js. Page text is set with `textContent`, never
`innerHTML`, so a thread subject cannot inject markup."""

from __future__ import annotations

CYTOSCAPE_URL = "https://cdnjs.cloudflare.com/ajax/libs/cytoscape/3.30.2/cytoscape.min.js"
NOTE = "Local only. Shows names and thread subjects from your mail."
NOTE_REDACTED = "Redacted view: companies, threads and people are placeholders."

CSS = """
:root {
  --bg: #fafaf8; --fg: #1d1d1b; --muted: #6b6b66; --line: #d8d8d2; --card: #ffffff;
  --org: #e9e9e3; --org-line: #9a9a92; --green: #2f9e5b; --red: #d64545; --blue: #2f7fd6;
  --acct-a: #7a5cc8; --acct-b: #d98a1f; --person: #8d8d88; --edge: #b4b4ac;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #161615; --fg: #ececec; --muted: #9a9a92; --line: #33332f; --card: #1f1f1d;
    --org: #2c2c29; --org-line: #6b6b66; --green: #4cc17f; --red: #ef6a6a; --blue: #5aa2ee;
    --acct-a: #a58cf0; --acct-b: #f0b050; --person: #77776f; --edge: #55554f;
  }
}
html.film { --bg: #0b0b0d; --fg: #f2f2f2; --muted: #9a9a92; --line: #26262a; --card: #151517;
  --org: #1d1d21; --org-line: #7a7a74; --green: #4cc17f; --red: #ef6a6a; --blue: #5aa2ee;
  --acct-a: #a58cf0; --acct-b: #f0b050; --person: #8d8d88; --edge: #4a4a50; }
html.film header, html.film #panel, html.film #tip { display: none; }
html.film .wrap { display: block; height: 100vh; }
html.film #cy { height: 100vh; }
html.film, html.film body { overflow: hidden; }
* { box-sizing: border-box; }
html, body { margin: 0; max-width: 100%; overflow-x: hidden; background: var(--bg);
  color: var(--fg); font: 14px/1.4 -apple-system, system-ui, "Segoe UI", sans-serif; }
header { padding: 12px 16px; border-bottom: 1px solid var(--line); }
h1 { font-size: 18px; margin: 0 12px 0 0; display: inline-block; }
a { color: var(--blue); }
.stats { display: inline-flex; flex-wrap: wrap; gap: 4px 14px; color: var(--muted); }
.stats b { color: var(--fg); font-weight: 600; }
.controls { display: flex; flex-wrap: wrap; gap: 8px 14px; align-items: center; margin-top: 8px; }
.controls input[type=search] { padding: 5px 8px; min-width: 0; width: 220px; max-width: 100%;
  border: 1px solid var(--line); border-radius: 6px; background: var(--card); color: var(--fg); }
.controls label { display: inline-flex; gap: 4px; align-items: center; white-space: nowrap; }
button { padding: 5px 10px; border: 1px solid var(--line); border-radius: 6px;
  background: var(--card); color: var(--fg); cursor: pointer; font: inherit; }
.note { color: var(--muted); font-size: 12px; margin: 6px 0 0; }
.wrap { display: grid; grid-template-columns: minmax(0, 1fr) 340px;
  height: calc(100vh - 120px); min-height: 420px; }
#cy { min-width: 0; min-height: 320px; background: var(--bg); }
#panel { border-left: 1px solid var(--line); background: var(--card); padding: 12px 14px;
  overflow: auto; overflow-wrap: anywhere; }
#panel h2 { font-size: 15px; margin: 0 0 6px; }
#panel dl { margin: 0; } #panel dt { color: var(--muted); font-size: 12px; margin-top: 8px; }
#panel dd { margin: 0; }
#panel ul { margin: 2px 0 0; padding-left: 16px; }
#panel li button { border: 0; padding: 0; background: none; color: var(--blue); text-align: left; }
.pill { display: inline-block; padding: 0 7px; border-radius: 9px; color: #fff; font-size: 12px; }
.pill.open { background: var(--green); } .pill.closed { background: var(--red); }
.pill.conversation { background: var(--blue); }
.muted { color: var(--muted); }
#tip { position: fixed; display: none; pointer-events: none; z-index: 5; max-width: 320px;
  padding: 4px 8px; border: 1px solid var(--line); border-radius: 6px;
  background: var(--card); box-shadow: 0 2px 8px rgba(0,0,0,.2); font-size: 12px; }
#msg { padding: 16px; color: var(--muted); }
.legend { display: flex; flex-wrap: wrap; gap: 2px 12px; color: var(--muted); font-size: 12px;
  margin-top: 4px; }
.legend i { display: inline-block; width: 10px; height: 10px; margin-right: 4px;
  vertical-align: baseline; }
@media (max-width: 800px) {
  .wrap { grid-template-columns: minmax(0, 1fr); grid-template-rows: 60vh auto; height: auto; }
  #panel { border-left: 0; border-top: 1px solid var(--line); max-height: none; }
}
"""

JS = r"""
"use strict";
const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const state = {
  company: REDACT ? "" : (params.get("company") || ""),
  people: params.has("people") ? params.get("people") !== "0" : null,
  apps: params.get("apps") === "1",
  closed: params.get("closed") === "1",
  data: null,
  cy: null,
};
const BIG = 400;
let readyResolve;
window.relayGraphReady = new Promise((resolve) => { readyResolve = resolve; });
if (FILM) document.documentElement.classList.add("film");

function el(tag, text, cls) {
  const e = document.createElement(tag);
  if (text !== undefined && text !== null) e.textContent = text;
  if (cls) e.className = cls;
  return e;
}
function cssv(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}
function day(s) { return s ? s.slice(0, 10) : "?"; }

function syncUrl() {
  const q = new URLSearchParams();
  if (state.company) q.set("company", state.company);
  if (state.people !== null) q.set("people", state.people ? "1" : "0");
  if (state.apps) q.set("apps", "1");
  if (state.closed) q.set("closed", "1");
  if (REDACT) q.set("redact", "1");
  if (FILM) q.set("film", "1");
  const s = q.toString();
  history.replaceState(null, "", location.pathname + (s ? "?" + s : ""));
}

// --- which nodes are visible under the toggles -------------------------------------------
function peopleOn() {
  return state.people === null ? state.data.nodes.length <= BIG : state.people;
}
function visibleElements() {
  const d = state.data;
  const byId = new Map(d.nodes.map((n) => [n.id, n]));
  const keepOpp = new Set(d.nodes.filter((n) => n.type === "opportunity" &&
    !(state.apps && n.kind !== "application") && !(state.closed && n.status !== "closed"))
    .map((n) => n.id));
  const keep = new Set(keepOpp);
  const filtering = state.apps || state.closed;
  for (const e of d.edges) {
    if (e.rel === "ABOUT" && keepOpp.has(e.target)) keep.add(e.source);
    if (e.rel === "AT" && keepOpp.has(e.source)) keep.add(e.target);
    if (e.rel === "CLOSES" && keepOpp.has(e.target)) keep.add(e.source);
  }
  for (const n of d.nodes) {
    if (n.type === "organization" && !filtering) keep.add(n.id);
    if (n.type === "thread" && !filtering) keep.add(n.id);
  }
  const people = peopleOn();
  if (people) {
    for (const e of d.edges) {
      if (e.rel === "WORKS_AT" && keep.has(e.target)) keep.add(e.source);
    }
  }
  const nodes = d.nodes.filter((n) => keep.has(n.id) && (n.type !== "person" || people));
  const ids = new Set(nodes.map((n) => n.id));
  const edges = d.edges.filter((e) => ids.has(e.source) && ids.has(e.target));
  return { nodes, edges, byId };
}

function accountIndex() {
  const accts = [...new Set(state.data.nodes.filter((n) => n.type === "thread")
    .map((n) => n.account))].sort();
  return new Map(accts.map((a, i) => [a, i]));
}

function toElements(vis) {
  const acct = accountIndex();
  const els = vis.nodes.map((n) => ({ group: "nodes", data: Object.assign({}, n, {
    kindClass: n.type === "opportunity" ? (n.status === "closed" ? "closed" : n.kind) : "",
    acct: n.type === "thread" ? (acct.get(n.account) || 0) : 0,
  }) }));
  vis.edges.forEach((e, i) => els.push({ group: "edges",
    data: Object.assign({ id: "e" + i }, e) }));
  return els;
}

function styleSheet() {
  const c = { green: cssv("--green"), red: cssv("--red"), blue: cssv("--blue"),
    a: cssv("--acct-a"), b: cssv("--acct-b"), fg: cssv("--fg"), edge: cssv("--edge"),
    org: cssv("--org"), orgLine: cssv("--org-line"), person: cssv("--person"),
    bg: cssv("--bg") };
  const sheet = [
    { selector: "node", style: { "font-size": 9, color: c.fg, "text-wrap": "ellipsis",
      "text-max-width": 110, "min-zoomed-font-size": 6 } },
    { selector: "node[type='organization']", style: {
      shape: "round-rectangle", label: "data(label)", width: "label", height: 30,
      padding: "10px", "background-color": c.org,
      "border-width": 1.5, "border-color": c.orgLine, "text-valign": "center",
      "text-halign": "center", "font-size": 12, "font-weight": 600, "text-max-width": 180 } },
    { selector: "node[type='opportunity']", style: { shape: "ellipse", width: 26, height: 26,
      label: "data(label)", "text-valign": "bottom", "text-margin-y": 3,
      "background-color": c.green, "border-width": 0 } },
    { selector: "node[type='opportunity'][kind='conversation']",
      style: { "background-color": c.blue } },
    { selector: "node[type='opportunity'][status='closed']",
      style: { "background-color": c.red } },
    { selector: "node[type='thread']", style: { shape: "ellipse", width: 9, height: 9,
      "background-color": c.a } },
    { selector: "node[type='thread'][acct=1]", style: { "background-color": c.b } },
    { selector: "node[type='person']", style: { shape: "diamond", width: 12, height: 12,
      "background-color": c.person, label: "data(label)", "text-valign": "bottom",
      "font-size": 8 } },
    { selector: "edge", style: { "curve-style": "bezier", "line-color": c.edge, width: 1,
      "target-arrow-shape": "none" } },
    { selector: "edge[rel='ABOUT']", style: { width: 1, opacity: 0.7 } },
    { selector: "edge[rel='AT']", style: { width: 2.5 } },
    { selector: "edge[rel='WORKS_AT']", style: { "line-style": "dotted", width: 1.5 } },
    { selector: "edge[rel='CLOSES']", style: { "line-color": c.red, "line-style": "dashed",
      width: 2.5, "target-arrow-shape": "triangle", "target-arrow-color": c.red, opacity: 1 } },
    { selector: ":selected", style: { "border-width": 3, "border-color": c.fg,
      "overlay-opacity": 0.08 } },
    { selector: "edge:selected", style: { width: 4 } },
  ];
  if (FILM) {
    sheet.push(
      { selector: "node", style: { "font-size": 14, "min-zoomed-font-size": 4 } },
      { selector: "node[type='organization']", style: { "font-size": 20, height: 44,
        padding: "14px" } },
      { selector: "node[type='opportunity']", style: { width: 40, height: 40,
        "font-size": 14 } },
      { selector: "node[type='thread']", style: { width: 16, height: 16, label: "" } },
      { selector: "node[type='person']", style: { width: 20, height: 20, "font-size": 12 } },
      { selector: "edge", style: { width: 2 } },
      { selector: "edge[rel='AT']", style: { width: 4 } },
    );
  }
  return sheet;
}

// --- drawing ------------------------------------------------------------------------------
function draw() {
  $("people").checked = peopleOn();
  $("apps").checked = state.apps;
  $("closed").checked = state.closed;
  const vis = visibleElements();
  const els = toElements(vis);
  $("msg").textContent = els.length ? "" : "Nothing in the graph matches.";
  if (!state.cy) {
    state.cy = cytoscape({ container: $("cy"), elements: [], style: styleSheet(),
      wheelSensitivity: 0.3, minZoom: 0.05, maxZoom: 4 });
    wire(state.cy);
  }
  const cy = state.cy;
  cy.elements().remove();
  cy.add(els);
  window.relayGraph = cy;
  const layout = cy.layout({ name: "cose", animate: els.length < 300, fit: true, padding: 30,
    nodeRepulsion: () => 9000, idealEdgeLength: () => 60, randomize: true });
  layout.one("layoutstop", () => readyResolve());
  layout.run();
  clearPanel();
}

function renderStats() {
  const s = state.data.stats, box = $("stats");
  box.textContent = "";
  const add = (label, value) => {
    const span = el("span", label + " ");
    span.appendChild(el("b", String(value)));
    box.appendChild(span);
  };
  add("organizations", s.organizations);
  for (const kind of Object.keys(s.by_kind).sort()) {
    add(kind + "s open/closed", s.by_kind[kind].open + "/" + s.by_kind[kind].closed);
  }
  add("threads", s.threads);
  add("closures", s.closures);
  if (s.people) add("people", s.people);
}

// --- side panel ---------------------------------------------------------------------------
function clearPanel() {
  const p = $("panel");
  p.textContent = "";
  p.appendChild(el("p", "Click a node for details. Double-click an organization to filter.",
    "muted"));
}
function field(dl, name, value) {
  if (value === null || value === undefined || value === "") return;
  dl.appendChild(el("dt", name));
  const dd = el("dd");
  if (value instanceof Node) dd.appendChild(value); else dd.textContent = value;
  dl.appendChild(dd);
}
function pill(status, kind) {
  return el("span", status === "closed" ? "closed" : "open", "pill " +
    (status === "closed" ? "closed" : kind === "conversation" ? "conversation" : "open"));
}
function list(items) {
  if (!items.length) return el("span", "none", "muted");
  const ul = el("ul");
  for (const it of items) {
    const li = el("li");
    if (it.id) {
      const b = el("button", it.text);
      b.onclick = () => select(it.id);
      li.appendChild(b);
    } else li.textContent = it.text;
    if (it.extra) li.appendChild(el("span", " " + it.extra, "muted"));
    ul.appendChild(li);
  }
  return ul;
}
function select(id) {
  const n = state.cy.getElementById(id);
  if (n.empty()) return;
  state.cy.elements().unselect();
  n.select();
  showNode(n.data());
  state.cy.animate({ center: { eles: n }, duration: 200 });
}
function showNode(n) {
  const d = state.data, byId = new Map(d.nodes.map((x) => [x.id, x]));
  const p = $("panel");
  p.textContent = "";
  p.appendChild(el("h2", n.label));
  const dl = el("dl");
  p.appendChild(dl);
  const threadItems = (ids) => ids.map((t) => byId.get(t)).filter(Boolean)
    .sort((a, b) => (a.last_at || "").localeCompare(b.last_at || ""))
    .map((t) => ({ id: t.id, text: t.label, extra: day(t.last_at) + " · " + t.account }));
  if (n.type === "organization") {
    field(dl, "Domains", n.domains.length ? n.domains.join(", ") : "none");
    const opps = d.edges.filter((e) => e.rel === "AT" && e.target === n.id)
      .map((e) => byId.get(e.source)).filter(Boolean);
    field(dl, "Opportunities", list(opps.map((o) => ({ id: o.id, text: o.label,
      extra: o.kind + ", " + o.status }))));
    const people = d.edges.filter((e) => e.rel === "WORKS_AT" && e.target === n.id)
      .map((e) => byId.get(e.source)).filter(Boolean);
    field(dl, "People", list(people.map((x) => ({ id: x.id, text: x.label }))));
  } else if (n.type === "opportunity") {
    field(dl, "Kind", n.kind);
    field(dl, "Status", pill(n.status, n.kind));
    if (n.reopened) field(dl, "Note", "a rejection exists, but a later message reopened it");
    field(dl, "Closed", n.closed_on);
    field(dl, "Phrase", n.closed_phrase);
    field(dl, "Closed through thread", n.closed_via_subject);
    field(dl, "Last activity", day(n.last_activity));
    const ts = d.edges.filter((e) => e.rel === "ABOUT" && e.target === n.id).map((e) => e.source);
    field(dl, "Threads (" + ts.length + ")", list(threadItems(ts)));
  } else if (n.type === "thread") {
    field(dl, "Account", n.account);
    field(dl, "First message", day(n.first_at));
    field(dl, "Last message", day(n.last_at));
    field(dl, "Last direction", n.last_direction);
    field(dl, "Has agent draft", n.has_draft ? "yes" : "no");
    const opps = d.edges.filter((e) => e.rel === "ABOUT" && e.source === n.id)
      .map((e) => byId.get(e.target)).filter(Boolean);
    field(dl, "Opportunity", list(opps.map((o) => ({ id: o.id, text: o.label,
      extra: o.status }))));
  } else if (n.type === "person") {
    const orgs = d.edges.filter((e) => e.rel === "WORKS_AT" && e.source === n.id)
      .map((e) => byId.get(e.target)).filter(Boolean);
    field(dl, "Works at", list(orgs.map((o) => ({ id: o.id, text: o.label }))));
  }
}

// --- events -------------------------------------------------------------------------------
function wire(cy) {
  const tip = $("tip");
  const showTip = (text, ev) => {
    tip.textContent = text;
    tip.style.display = "block";
    const x = Math.min(ev.originalEvent.clientX + 12, window.innerWidth - 330);
    tip.style.left = Math.max(4, x) + "px";
    tip.style.top = ev.originalEvent.clientY + 14 + "px";
  };
  cy.on("tap", "node", (ev) => showNode(ev.target.data()));
  cy.on("tap", (ev) => { if (ev.target === cy) clearPanel(); });
  if (!REDACT) {
    cy.on("dbltap", "node[type='organization']", (ev) => setCompany(ev.target.data("label")));
  }
  cy.on("mouseover", "node", (ev) => {
    const n = ev.target.data();
    if (n.type === "thread" || n.type === "person") showTip(n.label, ev);
  });
  cy.on("mouseover", "edge[rel='CLOSES']", (ev) =>
    showTip("closed: “" + (ev.target.data("phrase") || "") + "”", ev));
  cy.on("tap", "edge[rel='CLOSES']", (ev) => {
    const p = $("panel");
    p.textContent = "";
    p.appendChild(el("h2", "Closure"));
    const dl = el("dl");
    p.appendChild(dl);
    field(dl, "Phrase", ev.target.data("phrase"));
  });
  cy.on("mouseout", "node, edge", () => { tip.style.display = "none"; });
}

async function load() {
  $("msg").textContent = "Loading…";
  try {
    const q = new URLSearchParams({ company: state.company, people: "1" });
    if (REDACT) q.set("redact", "1");
    const res = await fetch("/graph.json?" + q.toString(), { cache: "no-store" });
    if (!res.ok) throw new Error("HTTP " + res.status);
    state.data = await res.json();
  } catch (err) {
    $("msg").textContent = "Could not load the graph: " + err.message;
    return;
  }
  $("search").value = state.company;
  renderStats();
  draw();
  syncUrl();
}
function setCompany(name) {
  state.company = name;
  load();
}
function init() {
  if (typeof cytoscape === "undefined") {
    $("msg").textContent = "cytoscape.js did not load (the page needs the internet for the CDN).";
    return;
  }
  $("search-form").addEventListener("submit", (ev) => {
    ev.preventDefault();
    setCompany($("search").value.trim());
  });
  $("showall").onclick = () => { $("search").value = ""; setCompany(""); };
  for (const [id, key] of [["people", "people"], ["apps", "apps"], ["closed", "closed"]]) {
    $(id).addEventListener("change", () => {
      state[key] = $(id).checked;
      if (state.data) { draw(); syncUrl(); }
    });
  }
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    if (state.cy) state.cy.style(styleSheet());
  });
  load();
}
document.addEventListener("DOMContentLoaded", init);
"""

HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Context graph</title><style>__CSS__</style>
<script src="__CYTOSCAPE__"></script></head><body>
<header>
<h1>Context graph</h1><span class="stats" id="stats"></span>
<form class="controls" id="search-form">
<input type="search" id="search" placeholder="Filter to a company" aria-label="Company">
<button type="submit">Filter</button><button type="button" id="showall">Show all</button>
<label><input type="checkbox" id="people"> People</label>
<label><input type="checkbox" id="apps"> Applications only</label>
<label><input type="checkbox" id="closed"> Closed only</label>
<a href="/">Eval dashboard</a>
</form>
<div class="legend"><span><i style="background:var(--green)"></i>open application</span>
<span><i style="background:var(--blue)"></i>open conversation</span>
<span><i style="background:var(--red)"></i>closed</span>
<span><i style="background:var(--acct-a)"></i>thread, first mailbox</span>
<span><i style="background:var(--acct-b)"></i>thread, second mailbox</span>
<span><i style="background:var(--person)"></i>person</span></div>
<p class="note">__NOTE__</p>
</header>
<div id="msg"></div>
<div class="wrap"><div id="cy"></div><aside id="panel"></aside></div>
<div id="tip"></div>
<script>__JS__</script></body></html>
"""


def render_graph_page(*, redact: bool = False, film: bool = False) -> str:
    flags = f"const REDACT = {str(redact).lower()}, FILM = {str(film).lower()};\n"
    return (
        HTML.replace("__CSS__", CSS)
        .replace("__CYTOSCAPE__", CYTOSCAPE_URL)
        .replace("__NOTE__", NOTE_REDACTED if redact else NOTE)
        .replace("__JS__", flags + JS)
    )
