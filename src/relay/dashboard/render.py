"""Render the dashboard metrics as one self-contained HTML page.

No external requests, no JavaScript: inline CSS and SVG charts drawn here. The input is the
aggregate dict from `metrics.collect`, so no message content can reach the page. Every chart
has a <title> and a visually hidden data table with the same numbers.

Colour: series colours identify one thing each. blue is the primary measure (accept, a
drafted reply, precision, the candidate), orange edits that were style or tone, aqua edits
that lacked context, yellow follow-ups the agent drafted. Everything else (respond, ignore,
notify, baselines, single-series rates) is neutral grey so it never competes for attention.
The live-inbox chart is the one place series colours are fixed per decision: accept blue,
edit orange, respond grey, ignored replies aqua, ignored follow-ups yellow.
Text always uses the text tokens, never a series colour.
"""

from __future__ import annotations

import math
from datetime import datetime
from html import escape
from typing import Any

W = 360  # SVG viewBox width; the SVG scales to 100% of its column
ML, MR, MT, MB = 30, 6, 8, 22  # plot margins (left has room for y labels)
GAP = 2  # gap between bars
NO_DATA = '<p class="empty">no data yet</p>'

CSS = """
:root{--surface:#fcfcfb;--text:#0b0b0b;--text-2:#52514e;--grid:#e8e7e2;
--series-1:#2a78d6;--series-2:#eb6834;--series-3:#1baf7a;--series-4:#eda100;
--neutral-1:#8f8e87;--neutral-2:#d3d2cb;--neutral-3:#52514e}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--surface:#1a1a19;
--text:#f0efec;--text-2:#c3c2b7;--grid:#2e2e2c;--series-1:#3987e5;--series-2:#d95926;
--series-3:#199e70;--series-4:#c98500;--neutral-1:#85847c;--neutral-2:#4a4944;
--neutral-3:#c3c2b7}}
:root[data-theme="dark"]{--surface:#1a1a19;--text:#f0efec;--text-2:#c3c2b7;--grid:#2e2e2c;
--series-1:#3987e5;--series-2:#d95926;--series-3:#199e70;--series-4:#c98500;
--neutral-1:#85847c;--neutral-2:#4a4944;--neutral-3:#c3c2b7}
*{box-sizing:border-box}
body{margin:0;background:var(--surface);color:var(--text);
font:16px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:760px;margin:0 auto;padding:16px}
h1{font-size:1.5rem;margin:8px 0 4px}
h2{font-size:1.2rem;margin:32px 0 8px;padding-top:12px;border-top:1px solid var(--grid)}
h3{font-size:.95rem;margin:16px 0 4px;font-weight:600}
.meta,.note,figcaption,.caption,.empty{color:var(--text-2);font-size:.875rem;margin:2px 0}
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(130px,1fr));gap:8px;margin:8px 0}
.tile{border:1px solid var(--grid);border-radius:6px;padding:8px 10px}
.tile .num{font-size:1.9rem;font-weight:650;line-height:1.15;font-variant-numeric:tabular-nums}
.tile .caption{margin:0}
figure{margin:0 0 8px}
svg.chart{display:block;width:100%;height:auto;max-width:560px}
svg text{fill:var(--text-2);font:9px system-ui,-apple-system,sans-serif}
.grid{stroke:var(--grid);stroke-width:1;vector-effect:non-scaling-stroke}
.line{fill:none;stroke-width:2;vector-effect:non-scaling-stroke;stroke-linejoin:round}
.s1{fill:var(--series-1)}.s2{fill:var(--series-2)}.s3{fill:var(--series-3)}
.s4{fill:var(--series-4)}.n1{fill:var(--neutral-1)}.n2{fill:var(--neutral-2)}
.n3{fill:var(--neutral-3)}
.l-s1{stroke:var(--series-1)}.l-n3{stroke:var(--neutral-3)}
.legend{display:flex;flex-wrap:wrap;gap:4px 14px;margin:4px 0;font-size:.8125rem;
color:var(--text-2);list-style:none;padding:0}
.legend i{display:inline-block;width:10px;height:10px;margin-right:5px;border-radius:2px;
vertical-align:-1px}
.legend .s1{background:var(--series-1)}.legend .s2{background:var(--series-2)}
.legend .s3{background:var(--series-3)}.legend .s4{background:var(--series-4)}
.legend .n1{background:var(--neutral-1)}.legend .n2{background:var(--neutral-2)}
.legend .n3{background:var(--neutral-3)}
table{border-collapse:collapse;width:100%;font-size:.8125rem;margin:6px 0}
th,td{text-align:left;padding:5px 6px 5px 0;border-bottom:1px solid var(--grid);
vertical-align:middle;overflow-wrap:anywhere}
th{color:var(--text-2);font-weight:600}
td.r,th.r{text-align:right;font-variant-numeric:tabular-nums}
td small{display:block;color:var(--text-2)}
svg.mini{width:100%;min-width:90px;max-width:150px;height:auto;display:block}
.sr-only{position:absolute!important;width:1px;height:1px;margin:-1px;padding:0;
overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap;border:0}
"""


# --- small formatting helpers -------------------------------------------------------------


def _e(value: Any) -> str:
    return escape(str(value), quote=True)


def _pct(v: float | None) -> str:
    return "–" if v is None else f"{v * 100:.0f}%"


def _dec(v: float | None) -> str:
    return "–" if v is None else f"{v:.2f}"


def _int(v: Any) -> str:
    return "–" if v is None else f"{v:,}"


def _short(iso: str) -> str:
    return iso[5:]  # YYYY-MM-DD -> MM-DD


def _tile(value: str, caption: str) -> str:
    return (
        f'<div class="tile"><div class="num">{_e(value)}</div>'
        f'<p class="caption">{_e(caption)}</p></div>'
    )


def _legend(items: list[tuple[str, str]]) -> str:
    entries = "".join(f'<li><i class="{cls}"></i>{_e(name)}</li>' for name, cls in items)
    return f'<ul class="legend">{entries}</ul>'


def _sr_table(title: str, head: list[str], rows: list[list[Any]]) -> str:
    th = "".join(f"<th>{_e(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{_e(c)}</td>" for c in r) + "</tr>" for r in rows)
    return (
        f'<table class="sr-only"><caption>{_e(title)}</caption>'
        f"<thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>"
    )


def _figure(title: str, svg: str, table: str, caption: str = "", legend: str = "") -> str:
    cap = f"<figcaption>{_e(caption)}</figcaption>" if caption else ""
    return f"<figure><h3>{_e(title)}</h3>{legend}{svg}{table}{cap}</figure>"


def _nice_max(v: float) -> int:
    if v <= 10:  # even, so the middle gridline lands on a whole number
        n = max(int(math.ceil(v)), 1)
        return n + (n % 2 if n > 1 else 0)
    step = 10 ** int(math.floor(math.log10(v)))
    for m in (1, 2, 2.5, 5, 10):
        if m * step >= v:
            return int(m * step)
    return int(10 * step)  # pragma: no cover


def _svg_open(title: str, height: float) -> str:
    return (
        f'<svg class="chart" viewBox="0 0 {W} {height:g}" role="img" '
        f'aria-label="{_e(title)}"><title>{_e(title)}</title>'
    )


def _axes(plot_h: float, ymax: float, fmt: Any, ticks: int = 3) -> str:
    """Recessive horizontal gridlines with y labels (one axis, no dual axes)."""
    out = []
    for i in range(ticks):
        frac = i / (ticks - 1)
        y = MT + plot_h * (1 - frac)
        out.append(f'<line class="grid" x1="{ML}" x2="{W - MR}" y1="{y:.1f}" y2="{y:.1f}"/>')
        out.append(
            f'<text x="{ML - 4}" y="{y + 3:.1f}" text-anchor="end">{_e(fmt(ymax * frac))}</text>'
        )
    return "".join(out)


def _xlabels(labels: list[str], slot: float, height: float, max_labels: int = 6) -> str:
    step = max(1, math.ceil(len(labels) / max_labels))
    return "".join(
        f'<text x="{ML + slot * (i + 0.5):.1f}" y="{height - 6:.1f}" text-anchor="middle">'
        f"{_e(_short(lab))}</text>"
        for i, lab in enumerate(labels)
        if i % step == 0
    )


# --- chart builders -------------------------------------------------------------------------


def stacked_bars(
    title: str,
    labels: list[str],
    series: list[tuple[str, str, list[int]]],
    *,
    unit: str = "",
    caption: str = "",
    height: float = 170,
) -> str:
    """Stacked vertical bars, one per label. `series` is [(name, css class, values)]."""
    if not labels or not any(sum(vals) for _, _, vals in series):
        return _figure(title, NO_DATA, "", caption)
    totals = [sum(vals[i] for _, _, vals in series) for i in range(len(labels))]
    ymax = _nice_max(max(totals))
    plot_h = height - MT - MB
    slot = (W - ML - MR) / len(labels)
    bw = max(slot - GAP, 1)
    parts = [_svg_open(title, height), _axes(plot_h, ymax, lambda v: f"{v:.0f}")]
    for i, label in enumerate(labels):
        x = ML + slot * i + GAP / 2
        y = MT + plot_h
        for name, cls, vals in series:
            if not vals[i]:
                continue
            h = plot_h * vals[i] / ymax
            y -= h
            parts.append(
                f'<rect class="{cls}" x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{h:.1f}">'
                f"<title>{_e(label)} {_e(name)}: {vals[i]}{_e(unit)}</title></rect>"
            )
    parts += [_xlabels(labels, slot, height), "</svg>"]
    table = _sr_table(
        title,
        ["period", *[n for n, _, _ in series]],
        [[lab, *[vals[i] for _, _, vals in series]] for i, lab in enumerate(labels)],
    )
    return _figure(title, "".join(parts), table, caption, _legend([(n, c) for n, c, _ in series]))


def line_chart(
    title: str,
    labels: list[str],
    values: list[float | None],
    *,
    name: str,
    cls: str = "n3",
    caption: str = "",
    height: float = 130,
) -> str:
    """A single 0-100% series as a 2px line with 9px markers. Gaps (None) break the line."""
    if not labels or all(v is None for v in values):
        return _figure(title, NO_DATA, "", caption)
    plot_h = height - MT - MB
    slot = (W - ML - MR) / len(labels)
    pts = [
        (ML + slot * (i + 0.5), MT + plot_h * (1 - v)) if v is not None else None
        for i, v in enumerate(values)
    ]
    parts = [_svg_open(title, height), _axes(plot_h, 1, lambda v: f"{v * 100:.0f}%")]
    run: list[tuple[float, float]] = []
    for p in [*pts, None]:
        if p is not None:
            run.append(p)
            continue
        if len(run) > 1:
            d = " ".join(f"{x:.1f},{y:.1f}" for x, y in run)
            parts.append(f'<polyline class="line l-{cls}" points="{d}"/>')
        run = []
    for i, p in enumerate(pts):
        if p is not None:
            parts.append(
                f'<circle class="{cls}" cx="{p[0]:.1f}" cy="{p[1]:.1f}" r="4.5">'
                f"<title>{_e(labels[i])} {_e(name)}: {_pct(values[i])}</title></circle>"
            )
    parts += [_xlabels(labels, slot, height), "</svg>"]
    table = _sr_table(
        title, ["period", name], [[lab, _pct(v)] for lab, v in zip(labels, values, strict=True)]
    )
    return _figure(title, "".join(parts), table, caption)


def hbars(
    title: str,
    rows: list[tuple[str, float, str, str]],
    *,
    vmax: float | None = None,
    caption: str = "",
) -> str:
    """Horizontal bars, one per row: (label, value, css class, printed value). Rows are
    labelled directly, so there is no legend."""
    if not rows:
        return _figure(title, NO_DATA, "", caption)
    label_w, value_w, row_h = 118, 54, 20
    top = max(vmax or 0, max(v for _, v, _, _ in rows)) or 1
    bar_max = W - label_w - value_w
    height = row_h * len(rows) + 6
    parts = [_svg_open(title, height)]
    for i, (label, value, cls, shown) in enumerate(rows):
        y = 3 + row_h * i
        length = max(bar_max * value / top, 0)
        parts.append(f'<text x="{label_w - 6}" y="{y + 13}" text-anchor="end">{_e(label)}</text>')
        if length > 0:
            parts.append(
                f'<rect class="{cls}" x="{label_w}" y="{y + 4}" width="{length:.1f}" height="10">'
                f"<title>{_e(label)}: {_e(shown)}</title></rect>"
            )
        parts.append(f'<text x="{label_w + length + 4:.1f}" y="{y + 13}">{_e(shown)}</text>')
    parts.append("</svg>")
    table = _sr_table(title, ["item", "value"], [[lab, shown] for lab, _, _, shown in rows])
    return _figure(title, "".join(parts), table, caption)


def mini_bars(title: str, items: list[tuple[str, float | None, str]]) -> str:
    """Tiny 0-1 bar rows for a table cell: (letter, value, css class). The visible table
    next to it carries the numbers, so no hidden table here."""
    row_h = 11
    height = row_h * len(items)
    bar_x, bar_w = 14, 120
    parts = [
        f'<svg class="mini" viewBox="0 0 {bar_x + bar_w + 4} {height}" role="img" '
        f'aria-label="{_e(title)}"><title>{_e(title)}</title>'
    ]
    for i, (letter, value, cls) in enumerate(items):
        y = row_h * i
        parts.append(f'<text x="0" y="{y + 8}">{_e(letter)}</text>')
        parts.append(f'<rect class="n2" x="{bar_x}" y="{y + 1}" width="{bar_w}" height="8"/>')
        if value:
            parts.append(
                f'<rect class="{cls}" x="{bar_x}" y="{y + 1}" width="{bar_w * value:.1f}" '
                f'height="8"><title>{_e(letter)} {_pct(value)}</title></rect>'
            )
    parts.append("</svg>")
    return "".join(parts)


def _table(head: list[tuple[str, bool]], rows: list[list[str]]) -> str:
    """HTML table. Cells are trusted HTML built here from escaped values."""
    th = "".join(f'<th class="{"r" if right else ""}">{_e(h)}</th>' for h, right in head)
    body = "".join(
        "<tr>"
        + "".join(f'<td class="{"r" if head[i][1] else ""}">{c}</td>' for i, c in enumerate(r))
        + "</tr>"
        for r in rows
    )
    return f"<table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>"


# --- sections -------------------------------------------------------------------------------


def _section(sid: str, heading: str, *blocks: str) -> str:
    return f'<section id="{sid}"><h2>{_e(heading)}</h2>{"".join(blocks)}</section>'


def _totals(m: dict[str, Any]) -> str:
    t = m.get("totals") or {}
    tiles = [
        ("messages", "messages synced"),
        ("threads", "threads"),
        ("triage_decisions", "triage decisions"),
        ("decisions", "human decisions logged"),
        ("drafts", "drafts written"),
        ("outcomes", "outcomes linked"),
        ("cards_resolved_in_gmail", "cards resolved by answering in Gmail"),
    ]
    return _section(
        "totals",
        "Totals",
        '<div class="tiles">' + "".join(_tile(_int(t.get(k)), cap) for k, cap in tiles) + "</div>",
    )


def _triage(m: dict[str, Any]) -> str:
    daily = m.get("triage_daily") or []
    evals = m.get("triage_evals") or []
    days = [d["day"] for d in daily]
    labels = [
        ("draft_reply", "s1"),
        ("draft_followup", "s4"),
        ("notify", "n1"),
        ("ignore", "n2"),
    ]
    series = [(n, c, [d["labels"].get(n, 0) for d in daily]) for n, c in labels]
    rules = sum(d["rules"] for d in daily)
    model = sum(d["model"] for d in daily)
    misses = sum(d["misses"] for d in daily)
    full = [e for e in evals if e.get("mode", "full") == "full" and e.get("recall") is not None]
    if full:
        last = full[-1]
        tile = _tile(_pct(last["recall"]), f"draft_reply recall, latest full eval ({last['name']})")
    else:
        tile = _tile("–", "draft_reply recall: no full eval recorded yet")

    stack = stacked_bars(
        "Messages triaged per day, by label (last 30 days)",
        days,
        series,
        caption=f"{misses} missed repl{'y' if misses == 1 else 'ies'} caught in this window.",
    )
    share = line_chart(
        "Share of triage decisions made by rules (vs the model), per day",
        days,
        [d["rules_share"] for d in daily],
        name="rules share",
        caption=(
            f"Over the window: {_pct(rules / (rules + model)) if rules + model else '–'} "
            "by rules, the rest by the model."
        ),
    )
    if evals:
        rows = []
        for e in evals:
            bars = mini_bars(
                f"{e['name']}: precision {_pct(e['precision'])}, recall {_pct(e['recall'])}",
                [("P", e["precision"], "s1"), ("R", e["recall"], "n1")],
            )
            run = (
                f"{_e(e['name'])}<small>{_e(e['created_at'])} · {_e(e['sample'] or '?')} · "
                f"{_e(e['mode'])} · rules {_pct(e['rules_share'])}</small>"
            )
            rows.append(
                [
                    run,
                    bars,
                    f"{_dec(e['precision'])} / {_dec(e['recall'])}",
                    _int(e["missed"]),
                ]
            )
        history = (
            "<h3>Eval history</h3>"
            + _legend([("precision (P)", "s1"), ("recall (R)", "n1")])
            + _table(
                [("Run", False), ("Bars", False), ("P / R", True), ("Missed", True)],
                rows,
            )
        )
    else:
        history = f"<h3>Eval history</h3>{NO_DATA}"
    return _section("triage", "Triage", f'<div class="tiles">{tile}</div>', stack, share, history)


def _drafting(m: dict[str, Any]) -> str:
    weekly = m.get("decisions_weekly") or []
    cats = (m.get("edit_categories") or {}).get("weekly") or []
    cat_by_week = {c["week"]: c for c in cats}
    weeks = [w["week"] for w in weekly]
    style = [cat_by_week.get(w, {}).get("style_tone", 0) for w in weeks]
    missing = [cat_by_week.get(w, {}).get("missing_context", 0) for w in weeks]
    edits = [w["counts"]["edit"] for w in weekly]
    uncategorised = [max(e - s - mi, 0) for e, s, mi in zip(edits, style, missing, strict=True)]
    series = [
        ("accept", "s1", [w["counts"]["accept"] for w in weekly]),
        ("edit: style or tone", "s2", style),
        ("edit: missing context", "s3", missing),
    ]
    if any(uncategorised):
        series.append(("edit: no category", "n3", uncategorised))
    series += [
        ("respond", "n1", [w["counts"]["respond"] for w in weekly]),
        ("ignore", "n2", [w["counts"]["ignore"] for w in weekly]),
    ]
    accepted = sum(w["counts"]["accept"] for w in weekly)
    edited = sum(edits)
    rate = accepted / (accepted + edited) if accepted + edited else None
    tile = _tile(_pct(rate), "of drafts accepted as written (accept / accept + edit)")
    backfill = sum(sum(w["by_source"]["backfill"].values()) for w in weekly)
    inbox = sum(sum(w["by_source"]["inbox"].values()) for w in weekly)
    stack = stacked_bars(
        "Decisions per week, by label",
        weeks,
        series,
        caption=f"{backfill} from backfilled sent mail, {inbox} from the live inbox.",
    )
    accept_line = line_chart(
        "Accept rate per week (accept / accept + edit)",
        weeks,
        [w["accept_rate"] for w in weekly],
        name="accept rate",
    )
    overall = (m.get("edit_categories") or {}).get("overall") or {}
    s, mc = overall.get("style_tone", 0), overall.get("missing_context", 0)
    split = hbars(
        "Why drafts were edited",
        [
            ("style or tone", s, "s2", _int(s)),
            ("missing context", mc, "s3", _int(mc)),
        ]
        if s + mc
        else [],
        caption="Style or tone: how it sounded. Missing context: what it did not know.",
    )
    inbox = m.get("inbox_weekly") or []
    inbox_chart = stacked_bars(
        "Live inbox decisions per week",
        [w["week"] for w in inbox],
        [
            (name, cls, [w[key] for w in inbox])
            for name, cls, key in (
                ("accept", "s1", "accept"),
                ("edit", "s2", "edit"),
                ("respond", "n1", "respond"),
                ("ignore reply", "s3", "ignore_reply"),
                ("ignore followup", "s4", "ignore_followup"),
            )
        ],
    )
    ratio_tile = _tile(
        _dec(m.get("inbox_ratio")),
        "ignores per accept, last 4 weeks; falling is good: drafts worth opening",
    )
    return _section(
        "drafting",
        "Drafting",
        f'<div class="tiles">{tile}</div>',
        stack,
        f'<div class="tiles">{ratio_tile}</div>',
        inbox_chart,
        accept_line,
        split,
    )


def _prediction(m: dict[str, Any]) -> str:
    p = m.get("prediction") or {}
    overall = p.get("overall") or {}
    weekly = p.get("weekly") or []
    tile = _tile(
        _pct(overall.get("accuracy")),
        f"of {_int(overall.get('n', 0))} predictions matched the human decision",
    )
    line = line_chart(
        "Prediction accuracy per week",
        [w["week"] for w in weekly],
        [w["accuracy"] for w in weekly],
        name="accuracy",
    )
    classes = p.get("by_class") or {}
    note = {
        "accept": "predicted accept, human accepted",
        "edit": "predicted edit, human edited for style or tone",
        "rewrite": "predicted rewrite, human edited for missing context",
    }
    rows = [
        [
            f"{_e(name)}<small>{_e(note.get(name, ''))}</small>",
            f"{_int(c['right'])} / {_int(c['total'])}",
            _pct(c["accuracy"]),
        ]
        for name, c in classes.items()
        if c["total"]
    ]
    table = (
        _table([("Predicted", False), ("Right", True), ("Accuracy", True)], rows)
        if rows
        else NO_DATA
    )
    return _section(
        "prediction",
        "Prediction",
        f'<div class="tiles">{tile}</div>',
        line,
        "<h3>By predicted class</h3>",
        table,
    )


def _gaps(m: dict[str, Any]) -> str:
    g = m.get("gaps") or {}
    total = g.get("total", 0)
    tile = _tile(
        _pct(g.get("user_only_share")), f"of {_int(total)} missing facts only the user knows"
    )
    kind_colors = {"user_only": "s3", "retrievable": "n1", "other": "n2"}
    kinds = g.get("by_kind") or {}
    kind_rows = [
        (k.replace("_", " "), v, kind_colors.get(k, "n2"), _int(v)) for k, v in kinds.items()
    ]
    kind_chart = hbars(
        "Missing facts: only the user knows vs retrievable",
        kind_rows if total else [],
        caption="User-only facts call for asking; retrievable ones for better retrieval.",
    )
    cat_rows = [
        (k.replace("_", " "), v, "n3", _int(v)) for k, v in (g.get("by_category") or {}).items()
    ]
    cat_chart = hbars("Missing facts by category", cat_rows)
    return _section(
        "gaps", "Context gaps", f'<div class="tiles">{tile}</div>', kind_chart, cat_chart
    )


def _replays(m: dict[str, Any]) -> str:
    runs = m.get("replays") or []
    if not runs:
        return _section(
            "replays",
            "Replays",
            f'<div class="tiles">{_tile("–", "no replay recorded yet")}</div>',
            NO_DATA,
        )
    last = runs[-1]
    tile = _tile(
        _dec(last["candidate_mean"]),
        f"similarity to the human text, latest candidate ({last['name']}); baseline "
        f"{_dec(last['baseline_mean'])}",
    )
    rows = []
    for r in runs:
        bars = mini_bars(
            f"{r['name']}: baseline {_dec(r['baseline_mean'])}, "
            f"candidate {_dec(r['candidate_mean'])}",
            [("B", r["baseline_mean"], "n1"), ("C", r["candidate_mean"], "s1")],
        )
        run = (
            f"{_e(r['name'])}<small>{_e(r['created_at'])} · {_e(r['model'] or '?')} · "
            f"n={_int(r['n'])}</small>"
        )
        rows.append(
            [
                run,
                bars,
                f"{_dec(r['baseline_mean'])} → {_dec(r['candidate_mean'])}",
                f"{_int(r['improved'])} / {_int(r['regressed'])}",
            ]
        )
    table = _table(
        [("Candidate", False), ("Bars", False), ("Mean", True), ("Up / down", True)], rows
    )
    return _section(
        "replays",
        "Replays",
        f'<div class="tiles">{tile}</div>',
        _legend([("baseline (B)", "n1"), ("candidate (C)", "s1")]),
        table,
    )


def _outcomes(m: dict[str, Any]) -> str:
    o = m.get("outcomes") or {}
    by_label = o.get("by_label") or {}
    accepted = by_label.get("accept")
    tile = _tile(
        _pct(accepted["rate"]) if accepted else "–",
        "of accepted drafts got a reply"
        + (f" ({accepted['replied']} of {accepted['linked']} linked)" if accepted else ""),
    )

    def rows(groups: dict[str, Any]) -> list[tuple[str, float, str, str]]:
        return [
            (
                name.replace("_", " "),
                g["rate"] or 0,
                "n3",
                f"{_pct(g['rate'])} ({g['replied']}/{g['linked']})",
            )
            for name, g in groups.items()
        ]

    kinds = o.get("kinds") or {}
    kind_rows = [[_e(k.replace("_", " ")), _int(v)] for k, v in kinds.items()]
    return _section(
        "outcomes",
        "Outcomes",
        f'<div class="tiles">{tile}</div>',
        hbars("Reply rate by decision", rows(by_label), vmax=1),
        hbars("Reply rate by edit category", rows(o.get("by_edit_category") or {}), vmax=1),
        "<h3>Outcomes recorded</h3>",
        _table([("Kind", False), ("Count", True)], kind_rows) if kind_rows else NO_DATA,
    )


def render_html(metrics: dict[str, Any], *, generated_at: datetime) -> str:
    """The whole dashboard as one self-contained HTML document."""
    stamp = generated_at.strftime("%Y-%m-%d %H:%M %Z").strip()
    body = "".join(
        f(metrics) for f in (_totals, _triage, _drafting, _prediction, _gaps, _replays, _outcomes)
    )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<meta name="color-scheme" content="light dark">'
        f"<title>Relay eval dashboard</title><style>{CSS}</style></head><body><main>"
        "<header><h1>Relay eval dashboard</h1>"
        f'<p class="meta" id="generated">Generated {_e(stamp)}</p>'
        '<p class="note">All numbers are aggregates; no message content is shown.</p>'
        '<p class="note"><a href="/graph">Context graph</a></p></header>'
        f"{body}</main></body></html>"
    )
