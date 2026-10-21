import re
from html.parser import HTMLParser

from dashboard_world import ADDRESSES, GAP_FREE_TEXT, NOW, SUBJECT, seed_world
from relay.dashboard import metrics, render


def page(conn, **kw):
    return render.render_html(metrics.collect(conn, now=NOW, **kw), generated_at=NOW)


class Collect(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags: list[tuple[str, dict]] = []
        self.text: list[str] = []

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))

    def handle_data(self, data):
        self.text.append(data)


def parse(html):
    p = Collect()
    p.feed(html)
    return p


def test_sections_in_order_and_header(conn):
    seed_world(conn)
    html = page(conn)
    ids = re.findall(r'<section id="(\w+)"', html)
    assert ids == ["totals", "triage", "drafting", "prediction", "gaps", "replays", "outcomes"]
    assert "<h1>Relay eval dashboard</h1>" in html
    assert "Generated 2026-10-21 15:00 UTC" in html
    assert "aggregates" in html and "no message content" in html


def test_page_leaks_no_addresses_subjects_or_text(conn):
    seed_world(conn)
    html = page(conn)
    body = re.sub(r"<style>.*?</style>", "", html, flags=re.S)  # CSS has @media
    visible = "\n".join(parse(body).text)
    without_stamp = "\n".join(line for line in visible.splitlines() if "Generated" not in line)
    assert "@" not in without_stamp
    assert not re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", html)
    for secret in (SUBJECT, *ADDRESSES, "ZZ body", "ZZ draft", GAP_FREE_TEXT, "meeting time"):
        assert secret not in html


def test_self_contained_no_external_requests_or_scripts(conn):
    seed_world(conn)
    html = page(conn)
    p = parse(html)
    names = {t for t, _ in p.tags}
    assert not names & {"script", "link", "img", "iframe", "object", "embed"}
    assert "http://" not in html.replace("http://www.w3.org", "") and "https://" not in html
    assert "url(" not in html and "@import" not in html
    assert 'name="viewport"' in html


def test_design_tokens_dark_mode_and_phone_layout(conn):
    html = page(conn)
    for token in ("#fcfcfb", "#0b0b0b", "#52514e", "#2a78d6", "#eb6834", "#1baf7a", "#eda100"):
        assert token in html
    for token in ("#1a1a19", "#f0efec", "#c3c2b7", "#3987e5", "#d95926", "#199e70", "#c98500"):
        assert token in html
    assert '@media (prefers-color-scheme: dark){:root:not([data-theme="light"])' in html
    assert ':root[data-theme="dark"]' in html
    assert re.search(r"body\{margin:0;background:var\(--surface\)", html)
    assert "padding:16px" in html
    # no series colour is ever used as a text colour
    assert not re.search(r"color:var\(--(series|neutral)", html.replace("background:var", ""))


def test_every_chart_has_title_and_hidden_table(conn):
    seed_world(conn)
    html = page(conn)
    p = parse(html)
    charts = [a for t, a in p.tags if t == "svg" and a.get("class") == "chart"]
    assert len(charts) >= 8
    figures = re.findall(r"<figure>.*?</figure>", html, flags=re.S)
    with_chart = [f for f in figures if 'class="chart"' in f]
    assert len(with_chart) == len(charts)
    for f in with_chart:
        assert re.search(r"<svg[^>]*><title>[^<]+</title>", f)
        assert '<table class="sr-only">' in f
    for svg in re.findall(r"<svg.*?</svg>", html, flags=re.S):
        assert 'viewBox="0 0 ' in svg and "<title>" in svg


def test_hidden_table_carries_the_same_numbers(conn):
    seed_world(conn)
    html = page(conn)
    fig = next(
        f
        for f in re.findall(r"<figure>.*?</figure>", html, flags=re.S)
        if "Decisions per week" in f
    )
    rows = re.findall(r"<tr>(.*?)</tr>", fig.split("<tbody>")[1], flags=re.S)
    cells = {
        re.findall(r"<td>(.*?)</td>", r)[0]: re.findall(r"<td>(.*?)</td>", r)[1:] for r in rows
    }
    # accept, edit style, edit missing, respond, ignore
    assert cells["2026-10-12"] == ["1", "1", "0", "0", "1"]
    assert cells["2026-10-19"] == ["1", "1", "1", "1", "2"]


def test_live_inbox_section_renders_chart_legend_table_and_tile(conn):
    seed_world(conn)
    html = page(conn)
    fig = next(
        f
        for f in re.findall(r"<figure>.*?</figure>", html, flags=re.S)
        if "Live inbox decisions per week" in f
    )
    assert html.index("Decisions per week, by label") < html.index(fig)
    assert fig.index('<ul class="legend">') < fig.index("<svg")
    for cls in ("s1", "s2", "n1", "s3", "s4"):
        assert f'<rect class="{cls}"' in fig and f'<i class="{cls}"></i>' in fig
    head = re.findall(r"<th>(.*?)</th>", fig)
    assert head == [
        "period", "accept", "edit", "respond", "ignore reply", "ignore followup"
    ]  # fmt: skip
    rows = re.findall(r"<tr>(.*?)</tr>", fig.split("<tbody>")[1], flags=re.S)
    cells = {
        re.findall(r"<td>(.*?)</td>", r)[0]: re.findall(r"<td>(.*?)</td>", r)[1:] for r in rows
    }
    assert cells["2026-10-12"] == ["0", "1", "0", "1", "0"]
    assert cells["2026-10-19"] == ["1", "1", "1", "0", "1"]
    assert "ignores per accept, last 4 weeks" in html
    assert "falling is good: drafts worth opening" in html
    assert '<div class="num">2.00</div>' in html


def test_live_inbox_ratio_tile_without_accepts_shows_dash(conn):
    html = render.render_html(metrics.collect(conn, now=NOW), generated_at=NOW)
    assert '<div class="num">–</div><p class="caption">ignores per accept' in html


def test_legend_only_for_multi_series_charts(conn):
    seed_world(conn)
    html = page(conn)
    for f in re.findall(r"<figure>.*?</figure>", html, flags=re.S):
        series = len(set(re.findall(r'<(?:rect|circle) class="(s\d|n\d)"', f)))
        if "Accept rate per week" in f or "Prediction accuracy" in f or "decided by rules" in f:
            assert "legend" not in f  # one series: no legend
        if "Decisions per week" in f or "Messages triaged per day" in f:
            assert "legend" in f and series >= 2


def test_marks_follow_thin_mark_rules(conn):
    seed_world(conn)
    html = page(conn)
    assert "stroke-width:2" in html  # 2px lines
    radii = {float(r) for r in re.findall(r'<circle[^>]* r="([\d.]+)"', html)}
    assert radii and min(radii) * 2 >= 8  # markers are at least 8px across


def test_empty_database_renders_no_data_lines(conn):
    html = render.render_html(metrics.collect(conn, now=NOW), generated_at=NOW)
    assert html.count("no data yet") >= 8
    assert "Traceback" not in html
    assert re.findall(r'<section id="(\w+)"', html)[-1] == "outcomes"


def test_render_tolerates_empty_metrics_dict():
    html = render.render_html({}, generated_at=NOW)
    assert "Relay eval dashboard" in html and "no data yet" in html


def test_values_are_html_escaped():
    data = {"replays": [{
        "name": "<b>x</b>", "created_at": "2026-10-21", "model": "m", "n": 1,
        "baseline_mean": 0.1, "candidate_mean": 0.2, "improved": 1, "regressed": 0,
    }]}  # fmt: skip
    html = render.render_html(data, generated_at=NOW)
    assert "<b>x</b>" not in html and "&lt;b&gt;x&lt;/b&gt;" in html
