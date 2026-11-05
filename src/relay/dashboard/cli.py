"""`relay dashboard ...` sub-app. The main CLI mounts `app`."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Annotated
from urllib.parse import parse_qs, urlsplit

import typer

from relay import db
from relay.dashboard import graph_page, graph_view, metrics, render

app = typer.Typer(help="Eval dashboard: one self-contained HTML page of aggregate metrics.")

DEFAULT_OUT = Path("reports/dashboard.html")
HOST = "127.0.0.1"  # local only: the graph page shows names and thread subjects
LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "[::1]"})


def build_page(weeks: int) -> str:
    """Collect fresh metrics and render the page."""
    with db.connect() as conn:
        data = metrics.collect(conn, weeks=weeks)
    return render.render_html(data, generated_at=datetime.now(UTC))


@app.command()
def build(
    out: Annotated[Path, typer.Option("--out", help="Where to write the HTML file.")] = DEFAULT_OUT,
    weeks: int = typer.Option(12, "--weeks", min=1, help="Weeks of history in weekly charts."),
) -> None:
    """Write the dashboard to a single HTML file."""
    page = build_page(weeks)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    typer.echo(str(out))


def build_graph_json(company: str | None, include_people: bool, redact: bool = False) -> str:
    """The context graph as JSON, read fresh from the database."""
    with db.connect() as conn:
        data = graph_view.graph_payload(
            conn, company=company, include_people=include_people, redact=redact
        )
    return json.dumps(data)


def _flag(query: dict[str, list[str]], name: str) -> bool:
    return query.get(name, [""])[0] == "1"


def make_handler(weeks: int) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, payload: str, content_type: str) -> None:
            body = payload.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 - http.server API
            # A page on another site must not be able to read this one through DNS rebinding.
            host = (self.headers.get("Host") or "").rpartition(":")[0] or self.headers.get("Host")
            if host not in LOCAL_HOSTS:
                self.send_error(403)
                return
            url = urlsplit(self.path)
            query = parse_qs(url.query)
            try:
                if url.path == "/":
                    self._send(build_page(weeks), "text/html; charset=utf-8")
                elif url.path == "/graph":
                    page = graph_page.render_graph_page(
                        redact=_flag(query, "redact"), film=_flag(query, "film")
                    )
                    self._send(page, "text/html; charset=utf-8")
                elif url.path == "/graph.json":
                    company = (query.get("company", [""])[0]).strip() or None
                    people = query.get("people", ["1"])[0] != "0"
                    redact = _flag(query, "redact")
                    self._send(build_graph_json(company, people, redact), "application/json")
                else:
                    self.send_error(404)
            except Exception as exc:  # noqa: BLE001 - show the failure, keep serving
                self.send_error(500, f"dashboard build failed: {type(exc).__name__}")

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

    return Handler


def make_server(port: int, weeks: int) -> ThreadingHTTPServer:
    """The dashboard server, bound to the loopback interface only."""
    return ThreadingHTTPServer((HOST, port), make_handler(weeks))


@app.command()
def serve(
    port: int = typer.Option(8765, "--port"),
    weeks: int = typer.Option(12, "--weeks", min=1),
) -> None:
    """Serve the dashboard on localhost, rebuilt from the database on every request."""
    server = make_server(port, weeks)
    typer.echo(f"http://{HOST}:{port}/  and http://{HOST}:{port}/graph  (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        typer.echo("stopped")
    finally:
        server.server_close()
