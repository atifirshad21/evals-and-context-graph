"""`relay dashboard ...` sub-app. The main CLI mounts `app`."""

from __future__ import annotations

from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Annotated

import typer

from relay import db
from relay.dashboard import metrics, render

app = typer.Typer(help="Eval dashboard: one self-contained HTML page of aggregate metrics.")

DEFAULT_OUT = Path("reports/dashboard.html")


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


def make_handler(weeks: int) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - http.server API
            if self.path.split("?")[0] != "/":
                self.send_error(404)
                return
            try:
                payload = build_page(weeks).encode("utf-8")
            except Exception as exc:  # noqa: BLE001 - show the failure, keep serving
                self.send_error(500, f"dashboard build failed: {type(exc).__name__}")
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

    return Handler


@app.command()
def serve(
    port: int = typer.Option(8765, "--port"),
    weeks: int = typer.Option(12, "--weeks", min=1),
) -> None:
    """Serve the dashboard on localhost, rebuilt from the database on every request."""
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(weeks))
    typer.echo(f"http://127.0.0.1:{port}/  (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        typer.echo("stopped")
    finally:
        server.server_close()
