"""`relay watch`: keep the system live with one long-running command.

Each cycle syncs new mail, triages it, finds silent threads and missed emails, submits
every thread that needs a draft to the LangGraph server (so a card appears in Agent
Inbox), and links outcomes as replies arrive. It never sends mail: the user sends from
Gmail themselves, and the drafting graph only ever saves Gmail drafts after approval.

Every step runs in its own try/except, so one failure never stops the rest of the cycle.
Submissions are remembered in memory and in a small JSON file (`RELAY_WATCH_STATE`,
default `~/.relay-watch-state.json`) so a restart does not resubmit a thread inside 24h.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any, Protocol

import typer
from google.auth.exceptions import RefreshError

from relay import db
from relay.drafting.cli import pending_candidates
from relay.evals.outcomes import link_outcomes
from relay.gmail.auth import AuthError
from relay.gmail.sync import sync_account
from relay.triage.digest import detect_misses
from relay.triage.followups import find_followup_candidates
from relay.triage.graph import triage_pending

DEFAULT_SERVER = "http://localhost:2024"
ASSISTANT_ID = "relay_draft"
STATE_ENV = "RELAY_WATCH_STATE"
RESUBMIT_AFTER = timedelta(hours=24)
PRUNE_AFTER = timedelta(days=7)

_dumps = json.dumps

# Relay thread ids (str) submitted by this process; cleared only by a restart.
_SUBMITTED: set[str] = set()

app = typer.Typer(help="Keep the system live: sync, triage, submit drafts, link outcomes.")


class Http(Protocol):
    def post(self, url: str, json: dict) -> dict: ...

    def get(self, url: str) -> dict: ...


class UrllibHttp:
    """Minimal JSON-over-HTTP client built on urllib."""

    def __init__(self, timeout: float = 15.0):
        self.timeout = timeout

    def _call(self, request: urllib.request.Request) -> dict:
        with urllib.request.urlopen(request, timeout=self.timeout) as response:  # noqa: S310
            raw = response.read()
        if not raw:
            return {}
        try:
            data = json.loads(raw)
        except ValueError:
            return {}
        return data if isinstance(data, dict) else {"result": data}

    def post(self, url: str, json: dict) -> dict:  # noqa: A002 - mirrors the protocol
        request = urllib.request.Request(
            url,
            data=_dumps(json).encode(),
            headers={"content-type": "application/json"},
            method="POST",
        )
        return self._call(request)

    def get(self, url: str) -> dict:
        return self._call(urllib.request.Request(url, method="GET"))


@dataclass
class Submission:
    relay_thread_id: str
    kind: str
    subject: str | None
    langgraph_thread_id: str | None = None
    run_id: str | None = None


@dataclass
class WatchReport:
    at: datetime
    synced: dict[str, int] = field(default_factory=dict)  # account -> new messages stored
    auth_failed: list[str] = field(default_factory=list)  # accounts needing `relay gmail auth`
    triaged: dict[str, int] = field(default_factory=dict)  # label -> count
    followups: int = 0
    misses: int = 0
    submitted: list[Submission] = field(default_factory=list)
    already_submitted: int = 0
    server_reachable: bool | None = None  # None: no submission was attempted
    outcomes_inserted: int = 0
    errors: list[str] = field(default_factory=list)

    def as_text(self) -> str:
        stamp = self.at.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
        lines = [f"[{stamp}] watch cycle"]
        sync_bits = [f"{email} +{n} msgs" for email, n in self.synced.items()]
        sync_bits += [f"{email} AUTH FAILED" for email in self.auth_failed]
        lines.append("  sync: " + ("; ".join(sync_bits) if sync_bits else "nothing"))
        total = sum(self.triaged.values())
        labels = " ".join(f"{k}={v}" for k, v in sorted(self.triaged.items()))
        lines.append(f"  triage: {total} new" + (f" ({labels})" if labels else ""))
        lines.append(f"  followups: {self.followups} new; misses: {self.misses} new")
        if self.submitted:
            items = "; ".join(f'{s.kind} "{s.subject or "(no subject)"}"' for s in self.submitted)
            lines.append(f"  submitted {len(self.submitted)}: {items}")
        else:
            lines.append("  submitted: none")
        if self.already_submitted:
            lines[-1] += f" ({self.already_submitted} already in the inbox)"
        if self.server_reachable is False:
            lines.append("  server: unreachable, submission skipped this cycle")
        lines.append(f"  outcomes: {self.outcomes_inserted} new")
        for error in self.errors:
            lines.append(f"  ! {error}")
        return "\n".join(lines)


# --- state file -------------------------------------------------------------


def state_path() -> Path:
    override = os.environ.get(STATE_ENV)
    return Path(override).expanduser() if override else Path.home() / ".relay-watch-state.json"


def _parse_time(value: Any) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def load_state(path: Path, now: datetime) -> dict[str, dict[str, Any]]:
    """Read the state file, dropping entries older than 7 days. Unreadable file -> empty."""
    try:
        raw = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    state: dict[str, dict[str, Any]] = {}
    for key, entry in raw.items():
        when = _parse_time(entry.get("submitted_at")) if isinstance(entry, dict) else None
        if when is not None and now - when <= PRUNE_AFTER:
            state[key] = entry
    return state


def save_state(path: Path, state: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True))
    tmp.replace(path)


def _recently_submitted(state: dict[str, dict[str, Any]], key: str, now: datetime) -> bool:
    entry = state.get(key)
    when = _parse_time(entry.get("submitted_at")) if entry else None
    return when is not None and now - when < RESUBMIT_AFTER


# --- the cycle --------------------------------------------------------------


def _step(conn, fn):
    """Run `fn(conn)` on the caller's connection, or on a fresh one when `conn` is None.

    A fresh connection per step means a long step (Gmail quota backoff, an LLM call)
    cannot leave the next step holding a connection the pooler already dropped.
    """
    return fn(conn) if conn is not None else db.with_fresh_conn(fn)


def _all_accounts(conn) -> list[str]:
    return [r[0] for r in conn.execute("select email from accounts order by email")]


def _err(prefix: str, exc: Exception) -> str:
    return f"{prefix}: {type(exc).__name__}: {exc}"


def run_once(
    conn=None,
    *,
    server_url: str = DEFAULT_SERVER,
    accounts: list[str] | None = None,
    since_days: int = 2,
    silence_days: int = 7,
    submit: bool = True,
    http: Http | None = None,
    now: datetime | None = None,
    state_file: Path | None = None,
) -> WatchReport:
    """One cycle. Pass `conn=None` (the loop does) to give every step its own fresh
    connection with one reconnect retry; pass a connection (tests) to use it throughout."""
    now = now or datetime.now(UTC)
    report = WatchReport(at=now)
    http = http or UrllibHttp()
    server = server_url.rstrip("/")

    try:
        emails = list(accounts) if accounts is not None else _step(conn, _all_accounts)
    except Exception as exc:  # noqa: BLE001
        report.errors.append(_err("listing accounts", exc))
        emails = []

    # 1. incremental sync
    for email in emails:
        try:
            extra = {} if conn is not None else {"reconnect": db.connect}
            result = _step(
                conn, lambda c, email=email, extra=extra: sync_account(c, email, **extra)
            )
            report.synced[email] = result.messages_inserted
            for thread_id, message in getattr(result, "errors", []):
                report.errors.append(f"sync {email} thread {thread_id}: {message}")
        except (AuthError, RefreshError):
            report.auth_failed.append(email)
        except Exception as exc:  # noqa: BLE001
            report.errors.append(_err(f"sync {email}", exc))

    # 2. triage, silence detector, miss detection
    labels: Counter[str] = Counter()
    for email in emails:
        try:
            decisions = _step(
                conn, lambda c, email=email: list(triage_pending(c, email, since_days=since_days))
            )
            labels.update(d.label for d in decisions)
        except Exception as exc:  # noqa: BLE001
            report.errors.append(_err(f"triage {email}", exc))
        try:
            found = _step(
                conn,
                lambda c, email=email: list(
                    find_followup_candidates(c, email, silence_days=silence_days)
                ),
            )
            report.followups += sum(1 for c in found if not getattr(c, "already_recorded", False))
        except Exception as exc:  # noqa: BLE001
            report.errors.append(_err(f"followups {email}", exc))
        try:
            report.misses += int(_step(conn, lambda c, email=email: detect_misses(c, email)) or 0)
        except Exception as exc:  # noqa: BLE001
            report.errors.append(_err(f"misses {email}", exc))
    report.triaged = dict(labels)

    # 3. submit threads that want a draft
    if submit:
        _submit_candidates(conn, emails, server, http, now, report, state_file or state_path())

    # 4. link outcomes
    try:
        report.outcomes_inserted = int(_step(conn, link_outcomes).total_inserted)
    except Exception as exc:  # noqa: BLE001
        report.errors.append(_err("outcomes", exc))

    return report


def _submit_candidates(
    conn,
    emails: list[str],
    server: str,
    http: Http,
    now: datetime,
    report: WatchReport,
    path: Path,
) -> None:
    candidates = []
    seen: set[str] = set()
    for email in emails:
        try:
            found = _step(conn, lambda cn, email=email: list(pending_candidates(cn, email)))
            for c in found:
                if str(c.thread_id) not in seen:
                    seen.add(str(c.thread_id))
                    candidates.append(c)
        except Exception as exc:  # noqa: BLE001
            report.errors.append(_err(f"pending {email}", exc))

    state = load_state(path, now)
    todo = []
    for c in candidates:
        key = str(c.thread_id)
        if key in _SUBMITTED or _recently_submitted(state, key, now):
            report.already_submitted += 1
        else:
            todo.append(c)
    if not todo:
        return

    try:
        http.get(f"{server}/ok")
    except Exception as exc:  # noqa: BLE001 - unreachable server is reported, not raised
        report.server_reachable = False
        report.errors.append(_err(f"server {server} unreachable", exc))
        return
    report.server_reachable = True

    for c in todo:
        key = str(c.thread_id)
        try:
            created = http.post(f"{server}/threads", {})
            lg_thread = created["thread_id"]
            run = http.post(
                f"{server}/threads/{lg_thread}/runs",
                {
                    "assistant_id": ASSISTANT_ID,
                    "input": {"thread_id": key, "kind": c.kind, "skip_gmail": False},
                },
            )
        except Exception as exc:  # noqa: BLE001
            report.errors.append(_err(f"submit {c.subject or key}", exc))
            continue
        run_id = run.get("run_id") if isinstance(run, dict) else None
        _SUBMITTED.add(key)
        state[key] = {
            "langgraph_thread_id": lg_thread,
            "run_id": run_id,
            "submitted_at": now.isoformat(),
        }
        report.submitted.append(Submission(key, c.kind, c.subject, lg_thread, run_id))
        try:
            save_state(path, state)
        except OSError as exc:
            report.errors.append(_err("saving watch state", exc))


# --- the loop ----------------------------------------------------------------


def watch(interval_minutes: float = 10, **kwargs: Any) -> None:
    """Run `run_once` forever, printing each report. Ctrl-C stops it cleanly."""
    auth_streak: dict[str, int] = {}
    typer.echo(f"watching every {interval_minutes:g} min (Ctrl-C to stop)")
    try:
        while True:
            try:
                report = run_once(None, **kwargs)  # a fresh connection per step
            except Exception as exc:  # noqa: BLE001 - keep the loop alive
                typer.echo(_err("cycle failed", exc), err=True)
            else:
                typer.echo(report.as_text())
                for email in list(auth_streak):
                    if email not in report.auth_failed:
                        del auth_streak[email]
                for email in report.auth_failed:
                    auth_streak[email] = auth_streak.get(email, 0) + 1
                    typer.echo(f"run `relay gmail auth` for {email}", err=True)
            time.sleep(interval_minutes * 60)
    except KeyboardInterrupt:
        typer.echo("\nwatch stopped")


# --- CLI ----------------------------------------------------------------------

_Server = Annotated[str, typer.Option("--server", help="LangGraph server URL.")]
_SinceDays = Annotated[int, typer.Option("--since-days", min=1, help="Triage window in days.")]


@app.command("once")
def once_command(
    server: _Server = DEFAULT_SERVER,
    no_submit: Annotated[
        bool, typer.Option("--no-submit", help="Do not send threads to the server.")
    ] = False,
    since_days: _SinceDays = 2,
) -> None:
    """Run one watch cycle and print the report."""
    report = run_once(None, server_url=server, since_days=since_days, submit=not no_submit)
    typer.echo(report.as_text())
    for email in report.auth_failed:
        typer.echo(f"run `relay gmail auth` for {email}", err=True)


@app.command("loop")
def loop_command(
    interval: Annotated[float, typer.Option("--interval", min=0.1, help="Minutes per cycle.")] = 10,
    server: _Server = DEFAULT_SERVER,
    since_days: _SinceDays = 2,
) -> None:
    """Run watch cycles forever."""
    watch(interval_minutes=interval, server_url=server, since_days=since_days)
