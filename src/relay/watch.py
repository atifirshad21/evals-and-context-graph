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
from uuid import UUID

import typer
from google.auth.exceptions import RefreshError
from psycopg.rows import dict_row

from relay import db, repo
from relay.drafting.answered import counterpart_emails, user_replied_after
from relay.drafting.backfill import ACCEPT_THRESHOLD, MIN_REPLY_CHARS, similarity
from relay.drafting.cli import pending_candidates
from relay.drafting.context import gather
from relay.drafting.graph import model_name
from relay.drafting.judge import JudgeModel, classify_edit, compute_diff, judge_record
from relay.drafting.quoting import strip_quoted
from relay.evals.outcomes import link_outcomes
from relay.gmail.auth import AuthError
from relay.gmail.sync import sync_account
from relay.models import Decision
from relay.triage.context import not_draft_sql, not_reaction_sql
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

    def delete(self, url: str) -> dict: ...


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

    def delete(self, url: str) -> dict:
        return self._call(urllib.request.Request(url, method="DELETE"))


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
    resolved_accept: int = 0  # cards the user answered in Gmail, by decision label
    resolved_edit: int = 0
    resolved_ignore: int = 0
    resolved_subjects: list[str] = field(default_factory=list)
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
        if self.resolved_subjects:
            subjects = "; ".join(f'"{s}"' for s in self.resolved_subjects)
            lines.append(
                f"  answered in Gmail {len(self.resolved_subjects)} "
                f"(accept={self.resolved_accept} edit={self.resolved_edit} "
                f"ignore={self.resolved_ignore}): {subjects}"
            )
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
    judge_model: JudgeModel | None = None,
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

    # 3a. cards the user already answered in Gmail become decisions and are closed
    _resolve_step(conn, http, server, now, report, state_file or state_path(), judge_model,
                  close_cards=submit)  # fmt: skip

    # 3b. submit threads that want a draft
    if submit:
        _submit_candidates(conn, emails, server, http, now, report, state_file or state_path())

    # 4. link outcomes
    try:
        report.outcomes_inserted = int(_step(conn, link_outcomes).total_inserted)
    except Exception as exc:  # noqa: BLE001
        report.errors.append(_err("outcomes", exc))

    return report


def _resolve_step(
    conn,
    http: Http,
    server: str,
    now: datetime,
    report: WatchReport,
    path: Path,
    judge_model: JudgeModel | None,
    *,
    close_cards: bool,
) -> None:
    try:
        state = load_state(path, now)
        if not any(
            e.get("langgraph_thread_id") and not e.get("card_closed") for e in state.values()
        ):
            return
        resolutions, errors = _step(
            conn,
            lambda c: resolve_answered(
                c,
                http=http if close_cards else None,
                state=state,
                judge_model=judge_model,
                server=server,
                now=now,
            ),
        )
    except Exception as exc:  # noqa: BLE001
        report.errors.append(_err("resolving answered cards", exc))
        return
    report.errors.extend(errors)
    for r in resolutions:
        setattr(report, f"resolved_{r.label}", getattr(report, f"resolved_{r.label}") + 1)
        report.resolved_subjects.append(r.subject or "(no subject)")
    try:
        save_state(path, state)
    except OSError as exc:
        report.errors.append(_err("saving watch state", exc))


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
            "kind": c.kind,
            "message_id": str(c.message_id),
        }
        report.submitted.append(Submission(key, c.kind, c.subject, lg_thread, run_id))
        try:
            save_state(path, state)
        except OSError as exc:
            report.errors.append(_err("saving watch state", exc))


# --- cards answered in Gmail ---------------------------------------------------

ANSWERED_FEEDBACK = "answered in Gmail"
ANSWERED_ELSEWHERE_FEEDBACK = "answered in Gmail (other account/thread)"


@dataclass
class Resolution:
    relay_thread_id: str
    subject: str | None
    label: str  # accept | edit | ignore
    card_closed: bool


def _find_draft(conn, thread_id: str, kind: str | None, message_id: str | None) -> dict | None:
    """The draft the card showed: triggered by the submitted message for a reply, else the
    latest draft on the thread (followups have no trigger of their own)."""
    with conn.cursor(row_factory=dict_row) as cur:
        if message_id and kind != "followup":
            cur.execute(
                "select id, body, created_at from drafts where thread_id = %s "
                "and trigger_message_id = %s order by created_at desc, id limit 1",
                (thread_id, message_id),
            )
        else:
            cur.execute(
                "select id, body, created_at from drafts where thread_id = %s "
                "order by created_at desc, id limit 1",
                (thread_id,),
            )
        return cur.fetchone()


def _find_reply(conn, thread_id: str, after: datetime) -> dict | None:
    """The user's first real (non-draft, non-reaction) message in the thread after `after`."""
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            f"""
            select o.id, o.sent_at, coalesce(o.body_text, '') as body
            from messages o
            where o.thread_id = %s
              and o.direction = 'outbound'
              and {not_draft_sql("o")}
              and {not_reaction_sql("o")}
              and o.sent_at > %s
            order by o.sent_at, o.id
            limit 1
            """,
            (thread_id, after),
        )
        return cur.fetchone()


def _find_reply_elsewhere(conn, thread_id: str, after: datetime) -> dict | None:
    """The user's first real mail to this thread's counterpart, from any account or thread.

    Same shape as `_find_reply`, plus `feedback` naming the other thread and account.
    """
    addrs = counterpart_emails(conn, thread_id)
    msg = user_replied_after(conn, counterpart_emails=addrs, after=after) if addrs else None
    if msg is None:
        return None
    row = conn.execute("select email from accounts where id = %s", (msg.account_id,)).fetchone()
    return {
        "id": msg.id,
        "sent_at": msg.sent_at,
        "body": msg.body_text or "",
        "feedback": (
            f"{ANSWERED_ELSEWHERE_FEEDBACK} [thread {msg.thread_id}, account "
            f"{row[0] if row else msg.account_id}]"
        ),
    }


def _close_card(http: Http, server: str, entry: dict[str, Any]) -> str | None:
    """DELETE the Agent Inbox card's LangGraph thread. Returns an error text, or None."""
    try:
        http.delete(f"{server}/threads/{entry['langgraph_thread_id']}")
    except Exception as exc:  # noqa: BLE001
        if getattr(exc, "code", None) == 404:  # already gone, e.g. closed from the inbox
            return None
        return _err("closing card", exc)
    return None


def resolve_answered(
    conn,
    *,
    http: Http | None,
    state: dict[str, dict[str, Any]],
    judge_model: JudgeModel | None = None,
    dry_run: bool = False,
    server: str = DEFAULT_SERVER,
    now: datetime | None = None,
) -> tuple[list[Resolution], list[str]]:
    """Turn replies the user sent from Gmail into decisions, then close their cards.

    Mutates `state` (marks `resolved_at` / `card_closed`); the caller saves it. With
    `dry_run` nothing is written or deleted. With `http=None` decisions are recorded but
    cards are left open. Returns the resolutions and per-entry error messages.
    """
    now = now or datetime.now(UTC)
    server = server.rstrip("/")
    resolutions: list[Resolution] = []
    errors: list[str] = []
    judge = judge_model

    for key, entry in state.items():
        if not entry.get("langgraph_thread_id") or entry.get("card_closed"):
            continue
        try:
            label = entry.get("resolved_label")
            if not entry.get("resolved_at"):
                draft = _find_draft(conn, key, entry.get("kind"), entry.get("message_id"))
                if draft is None:
                    continue
                has_decision = conn.execute(
                    "select 1 from decisions where draft_id = %s", (draft["id"],)
                ).fetchone()
                if has_decision:
                    continue
                reply = _find_reply(conn, key, draft["created_at"])
                if reply is None:
                    reply = _find_reply_elsewhere(conn, key, draft["created_at"])
                if reply is None:
                    continue
                answered = reply.get("feedback", ANSWERED_FEEDBACK)
                final_body = strip_quoted(reply["body"])
                label, category, diff, judged = "ignore", None, None, None
                feedback = answered if "feedback" in reply else f"{answered} (short)"
                if len(final_body) >= MIN_REPLY_CHARS:
                    feedback = answered
                    score = similarity(draft["body"], final_body)
                    label = "accept" if score >= ACCEPT_THRESHOLD else "edit"
                    if label == "edit":
                        diff = compute_diff(draft["body"], final_body)
                        if not dry_run:
                            if judge is None:
                                from relay.drafting.model import AnthropicJudgeModel

                                judge = AnthropicJudgeModel()
                            bundle = gather(
                                conn, UUID(key), as_of=reply["sent_at"] - timedelta(seconds=1)
                            )
                            verdict = classify_edit(draft["body"], final_body, bundle, judge)
                            category = verdict.category
                            judged = judge_record(verdict, model_name(judge))
                if not dry_run:
                    repo.insert_decision(
                        conn,
                        Decision(
                            draft_id=draft["id"],
                            label=label,  # type: ignore[arg-type]
                            final_body=final_body,
                            edit_category=category,  # type: ignore[arg-type]
                            diff=diff,
                            judge=judged,
                            feedback=feedback,
                            source="inbox",
                        ),
                    )
                    entry["resolved_at"] = now.isoformat()
                    entry["resolved_label"] = label
                    entry["card_closed"] = False
                fresh = True
            else:
                fresh = False  # decision recorded in an earlier cycle: only the DELETE is left
            closed = False
            if not dry_run and http is not None:
                error = _close_card(http, server, entry)
                closed = error is None
                if error:
                    errors.append(error)
                entry["card_closed"] = closed
            if fresh:
                row = conn.execute("select subject from threads where id = %s", (key,)).fetchone()
                resolutions.append(Resolution(key, row[0] if row else None, label, closed))
        except Exception as exc:  # noqa: BLE001 - one bad entry must not block the rest
            errors.append(_err(f"resolve {key}", exc))
    return resolutions, errors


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
