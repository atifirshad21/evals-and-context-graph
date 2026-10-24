"""`relay triage ...` sub-app. The main CLI mounts `app`."""

from __future__ import annotations

import typer

from relay import db
from relay.dashboard import store
from relay.triage import backfill, digest, followups, graph
from relay.triage.model import TRIAGE_MODEL
from relay.triage.prompts import PROMPT_VERSION
from relay.triage.rules import RULES_VERSION

app = typer.Typer(help="Triage: decide ignore / notify / draft reply / draft follow-up.")

EmailOption = typer.Option(..., "--email", help="Account email address.")


@app.command()
def run(
    email: str = EmailOption,
    days: int = typer.Option(7, "--days", help="Look back this many days."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Decide but do not log."),
) -> None:
    """Triage untriaged inbound messages. Calls the model for anything the rules skip."""
    with db.connect() as conn:
        decisions = graph.triage_pending(conn, email, since_days=days, dry_run=dry_run)
    for d in decisions:
        by = (d.model or "?").removeprefix("rule:")
        typer.echo(f"{d.label:<14} {by:<22} {d.reason}")
    suffix = " (dry run, nothing logged)" if dry_run else ""
    typer.echo(f"{len(decisions)} message(s) triaged{suffix}")


@app.command("followups")
def followups_cmd(
    email: str = EmailOption,
    silence_days: int = typer.Option(7, "--silence-days"),
    max_silence_days: int = typer.Option(
        30,
        "--max-silence-days",
        help="Skip threads silent longer than this (treated as closed).",
    ),
    dry_run: bool = typer.Option(False, "--dry-run"),
    audit: bool = typer.Option(
        False,
        "--audit",
        help="Do not look for new candidates: check every existing follow-up draft against "
        "today's rules (closed thread, two nudges already sent) as of its creation.",
    ),
) -> None:
    """Find threads where the user spoke last and nobody has answered."""
    if audit:
        with db.connect() as conn:
            typer.echo(followups.audit_text(followups.audit_followup_drafts(conn, email)))
        return
    with db.connect() as conn:
        found = followups.find_followup_candidates(
            conn,
            email,
            silence_days=silence_days,
            max_silence_days=max_silence_days,
            dry_run=dry_run,
        )
    candidates = [c for c in found if not c.skipped]
    skipped = [c for c in found if c.skipped]
    for c in candidates:
        state = "already logged" if c.already_recorded else ("dry run" if dry_run else "logged")
        typer.echo(f"{c.days_silent:>3}d silent  {c.subject or '(no subject)'}  [{state}]")
    for c in skipped:
        typer.echo(
            f"{c.days_silent:>3}d silent  {c.subject or '(no subject)'}  "
            f"[skipped, {c.skip_reason}: {c.skip_detail}]"
        )
    closed = sum(c.skip_reason == followups.SKIP_CLOSED for c in skipped)
    capped = sum(c.skip_reason == followups.SKIP_CAPPED for c in skipped)
    typer.echo(f"{len(candidates)} follow-up candidate(s) (closed {closed}, capped {capped})")


@app.command("eval")
def eval_cmd(
    email: str = EmailOption,
    limit: int | None = typer.Option(None, "--limit", help="Evaluate at most N messages."),
    rules_only: bool = typer.Option(
        False,
        "--rules-only",
        help="Never call the model: messages the rules do not decide are reported as "
        "undecided. Free to run.",
    ),
    model_only: bool = typer.Option(
        False,
        "--model-only",
        help="Evaluate only the messages the rules do not decide (rule-decided ones are "
        "counted and skipped), to see the model on the hard cases.",
    ),
    repeats: int = typer.Option(
        1,
        "--repeats",
        min=1,
        help="Call the model N times per model-decided message and report how often the "
        "label flips. Cost scales with N: N times the API calls.",
    ),
    sample: str = typer.Option(
        "recent",
        "--sample",
        help="recent = the newest N messages. stratified = up to N/2 messages the user "
        "replied to plus the rest not replied to, so recall has positives to measure.",
    ),
    no_record: bool = typer.Option(
        False,
        "--no-record",
        help="Do not save the result as an eval_runs row (the dashboard reads those).",
    ),
) -> None:
    """Score triage against history (no triage decisions are logged; the result is saved
    to eval_runs unless --no-record). Messages the rules do not
    decide are sent to the model, which costs API credits (use --rules-only to avoid it)."""
    if sample not in backfill.SAMPLES:
        raise typer.BadParameter(f"--sample must be one of: {', '.join(backfill.SAMPLES)}")
    if rules_only and model_only:
        raise typer.BadParameter("--rules-only and --model-only cannot be combined")
    if rules_only and repeats > 1:
        raise typer.BadParameter(
            "--repeats needs the model, so it cannot be used with --rules-only"
        )
    with db.connect() as conn:
        report = backfill.evaluate(
            conn,
            email,
            limit=limit,
            rules_only=rules_only,
            model_only=model_only,
            repeats=repeats,
            sample=sample,
        )
        if not no_record:
            store.insert_eval_run(
                conn,
                "triage_eval",
                f"{RULES_VERSION}+{PROMPT_VERSION}",
                email,
                {
                    "limit": limit,
                    "sample": sample,
                    "rules_version": RULES_VERSION,
                    "prompt_version": PROMPT_VERSION,
                    "model": None if rules_only else TRIAGE_MODEL,
                    "rules_only": rules_only,
                    "model_only": model_only,
                    "repeats": repeats,
                },
                _eval_metrics(report),
            )
    typer.echo(report.as_text())


def _eval_metrics(report: backfill.EvalReport) -> dict:
    """Aggregates of an eval report for eval_runs.metrics: counts and rates, no message text."""
    needs = sum(report.matrix.get(backfill.NEEDS_REPLY, {}).values())
    no_reply = sum(report.matrix.get(backfill.NO_REPLY, {}).values())
    return {
        "precision": report.precision,
        "recall": report.recall,
        "drafted": report.true_positives + report.false_positives,
        "needs_reply": needs,
        "no_reply": no_reply,
        "missed": report.missed_replies,
        "missed_by_label": report.missed_replies_by_label(),
        "rules_share": report.rule_share,
        "model_share": report.model_share,
        "labels": report.predicted_counts(),
    }


@app.command("digest")
def digest_cmd(
    email: str = EmailOption,
    days: int = typer.Option(1, "--days"),
    show_ignored: bool = typer.Option(
        False, "--show-ignored", help="Also list ignored (bulk) mail, not just notify."
    ),
) -> None:
    """Ranked digest of recent notify skips and caught misses, so wrong skips can be spotted."""
    with db.connect() as conn:
        typer.echo(digest.skipped_digest(conn, email, days=days, show_ignored=show_ignored))


@app.command()
def misses(email: str = EmailOption) -> None:
    """Log skipped messages the user replied to by hand."""
    with db.connect() as conn:
        count = digest.detect_misses(conn, email)
    typer.echo(f"{count} new miss(es) logged")
