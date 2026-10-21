"""Aggregates for the eval dashboard.

`collect` returns plain JSON-serialisable numbers and enum-like names only. It never selects
an email address, person or account name, subject, body or draft text, so whatever is built
from it (the HTML page, a screenshot, a write-up) cannot leak other people's mail.

Windows: the weekly series cover the last `weeks` ISO weeks (Monday start, UTC, oldest first,
empty weeks included as zeros). `inbox_weekly` is the live-inbox slice of the decisions
(source = 'inbox') with ignores split by the draft's kind. The `overall` figures inside
decisions, edit categories and prediction cover the same window, so a chart and its headline
always agree. Gaps, outcomes, totals and the eval history are all-time.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import UTC, date, datetime, timedelta
from typing import Any

import psycopg

from relay.drafting.gaps import KINDS as GAP_KINDS
from relay.drafting.gaps import TAXONOMY_BY_ID
from relay.evals import scoring

DECISION_LABELS = ("accept", "edit", "respond", "ignore")
SOURCES = ("backfill", "inbox")
INBOX_SERIES = ("accept", "edit", "respond", "ignore_reply", "ignore_followup")
EDIT_CATEGORIES = ("style_tone", "missing_context")
TRIAGE_LABELS = ("ignore", "notify", "draft_reply", "draft_followup")
PREDICTIONS = ("accept", "edit", "rewrite")
OUTCOME_KINDS = ("replied", "meeting_booked", "no_reply_7d", "no_reply_14d")
TRIAGE_DAYS = 30
RATIO_WEEKS = 4
ANSWERED_IN_GMAIL = "answered in Gmail"

# The same mapping as the v_prediction_accuracy view and the backfill.
_CORRECT_SQL = """
    (dr.predicted_decision = 'accept'  and d.label = 'accept')
 or (dr.predicted_decision = 'edit'    and d.label = 'edit' and d.edit_category = 'style_tone')
 or (dr.predicted_decision = 'rewrite' and d.label = 'edit' and d.edit_category = 'missing_context')
"""


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def _week_start(day: date) -> date:
    return day - timedelta(days=day.weekday())


def _weeks(now: datetime, weeks: int) -> list[date]:
    first = _week_start(now.astimezone(UTC).date()) - timedelta(weeks=weeks - 1)
    return [first + timedelta(weeks=i) for i in range(weeks)]


def _start(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, tzinfo=UTC)


def _rows(conn: psycopg.Connection, query: str, params: tuple = ()) -> list[tuple]:
    return conn.execute(query, params).fetchall()


def _decisions_weekly(conn: psycopg.Connection, weeks: list[date]) -> list[dict[str, Any]]:
    counts: dict[tuple[date, str, str], int] = {}
    for week, label, source, n in _rows(
        conn,
        """
        select date_trunc('week', created_at at time zone 'UTC')::date, label, source, count(*)
        from decisions where created_at >= %s group by 1, 2, 3
        """,
        (_start(weeks[0]),),
    ):
        counts[(week, label, source)] = n
    out = []
    for week in weeks:
        by_source = {
            s: {lbl: counts.get((week, lbl, s), 0) for lbl in DECISION_LABELS} for s in SOURCES
        }
        total = {lbl: sum(by_source[s][lbl] for s in SOURCES) for lbl in DECISION_LABELS}
        out.append(
            {
                "week": week.isoformat(),
                "counts": total,
                "by_source": by_source,
                "accept_rate": _rate(total["accept"], total["accept"] + total["edit"]),
            }
        )
    return out


def _inbox_weekly(conn: psycopg.Connection, weeks: list[date]) -> list[dict[str, Any]]:
    """Live inbox decisions per week; an ignore is split by the kind of draft it dismissed."""
    counts: dict[tuple[date, str], int] = {}
    for week, key, n in _rows(
        conn,
        """
        select date_trunc('week', d.created_at at time zone 'UTC')::date,
               case when d.label = 'ignore' then 'ignore_' || dr.kind else d.label end,
               count(*)
        from decisions d join drafts dr on dr.id = d.draft_id
        where d.source = 'inbox' and d.created_at >= %s
        group by 1, 2
        """,
        (_start(weeks[0]),),
    ):
        counts[(week, key)] = n
    return [
        {"week": w.isoformat(), **{k: counts.get((w, k), 0) for k in INBOX_SERIES}} for w in weeks
    ]


def inbox_ratio_for(weekly: list[dict[str, Any]]) -> float | None:
    """Ignores per accept over the last RATIO_WEEKS weeks; None when nothing was accepted."""
    recent = weekly[-RATIO_WEEKS:]
    accepts = sum(w["accept"] for w in recent)
    ignores = sum(w["ignore_reply"] + w["ignore_followup"] for w in recent)
    return round(ignores / accepts, 4) if accepts else None


def _edit_categories(conn: psycopg.Connection, weeks: list[date]) -> dict[str, Any]:
    counts: dict[tuple[date, str], int] = {}
    for week, category, n in _rows(
        conn,
        """
        select date_trunc('week', created_at at time zone 'UTC')::date, edit_category, count(*)
        from decisions
        where label = 'edit' and edit_category is not null and created_at >= %s
        group by 1, 2
        """,
        (_start(weeks[0]),),
    ):
        counts[(week, category)] = n
    weekly = [
        {"week": w.isoformat(), **{c: counts.get((w, c), 0) for c in EDIT_CATEGORIES}}
        for w in weeks
    ]
    overall = {c: sum(row[c] for row in weekly) for c in EDIT_CATEGORIES}
    return {"overall": overall, "weekly": weekly}


def _prediction(conn: psycopg.Connection, weeks: list[date]) -> dict[str, Any]:
    rows = _rows(
        conn,
        f"""
        select date_trunc('week', dr.created_at at time zone 'UTC')::date,
               dr.predicted_decision, ({_CORRECT_SQL}) as correct, count(*)
        from drafts dr join decisions d on d.draft_id = dr.id
        where dr.predicted_decision is not null and dr.created_at >= %s
        group by 1, 2, 3
        """,  # noqa: S608 - constant fragment
        (_start(weeks[0]),),
    )
    per_week: dict[date, list[int]] = defaultdict(lambda: [0, 0])  # [correct, n]
    per_class: dict[str, list[int]] = {p: [0, 0] for p in PREDICTIONS}  # [right, total]
    for week, predicted, correct, n in rows:
        per_week[week][1] += n
        per_class[predicted][1] += n
        if correct:
            per_week[week][0] += n
            per_class[predicted][0] += n
    n_all = sum(v[1] for v in per_class.values())
    right_all = sum(v[0] for v in per_class.values())
    return {
        "overall": {"n": n_all, "correct": right_all, "accuracy": _rate(right_all, n_all)},
        "by_class": {
            p: {"right": v[0], "total": v[1], "accuracy": _rate(v[0], v[1])}
            for p, v in per_class.items()
        },
        "weekly": [
            {
                "week": w.isoformat(),
                "n": per_week[w][1],
                "correct": per_week[w][0],
                "accuracy": _rate(per_week[w][0], per_week[w][1]),
            }
            for w in weeks
        ],
    }


def _gaps(conn: psycopg.Connection) -> dict[str, Any]:
    by_kind = {k: 0 for k in GAP_KINDS}
    by_category: Counter[str] = Counter()
    for category, kind, n in _rows(
        conn, "select category, kind, count(*) from gap_labels group by 1, 2"
    ):
        by_kind[kind] += n
        # Category ids come from a fixed taxonomy; anything else is model free text, so
        # it is folded into "other" rather than shown.
        by_category[category if category in TAXONOMY_BY_ID else "other"] += n
    total = sum(by_kind.values())
    return {
        "total": total,
        "by_kind": by_kind,
        "by_category": dict(sorted(by_category.items(), key=lambda kv: (-kv[1], kv[0]))),
        "user_only_share": _rate(by_kind["user_only"], total),
    }


def _triage_daily(conn: psycopg.Connection, now: datetime) -> list[dict[str, Any]]:
    today = now.astimezone(UTC).date()
    days = [today - timedelta(days=i) for i in range(TRIAGE_DAYS - 1, -1, -1)]
    since = _start(days[0])
    by_label: dict[tuple[date, str], int] = {}
    by_who: dict[tuple[date, bool], int] = {}
    for day, label, by_rule, n in _rows(
        conn,
        """
        select (created_at at time zone 'UTC')::date, label, coalesce(model like 'rule:%%', false),
               count(*)
        from triage_decisions where created_at >= %s group by 1, 2, 3
        """,
        (since,),
    ):
        by_label[(day, label)] = by_label.get((day, label), 0) + n
        by_who[(day, by_rule)] = by_who.get((day, by_rule), 0) + n
    misses = {
        day: n
        for day, n in _rows(
            conn,
            "select (created_at at time zone 'UTC')::date, count(*) from triage_misses "
            "where created_at >= %s group by 1",
            (since,),
        )
    }
    out = []
    for day in days:
        labels = {lbl: by_label.get((day, lbl), 0) for lbl in TRIAGE_LABELS}
        rules, model = by_who.get((day, True), 0), by_who.get((day, False), 0)
        out.append(
            {
                "day": day.isoformat(),
                "labels": labels,
                "total": sum(labels.values()),
                "rules": rules,
                "model": model,
                "rules_share": _rate(rules, rules + model),
                "misses": misses.get(day, 0),
            }
        )
    return out


def _eval_runs(conn: psycopg.Connection, kind: str) -> list[tuple]:
    return _rows(
        conn,
        "select name, created_at, config, metrics from eval_runs where kind = %s "
        "order by created_at, id",
        (kind,),
    )


def _triage_evals(conn: psycopg.Connection) -> list[dict[str, Any]]:
    out = []
    for name, created_at, config, metrics in _eval_runs(conn, "triage_eval"):
        mode = (
            "rules_only"
            if config.get("rules_only")
            else "model_only"
            if config.get("model_only")
            else "full"
        )
        out.append(
            {
                "name": name,
                "created_at": created_at.astimezone(UTC).date().isoformat(),
                "sample": config.get("sample"),
                "mode": mode,
                "precision": metrics.get("precision"),
                "recall": metrics.get("recall"),
                "missed": metrics.get("missed"),
                "rules_share": metrics.get("rules_share"),
            }
        )
    return out


def _replays(conn: psycopg.Connection) -> list[dict[str, Any]]:
    return [
        {
            "name": name,
            "created_at": created_at.astimezone(UTC).date().isoformat(),
            "model": config.get("model"),
            "n": metrics.get("n"),
            "baseline_mean": metrics.get("baseline_mean"),
            "candidate_mean": metrics.get("candidate_mean"),
            "improved": metrics.get("improved"),
            "regressed": metrics.get("regressed"),
        }
        for name, created_at, config, metrics in _eval_runs(conn, "replay")
    ]


def _reply_rates(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    return {
        group: {"replied": replied, "linked": linked, "rate": _rate(replied, linked)}
        for group, (replied, linked) in scoring.reply_rates(rows, key).items()
    }


def _outcomes(conn: psycopg.Connection) -> dict[str, Any]:
    rows = scoring.decision_outcomes(conn)
    kinds = {k: 0 for k in OUTCOME_KINDS}
    for kind, n in _rows(conn, "select kind, count(*) from outcomes group by 1"):
        kinds[kind] = n
    return {
        "by_label": _reply_rates(rows, "label"),
        "by_edit_category": _reply_rates(
            [r for r in rows if r["label"] == "edit"], "edit_category"
        ),
        "kinds": kinds,
    }


def _totals(conn: psycopg.Connection) -> dict[str, int]:
    def count(table: str) -> int:
        (n,) = conn.execute(f"select count(*) from {table}").fetchone()  # type: ignore[misc]  # noqa: S608
        return n

    (resolved,) = conn.execute(
        "select count(*) from decisions where feedback like %s", (ANSWERED_IN_GMAIL + "%",)
    ).fetchone()  # type: ignore[misc]
    return {
        "messages": count("messages"),
        "threads": count("threads"),
        "triage_decisions": count("triage_decisions"),
        "decisions": count("decisions"),
        "drafts": count("drafts"),
        "outcomes": count("outcomes"),
        "cards_resolved_in_gmail": resolved,
    }


def collect(
    conn: psycopg.Connection, *, weeks: int = 12, now: datetime | None = None
) -> dict[str, Any]:
    """All dashboard aggregates as a JSON-serialisable dict. See the module docstring."""
    if weeks < 1:
        raise ValueError("weeks must be at least 1")
    now = now or datetime.now(UTC)
    window = _weeks(now, weeks)
    inbox_weekly = _inbox_weekly(conn, window)
    return {
        "weeks": weeks,
        "totals": _totals(conn),
        "decisions_weekly": _decisions_weekly(conn, window),
        "inbox_weekly": inbox_weekly,
        "inbox_ratio": inbox_ratio_for(inbox_weekly),
        "edit_categories": _edit_categories(conn, window),
        "prediction": _prediction(conn, window),
        "gaps": _gaps(conn),
        "triage_daily": _triage_daily(conn, now),
        "triage_evals": _triage_evals(conn),
        "replays": _replays(conn),
        "outcomes": _outcomes(conn),
    }
