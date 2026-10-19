"""Small helpers shared by tests."""

from datetime import UTC, datetime, timedelta


def at(week_start: str, days: int = 0) -> datetime:
    """UTC timestamp `days` after a YYYY-MM-DD date, at noon."""
    base = datetime.fromisoformat(week_start).replace(hour=12, tzinfo=UTC)
    return base + timedelta(days=days)
