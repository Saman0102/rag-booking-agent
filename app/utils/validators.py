"""Small standalone validation helpers used across services."""

from __future__ import annotations

from datetime import UTC, date, datetime


def is_future_date(value: date) -> bool:
    return value >= datetime.now(UTC).date()
