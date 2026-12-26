import json
from collections.abc import Mapping
from datetime import UTC, datetime, tzinfo
from types import MappingProxyType
from typing import Final
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

_WEEKDAYS_EN: Final[Mapping[int, str]] = MappingProxyType({
    1: "Monday",
    2: "Tuesday",
    3: "Wednesday",
    4: "Thursday",
    5: "Friday",
    6: "Saturday",
    7: "Sunday",
})

_EPOCH: Final = datetime(1970, 1, 1, tzinfo=UTC)
_SECONDS_PER_DAY: Final[int] = 86_400


def _format_utc_offset(now: datetime) -> str:
    """Format an aware datetime's UTC offset as '+HHMM' or '-HHMM'."""
    offset = now.utcoffset()
    if offset is None:
        raise ValueError(f"_format_utc_offset requires an aware datetime, got naive: {now!r}")

    total_seconds = int(offset.total_seconds())
    sign = '+' if total_seconds >= 0 else '-'
    total_seconds = abs(total_seconds)
    hours, rem = divmod(total_seconds, 3600)
    minutes = rem // 60

    return f'{sign}{hours:02d}{minutes:02d}'


def get_datetime(timezone: str | None = None, *, _now: datetime | None = None) -> str:
    """
    Return the current date and time in the given IANA timezone (UTC by default) as a JSON-encoded string.

    CONTRACT: ``timezone`` is assumed already validated by ``GetDatetimeArgs`` (``None`` or a valid IANA name);
    ``timezone=""`` is treated as UTC, while unvalidated invalid keys raise ``ZoneInfoNotFoundError`` or
    ``ValueError`` (malformed ``ZoneInfo`` key syntax). Without ``tzdata`` the default UTC path still works via
    stdlib ``datetime.UTC``, while non-UTC requests are rejected at validation time. ``_now`` is a test-only
    injection point — see Args.

    Args:
        timezone: IANA timezone name, or ``None`` / ``""`` for UTC (ignored for conversion when ``_now`` is provided).
        _now: Test-only injection point. If provided, must be an aware datetime; it is used as-is instead of
            ``datetime.now(tz)`` without converting it to ``timezone``. Production callers must not pass this.

    Returns:
        JSON-encoded object with the following fields:
            - datetime: ISO-8601 timestamp with offset (second precision)
            - timezone: resolved tzinfo name (as ``str(now.tzinfo)``; UTC-equivalent aliases are not normalized)
            - utc_offset: numeric offset '+HHMM' / '-HHMM'
            - date: 'YYYY-MM-DD'
            - time: 'HH:MM:SS'
            - day_of_week: English weekday name (Monday..Sunday)
            - iso_weekday: 1 (Monday) .. 7 (Sunday)
            - unix_timestamp: integer epoch seconds (exact, matches ``datetime``)
    """
    if timezone:
        tz: tzinfo = ZoneInfo(timezone)
    else:
        try:
            tz = ZoneInfo("UTC")
        except ZoneInfoNotFoundError:
            # ``tzdata`` is missing, but UTC is representable via stdlib datetime.UTC, so the default case still works;
            # non-UTC requests need tzdata and are rejected at validation time with a clear error
            tz = UTC

    source = _now if _now is not None else datetime.now(tz)
    now = source.replace(microsecond=0)
    # Integer arithmetic: ``datetime.timestamp()`` returns a float, which is
    # exact for dates near the epoch but can lose a second far from it
    delta = now - _EPOCH
    unix_timestamp = delta.days * _SECONDS_PER_DAY + delta.seconds
    payload = {
        "datetime": now.isoformat(),
        "timezone": str(now.tzinfo),
        "utc_offset": _format_utc_offset(now),
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        # Dictionary lookup, not strftime("%A"): immune to LC_TIME
        "day_of_week": _WEEKDAYS_EN[now.isoweekday()],
        "iso_weekday": now.isoweekday(),
        "unix_timestamp": unix_timestamp,
    }

    return json.dumps(payload, ensure_ascii=False)
