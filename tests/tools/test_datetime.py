"""Unit tests for det_spine.tools._datetime: UTC offset formatting, epoch math, DST, and locale independence."""
import calendar
import json
import locale
import os
import time
from datetime import UTC, datetime, timedelta
from datetime import timezone as dt_timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pytest
from _testing import EXPECTED_PAYLOAD_KEYS

import det_spine.tools._datetime as dt_mod
from det_spine.tools._datetime import _format_utc_offset, get_datetime


@pytest.fixture
def non_english_lc_time():
    """Temporarily switch LC_TIME to a non-English locale (failing in CI if none is available)."""
    original = locale.setlocale(locale.LC_TIME)
    candidates = (
        'ru_RU.UTF-8',
        'ru-RU',
        'Russian_Russia.1251',
        'de_DE.UTF-8',
        'de-DE',
        'German_Germany.1252',
    )

    for candidate in candidates:
        try:
            locale.setlocale(locale.LC_TIME, candidate)
            break
        except locale.Error:
            continue
    else:
        msg = f'No non-English LC_TIME locale installed on host (tried: {candidates})'
        if os.environ.get('CI', '').lower() == 'true':
            pytest.fail(msg)
        pytest.skip(msg)

    try:
        yield
    finally:
        locale.setlocale(locale.LC_TIME, original)


# ---------------------------------------------------------------------------
# _format_utc_offset
# ---------------------------------------------------------------------------

def test_format_utc_offset_rejects_naive_datetime():
    """Naive datetimes must raise ValueError instead of silently assuming UTC."""
    naive = datetime(2026, 1, 1, 12, 0, 0)

    with pytest.raises(ValueError, match='aware datetime'):
        _format_utc_offset(naive)


@pytest.mark.parametrize('dt_value,expected', [
    (datetime(2026, 1, 1, tzinfo=dt_timezone(timedelta(0))), '+0000'),
    (datetime(2026, 1, 1, tzinfo=ZoneInfo('Europe/Moscow')), '+0300'),
    (datetime(2026, 1, 1, tzinfo=ZoneInfo('Asia/Kolkata')), '+0530'),
    (datetime(2026, 1, 1, tzinfo=ZoneInfo('Asia/Kathmandu')), '+0545'),
    # Critical negative offset with non-zero minutes: sign + abs() must precede divmod
    (datetime(2026, 1, 15, tzinfo=ZoneInfo('America/St_Johns')), '-0330'),
    (datetime(2026, 1, 1, tzinfo=dt_timezone(timedelta(seconds=90))), '+0001'),
    (datetime(2026, 1, 1, tzinfo=dt_timezone(timedelta(seconds=-90))), '-0001'),
])
def test_format_utc_offset_formats_offsets_and_truncates_seconds(dt_value: datetime, expected: str):
    """Formats positive/negative/fractional-hour offsets and truncates sub-minute seconds."""
    assert _format_utc_offset(dt_value) == expected


# ---------------------------------------------------------------------------
# get_datetime: epoch math, precision, DST, and contract
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('now,expected_ts', [
    (datetime(1970, 1, 1, 0, 0, 0, tzinfo=UTC), 0),
    # Negative timedelta normalization: timedelta(days=-1, seconds=86399) -> -1
    (datetime(1969, 12, 31, 23, 59, 59, tzinfo=UTC), -1),
    (datetime(2026, 11, 21, 12, 0, 0, tzinfo=ZoneInfo('Europe/Moscow')), None),
    (datetime(2099, 12, 31, 23, 59, 59, tzinfo=UTC), None),
])
def test_get_datetime_integer_unix_timestamp_matches_timegm(now: datetime, expected_ts: int | None):
    """unix_timestamp uses exact integer arithmetic matching calendar.timegm across epoch boundaries."""
    payload = json.loads(get_datetime(str(now.tzinfo), _now=now))
    oracle = calendar.timegm(now.utctimetuple())

    assert isinstance(payload['unix_timestamp'], int)
    assert payload['unix_timestamp'] == oracle
    if expected_ts is not None:
        assert payload['unix_timestamp'] == expected_ts


def test_get_datetime_truncates_microseconds_without_rounding():
    """Microsecond 999999 is truncated to 0, never rounded up to the next second."""
    now = datetime(2026, 3, 2, 14, 5, 9, 999999, tzinfo=UTC)
    payload = json.loads(get_datetime(None, _now=now))

    assert payload['datetime'] == '2026-03-02T14:05:09+00:00'
    assert payload['time'] == '14:05:09'
    assert payload['unix_timestamp'] == calendar.timegm(now.replace(microsecond=0).utctimetuple())


def test_get_datetime_dst_transition_fold_and_seasonal_offsets():
    """Ambiguous wall-clock times (fold=0 vs fold=1) resolve distinct DST offsets and epoch timestamps."""
    tz = ZoneInfo('America/New_York')
    # 2026-11-01 01:30 occurs twice in America/New_York during fall-back
    before_fallback = datetime(2026, 11, 1, 1, 30, tzinfo=tz, fold=0)
    after_fallback = datetime(2026, 11, 1, 1, 30, tzinfo=tz, fold=1)

    p_edt = json.loads(get_datetime('America/New_York', _now=before_fallback))
    p_est = json.loads(get_datetime('America/New_York', _now=after_fallback))

    assert p_edt['date'] == p_est['date'] == '2026-11-01'
    assert p_edt['time'] == p_est['time'] == '01:30:00'
    assert p_edt['utc_offset'] == '-0400'
    assert p_est['utc_offset'] == '-0500'
    assert p_est['unix_timestamp'] - p_edt['unix_timestamp'] == 3600

    # Seasonal controls (mid-winter vs mid-summer)
    winter = datetime(2026, 1, 15, 12, 0, tzinfo=tz)
    summer = datetime(2026, 7, 15, 12, 0, tzinfo=tz)
    assert json.loads(get_datetime('America/New_York', _now=winter))['utc_offset'] == '-0500'
    assert json.loads(get_datetime('America/New_York', _now=summer))['utc_offset'] == '-0400'


def test_get_datetime_non_dst_zone_constant_offset():
    """Zones without DST (Europe/Moscow) keep a constant +0300 offset across winter and summer."""
    winter = datetime(2026, 1, 15, 12, 0, tzinfo=ZoneInfo('Europe/Moscow'))
    summer = datetime(2026, 7, 15, 12, 0, tzinfo=ZoneInfo('Europe/Moscow'))

    assert json.loads(get_datetime('Europe/Moscow', _now=winter))['utc_offset'] == '+0300'
    assert json.loads(get_datetime('Europe/Moscow', _now=summer))['utc_offset'] == '+0300'


def test_get_datetime_fallback_to_stdlib_utc_when_tzdata_missing(monkeypatch):
    """Default UTC path falls back to stdlib datetime.UTC without tzdata, while named zones still raise."""

    def _raise_missing_tzdata(key: str):
        raise ZoneInfoNotFoundError(key)

    monkeypatch.setattr(dt_mod, 'ZoneInfo', _raise_missing_tzdata)

    payload = json.loads(get_datetime(None))
    assert payload['timezone'] == 'UTC'
    assert payload['utc_offset'] == '+0000'

    # Paired control: proves the monkeypatch is active and non-UTC requests are not silently swallowed
    with pytest.raises(ZoneInfoNotFoundError):
        get_datetime('Europe/Moscow')


@pytest.mark.parametrize('day,expected_name,expected_iso', [
    (16, 'Monday', 1),
    (17, 'Tuesday', 2),
    (18, 'Wednesday', 3),
    (19, 'Thursday', 4),
    (20, 'Friday', 5),
    (21, 'Saturday', 6),
    (22, 'Sunday', 7),  # ISO weekday: Sunday is 7, not 0
])
def test_get_datetime_weekdays_and_iso_weekday(day: int, expected_name: str, expected_iso: int):
    """Maps all seven days of the week to English names and ISO-8601 weekday numbers (1..7)."""
    now = datetime(2026, 11, day, 10, 0, 0, tzinfo=UTC)
    payload = json.loads(get_datetime(None, _now=now))

    assert payload['day_of_week'] == expected_name
    assert payload['iso_weekday'] == expected_iso


def test_get_datetime_day_of_week_is_independent_of_lc_time(non_english_lc_time):
    """day_of_week stays English even when process LC_TIME is set to a non-English locale."""
    now = datetime(2026, 11, 21, 10, 0, 0, tzinfo=UTC)  # Saturday
    payload = json.loads(get_datetime(None, _now=now))

    assert payload['day_of_week'] == 'Saturday'


def test_get_datetime_uses_injected_now_tzinfo_verbatim():
    """_now is assumed to already be in the target zone; get_datetime does not call .astimezone()."""
    utc_now = datetime(2026, 11, 21, 10, 0, 0, tzinfo=UTC)
    payload = json.loads(get_datetime('Europe/Moscow', _now=utc_now))

    assert payload['timezone'] == 'UTC'
    assert payload['utc_offset'] == '+0000'


def test_get_datetime_live_smoke_without_now():
    """Live call without _now succeeds and produces a current epoch timestamp."""
    before = int(time.time())
    payload = json.loads(get_datetime())
    after = int(time.time())

    assert set(payload) == EXPECTED_PAYLOAD_KEYS
    assert before - 1 <= payload['unix_timestamp'] <= after + 2
