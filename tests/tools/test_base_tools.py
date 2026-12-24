"""Unit tests for GetDatetimeArgs validation and create_base_tools() registry integration."""
import inspect
import json
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pytest
from pydantic import ValidationError
from tools.test_datetime import EXPECTED_PAYLOAD_KEYS

import det_spine.tools.base_tools as base_tools_mod
from det_spine.tools import ToolRegistry, ToolStatus, create_base_tools
from det_spine.tools.base_tools import GetDatetimeArgs

# ---------------------------------------------------------------------------
# GetDatetimeArgs validation
# ---------------------------------------------------------------------------

def test_get_datetime_args_defaults_and_valid_zone_preserved_verbatim():
    """Omitted/None timezone passes; valid IANA names are returned without stripping."""
    assert GetDatetimeArgs().timezone is None
    assert GetDatetimeArgs(timezone=None).timezone is None
    assert GetDatetimeArgs(timezone='Europe/Moscow').timezone == 'Europe/Moscow'


def test_get_datetime_args_rejects_empty_string_explicitly():
    """Empty string is rejected with a dedicated message instructing to omit the field."""
    with pytest.raises(ValidationError, match='empty string is not accepted'):
        GetDatetimeArgs(timezone='')


@pytest.mark.parametrize('invalid_zone', [
    'Not/AZone',
    '   ',
    ' UTC ',  # surrounding whitespace is not stripped
    'Europe/ Moscow',  # internal space
    'Europe/\tMoscow',  # internal tab
    '/UTC',  # triggers ZoneInfo ValueError branch (path-like key)
    '../UTC',  # triggers ZoneInfo ValueError branch
])
def test_get_datetime_args_rejects_unknown_and_malformed_zones(invalid_zone: str):
    """Unknown IANA names, whitespace, and path-like keys are rejected as Unknown IANA timezone."""
    with pytest.raises(ValidationError, match='Unknown IANA timezone'):
        GetDatetimeArgs(timezone=invalid_zone)


@pytest.mark.parametrize(
    'raised_exc',
    [PermissionError('access denied'), OSError('invalid path')],
    ids=['permission_error', 'os_error'],
)
def test_get_datetime_args_converts_zoneinfo_oserror_to_validation_error(
        monkeypatch: pytest.MonkeyPatch,
        raised_exc: OSError,
):
    """PermissionError/OSError raised by ZoneInfo (e.g. Windows/Python 3.12 load_tzdata) converts to ValidationError."""

    def _raise_os_error(_key: str):
        raise raised_exc

    monkeypatch.setattr(base_tools_mod, 'ZoneInfo', _raise_os_error)
    with pytest.raises(ValidationError, match='Unknown IANA timezone'):
        GetDatetimeArgs(timezone='Europe/Moscow')


def test_get_datetime_args_distinguishes_missing_tzdata_from_unknown_zone(monkeypatch):
    """Host missing tzdata produces an operator message, while a valid host reports unknown zone."""
    real_zone_info = ZoneInfo

    def _no_tzdata(key: str):
        raise ZoneInfoNotFoundError(key)

    monkeypatch.setattr(base_tools_mod, 'ZoneInfo', _no_tzdata)
    with pytest.raises(ValidationError, match='tzdata'):
        GetDatetimeArgs(timezone='Europe/Moscow')

    # Paired control: UTC works -> host has tzdata -> error must blame the unknown zone name
    def _only_utc_available(key: str):
        if key == 'UTC':
            return real_zone_info('UTC')
        raise ZoneInfoNotFoundError(key)

    monkeypatch.setattr(base_tools_mod, 'ZoneInfo', _only_utc_available)
    with pytest.raises(ValidationError, match='Unknown IANA timezone'):
        GetDatetimeArgs(timezone='Europe/Moscow')


# ---------------------------------------------------------------------------
# create_base_tools & ToolRegistry integration
# ---------------------------------------------------------------------------

async def test_create_base_tools_registers_and_executes_get_datetime():
    """create_base_tools exposes get_datetime as a concurrency-safe async tool whose JSON keys match Tool.description."""
    tools = create_base_tools()
    assert [t.name for t in tools] == ['get_datetime']
    assert inspect.iscoroutinefunction(tools[0].fn)
    assert tools[0].concurrency_safe is True

    registry = ToolRegistry(tools, default_timeout_seconds=5.0, max_output_chars=15000)
    result = await registry.invoke({'name': 'get_datetime', 'arguments': {}})

    assert result.status is ToolStatus.OK
    assert result.truncated is False
    payload = json.loads(result.content)
    assert payload['timezone'] == 'UTC'
    assert set(payload) == EXPECTED_PAYLOAD_KEYS
    for key in payload:
        assert key in tools[0].description
