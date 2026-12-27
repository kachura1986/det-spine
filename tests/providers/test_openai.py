"""Unit tests for AsyncOpenAI client validation in det_spine.providers.openai."""
import math
from types import SimpleNamespace
from typing import Any

import httpx2
import openai
import pytest

from det_spine.providers import validate_openai_client

try:
    import httpx
except ImportError:
    httpx = None  # type: ignore[assignment]

_SKIP_NO_HTTPX = pytest.mark.skipif(httpx is None, reason='httpx is not installed')


class _ForeignTimeout:
    __module__ = 'httpx'
    __qualname__ = 'Timeout'

    def __init__(self) -> None:
        self.connect = 5.0
        self.read = None
        self.write = None
        self.pool = None

    def __repr__(self) -> str:
        return 'Timeout(connect=5.0, read=None, write=None, pool=None)'


# ---------------------------------------------------------------------------
# validate_openai_client: fail-fast AsyncOpenAI retry & timeout checks
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'client_kwargs,expected_match',
    [
        ({'timeout': None, 'max_retries': 1}, 'max_retries'),
        ({'timeout': None}, 'max_retries'),  # SDK default max_retries=2
        ({'max_retries': 0}, 'timeout'),  # SDK default timeout is not None
        ({'timeout': 30.0, 'max_retries': 0}, 'timeout'),
        ({'timeout': httpx2.Timeout(5.0), 'max_retries': 0}, 'timeout'),  # positional sets read/write/pool too
        ({'timeout': httpx2.Timeout(None, read=5.0), 'max_retries': 0}, 'timeout'),
        ({'timeout': httpx2.Timeout(None, write=5.0), 'max_retries': 0}, 'timeout'),
        ({'timeout': httpx2.Timeout(None, pool=5.0), 'max_retries': 0}, 'timeout'),
        ({'timeout': httpx2.Timeout(None, connect=5.0, read=5.0), 'max_retries': 0}, 'timeout'),
        ({'timeout': httpx2.Timeout(None, connect=0), 'max_retries': 0}, 'timeout'),
        ({'timeout': httpx2.Timeout(None, connect=-1.0), 'max_retries': 0}, 'timeout'),
        ({'timeout': httpx2.Timeout(None, connect=True), 'max_retries': 0}, 'timeout'),
        ({'timeout': httpx2.Timeout(None, connect=False), 'max_retries': 0}, 'timeout'),
        ({'timeout': httpx2.Timeout(None, connect=math.nan), 'max_retries': 0}, 'timeout'),
        ({'timeout': httpx2.Timeout(None, connect=math.inf), 'max_retries': 0}, 'timeout'),
        ({'timeout': httpx2.Timeout(None, connect=-math.inf), 'max_retries': 0}, 'timeout'),
        ({'timeout': httpx2.Timeout(None, connect=10 ** 1000), 'max_retries': 0}, 'timeout'),
    ],
    ids=[
        'max_retries_1',
        'default_max_retries',
        'default_timeout',
        'float_timeout',
        'httpx2_positional_timeout',
        'httpx2_read_timeout',
        'httpx2_write_timeout',
        'httpx2_pool_timeout',
        'httpx2_connect_and_read_timeout',
        'connect_zero',
        'connect_negative',
        'connect_bool_true',
        'connect_bool_false',
        'connect_nan',
        'connect_inf',
        'connect_neg_inf',
        'connect_overflow_int',
    ],
)
async def test_validate_openai_client_rejects_misconfigured_client(
        client_kwargs: dict[str, Any], expected_match: str,
) -> None:
    """Fail fast when a real AsyncOpenAI client leaves SDK retries enabled or violates the timeout contract."""
    async with openai.AsyncOpenAI(api_key='test-key', **client_kwargs) as client:
        with pytest.raises(ValueError, match=expected_match) as exc_info:
            validate_openai_client(client)

        msg = str(exc_info.value)
        assert '{timeout!r}' not in msg
        if expected_match == 'timeout':
            assert repr(client.timeout) in msg


@pytest.mark.parametrize(
    'foreign_timeout_factory',
    [
        _ForeignTimeout,
        pytest.param(lambda: httpx.Timeout(None, connect=5.0), marks=_SKIP_NO_HTTPX),
    ],
    ids=['synthetic_foreign_timeout', 'real_httpx_timeout'],
)
async def test_validate_openai_client_error_distinguishes_httpx_and_httpx2_timeout_types(
        foreign_timeout_factory,
) -> None:
    """Error message reports the qualified timeout type (distinguishing httpx.Timeout from httpx2.Timeout) and mentions asyncio.timeout."""
    httpx2_timeout = httpx2.Timeout(None, read=5.0)
    httpx2_type = f'{type(httpx2_timeout).__module__}.{type(httpx2_timeout).__qualname__}'
    async with openai.AsyncOpenAI(api_key='test-key', timeout=httpx2_timeout, max_retries=0) as client:
        with pytest.raises(ValueError) as exc_httpx2:
            validate_openai_client(client)

    msg_httpx2 = str(exc_httpx2.value)
    assert f'(type {httpx2_type})' in msg_httpx2
    assert 'asyncio.timeout' in msg_httpx2
    assert 'asyncio.wait_for' not in msg_httpx2

    foreign_timeout = foreign_timeout_factory()
    foreign_type = f'{type(foreign_timeout).__module__}.{type(foreign_timeout).__qualname__}'
    assert foreign_type != httpx2_type
    fake_client = SimpleNamespace(max_retries=0, timeout=foreign_timeout)

    with pytest.raises(ValueError) as exc_foreign:
        validate_openai_client(fake_client)  # type: ignore[arg-type]

    msg_foreign = str(exc_foreign.value)
    assert repr(foreign_timeout) in msg_foreign
    assert f'(type {foreign_type})' in msg_foreign
    assert 'httpx2.Timeout' in msg_foreign
    assert 'asyncio.timeout' in msg_foreign


@pytest.mark.parametrize(
    'timeout_value',
    [
        None,
        httpx2.Timeout(None),
        httpx2.Timeout(None, connect=5.0),
        httpx2.Timeout(None, connect=10),
    ],
    ids=[
        'none_timeout',
        'httpx2_all_none_timeout',
        'httpx2_connect_float_timeout',
        'httpx2_connect_int_timeout',
    ],
)
async def test_validate_openai_client_accepts_valid_timeout_and_disabled_retries(
        timeout_value: httpx2.Timeout | None,
) -> None:
    """Accept real AsyncOpenAI clients with max_retries=0 and disabled request timeouts (with optional connect timeout)."""
    async with openai.AsyncOpenAI(api_key='test-key', timeout=timeout_value, max_retries=0) as client:
        validate_openai_client(client)
