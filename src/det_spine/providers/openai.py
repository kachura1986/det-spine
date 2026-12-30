import httpx2
from openai import AsyncOpenAI

from .._utils import is_positive_finite_number


def validate_openai_client(client: AsyncOpenAI) -> None:
    """
    Require `max_retries=0` and disabled read/write/pool timeouts so the model request owns deadlines.
    Accepts `timeout=None` or `httpx2.Timeout` with only `connect` set (positive finite or `None`).

    WARNING: a default `AsyncOpenAI(max_retries=0)` does NOT pass — the SDK's built-in timeout is active;
    pass `timeout=None` or `httpx2.Timeout(None, connect=...)` explicitly (`httpx2`, not `httpx`;
    see `docs/adr/0001-financially-safe-retries.md`).
    """
    if client.max_retries != 0:
        raise ValueError(
            f"client.max_retries must be 0, got {client.max_retries!r}; retries are managed by the det_spine runtime."
        )

    timeout = client.timeout
    timeout_valid = timeout is None or (
            isinstance(timeout, httpx2.Timeout)
            and (timeout.connect is None or is_positive_finite_number(timeout.connect))
            and timeout.read is None
            and timeout.write is None
            and timeout.pool is None
    )

    if not timeout_valid:
        timeout_type = f'{type(timeout).__module__}.{type(timeout).__qualname__}'
        raise ValueError(
            f"client.timeout must be None or httpx2.Timeout(None, connect=<positive finite float | None>), "
            f"got {timeout!r} (type {timeout_type}); "
            "read/write/pool timeouts must be disabled so asyncio.timeout on the model request remains the sole "
            "request timeout enforcer."
        )
