import httpx2
from openai import AsyncOpenAI

from det_spine._utils import is_positive_finite_number


def validate_openai_client(client: AsyncOpenAI) -> None:
    """
    Require ``max_retries=0`` and disabled read/write/pool timeouts so the model request owns deadlines.

    Accepts ``timeout=None`` or an ``httpx2.Timeout`` with ``read=None``, ``write=None``, ``pool=None``, and
    ``connect`` set to a positive finite number or ``None``.

    WARNING: a default ``AsyncOpenAI(max_retries=0)`` does NOT pass this check because of the SDK's built-in timeout -
    pass ``timeout=None`` or ``httpx2.Timeout(None, connect=...)`` explicitly (note: ``httpx2``, not ``httpx``).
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
