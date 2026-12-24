from typing import Final
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ._datetime import get_datetime
from .tool import Tool

_MAX_OUTPUT_CHARS_HARD_CAP: Final[int] = 1000


class GetDatetimeArgs(BaseModel):
    model_config = ConfigDict(extra='forbid')

    timezone: str | None = Field(
        default=None,
        description=(
            "IANA timezone name, e.g. 'Europe/Moscow', 'America/New_York', 'Asia/Tokyo'. If omitted or null, "
            "UTC is used. Empty string is rejected: omit the field instead when UTC is intended."
        ),
    )

    @field_validator("timezone")
    @classmethod
    def _check_timezone(cls, v: str | None) -> str | None:
        if v is None:
            return None

        if v == '':
            raise ValueError(
                "timezone must be a valid IANA name or omitted; empty string is not accepted (omit the field for UTC)."
            )

        if any(ch.isspace() for ch in v):
            raise ValueError(
                f"Unknown IANA timezone: {v!r}. Use a name like 'Europe/Moscow' or omit the field for UTC."
            )

        try:
            ZoneInfo(v)
        except ZoneInfoNotFoundError as exc:
            # Distinguish host misconfiguration (no tzdata; model cannot fix it) from
            # an unknown zone name (model error; retry is possible)
            try:
                ZoneInfo('UTC')
            except ZoneInfoNotFoundError:
                raise ValueError(
                    "Server has no IANA timezone database (`tzdata` is not installed). "
                    "Omit `timezone` to get UTC, or report this to the operator."
                ) from exc

            raise ValueError(
                f"Unknown IANA timezone: {v!r}. Use a name like 'Europe/Moscow' or omit the field for UTC."
            ) from exc

        except (ValueError, OSError) as exc:
            # Python 3.12 on Windows may raise PermissionError/OSError in zoneinfo.load_tzdata
            # for invalid filename characters or trailing dots/spaces
            raise ValueError(
                f"Unknown IANA timezone: {v!r}. Use a name like 'Europe/Moscow' or omit the field for UTC."
            ) from exc

        return v


def create_base_tools() -> list[Tool]:
    """
    Return the default base tools as a list.

    CONTRACT: used as the default catalog when ``tools`` is not supplied to ``build_agent_services`` (passing ``tools``
    replaces this list without auto-merging, and ``AgentConfig.tools`` may exclude ``get_datetime``). Callers combining
    these with domain tools pass the merged list to ``build_agent_services(..., tools=...)`` (or directly to
    ``ToolRegistry`` for low-level use), which validates async-callable and unique names in one place. ``get_datetime``
    declares its own ``max_output_chars``, inherits only ``default_timeout_seconds`` from ToolRegistry, and is marked
    ``concurrency_safe=True`` (it has no side effects and may run in parallel with other safe tools).

    Returns:
        The base tools, ready to be merged with domain tools.
    """

    async def get_datetime_tool(timezone: str | None = None) -> str:
        return get_datetime(timezone)

    return [
        Tool(
            name="get_datetime",
            description="""
Get the current date and time in an IANA timezone (UTC if omitted).

Call whenever the answer depends on the current moment ("what time is it?", "today's date", "what day is it in Tokyo?",
scheduling relative to "now", etc.). The model's internal sense of the current time is unreliable.

Returns JSON: datetime (ISO-8601, seconds), timezone, utc_offset ("+0300"), date ("YYYY-MM-DD"), time ("HH:MM:SS"),
day_of_week (Monday..Sunday), iso_weekday (1..7), unix_timestamp (epoch seconds).
""",
            fn=get_datetime_tool,
            args_model=GetDatetimeArgs,
            max_output_chars=_MAX_OUTPUT_CHARS_HARD_CAP,
            concurrency_safe=True,
        ),
    ]
