from collections.abc import Mapping, Sequence
from enum import Enum, StrEnum
from typing import Any, Final, Literal, NotRequired, Protocol, TypedDict

from pydantic import BaseModel, ConfigDict, Field

# Keep as a plain Literal assignment (not PEP 695 `type`) so typing.get_args(ReasoningEffort) works for introspection
ReasoningEffort = Literal['none', 'minimal', 'low', 'medium', 'high', 'xhigh']


class Unset(Enum):
    """Singleton sentinel distinguishing omitted arguments from explicit ``None``."""

    UNSET = 'UNSET'

    def __repr__(self) -> str:
        return 'UNSET'


UNSET: Final[Literal[Unset.UNSET]] = Unset.UNSET


class TextContentPart(TypedDict):
    """OpenAI-style text part inside a multimodal user message."""

    type: Literal['text']
    text: NotRequired[str | None]


class ImageUrlSpec(TypedDict):
    """Nested ``image_url`` object inside an OpenAI-style multimodal user message."""

    url: str


class ImageUrlContentPart(TypedDict):
    """OpenAI-style ``image_url`` part inside a multimodal user message."""

    type: Literal['image_url']
    image_url: str | ImageUrlSpec


class ImageUrlLike(Protocol):
    """Structural static-typing contract for URL-based image attachments (see ``MultimodalContentItem``)."""

    @property
    def url(self) -> str: ...


class BinaryContentLike(Protocol):
    """Structural static-typing contract for binary media attachments (see ``MultimodalContentItem``)."""

    @property
    def data(self) -> bytes | bytearray | memoryview: ...

    @property
    def media_type(self) -> str: ...


# CONTRACT: ImageUrlLike and BinaryContentLike are structural Protocols for static type checking;
# the runtime accepts native ``pydantic_ai.messages.ImageUrl`` / ``BinaryContent`` instances and
# OpenAI-style ``'text'`` / ``'image_url'`` mappings, not arbitrary custom classes
# (enforced by :func:`~det_spine.domain.validate_initial_messages`).
type MultimodalContentItem = (
        str
        | TextContentPart
        | ImageUrlContentPart
        | Mapping[str, Any]
        | ImageUrlLike
        | BinaryContentLike
)

type MessageContent = str | Sequence[MultimodalContentItem]


class IncompleteReason(StrEnum):
    """Normalized reason why model generation stopped before producing a complete reply."""

    MAX_OUTPUT_TOKENS = 'max_output_tokens'
    CONTENT_FILTER = 'content_filter'
    ERROR = 'error'
    UNKNOWN = 'unknown'


class ToolCall(TypedDict):
    id: str
    name: str
    # Valid tool calls carry dict[str, Any]; malformed arguments pass through to ToolRegistry.invoke()
    arguments: Any


class Reply(BaseModel):
    """
    Represent a normalized model response.

    Attributes:
        text: Text content of the response.
        tool_calls: Tool calls requested by the model.
        model: Name of the model that generated the response.
        in_tokens: Number of input tokens (includes cached read and cache write tokens).
        out_tokens: Number of output tokens (includes reasoning tokens when reported by the provider).
        cached_tokens: Number of cache-read tokens included in ``in_tokens``.
        cache_write_tokens: Number of cache-write tokens included in ``in_tokens``.
        reasoning_tokens: Number of reasoning tokens included in ``out_tokens``.
        cost: Estimated response cost, in the currency of the configured tariff (typically USD).
        incomplete_reason: Normalized reason why generation stopped early, or ``None`` when completed normally.
    """

    model_config = ConfigDict(frozen=True, extra='forbid')

    text: str = ''
    tool_calls: list[ToolCall] = Field(default_factory=list)
    model: str = ''
    in_tokens: int = Field(default=0, ge=0, strict=True)
    out_tokens: int = Field(default=0, ge=0, strict=True)
    cached_tokens: int = Field(default=0, ge=0, strict=True)
    cache_write_tokens: int = Field(default=0, ge=0, strict=True)
    reasoning_tokens: int = Field(default=0, ge=0, strict=True)
    cost: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    incomplete_reason: IncompleteReason | None = None
