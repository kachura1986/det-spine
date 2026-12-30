from collections.abc import Mapping, Sequence
from enum import Enum, StrEnum
from typing import Any, Final, Literal, NotRequired, Protocol, TypedDict

from pydantic import BaseModel, ConfigDict, Field

# Keep as a plain Literal assignment (not PEP 695 `type`) so typing.get_args(ReasoningEffort) works for introspection
ReasoningEffort = Literal['none', 'minimal', 'low', 'medium', 'high', 'xhigh']


class Unset(Enum):
    """Singleton sentinel distinguishing omitted arguments from explicit `None`."""

    UNSET = 'UNSET'

    def __repr__(self) -> str:
        return 'UNSET'


UNSET: Final[Literal[Unset.UNSET]] = Unset.UNSET


class TextContentPart(TypedDict):
    """OpenAI-style text part inside a multimodal user message."""

    type: Literal['text']
    text: NotRequired[str | None]


class ImageUrlSpec(TypedDict):
    """Nested `image_url` object inside an OpenAI-style multimodal user message."""

    url: str


class ImageUrlContentPart(TypedDict):
    """OpenAI-style `image_url` part inside a multimodal user message."""

    type: Literal['image_url']
    image_url: str | ImageUrlSpec


class ImageUrlLike(Protocol):
    """Structural static-typing contract for URL-based image attachments (see `MultimodalContentItem`)."""

    @property
    def url(self) -> str: ...


class BinaryContentLike(Protocol):
    """Structural static-typing contract for binary media attachments (see `MultimodalContentItem`)."""

    @property
    def data(self) -> bytes | bytearray | memoryview: ...

    @property
    def media_type(self) -> str: ...


# CONTRACT: ImageUrlLike and BinaryContentLike are structural Protocols for static type checking;
# the runtime accepts native `pydantic_ai.messages.ImageUrl` / `BinaryContent` instances and
# OpenAI-style `'text'` / `'image_url'` mappings, not arbitrary custom classes
# (enforced by `validate_initial_messages`).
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
    """Normalized model response: text, tool calls, token/cost usage, and incomplete reason."""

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
