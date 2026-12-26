from typing import Final

__version__: Final[str] = '0.11.2'

# Wire schema version emitted on every JSONL trace record (including in-band markers).
# Declared in this leaf module so tracing.recorder and tracing.writer can read it without cyclic imports.
TRACE_SCHEMA_VERSION: Final[int] = 1
