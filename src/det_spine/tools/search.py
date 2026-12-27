import hashlib
import math
import re
import unicodedata
from collections import Counter, OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from .._utils import (
    is_async_callable,
    is_non_empty_str,
    validate_non_negative_finite_number,
    validate_non_negative_int,
    validate_positive_finite_number,
    validate_positive_int,
)
from .tool import Tool, ToolOutput
from .toolset import ToolResolver, ToolSelectContext, Toolset

_TOKEN_SPLIT_RE = re.compile(r'[\W_]+')
_MIN_PREFIX_LEN = 4
_MAX_PREFIX_LEN = 6

_PRIMARY_WEIGHT = 3.0
_TAGS_WEIGHT = 2.0
_DESCRIPTION_WEIGHT = 1.0

_EXACT_WEIGHT = 1.0
# Keep 3 matching prefix stems (4..6 chars) strictly below 1 exact match (3 * 0.25 = 0.75 < 1.0)
_STEM_WEIGHT = 0.25

_PRESELECT_CACHE_MAX_SIZE = 256
_DEFAULT_SEARCH_LIMIT: Final[int] = 5
_EMPTY_TF: Mapping[str, int] = MappingProxyType({})


@dataclass(frozen=True)
class ToolSearchEntry:
    """
    Searchable wrapper around a :class:`Tool` with optional lexical metadata.

    CONTRACT: ``tags`` and ``aliases`` enrich lexical indexing without modifying ``tool.description``
    or ``tool.parameters`` sent to the LLM.
    """

    tool: Tool
    tags: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.tool, Tool):
            raise TypeError(f'ToolSearchEntry.tool must be a Tool; got {type(self.tool).__name__}.')

        if not isinstance(self.tags, tuple) or not all(isinstance(tag, str) for tag in self.tags):
            raise TypeError('ToolSearchEntry.tags must be a tuple of strings.')

        if not isinstance(self.aliases, tuple) or not all(isinstance(alias, str) for alias in self.aliases):
            raise TypeError('ToolSearchEntry.aliases must be a tuple of strings.')


class ToolSearchBackend(Protocol):
    """Async search backend protocol returning candidate tool names ranked by relevance."""

    async def search(self, query: str, *, limit: int) -> Sequence[str]: ...


def _strip_diacritics(text: str) -> str:
    """Strip combining diacritics (Unicode category ``Mn``) while preserving Cyrillic ``й``."""
    return ''.join(
        ch
        if ch.isascii() or ch == 'й'
        else ''.join(
            c
            for c in unicodedata.normalize('NFD', ch)
            if unicodedata.category(c) != 'Mn'
        )
        for ch in text
    )


def _tokenize(text: str) -> tuple[list[str], list[str]]:
    """
    Normalize ``text`` and return ``(exact_tokens, stem_tokens)``; see
    :class:`InMemoryBM25SearchBackend` for the full tokenization specification.
    """
    if text.isascii():
        normalized = text.lower()
    else:
        normalized = _strip_diacritics(
            unicodedata.normalize('NFKC', text).casefold().replace('ё', 'е')
        )

    exact: list[str] = []
    stems: list[str] = []

    for raw in _TOKEN_SPLIT_RE.split(normalized):
        if not raw:
            continue
        exact.append(raw)
        if len(raw) >= _MIN_PREFIX_LEN:
            upper = min(len(raw), _MAX_PREFIX_LEN)
            for prefix_len in range(_MIN_PREFIX_LEN, upper + 1):
                stems.append(f'~{raw[:prefix_len]}')

    return exact, stems


def _build_tf(tokens: Sequence[str]) -> Mapping[str, int]:
    """Build a compact term-frequency mapping, reusing ``_EMPTY_TF`` when ``tokens`` is empty."""
    if not tokens:
        return _EMPTY_TF

    tf: dict[str, int] = {}
    for token in tokens:
        tf[token] = tf.get(token, 0) + 1
    return tf


def _normalize_entries(entries: Sequence[Tool | ToolSearchEntry]) -> tuple[ToolSearchEntry, ...]:
    """Convert raw ``Tool | ToolSearchEntry`` items into validated entries with unique tool names."""
    if not entries:
        raise ValueError('entries must contain at least one Tool or ToolSearchEntry.')

    normalized: list[ToolSearchEntry] = []
    seen_names: set[str] = set()

    for item in entries:
        if isinstance(item, ToolSearchEntry):
            entry = item
        elif isinstance(item, Tool):
            entry = ToolSearchEntry(tool=item)
        else:
            raise TypeError(f'entries items must be Tool or ToolSearchEntry; got {type(item).__name__}.')

        tool_name = entry.tool.name
        if tool_name in seen_names:
            raise ValueError(f"Duplicate tool name in search entries: '{tool_name}'.")
        seen_names.add(tool_name)
        normalized.append(entry)

    return tuple(normalized)


def _filter_and_dedupe(raw_names: Sequence[str], *, allowed: Mapping[str, Tool], limit: int) -> list[str]:
    """Filter candidate tool names to ``allowed``, remove duplicates preserving order, and slice to ``limit``."""
    if limit <= 0:
        return []

    result: list[str] = []
    seen: set[str] = set()

    for name in raw_names:
        if name not in allowed or name in seen:
            continue
        seen.add(name)
        result.append(name)
        if len(result) >= limit:
            break

    return result


@dataclass(frozen=True, slots=True)
class _IndexedDoc:
    """Precomputed field term frequencies (exact + prefix stems) and true word lengths for one tool."""

    name: str
    catalog_index: int
    primary_tf: Mapping[str, int]
    primary_stem_tf: Mapping[str, int]
    primary_len: int
    tags_tf: Mapping[str, int]
    tags_stem_tf: Mapping[str, int]
    tags_len: int
    desc_tf: Mapping[str, int]
    desc_stem_tf: Mapping[str, int]
    desc_len: int


class InMemoryBM25SearchBackend:
    """
    Deterministic in-memory Unicode BM25 search backend with zero external dependencies.

    CONTRACT: tokenizes whitespace/punctuation-delimited Unicode scripts (via ``NFKC`` normalization, ``casefold()``,
    Cyrillic ``ё`` -> ``е`` folding, diacritics stripping preserving ``й``, and ``snake_case`` splitting), scores tools
    across weighted fields (``name`` / ``aliases`` x3, ``tags`` x2, ``description`` x1) with exact tokens (x1.0)
    weighted ahead of 4..6 char prefix stems (x0.25) and field lengths computed strictly from real word counts (without
    stem inflation), drops zero-score candidates, breaks ties deterministically by ``(-score, catalog_index)``, and
    returns at most ``limit`` tool names. Unsegmented scripts (e.g. CJK) and semantic retrieval require a custom
    :class:`ToolSearchBackend`.

    Raises:
        ValueError: If ``k1`` is not a non-negative finite number, ``b`` is not a finite number in
            ``[0.0, 1.0]``, or ``entries`` is empty or contains duplicate tool names.
        TypeError: If ``entries`` contains items that are neither :class:`Tool` nor :class:`ToolSearchEntry`.
    """

    def __init__(
            self,
            entries: Sequence[Tool | ToolSearchEntry],
            *,
            k1: float = 1.5,
            b: float = 0.75,
    ) -> None:
        validate_non_negative_finite_number(k1, label='k1')
        validate_non_negative_finite_number(b, label='b')
        if b > 1.0:
            raise ValueError('b must be between 0.0 and 1.0.')

        normalized = _normalize_entries(entries)
        self._k1 = float(k1)
        self._b = float(b)

        docs: list[_IndexedDoc] = []
        df: Counter[str] = Counter()

        for idx, entry in enumerate(normalized):
            primary_exact, primary_stems = _tokenize(f'{entry.tool.name} {" ".join(entry.aliases)}')
            tags_exact, tags_stems = _tokenize(' '.join(entry.tags))
            desc_exact, desc_stems = _tokenize(entry.tool.description)

            primary_tf = _build_tf(primary_exact)
            primary_stem_tf = _build_tf(primary_stems)
            tags_tf = _build_tf(tags_exact)
            tags_stem_tf = _build_tf(tags_stems)
            desc_tf = _build_tf(desc_exact)
            desc_stem_tf = _build_tf(desc_stems)

            doc_terms = (
                    set(primary_tf)
                    | set(primary_stem_tf)
                    | set(tags_tf)
                    | set(tags_stem_tf)
                    | set(desc_tf)
                    | set(desc_stem_tf)
            )
            for term in doc_terms:
                df[term] += 1

            docs.append(
                _IndexedDoc(
                    name=entry.tool.name,
                    catalog_index=idx,
                    primary_tf=primary_tf,
                    primary_stem_tf=primary_stem_tf,
                    primary_len=len(primary_exact),
                    tags_tf=tags_tf,
                    tags_stem_tf=tags_stem_tf,
                    tags_len=len(tags_exact),
                    desc_tf=desc_tf,
                    desc_stem_tf=desc_stem_tf,
                    desc_len=len(desc_exact),
                )
            )

        self._docs: tuple[_IndexedDoc, ...] = tuple(docs)
        total_docs = len(self._docs)

        # BM25+ smoothed IDF stays strictly positive even on small 1-2 tool catalogs
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (total_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

        self._avg_primary_len = sum(d.primary_len for d in self._docs) / total_docs
        self._avg_tags_len = sum(d.tags_len for d in self._docs) / total_docs
        self._avg_desc_len = sum(d.desc_len for d in self._docs) / total_docs

    def _field_bm25(
            self,
            query_exact: Sequence[str],
            query_stems: Sequence[str],
            exact_tf: Mapping[str, int],
            stem_tf: Mapping[str, int],
            doc_len: int,
            avg_len: float,
    ) -> float:
        if doc_len == 0 or avg_len <= 0.0:
            return 0.0

        k1 = self._k1
        b = self._b
        norm = k1 * (1.0 - b + b * (doc_len / avg_len))
        score = 0.0

        for term in query_exact:
            freq = exact_tf.get(term, 0)
            if freq <= 0:
                continue
            idf = self._idf.get(term, 0.0)
            if idf <= 0.0:
                continue
            score += _EXACT_WEIGHT * idf * ((freq * (k1 + 1.0)) / (freq + norm))

        for stem in query_stems:
            freq = stem_tf.get(stem, 0)
            if freq <= 0:
                continue
            idf = self._idf.get(stem, 0.0)
            if idf <= 0.0:
                continue
            score += _STEM_WEIGHT * idf * ((freq * (k1 + 1.0)) / (freq + norm))

        return score

    async def search(self, query: str, *, limit: int) -> list[str]:
        """Rank indexed tools against ``query`` and return up to ``limit`` deterministic tool names."""
        if limit <= 0 or not query or not query.strip():
            return []

        query_exact, query_stems = _tokenize(query)
        if not query_exact:
            return []

        scored: list[tuple[float, int, str]] = []
        for doc in self._docs:
            primary_score = self._field_bm25(
                query_exact,
                query_stems,
                doc.primary_tf,
                doc.primary_stem_tf,
                doc.primary_len,
                self._avg_primary_len,
            )
            tags_score = self._field_bm25(
                query_exact,
                query_stems,
                doc.tags_tf,
                doc.tags_stem_tf,
                doc.tags_len,
                self._avg_tags_len,
            )
            desc_score = self._field_bm25(
                query_exact,
                query_stems,
                doc.desc_tf,
                doc.desc_stem_tf,
                doc.desc_len,
                self._avg_desc_len,
            )
            score = (
                    _PRIMARY_WEIGHT * primary_score
                    + _TAGS_WEIGHT * tags_score
                    + _DESCRIPTION_WEIGHT * desc_score
            )
            if score > 0.0:
                scored.append((score, doc.catalog_index, doc.name))

        scored.sort(key=lambda item: (-item[0], item[1]))

        return [tool_name for _, _, tool_name in scored[:limit]]


class _PreselectResolver:
    """
    Bounded per-toolset LRU push resolver (256 entries keyed by ``(run_id, sha256(query))``) backing
    ``create_tool_search_toolset``.
    """

    __slots__ = ('_backend', '_allowed', '_limit', '_cache')

    def __init__(
            self,
            backend: ToolSearchBackend,
            allowed: Mapping[str, Tool],
            limit: int,
    ) -> None:
        self._backend = backend
        self._allowed = allowed
        self._limit = limit
        self._cache: OrderedDict[tuple[str, str], tuple[str, ...]] = OrderedDict()

    async def __call__(self, select_ctx: ToolSelectContext) -> Sequence[str]:
        query = select_ctx.last_user_message.strip()
        if not query:
            return ()

        query_digest = hashlib.sha256(query.encode('utf-8')).hexdigest()
        cache_key = (select_ctx.run_id, query_digest)
        cached = self._cache.get(cache_key)
        if cached is not None:
            self._cache.move_to_end(cache_key)
            return cached

        raw_names = await self._backend.search(query, limit=self._limit)
        selected = tuple(_filter_and_dedupe(raw_names, allowed=self._allowed, limit=self._limit))
        self._cache[cache_key] = selected
        self._cache.move_to_end(cache_key)
        while len(self._cache) > _PRESELECT_CACHE_MAX_SIZE:
            self._cache.popitem(last=False)
        return selected


def create_tool_search_toolset(
        name: str,
        entries: Sequence[Tool | ToolSearchEntry],
        *,
        backend: ToolSearchBackend | None = None,
        search_tool_name: str = 'search_tools',
        max_results: int = _DEFAULT_SEARCH_LIMIT,
        timeout_seconds: float | None = None,
        preselect_top_k: int = 3,
        resolve_timeout_seconds: float = 1.0,
        on_resolve_error: Literal['fallback', 'fail'] = 'fallback',
) -> Toolset:
    """
    Build a hybrid (Push + Pull) dynamic :class:`Toolset` backed by a tool search index.

    CONTRACT:
        - Validates ``name``, ``search_tool_name``, ``max_results > 0``, ``preselect_top_k >= 0``,
          entry uniqueness, absence of ``search_tool_name`` collision with entity tools, and async
          ``backend.search`` fail-fast at construction.
        - Exposes a concurrency-safe ``search_tools(query, limit)`` meta-tool in ``always_visible``
          that clamps ``limit`` into ``[1, max_results]``, filters/deduplicates backend output strictly
          to this toolset's entity tools, and returns ``ToolOutput(content=..., activate_tools=...)``.
        - When ``preselect_top_k > 0``, attaches an async push resolver that preselects up to
          ``min(preselect_top_k, max_results)`` tools from ``select_ctx.last_user_message`` (skipping
          backend calls when the latest user message has no text) and memoizes successful results in a
          bounded per-toolset LRU cache (256 entries owned by the :class:`Toolset` instance, keyed by
          ``(select_ctx.run_id, sha256(query))``) so steps 2..N do not repeat backend queries for the
          same run and user message while transient errors remain uncached.

    Args:
        name: Unique toolset name referenced from ``AgentConfig.toolsets``.
        entries: Indexed domain tools or :class:`ToolSearchEntry` wrappers.
        backend: Optional custom async :class:`ToolSearchBackend`; defaults to :class:`InMemoryBM25SearchBackend`.
        search_tool_name: Name of the generated meta-tool. Defaults to ``'search_tools'``.
        max_results: Maximum number of tools returned/activated per search call.
        timeout_seconds: Optional per-tool timeout override for the generated search meta-tool.
        preselect_top_k: Number of tools preselected before step 1 via push resolver (``0`` = pure Pull).
        resolve_timeout_seconds: Timeout in seconds for the push resolver when ``preselect_top_k > 0``.
        on_resolve_error: Failure policy for the push resolver (``'fallback'`` or ``'fail'``).

    Returns:
        Configured dynamic :class:`Toolset`.

    Raises:
        ValueError: On invalid numeric bounds, blank names, empty/duplicate entries, or name collisions.
        TypeError: If ``entries`` contains invalid items or ``backend.search`` is not an async callable.
    """
    if not is_non_empty_str(name):
        raise ValueError('name must be a non-empty string.')

    if not is_non_empty_str(search_tool_name):
        raise ValueError('search_tool_name must be a non-empty string.')

    validate_positive_int(max_results, label='max_results')
    validate_non_negative_int(preselect_top_k, label='preselect_top_k')

    if timeout_seconds is not None:
        validate_positive_finite_number(timeout_seconds, label='timeout_seconds')

    normalized_entries = _normalize_entries(entries)
    entity_tools = tuple(entry.tool for entry in normalized_entries)
    entity_by_name: dict[str, Tool] = {tool.name: tool for tool in entity_tools}

    if search_tool_name in entity_by_name:
        raise ValueError(f"search_tool_name '{search_tool_name}' collides with an entity tool in toolset '{name}'.")

    if backend is None:
        resolved_backend: ToolSearchBackend = InMemoryBM25SearchBackend(normalized_entries)
    else:
        search_fn = getattr(backend, 'search', None)
        if not is_async_callable(search_fn):
            raise TypeError(f"backend.search must be an async callable; got {type(search_fn).__name__}.")
        resolved_backend = backend

    default_limit = min(_DEFAULT_SEARCH_LIMIT, max_results)

    class _SearchToolsArgs(BaseModel):
        model_config = ConfigDict(extra='forbid')

        query: str = Field(
            min_length=1,
            description='Search query with entity names, domain terms, or action keywords.',
        )
        limit: int = Field(
            default=default_limit,
            description=f'Maximum number of matching tools to return (clamped to 1..{max_results}).',
        )

    async def _search_tools(query: str, limit: int = default_limit) -> ToolOutput:
        effective_limit = max(1, min(limit, max_results))
        raw_names = await resolved_backend.search(query, limit=effective_limit)
        found_names = _filter_and_dedupe(raw_names, allowed=entity_by_name, limit=effective_limit)

        payload: dict[str, Any] = {
            'found': [
                {
                    'name': tool_name,
                    'description': entity_by_name[tool_name].description.strip(),
                }
                for tool_name in found_names
            ],
            'activated': found_names,
        }
        return ToolOutput(content=payload, activate_tools=tuple(found_names))

    search_tool = Tool(
        name=search_tool_name,
        description=(
            'Search and activate additional domain tools by entity name, domain keyword, or synonym. '
            'Activated tools become available for invocation on the next step.'
        ),
        fn=_search_tools,
        args_model=_SearchToolsArgs,
        timeout_seconds=timeout_seconds,
        concurrency_safe=True,
    )

    preselect_resolver: ToolResolver | None = None
    if preselect_top_k > 0:
        validate_positive_finite_number(resolve_timeout_seconds, label='resolve_timeout_seconds')
        preselect_limit = min(preselect_top_k, max_results)
        preselect_resolver = _PreselectResolver(
            backend=resolved_backend,
            allowed=entity_by_name,
            limit=preselect_limit,
        )

    return Toolset.dynamic(
        name=name,
        tools=(search_tool, *entity_tools),
        deferred=True,
        always_visible=(search_tool_name,),
        resolver=preselect_resolver,
        resolve_timeout_seconds=resolve_timeout_seconds if preselect_resolver is not None else None,
        on_resolve_error=on_resolve_error,
    )
