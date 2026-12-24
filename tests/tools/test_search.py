"""Unit tests for ToolSearchEntry, InMemoryBM25SearchBackend, and create_tool_search_toolset."""
import asyncio
import hashlib
import json
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

import pytest
from _testing import make_select_ctx, make_tool

import det_spine.tools.search as search_mod
from det_spine.tools import ToolRegistry, ToolsetMode, ToolStatus
from det_spine.tools.search import (
    InMemoryBM25SearchBackend,
    ToolSearchEntry,
    create_tool_search_toolset,
)

# ---------------------------------------------------------------------------
# InMemoryBM25SearchBackend: hyperparameter validation, aliases, inflections, weights, tie-break
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ('k1', 'b'),
    [
        (0, 0),
        (0.0, 0.0),
        (0.0, 1.0),
        (1.5, 0.0),
        (1.5, 1),
        (2, 0.5),
    ],
    ids=['int_zeros', 'float_zeros', 'k1_0_b_1', 'k1_1_5_b_0', 'b_int_1', 'int_k1_mid_b'],
)
async def test_bm25_accepts_boundary_hyperparameters_normalizes_to_float_and_searches(
        k1: int | float,
        b: int | float,
) -> None:
    """InMemoryBM25SearchBackend accepts boundary k1=0.0 and b in [0.0, 1.0], stores floats, and searches safely."""
    entries = [
        ToolSearchEntry(
            tool=make_tool('billing_list_invoices', description='List customer invoices.'),
            tags=('billing',),
            aliases=('invoice',),
        ),
        ToolSearchEntry(
            tool=make_tool('crm_get_customer', description='Fetch customer profile.'),
            tags=('crm',),
            aliases=('client',),
        ),
    ]
    backend = InMemoryBM25SearchBackend(entries, k1=k1, b=b)

    assert type(backend._k1) is float
    assert type(backend._b) is float
    assert backend._k1 == float(k1)
    assert backend._b == float(b)
    assert await backend.search('invoice', limit=2) == ['billing_list_invoices']


@pytest.mark.parametrize(
    'bad_k1',
    [-0.1, -1, True, False, float('nan'), float('inf'), float('-inf'), '1.5', 10 ** 400],
    ids=['neg_float', 'neg_int', 'bool_true', 'bool_false', 'nan', 'inf', 'neg_inf', 'str', 'overflow_int'],
)
def test_bm25_rejects_invalid_k1_fail_fast(bad_k1: Any) -> None:
    """InMemoryBM25SearchBackend fails fast with ValueError on negative, bool, non-finite, str, or overflowing k1."""
    with pytest.raises(ValueError, match='k1'):
        InMemoryBM25SearchBackend([make_tool('entity_a')], k1=bad_k1)


@pytest.mark.parametrize(
    'bad_b',
    [-0.01, -1, 1.01, 2, True, False, float('nan'), float('inf'), float('-inf'), '0.75', 10 ** 400],
    ids=[
        'neg_float',
        'neg_int',
        'above_1_float',
        'above_1_int',
        'bool_true',
        'bool_false',
        'nan',
        'inf',
        'neg_inf',
        'str',
        'overflow_int',
    ],
)
def test_bm25_rejects_invalid_b_fail_fast(bad_b: Any) -> None:
    """InMemoryBM25SearchBackend fails fast with ValueError on b outside [0.0, 1.0], bool, non-finite, str, or overflowing int."""
    with pytest.raises(ValueError, match='b'):
        InMemoryBM25SearchBackend([make_tool('entity_a')], b=bad_b)


async def test_bm25_english_aliases_snake_case_and_word_inflections() -> None:
    """InMemoryBM25SearchBackend matches aliases, case-insensitive queries, snake_case splits, and inflected forms."""
    entries = [
        ToolSearchEntry(
            tool=make_tool('crm_get_customer', description='Fetch customer profile and tier.'),
            tags=('crm', 'client'),
            aliases=('buyer', 'account'),
        ),
        ToolSearchEntry(
            tool=make_tool('billing_list_invoices', description='List customer invoices and amounts.'),
            tags=('billing', 'finance'),
            aliases=('bill', 'statement', 'waybill'),
        ),
        ToolSearchEntry(
            tool=make_tool('logistics_get_shipment', description='Track warehouse shipment status.'),
            tags=('logistics', 'delivery'),
            aliases=('consignment', 'dispatch'),
        ),
        ToolSearchEntry(
            tool=make_tool('inventory_check_stock', description='Check warehouse stock levels for SKU.'),
            tags=('inventory', 'warehouse'),
            aliases=('availability', 'depot'),
        ),
    ]
    backend = InMemoryBM25SearchBackend(entries)

    # Case-insensitive and plural/inflected forms ("statements", "waybills") match singular aliases via prefix stems
    assert (await backend.search('STATEMENT', limit=3))[0] == 'billing_list_invoices'
    assert (await backend.search('review statements and waybills', limit=3))[0] == 'billing_list_invoices'
    assert (await backend.search('invoicing', limit=3))[0] == 'billing_list_invoices'

    # Inflected words ("consignments", "warehousing", "buyers") match aliases/tags
    assert (await backend.search('consignments status', limit=3))[0] == 'logistics_get_shipment'
    assert (await backend.search('warehousing depot check', limit=3))[0] == 'inventory_check_stock'
    assert (await backend.search('buyers profile', limit=3))[0] == 'crm_get_customer'

    # Direct English & snake_case tool name splitting
    assert (await backend.search('invoices', limit=3))[0] == 'billing_list_invoices'
    assert (await backend.search('shipment delivery', limit=3))[0] == 'logistics_get_shipment'

    # Empty, punctuation-only, or non-matching queries and non-positive limits return []
    assert await backend.search('', limit=5) == []
    assert await backend.search('   !!! ---  ', limit=5) == []
    assert await backend.search('nonexistent_gibberish_xyz', limit=5) == []
    assert await backend.search('invoice', limit=0) == []
    assert await backend.search('invoice', limit=-2) == []


async def test_bm25_unicode_german_casefold_greek_and_diacritics() -> None:
    """InMemoryBM25SearchBackend handles NFKC, German ß/ss casefolding, Greek script, and diacritic-insensitive matching."""
    entries = [
        ToolSearchEntry(
            tool=make_tool('crm_get_customer', description='Kundenprofil und Stammdaten abrufen.'),
            tags=('kunde', 'auftraggeber'),
            aliases=('käufer', 'mandant'),
        ),
        ToolSearchEntry(
            tool=make_tool('billing_list_invoices', description='Rechnungen und Zahlungsberichte auflisten.'),
            tags=('abrechnung', 'finanzen'),
            aliases=('rechnung', 'beleg', 'gebühr'),
        ),
        ToolSearchEntry(
            tool=make_tool('logistics_get_shipment', description='Lieferung und Straßenadresse im Lager prüfen.'),
            tags=('logistik', 'versand'),
            aliases=('lieferung', 'straße', 'lieferschein'),
        ),
        ToolSearchEntry(
            tool=make_tool('gr_order_check', description='Έλεγχος παραγγελίας και πελάτη.'),
            tags=('πελάτης', 'παραγγελία'),
            aliases=('τιμολόγιο', 'αποθήκη'),
        ),
        ToolSearchEntry(
            tool=make_tool('eu_cafe_menu', description='Über café menu and résumé catalog.'),
            tags=('café', 'naïve'),
            aliases=('über', 'résumé'),
        ),
    ]
    backend = InMemoryBM25SearchBackend(entries)

    # German inflections, umlauts, and casefolding
    assert (await backend.search('KÄUFERN und Auftraggebern', limit=3))[0] == 'crm_get_customer'
    assert (await backend.search('Rechnungen und Gebühren prüfen', limit=3))[0] == 'billing_list_invoices'
    assert (await backend.search('Lieferscheine für Lieferungen', limit=3))[0] == 'logistics_get_shipment'

    # German ß <-> ss Unicode casefolding
    assert (await backend.search('STRASSE adresse', limit=3))[0] == 'logistics_get_shipment'
    assert (await backend.search('strasse', limit=3))[0] == 'logistics_get_shipment'

    # Non-Latin Unicode script (Greek), including unaccented and NFD-decomposed queries
    assert (await backend.search('παραγγελία πελάτης', limit=3))[0] == 'gr_order_check'
    assert (await backend.search('ΤΙΜΟΛΌΓΙΟ', limit=3))[0] == 'gr_order_check'
    assert (await backend.search('πελατης τιμολογιο', limit=3))[0] == 'gr_order_check'
    assert (await backend.search('πελα\u0301της', limit=3))[0] == 'gr_order_check'

    # Accented Latin diacritics, NFD-decomposed input, and plain ASCII fallback
    assert (await backend.search('café résumé', limit=3))[0] == 'eu_cafe_menu'
    assert (await backend.search('cafe\u0301 re\u0301sume\u0301', limit=3))[0] == 'eu_cafe_menu'
    assert (await backend.search('cafe resume', limit=3))[0] == 'eu_cafe_menu'
    assert (await backend.search('ÜBER', limit=3))[0] == 'eu_cafe_menu'
    assert (await backend.search('uber', limit=3))[0] == 'eu_cafe_menu'


async def test_bm25_cyrillic_inflections_and_yo_ye_normalization() -> None:
    """InMemoryBM25SearchBackend handles Cyrillic inflections, NFD normalization, preserving 'й', and ё/е folding."""
    entries = [
        ToolSearchEntry(
            tool=make_tool('crm_get_customer', description='Профиль клиента и категория.'),
            tags=('crm', 'клиенты'),
            aliases=('клиент', 'покупатель'),
        ),
        ToolSearchEntry(
            tool=make_tool('billing_list_invoices', description='Список счетов и платежей клиента.'),
            tags=('биллинг', 'финансы'),
            aliases=('счет', 'расчет', 'платеж', 'отчет'),
        ),
        ToolSearchEntry(
            tool=make_tool('logistics_get_shipment', description='Статус отгрузки и накладных.'),
            tags=('логистика', 'доставка'),
            aliases=('отгрузка', 'доставка', 'накладная'),
        ),
        ToolSearchEntry(
            tool=make_tool('inventory_check_stock', description='Проверка складского учёта и остатков.'),
            tags=('инвентаризация', 'склад'),
            aliases=('склад', 'остаток', 'учёт'),
        ),
    ]
    backend = InMemoryBM25SearchBackend(entries)

    # Cyrillic inflections across aliases and tags
    assert (await backend.search('проверь клиента и покупателей', limit=3))[0] == 'crm_get_customer'
    assert (await backend.search('статус отгрузок и накладные', limit=3))[0] == 'logistics_get_shipment'

    # Bidirectional ё/е normalization (exact tokens, uppercase Ё, NFD е + U+0308, and prefix stems)
    assert (await backend.search('проверь расчёт и платёж', limit=3))[0] == 'billing_list_invoices'
    assert (await backend.search('РАСЧЁТЫ и отчётность', limit=3))[0] == 'billing_list_invoices'
    assert (await backend.search('проверь учет остатков на складе', limit=3))[0] == 'inventory_check_stock'
    assert (await backend.search('УЧЕТ', limit=3))[0] == 'inventory_check_stock'
    assert (await backend.search('уче\u0308т', limit=3))[0] == 'inventory_check_stock'

    # Cyrillic 'й' (including NFD и + U+0306) is preserved and not folded into 'и'
    assert search_mod._tokenize('мой') == (['мой'], [])
    assert search_mod._tokenize('мои\u0306') == (['мой'], [])
    assert search_mod._tokenize('мои') == (['мои'], [])


async def test_bm25_exact_token_and_short_acronym_outrank_stem_only_match_and_doc_len_stays_uninflated() -> None:
    """Exact matches (including 3-char acronyms) outrank stem-only matches, and doc_len counts real words only."""
    # (A) Short 3-char acronym exact match ('sku') beats a stem-only match ('warehousing' -> 'warehouse')
    entries_acronym = [
        ToolSearchEntry(
            tool=make_tool('stem_only_tool', description='Helper.'),
            aliases=('warehouse',),
        ),
        ToolSearchEntry(
            tool=make_tool('exact_acronym_tool', description='Helper.'),
            aliases=('sku',),
        ),
    ]
    backend_acronym = InMemoryBM25SearchBackend(entries_acronym)
    assert await backend_acronym.search('sku warehousing', limit=2) == [
        'exact_acronym_tool',
        'stem_only_tool',
    ]

    # (B) Exact long word ('statement') outranks stem-only inflected word ('statements')
    entries_exact_vs_stem = [
        ToolSearchEntry(
            tool=make_tool('inflected_tool', description='Helper.'),
            aliases=('statements',),
        ),
        ToolSearchEntry(
            tool=make_tool('exact_tool', description='Helper.'),
            aliases=('statement',),
        ),
    ]
    backend_exact = InMemoryBM25SearchBackend(entries_exact_vs_stem)
    assert await backend_exact.search('statement', limit=2) == ['exact_tool', 'inflected_tool']

    # (C) True word-count doc_len is not inflated by prefix stems, and empty fields reuse shared _EMPTY_TF
    doc_short = backend_acronym._docs[1]  # name 'exact_acronym_tool' (3 words) + alias 'sku' (1 word) = 4
    doc_long = backend_acronym._docs[0]  # name 'stem_only_tool' (3 words) + alias 'warehouse' (1 word) = 4
    assert doc_short.primary_len == 4
    assert doc_long.primary_len == 4
    assert doc_short.desc_len == 1
    assert doc_long.desc_len == 1
    assert doc_short.tags_tf is search_mod._EMPTY_TF
    assert doc_short.tags_stem_tf is search_mod._EMPTY_TF


async def test_bm25_field_weights_prefer_aliases_over_tags_over_description() -> None:
    """Field weights rank name/aliases (x3) ahead of tags (x2) ahead of description (x1)."""
    entries = [
        ToolSearchEntry(
            tool=make_tool('desc_only', description='Handles quantum billing audits.'),
            tags=('general',),
            aliases=('misc',),
        ),
        ToolSearchEntry(
            tool=make_tool('tag_match', description='General helper tool.'),
            tags=('quantum',),
            aliases=('misc',),
        ),
        ToolSearchEntry(
            tool=make_tool('alias_match', description='General helper tool.'),
            tags=('general',),
            aliases=('quantum',),
        ),
    ]
    backend = InMemoryBM25SearchBackend(entries)

    ranked = await backend.search('quantum', limit=3)
    assert ranked == ['alias_match', 'tag_match', 'desc_only']


async def test_bm25_deterministic_tie_break_by_catalog_index() -> None:
    """Equal BM25 scores break ties deterministically by original catalog order."""
    entries = [
        ToolSearchEntry(
            tool=make_tool('z_tool', description='Alpha beta gamma.'),
            tags=('common',),
            aliases=('shared',),
        ),
        ToolSearchEntry(
            tool=make_tool('a_tool', description='Alpha beta gamma.'),
            tags=('common',),
            aliases=('shared',),
        ),
        ToolSearchEntry(
            tool=make_tool('m_tool', description='Alpha beta gamma.'),
            tags=('common',),
            aliases=('shared',),
        ),
    ]
    backend = InMemoryBM25SearchBackend(entries)

    assert await backend.search('shared', limit=3) == ['z_tool', 'a_tool', 'm_tool']
    assert await backend.search('shared', limit=2) == ['z_tool', 'a_tool']


# ---------------------------------------------------------------------------
# create_tool_search_toolset: clamping, custom backend filtering, resolver
# ---------------------------------------------------------------------------

async def test_create_tool_search_toolset_clamps_limit_dedupes_and_filters_foreign_names() -> None:
    """search_tools clamps limit to [1, max_results], deduplicates, and drops foreign names from custom backends."""
    received_limits: list[int] = []

    class _NoisyBackend:
        async def search(self, query: str, *, limit: int) -> Sequence[str]:
            del query
            received_limits.append(limit)
            return ['foreign_tool', 'entity_b', 'entity_b', 'entity_a', 'search_tools', 'entity_c']

    entity_a = make_tool('entity_a', description='Entity A description')
    entity_b = make_tool('entity_b', description='Entity B description')
    entity_c = make_tool('entity_c', description='Entity C description')

    ts = create_tool_search_toolset(
        'entities',
        [entity_a, entity_b, entity_c],
        backend=_NoisyBackend(),
        max_results=2,
        preselect_top_k=3,
        resolve_timeout_seconds=1.0,
    )
    assert ts.mode is ToolsetMode.DYNAMIC
    assert ts.deferred is True
    assert ts.always_visible == ('search_tools',)
    assert ts.resolver is not None
    assert ts.resolve_timeout_seconds == 1.0

    search_tool = next(t for t in ts.tools if t.name == 'search_tools')
    assert search_tool.concurrency_safe is True

    registry = ToolRegistry(ts.tools, default_timeout_seconds=5.0, max_output_chars=4_000)

    # limit=10 clamped to max_results=2; foreign_tool & search_tools filtered; duplicates removed
    res_hi = await registry.invoke({'name': 'search_tools', 'arguments': {'query': 'anything', 'limit': 10}})
    assert res_hi.status is ToolStatus.OK
    assert res_hi.activated_tools == ('entity_b', 'entity_a')
    payload_hi = json.loads(res_hi.content)
    assert [item['name'] for item in payload_hi['found']] == ['entity_b', 'entity_a']
    assert payload_hi['activated'] == ['entity_b', 'entity_a']
    assert received_limits[-1] == 2

    # limit=0 / -5 clamped to 1
    res_lo = await registry.invoke({'name': 'search_tools', 'arguments': {'query': 'anything', 'limit': -5}})
    assert res_lo.status is ToolStatus.OK
    assert res_lo.activated_tools == ('entity_b',)
    assert received_limits[-1] == 1

    # Push resolver respects min(preselect_top_k, max_results) == 2 and filters foreign/search_tools
    preselected = await ts.resolver(make_select_ctx('find entity'))
    assert list(preselected) == ['entity_b', 'entity_a']
    assert received_limits[-1] == 2

    # Empty/whitespace user message skips backend call completely
    calls_before = len(received_limits)
    assert await ts.resolver(make_select_ctx('   \n\t ')) == ()
    assert len(received_limits) == calls_before


async def test_preselect_resolver_memoizes_per_run_and_query_with_bounded_lru_and_no_error_caching(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Push resolver memoizes successful lookups per (run_id, sha256(query)), skips caching errors, and bounds cache size."""
    monkeypatch.setattr(search_mod, '_PRESELECT_CACHE_MAX_SIZE', 2)

    seen_queries: list[str] = []
    fail_next = False

    class _CountingBackend:
        async def search(self, query: str, *, limit: int) -> Sequence[str]:
            del limit
            seen_queries.append(query)
            if fail_next:
                raise ConnectionError('transient search error')
            return ['entity_a']

    ts = create_tool_search_toolset(
        'entities',
        [make_tool('entity_a'), make_tool('entity_b')],
        backend=_CountingBackend(),
        preselect_top_k=2,
        resolve_timeout_seconds=1.0,
    )
    assert isinstance(ts.resolver, search_mod._PreselectResolver)
    preselect_cache = ts.resolver._cache
    assert isinstance(preselect_cache, OrderedDict)

    # Steps 1..3 within the same run_id and same (whitespace-normalized) query hit the backend once
    r1 = await ts.resolver(make_select_ctx('  find entity  ', run_id='run-1', step=1))
    r2 = await ts.resolver(make_select_ctx('find entity', run_id='run-1', step=2))
    r3 = await ts.resolver(make_select_ctx('find entity', run_id='run-1', step=3))
    assert list(r1) == ['entity_a']
    assert r2 == r1 and r3 == r1
    assert seen_queries == ['find entity']

    # Cache keys store SHA-256 digests rather than raw user prompt text
    expected_digest = hashlib.sha256(b'find entity').hexdigest()
    assert ('run-1', expected_digest) in preselect_cache
    assert all(key[1] != 'find entity' for key in preselect_cache)

    # Distinct query in same run or same query in a new run_id queries the backend
    await ts.resolver(make_select_ctx('other query', run_id='run-1', step=4))
    assert len(seen_queries) == 2

    # Touch ('run-1', 'find entity') so ('run-1', 'other query') becomes LRU and gets evicted on 3rd key
    await ts.resolver(make_select_ctx('find entity', run_id='run-1', step=5))
    assert len(seen_queries) == 2

    await ts.resolver(make_select_ctx('find entity', run_id='run-2', step=1))
    assert len(seen_queries) == 3

    # ('run-1', 'find entity') survived LRU eviction; ('run-1', 'other query') was evicted and re-queries
    await ts.resolver(make_select_ctx('find entity', run_id='run-1', step=6))
    assert len(seen_queries) == 3
    await ts.resolver(make_select_ctx('other query', run_id='run-1', step=7))
    assert len(seen_queries) == 4

    # Transient backend failure is not cached: subsequent retry on next step succeeds
    fail_next = True
    with pytest.raises(ConnectionError, match='transient search error'):
        await ts.resolver(make_select_ctx('flaky query', run_id='run-err', step=1))
    assert len(seen_queries) == 5

    fail_next = False
    recovered = await ts.resolver(make_select_ctx('flaky query', run_id='run-err', step=2))
    assert list(recovered) == ['entity_a']
    assert len(seen_queries) == 6


async def test_preselect_resolver_concurrent_cache_miss_updates_lru_via_move_to_end(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When two coroutines miss on the same (run_id, query_digest), the later completion moves the key to MRU."""
    monkeypatch.setattr(search_mod, '_PRESELECT_CACHE_MAX_SIZE', 2)

    first_entered = asyncio.Event()
    release_first = asyncio.Event()
    calls: list[str] = []

    class _ConcurrentBackend:
        async def search(self, query: str, *, limit: int) -> Sequence[str]:
            del limit
            calls.append(query)
            if query == 'query a' and len(calls) == 1:
                first_entered.set()
                await release_first.wait()
            return ['entity_a'] if query == 'query a' else ['entity_b']

    ts = create_tool_search_toolset(
        'entities',
        [make_tool('entity_a'), make_tool('entity_b')],
        backend=_ConcurrentBackend(),
        preselect_top_k=2,
        resolve_timeout_seconds=1.0,
    )
    assert isinstance(ts.resolver, search_mod._PreselectResolver)

    # Coroutine 1 misses on 'query a' and pauses inside backend.search
    task1 = asyncio.create_task(ts.resolver(make_select_ctx('query a', run_id='run-1', step=1)))
    await asyncio.wait_for(first_entered.wait(), timeout=2.0)

    # Coroutine 2 concurrently misses on the same key and populates cache: [A]
    res2 = await ts.resolver(make_select_ctx('query a', run_id='run-1', step=2))
    assert list(res2) == ['entity_a']

    # Query B populates cache: [A, B] (A is currently LRU)
    res_b = await ts.resolver(make_select_ctx('query b', run_id='run-1', step=3))
    assert list(res_b) == ['entity_b']

    # Coroutine 1 finishes and rewrites A -> move_to_end must refresh order to [B, A]
    release_first.set()
    res1 = await asyncio.wait_for(task1, timeout=2.0)
    assert list(res1) == ['entity_a']

    # Query C evicts B (not A), leaving [A, C]
    res_c = await ts.resolver(make_select_ctx('query c', run_id='run-1', step=4))
    assert list(res_c) == ['entity_b']

    key_a = ('run-1', hashlib.sha256(b'query a').hexdigest())
    key_b = ('run-1', hashlib.sha256(b'query b').hexdigest())
    key_c = ('run-1', hashlib.sha256(b'query c').hexdigest())

    assert list(ts.resolver._cache) == [key_a, key_c]
    assert key_b not in ts.resolver._cache
    assert len(calls) == 4

    # A is still cached; B was evicted and hits the backend again
    await ts.resolver(make_select_ctx('query a', run_id='run-1', step=5))
    assert len(calls) == 4
    await ts.resolver(make_select_ctx('query b', run_id='run-1', step=6))
    assert len(calls) == 5


def test_create_tool_search_toolset_pure_pull_mode_disables_resolver() -> None:
    """preselect_top_k=0 creates a pure Pull toolset with resolver=None and resolve_timeout_seconds=None."""
    ts = create_tool_search_toolset(
        'pull_only',
        [make_tool('entity_a')],
        preselect_top_k=0,
    )

    assert ts.mode is ToolsetMode.DYNAMIC
    assert ts.deferred is True
    assert ts.always_visible == ('search_tools',)
    assert ts.resolver is None
    assert ts.resolve_timeout_seconds is None


def test_tool_search_entry_and_factory_fail_fast_validation() -> None:
    """ToolSearchEntry and create_tool_search_toolset reject invalid arguments fail-fast."""
    t_a = make_tool('entity_a')

    with pytest.raises(TypeError, match='ToolSearchEntry.tool'):
        ToolSearchEntry(tool='not-a-tool')  # type: ignore[arg-type]

    with pytest.raises(TypeError, match='tags'):
        ToolSearchEntry(tool=t_a, tags=['list-not-tuple'])  # type: ignore[arg-type]

    with pytest.raises(TypeError, match='aliases'):
        ToolSearchEntry(tool=t_a, aliases=(123,))  # type: ignore[arg-type]

    with pytest.raises(ValueError, match='name'):
        create_tool_search_toolset('   ', [t_a])

    with pytest.raises(ValueError, match='search_tool_name'):
        create_tool_search_toolset('ts', [t_a], search_tool_name='   ')

    with pytest.raises(ValueError, match='at least one'):
        create_tool_search_toolset('ts', [])

    with pytest.raises(ValueError, match='Duplicate tool name'):
        create_tool_search_toolset('ts', [t_a, make_tool('entity_a')])

    with pytest.raises(ValueError, match='collides'):
        create_tool_search_toolset('ts', [make_tool('search_tools')])

    with pytest.raises(ValueError, match='max_results'):
        create_tool_search_toolset('ts', [t_a], max_results=0)

    with pytest.raises(ValueError, match='max_results'):
        create_tool_search_toolset('ts', [t_a], max_results=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match='preselect_top_k'):
        create_tool_search_toolset('ts', [t_a], preselect_top_k=-1)

    with pytest.raises(ValueError, match='preselect_top_k'):
        create_tool_search_toolset('ts', [t_a], preselect_top_k=True)  # type: ignore[arg-type]

    class _SyncBackend:
        def search(self, query: str, *, limit: int) -> Sequence[str]:
            del query, limit
            return ['entity_a']

    with pytest.raises(TypeError, match='async callable'):
        create_tool_search_toolset('ts', [t_a], backend=_SyncBackend())  # type: ignore[arg-type]
