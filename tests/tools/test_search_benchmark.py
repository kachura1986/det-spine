"""Scalability and ranking-quality benchmarks for InMemoryBM25SearchBackend and Hybrid ToolSearch."""
import gc
import time
import tracemalloc
from collections.abc import Sequence

import pytest
from _testing import make_select_ctx, make_tool

from det_spine.tools.search import (
    InMemoryBM25SearchBackend,
    ToolSearchEntry,
    create_tool_search_toolset,
)

_CATALOG_SIZES = (100, 1_000, 10_000)
_MAX_INDEX_MEM_MB: dict[int, float] = {
    100: 2.0,
    1_000: 12.0,
    10_000: 80.0,
}

_NOISE_DOMAINS = (
    'telemetry',
    'catalog',
    'analytics',
    'messaging',
    'scheduling',
    'reporting',
    'archiving',
    'provisioning',
)
_NOISE_ACTIONS = (
    'fetch',
    'list',
    'sync',
    'export',
    'inspect',
    'refresh',
    'summarize',
    'archive',
)
_NOISE_NOUNS = (
    'record',
    'metric',
    'bundle',
    'snapshot',
    'channel',
    'template',
    'queue',
    'artifact',
)

_BENCHMARK_QUERIES: tuple[tuple[str, str], ...] = (
    ('review billing statements', 'billing_list_invoices'),
    ('consignments delivery tracking', 'logistics_get_shipment'),
    ('sku availability depot', 'inventory_check_sku'),
    ('KÄUFERN account profile', 'crm_get_customer'),
    ('STRASSE logistics', 'logistics_get_shipment'),
    ('monthly salary disbursement', 'payroll_run_disbursement'),
    ('regulator ledger export', 'compliance_audit_ledger'),
    ('Rechnungen finanzen', 'billing_list_invoices'),
)


def _anchor_entries() -> list[ToolSearchEntry]:
    """Build deterministic domain anchor entries verified by ranking quality checks."""
    return [
        ToolSearchEntry(
            tool=make_tool(
                'crm_get_customer',
                description='Fetch customer profile, tier, and account metadata.',
                concurrency_safe=True,
            ),
            tags=('crm', 'account'),
            aliases=('client', 'käufer'),
        ),
        ToolSearchEntry(
            tool=make_tool(
                'billing_list_invoices',
                description='List customer invoices, statements, and payment totals.',
                concurrency_safe=True,
            ),
            tags=('billing', 'finanzen'),
            aliases=('statement', 'rechnung'),
        ),
        ToolSearchEntry(
            tool=make_tool(
                'logistics_get_shipment',
                description='Track warehouse shipment and delivery status.',
                concurrency_safe=True,
            ),
            tags=('logistics', 'delivery'),
            aliases=('consignment', 'straße'),
        ),
        ToolSearchEntry(
            tool=make_tool(
                'inventory_check_sku',
                description='Check warehouse stock levels and availability for a SKU.',
                concurrency_safe=True,
            ),
            tags=('inventory', 'stock'),
            aliases=('sku', 'depot'),
        ),
        ToolSearchEntry(
            tool=make_tool(
                'payroll_run_disbursement',
                description='Run monthly employee salary disbursement batch.',
                concurrency_safe=True,
            ),
            tags=('payroll', 'compensation'),
            aliases=('salary', 'lohnabrechnung'),
        ),
        ToolSearchEntry(
            tool=make_tool(
                'compliance_audit_ledger',
                description='Export immutable compliance audit ledger records.',
                concurrency_safe=True,
            ),
            tags=('compliance', 'audit'),
            aliases=('regulator', 'prüfung'),
        ),
    ]


def _build_synthetic_catalog(size: int) -> list[ToolSearchEntry]:
    """Generate a deterministic catalog of ``size`` tools with anchor tools placed near the tail."""
    anchors = _anchor_entries()
    noise_count = size - len(anchors)
    assert noise_count > 0

    entries: list[ToolSearchEntry] = []
    for idx in range(noise_count):
        domain = _NOISE_DOMAINS[idx % len(_NOISE_DOMAINS)]
        action = _NOISE_ACTIONS[(idx // len(_NOISE_DOMAINS)) % len(_NOISE_ACTIONS)]
        noun = _NOISE_NOUNS[(idx // (len(_NOISE_DOMAINS) * len(_NOISE_ACTIONS))) % len(_NOISE_NOUNS)]
        entries.append(
            ToolSearchEntry(
                tool=make_tool(
                    f'{domain}_{action}_{noun}_{idx}',
                    description=f'{action.capitalize()} {domain} {noun} entry {idx} for internal pipeline.',
                    concurrency_safe=True,
                ),
                tags=(domain, noun),
                aliases=(f'{domain}{idx}', f'{noun}ref{idx}'),
            )
        )

    # Place anchors at the end of the catalog so early-index tie-breaking cannot skew recall
    entries.extend(anchors)
    return entries


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    """Compute a deterministic nearest-rank percentile from a non-empty sorted sequence."""
    idx = min(len(sorted_values) - 1, int(len(sorted_values) * pct))
    return sorted_values[idx]


# ---------------------------------------------------------------------------
# 1. BM25 scalability: index latency, memory, search p50/p95, ranking recall
# ---------------------------------------------------------------------------

@pytest.mark.benchmark
@pytest.mark.parametrize('catalog_size', _CATALOG_SIZES, ids=[f'n_{n}' for n in _CATALOG_SIZES])
async def test_bm25_search_scalability_and_ranking_quality_benchmark(catalog_size: int) -> None:
    """Measure BM25 indexing time, memory footprint, search p50/p95 latency, and Top-1/Top-3 recall."""
    entries = _build_synthetic_catalog(catalog_size)
    assert len(entries) == catalog_size

    gc.collect()
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()

    try:
        mem_before, _ = tracemalloc.get_traced_memory()
        t_index_start = time.perf_counter()
        backend = InMemoryBM25SearchBackend(entries)
        index_ms = (time.perf_counter() - t_index_start) * 1000.0
        mem_after, mem_peak = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()

    index_mem_mb = max(0.0, (mem_after - mem_before) / (1024 * 1024))
    peak_mem_mb = mem_peak / (1024 * 1024)

    iterations = 5
    latencies_ms: list[float] = []
    top1_hits = 0
    top3_hits = 0
    total_queries = 0

    for _ in range(iterations):
        for query, expected_tool in _BENCHMARK_QUERIES:
            t0 = time.perf_counter()
            ranked = await backend.search(query, limit=5)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            total_queries += 1
            if ranked and ranked[0] == expected_tool:
                top1_hits += 1
            if expected_tool in ranked[:3]:
                top3_hits += 1

    latencies_ms.sort()
    p50_ms = _percentile(latencies_ms, 0.50)
    p95_ms = _percentile(latencies_ms, 0.95)
    recall_at_1 = top1_hits / total_queries
    recall_at_3 = top3_hits / total_queries
    max_mem_mb = _MAX_INDEX_MEM_MB[catalog_size]

    assert index_ms >= 0.0
    assert index_mem_mb <= max_mem_mb, (
        f'BM25 index memory exceeded budget at size={catalog_size}: '
        f'{index_mem_mb:.2f} MB > {max_mem_mb:.2f} MB'
    )
    assert recall_at_1 == 1.0, f'Expected 100% Top-1 recall at size={catalog_size}; got {recall_at_1:.2%}'
    assert recall_at_3 == 1.0, f'Expected 100% Top-3 recall at size={catalog_size}; got {recall_at_3:.2%}'

    print(
        f'\n[bench-bm25] size={catalog_size} index_ms={index_ms:.2f} '
        f'index_mem_mb={index_mem_mb:.2f} peak_mem_mb={peak_mem_mb:.2f} '
        f'p50_ms={p50_ms:.3f} p95_ms={p95_ms:.3f} '
        f'recall@1={recall_at_1:.2f} recall@3={recall_at_3:.2f}'
    )


# ---------------------------------------------------------------------------
# 2. Hybrid mode repeat-search cost: cold Push (step 1) vs memoized steps 2..N
# ---------------------------------------------------------------------------

@pytest.mark.benchmark
@pytest.mark.parametrize('catalog_size', _CATALOG_SIZES, ids=[f'n_{n}' for n in _CATALOG_SIZES])
async def test_hybrid_push_memoization_cost_benchmark(catalog_size: int) -> None:
    """Measure cold step-1 Push cost vs memoized steps 2..10 in Hybrid create_tool_search_toolset."""
    entries = _build_synthetic_catalog(catalog_size)
    inner_backend = InMemoryBM25SearchBackend(entries)
    backend_calls = 0

    class _CountingBackend:
        async def search(self, query: str, *, limit: int) -> Sequence[str]:
            nonlocal backend_calls
            backend_calls += 1
            return await inner_backend.search(query, limit=limit)

    toolset = create_tool_search_toolset(
        f'bench_hybrid_{catalog_size}',
        entries,
        backend=_CountingBackend(),
        preselect_top_k=3,
        max_results=5,
        resolve_timeout_seconds=5.0,
    )
    assert toolset.resolver is not None

    query = 'review customer statements and STRASSE logistics'
    run_id = f'bench-run-{catalog_size}'

    t_cold = time.perf_counter()
    cold_result = await toolset.resolver(
        make_select_ctx(query, run_id=run_id, agent_name='bench_agent', step=1)
    )
    cold_ms = (time.perf_counter() - t_cold) * 1000.0

    cached_latencies_ms: list[float] = []
    total_steps = 10
    for step in range(2, total_steps + 1):
        t0 = time.perf_counter()
        cached_result = await toolset.resolver(
            make_select_ctx(query, run_id=run_id, agent_name='bench_agent', step=step)
        )
        cached_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        assert cached_result == cold_result

    cached_latencies_ms.sort()
    cached_p50_ms = _percentile(cached_latencies_ms, 0.50)
    cached_p95_ms = _percentile(cached_latencies_ms, 0.95)
    speedup = cold_ms / max(cached_p50_ms, 1e-6)

    assert backend_calls == 1
    assert 'billing_list_invoices' in cold_result
    assert 'logistics_get_shipment' in cold_result

    print(
        f'\n[bench-hybrid] size={catalog_size} cold_ms={cold_ms:.3f} '
        f'cached_p50_ms={cached_p50_ms:.4f} cached_p95_ms={cached_p95_ms:.4f} '
        f'speedup={speedup:.1f}x backend_calls={backend_calls}/{total_steps}'
    )
