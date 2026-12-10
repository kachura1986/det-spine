"""End-to-end integration tests for hybrid Push + Pull tool search lifecycle, history trimming, and Unicode BM25."""
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from _testing import EchoArgs, assert_no_resource_warnings, make_agent_config, make_tool, read_jsonl, user_msg
from contract._driver import assert_zero_pii
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

import det_spine.context.context_window as cw_mod
from det_spine import (
    ModelSettings,
    TerminationReason,
    Tool,
    TraceWriter,
    build_agent_services,
)
from det_spine.runtime.history import messages_to_canonical_history
from det_spine.tools.search import (
    InMemoryBM25SearchBackend,
    ToolSearchEntry,
    create_tool_search_toolset,
)

# ---------------------------------------------------------------------------
# Multi-step lifecycle: Push -> Pull activation -> history trimming -> invoke
# ---------------------------------------------------------------------------

async def test_hybrid_push_pull_lifecycle_survives_history_trimming(tmp_path: Path) -> None:
    """Activated tools stay visible via deps.tools.activated_tools even after earlier search_tools steps are trimmed, while Push memoizes per run."""
    invoked_tools: list[str] = []
    backend_queries: list[str] = []

    async def _crm_fn(value: str = 'ok') -> str:
        invoked_tools.append(f'crm:{value}')
        return f'CRM-CUSTOMER-SECRET:{value}:' + ('x' * 350)

    async def _billing_fn(value: str = 'ok') -> str:
        invoked_tools.append(f'billing:{value}')
        return f'INVOICE-LINK:SHP-7741:{value}:' + ('y' * 350)

    async def _logistics_fn(value: str = 'ok') -> str:
        invoked_tools.append(f'logistics:{value}')
        return f'SHIPMENT-OK:{value}'

    async def _inventory_fn(value: str = 'ok') -> str:
        invoked_tools.append(f'inventory:{value}')
        return f'STOCK-OK:{value}'

    entries = [
        ToolSearchEntry(
            tool=Tool(name='crm_get_customer', description='Fetch CRM customer.', fn=_crm_fn, args_model=EchoArgs,
                      concurrency_safe=True),
            tags=('crm',),
            aliases=('client',),
        ),
        ToolSearchEntry(
            tool=Tool(name='billing_list_invoices', description='List customer invoices.', fn=_billing_fn,
                      args_model=EchoArgs, concurrency_safe=True),
            tags=('billing',),
            aliases=('bill', 'statement'),
        ),
        ToolSearchEntry(
            tool=Tool(name='logistics_get_shipment', description='Fetch warehouse shipment.', fn=_logistics_fn,
                      args_model=EchoArgs, concurrency_safe=True),
            tags=('logistics',),
            aliases=('consignment',),
        ),
        ToolSearchEntry(
            tool=Tool(name='inventory_check_stock', description='Check warehouse stock.', fn=_inventory_fn,
                      args_model=EchoArgs, concurrency_safe=True),
            tags=('inventory',),
            aliases=('warehouse',),
        ),
    ]
    inner_backend = InMemoryBM25SearchBackend(entries)

    class _SpyBackend:
        async def search(self, query: str, *, limit: int) -> Sequence[str]:
            backend_queries.append(query)
            return await inner_backend.search(query, limit=limit)

    ts = create_tool_search_toolset(
        'enterprise',
        entries,
        backend=_SpyBackend(),
        preselect_top_k=2,
        max_results=4,
        resolve_timeout_seconds=1.0,
    )

    seen_tool_names_per_step: list[list[str]] = []
    seen_window_sizes: list[int] = []
    step_num = 0

    def _model_factory(settings: ModelSettings) -> FunctionModel:
        def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal step_num
            step_num += 1
            seen_tool_names_per_step.append([t.name for t in info.function_tools])
            seen_window_sizes.append(len(messages_to_canonical_history(messages)))

            if step_num == 1:
                # Step 1 (Push): crm_get_customer and billing_list_invoices are already available
                return ModelResponse(
                    parts=[
                        ToolCallPart(tool_name='crm_get_customer', args={'value': 'ACME'}, tool_call_id='c1'),
                        ToolCallPart(tool_name='billing_list_invoices', args={'value': 'ACME'}, tool_call_id='c2'),
                    ],
                    usage=RequestUsage(input_tokens=30, output_tokens=15),
                )
            if step_num == 2:
                # Step 2 (Pull): discover logistics_get_shipment & inventory_check_stock
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='search_tools',
                            args={'query': 'consignment warehouse'},
                            tool_call_id='c3',
                        ),
                    ],
                    usage=RequestUsage(input_tokens=30, output_tokens=15),
                )
            if step_num == 3:
                # Step 3: call logistics_get_shipment after history trimming drops older middle turns
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='logistics_get_shipment',
                            args={'value': 'SHP-7741'},
                            tool_call_id='c4',
                        ),
                    ],
                    usage=RequestUsage(input_tokens=30, output_tokens=15),
                )
            return ModelResponse(
                parts=[TextPart(content='All entities checked.')],
                usage=RequestUsage(input_tokens=30, output_tokens=15),
            )

        return FunctionModel(_handler, model_name=settings.model_name)

    # Multi-turn initial history + tight char budget forces prepare_model_history to drop middle turns
    dialog: list[Any] = []
    for i in range(6):
        dialog.append(user_msg(f'old-q-{i}-' + ('a' * 250), role='user'))
        dialog.append(user_msg(f'old-a-{i}-' + ('b' * 250), role='assistant'))
    dialog.append(user_msg('Review client ACME and their statement', role='user'))

    cfg = make_agent_config(
        budget={'max_steps': 6, 'max_seconds': 30.0, 'max_tokens': 20_000, 'max_cost': 0.5},
        policy={
            'empty_limit': 2,
            'repeat_limit': 3,
            'max_tool_calls_per_step': 4,
            'max_concurrent_tools': 4,
        },
        context={
            'max_messages': 12,
            'max_estimated_chars': cw_mod.RESERVED_OUTPUT_CHARS + 2_500,
            'reserved_output_chars': cw_mod.RESERVED_OUTPUT_CHARS,
            'per_tool_msg_limit': 1_000,
            'multimodal_part_weight': 1_000,
        },
        tools=['get_datetime'],
        toolsets=['enterprise'],
    )

    with assert_no_resource_warnings():
        with TraceWriter(tmp_path / 'runs_lifecycle') as writer:
            services = build_agent_services(
                {'ops': cfg},
                model_factory=_model_factory,
                trace_writer=writer,
                tools=[make_tool('get_datetime', concurrency_safe=True)],
                toolsets=[ts],
                max_concurrent_runs=1,
            )
            res = await services['ops'].run(dialog, metadata={'tenant_id': 'SECRET-TENANT-99'})
            assert writer.flush()

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == 'All entities checked.'
    assert res.steps == 4

    # Backend was called exactly twice across 4 steps: 1 memoized Push on step 1 + 1 explicit Pull on step 2
    assert backend_queries == [
        'Review client ACME and their statement',
        'consignment warehouse',
    ]

    # Step 1 (Push): crm_get_customer & billing_list_invoices preselected; logistics/inventory still hidden
    assert set(seen_tool_names_per_step[0]) == {
        'get_datetime',
        'search_tools',
        'crm_get_customer',
        'billing_list_invoices',
    }

    # Step 3 (after Pull activation): preselected Push tools and Pull-activated tools are all visible & callable
    assert 'crm_get_customer' in seen_tool_names_per_step[2]
    assert 'billing_list_invoices' in seen_tool_names_per_step[2]
    assert 'logistics_get_shipment' in seen_tool_names_per_step[2]
    assert 'inventory_check_stock' in seen_tool_names_per_step[2]
    assert set(invoked_tools) == {'crm:ACME', 'billing:ACME', 'logistics:SHP-7741'}

    # History trimming actively dropped earlier turns (window never grew to full 13+ dialog length)
    assert all(size < len(dialog) for size in seen_window_sizes)

    # Zero-PII verification and step telemetry (visible_tools + dropped_msgs) on trace
    assert res.trace_path is not None
    raw_trace = Path(res.trace_path).read_text(encoding='utf-8')
    assert_zero_pii(raw_trace, ['CRM-CUSTOMER-SECRET', 'SECRET-TENANT-99', 'consignment warehouse'])

    step_records = [r for r in read_jsonl(res.trace_path) if r['t'] == 'step']
    assert len(step_records) == 4
    assert step_records[0]['visible_tools'] == [
        'billing_list_invoices',
        'crm_get_customer',
        'get_datetime',
        'search_tools',
    ]
    assert step_records[2]['visible_tools'] == [
        'billing_list_invoices',
        'crm_get_customer',
        'get_datetime',
        'inventory_check_stock',
        'logistics_get_shipment',
        'search_tools',
    ]
    assert all(r['dropped_msgs'] > 0 for r in step_records)


# ---------------------------------------------------------------------------
# Unicode E2E: German (ß/ss) and Russian (ё/е) Push + Pull tool search
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    (
            'toolset_name',
            'agent_key',
            'catalog_spec',
            'secret_prefixes',
            'entity_arg',
            'pull_query',
            'shipment_arg',
            'user_query',
            'final_answer',
            'pii_secrets',
    ),
    [
        (
                'de_entities',
                'de_ops',
                (
                        ('crm_get_customer', 'Kundenkartei abrufen.', ('kunde',), ('käufer', 'auftraggeber')),
                        ('billing_list_invoices', 'Rechnungen auflisten.', ('finanzen',), ('rechnung', 'gebühr')),
                        ('logistics_get_shipment', 'Straßenversand prüfen.', ('logistik',), ('lieferschein', 'straße')),
                ),
                ('GEHEIM-KUNDE', 'GEHEIM-RECHNUNG', 'GEHEIM-LIEFERSCHEIN'),
                'Müller-GmbH',
                'STRASSE lieferscheine',
                'LFS-42',
                'Prüfe Käufer sowie Rechnungen',
                'Kunde und Lieferschein geprüft.',
                ['GEHEIM-KUNDE', 'GEHEIM-RECHNUNG', 'GEHEIM-LIEFERSCHEIN', 'Müller-GmbH', 'STRASSE'],
        ),
        (
                'ru_entities',
                'ru_ops',
                (
                        ('crm_get_customer', 'Получить профиль клиента.', ('клиенты',), ('клиент', 'покупатель')),
                        ('billing_list_invoices', 'Список счетов и расчетов.', ('финансы',),
                         ('счет', 'расчет', 'платеж')),
                        (
                                'logistics_get_shipment',
                                'Проверить складской учёт и отгрузку.',
                                ('логистика',),
                                ('отгрузка', 'учёт', 'накладная'),
                        ),
                ),
                ('СЕКРЕТ-КЛИЕНТ', 'СЕКРЕТ-РАСЧЁТ', 'СЕКРЕТ-ОТГРУЗКА'),
                'ООО-Ромашка',
                'УЧЕТ накладных и отгрузки',
                'ОТГ-42',
                'Проверь клиента и его расчёт по платежам',
                'Клиент, расчёт и отгрузка проверены.',
                ['СЕКРЕТ-КЛИЕНТ', 'СЕКРЕТ-РАСЧЁТ', 'СЕКРЕТ-ОТГРУЗКА', 'ООО-Ромашка', 'УЧЕТ'],
        ),
    ],
    ids=['german_casefolding', 'russian_yo_ye_normalization'],
)
async def test_hybrid_push_pull_unicode_queries_and_zero_pii(
        tmp_path: Path,
        toolset_name: str,
        agent_key: str,
        catalog_spec: tuple[tuple[str, str, tuple[str, ...], tuple[str, ...]], ...],
        secret_prefixes: tuple[str, str, str],
        entity_arg: str,
        pull_query: str,
        shipment_arg: str,
        user_query: str,
        final_answer: str,
        pii_secrets: list[str],
) -> None:
    """Built-in Unicode BM25 handles German (ß/ss) and Russian (ё/е) Push + Pull tool search with zero-PII traces."""
    invoked: list[str] = []

    def _make_entity_fn(domain: str, secret_prefix: str):
        async def _fn(value: str = 'ok') -> str:
            invoked.append(f'{domain}:{value}')
            return f'{secret_prefix}:{value}'

        return _fn

    domains = ('crm', 'billing', 'logistics')
    entries = [
        ToolSearchEntry(
            tool=Tool(
                name=name,
                description=description,
                fn=_make_entity_fn(domain, prefix),
                args_model=EchoArgs,
                concurrency_safe=True,
            ),
            tags=tags,
            aliases=aliases,
        )
        for (name, description, tags, aliases), domain, prefix in zip(
            catalog_spec,
            domains,
            secret_prefixes,
            strict=True,
        )
    ]
    ts = create_tool_search_toolset(
        toolset_name,
        entries,
        preselect_top_k=2,
        max_results=3,
        resolve_timeout_seconds=1.0,
    )

    seen_tools_per_step: list[list[str]] = []
    step_num = 0

    def _model_factory(settings: ModelSettings) -> FunctionModel:
        def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal step_num
            del messages
            step_num += 1
            seen_tools_per_step.append([t.name for t in info.function_tools])
            if step_num == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(tool_name='crm_get_customer', args={'value': entity_arg}, tool_call_id='u1'),
                        ToolCallPart(tool_name='billing_list_invoices', args={'value': entity_arg}, tool_call_id='u2'),
                    ],
                    usage=RequestUsage(input_tokens=20, output_tokens=10),
                )
            if step_num == 2:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='search_tools',
                            args={'query': pull_query},
                            tool_call_id='u3',
                        ),
                    ],
                    usage=RequestUsage(input_tokens=20, output_tokens=10),
                )
            if step_num == 3:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='logistics_get_shipment',
                            args={'value': shipment_arg},
                            tool_call_id='u4',
                        ),
                    ],
                    usage=RequestUsage(input_tokens=20, output_tokens=10),
                )
            return ModelResponse(
                parts=[TextPart(content=final_answer)],
                usage=RequestUsage(input_tokens=20, output_tokens=10),
            )

        return FunctionModel(_handler, model_name=settings.model_name)

    cfg = make_agent_config(
        budget={'max_steps': 5, 'max_seconds': 30.0, 'max_tokens': 10_000, 'max_cost': 0.5},
        tools=[],
        toolsets=[toolset_name],
    )

    with assert_no_resource_warnings():
        with TraceWriter(tmp_path / f'runs_{toolset_name}') as writer:
            services = build_agent_services(
                {agent_key: cfg},
                model_factory=_model_factory,
                trace_writer=writer,
                tools=[],
                toolsets=[ts],
                max_concurrent_runs=1,
            )
            res = await services[agent_key].run([user_msg(user_query)])
            assert writer.flush()

    assert res.reason is TerminationReason.DONE_UNVERIFIED
    assert res.answer == final_answer
    assert set(seen_tools_per_step[0]) == {'search_tools', 'crm_get_customer', 'billing_list_invoices'}
    assert 'logistics_get_shipment' in seen_tools_per_step[2]
    assert set(invoked) == {f'crm:{entity_arg}', f'billing:{entity_arg}', f'logistics:{shipment_arg}'}

    assert res.trace_path is not None
    raw_trace = Path(res.trace_path).read_text(encoding='utf-8')
    assert_zero_pii(raw_trace, pii_secrets)
