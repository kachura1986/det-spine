"""Unit tests for RunIdLogFilter and ContextVar run_id binding in det_spine._context."""
import asyncio
import io
import logging

import pytest

from det_spine import RunIdLogFilter, get_current_run_id
from det_spine._context import bind_run_id


def test_bind_run_id_supports_nesting_and_restores_on_exception():
    """bind_run_id stacks nested bindings and restores the previous ContextVar value on normal or error exit."""
    assert get_current_run_id() is None

    with bind_run_id('outer-run'):
        assert get_current_run_id() == 'outer-run'

        with bind_run_id('inner-run'):
            assert get_current_run_id() == 'inner-run'
        assert get_current_run_id() == 'outer-run'

        with pytest.raises(RuntimeError, match='boom'):
            with bind_run_id('failing-run'):
                assert get_current_run_id() == 'failing-run'
                raise RuntimeError('boom')
        assert get_current_run_id() == 'outer-run'

    assert get_current_run_id() is None


async def test_bind_run_id_inherits_in_child_tasks_and_isolates_concurrent_coroutines():
    """Child asyncio tasks inherit the bound run_id while concurrent sibling bindings stay isolated."""
    both_entered = asyncio.Event()
    entered_count = 0

    async def _run_isolated(run_id: str) -> tuple[str | None, list[str | None]]:
        nonlocal entered_count
        child_ids: list[str | None] = []

        async def _child() -> None:
            await asyncio.sleep(0)
            child_ids.append(get_current_run_id())

        with bind_run_id(run_id):
            entered_count += 1
            if entered_count == 2:
                both_entered.set()
            await asyncio.wait_for(both_entered.wait(), timeout=2.0)

            async with asyncio.TaskGroup() as tg:
                tg.create_task(_child())
                tg.create_task(_child())

            return get_current_run_id(), child_ids

    assert get_current_run_id() is None
    (id_a, children_a), (id_b, children_b) = await asyncio.gather(
        _run_isolated('run-a'),
        _run_isolated('run-b'),
    )

    assert id_a == 'run-a'
    assert children_a == ['run-a', 'run-a']
    assert id_b == 'run-b'
    assert children_b == ['run-b', 'run-b']
    assert get_current_run_id() is None


def test_run_id_log_filter_populates_outside_inside_and_preserves_explicit_extra():
    """RunIdLogFilter sets None outside runs, active run_id inside bind_run_id, and preserves explicit extra['run_id']."""
    log_filter = RunIdLogFilter()
    formatter = logging.Formatter('%(run_id)s %(message)s')

    def _make_record(msg: str, *, extra_run_id: str | None = None) -> logging.LogRecord:
        record = logging.LogRecord(
            name='det_spine.test',
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg=msg,
            args=(),
            exc_info=None,
        )
        if extra_run_id is not None:
            record.run_id = extra_run_id
        assert log_filter.filter(record) is True
        return record

    # (A) Outside any run: run_id is set to None so '%(run_id)s' formatters do not raise KeyError
    outside = _make_record('outside')
    assert outside.run_id is None
    assert formatter.format(outside) == 'None outside'

    # (B) Inside bind_run_id: populates active run_id; explicit non-None extra['run_id'] is preserved
    with bind_run_id('20261208_120000_deadbeef'):
        inside = _make_record('inside')
        assert inside.run_id == '20261208_120000_deadbeef'
        assert formatter.format(inside) == '20261208_120000_deadbeef inside'

        explicit = _make_record('from-worker', extra_run_id='worker-explicit-id')
        assert explicit.run_id == 'worker-explicit-id'
        assert formatter.format(explicit) == 'worker-explicit-id from-worker'

    # (C) Restored after exiting bind_run_id
    after = _make_record('after')
    assert after.run_id is None


def test_run_id_log_filter_on_handler_formats_child_logger_records_inside_and_outside_bind():
    """Attaching RunIdLogFilter to a Handler enriches propagated child-logger records for %(run_id)s formatters without KeyError."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.addFilter(RunIdLogFilter())
    handler.setFormatter(logging.Formatter('%(levelname)s [run_id=%(run_id)s] %(name)s: %(message)s'))

    parent_logger = logging.getLogger('det_spine')
    child_logger = logging.getLogger('det_spine.runtime.instrumentation')
    prev_parent_level = parent_logger.level
    prev_child_level = child_logger.level
    prev_propagate = parent_logger.propagate

    parent_logger.addHandler(handler)
    parent_logger.setLevel(logging.INFO)
    child_logger.setLevel(logging.NOTSET)
    parent_logger.propagate = False
    try:
        child_logger.info('outside run')
        with bind_run_id('20261209_100000_cafebabe'):
            child_logger.info('inside run')
        child_logger.info('after run')
    finally:
        parent_logger.removeHandler(handler)
        parent_logger.setLevel(prev_parent_level)
        child_logger.setLevel(prev_child_level)
        parent_logger.propagate = prev_propagate

    lines = stream.getvalue().splitlines()
    assert lines == [
        'INFO [run_id=None] det_spine.runtime.instrumentation: outside run',
        'INFO [run_id=20261209_100000_cafebabe] det_spine.runtime.instrumentation: inside run',
        'INFO [run_id=None] det_spine.runtime.instrumentation: after run',
    ]
