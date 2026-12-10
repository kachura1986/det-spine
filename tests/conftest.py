import pytest
from _testing import FakeRunner

from det_spine import BudgetLimits, Trace, TraceWriter


@pytest.fixture
def trace_writer(tmp_path):
    writer = TraceWriter(tmp_path)
    yield writer
    assert writer.close()


@pytest.fixture
def trace(trace_writer):
    t = Trace(trace_writer)
    yield t
    t.close()


@pytest.fixture
def service_kwargs(trace_writer):
    return dict(
        runner=FakeRunner(),
        system_prompt="sys",
        trace_writer=trace_writer,
        budget_limits=BudgetLimits(max_steps=1, max_seconds=10, max_tokens=1000, max_cost=0),
    )
