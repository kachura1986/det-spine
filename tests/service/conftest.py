import pytest
from _testing import FakeRunner

from det_spine import BudgetLimits


@pytest.fixture
def service_kwargs(trace_writer):
    return dict(
        runner=FakeRunner(),
        system_prompt="sys",
        trace_writer=trace_writer,
        budget_limits=BudgetLimits(max_steps=1, max_seconds=10, max_tokens=1000, max_cost=0),
    )
