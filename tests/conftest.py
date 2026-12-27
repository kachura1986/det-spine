import os

import pytest
from hypothesis import settings

from det_spine import Trace, TraceWriter

settings.register_profile('default')
settings.register_profile('ci', derandomize=True, print_blob=True)

_hypothesis_profile = os.environ.get('HYPOTHESIS_PROFILE')
if _hypothesis_profile:
    settings.load_profile(_hypothesis_profile)
elif os.environ.get('CI', '').lower() == 'true':
    settings.load_profile('ci')
else:
    settings.load_profile('default')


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
