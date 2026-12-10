"""Unit tests for Toolset fail-fast validation in det_spine.tools.toolset."""
import pytest
from _testing import make_tool

from det_spine.tools import ToolSelectContext, Toolset, ToolsetMode


def test_toolset_validation_rules() -> None:
    """Toolset enforces static/dynamic invariants, async resolvers, timeouts, and member subsets fail-fast."""
    t_a = make_tool('alpha')
    t_b = make_tool('beta')

    async def _async_resolver(_ctx: ToolSelectContext) -> list[str]:
        return ['alpha']

    static_ts = Toolset.static('base', [t_a, t_b])
    assert static_ts.mode is ToolsetMode.STATIC

    dyn_ts = Toolset.dynamic(
        'dyn',
        [t_a, t_b],
        deferred=True,
        always_visible=('alpha',),
        resolver=_async_resolver,
        resolve_timeout_seconds=1.0,
        fallback_tools=('beta',),
    )
    assert dyn_ts.mode is ToolsetMode.DYNAMIC

    with pytest.raises(ValueError, match='non-empty string'):
        Toolset.static('   ', [t_a])

    with pytest.raises(ValueError, match='at least one tool'):
        Toolset.static('empty', [])

    with pytest.raises(ValueError, match='duplicate tool name'):
        Toolset.static('dup', [t_a, make_tool('alpha')])

    with pytest.raises(ValueError, match='always_visible'):
        Toolset.dynamic('bad_av', [t_a], always_visible=('missing',))

    with pytest.raises(ValueError, match='fallback_tools'):
        Toolset.dynamic('bad_fb', [t_a], fallback_tools=('missing',))

    with pytest.raises(ValueError, match='mode=STATIC'):
        Toolset(name='bad_static', mode=ToolsetMode.STATIC, tools=(t_a,), deferred=True)

    with pytest.raises(ValueError, match='mode=DYNAMIC'):
        Toolset.dynamic('bad_dyn', [t_a], deferred=False, resolver=None)

    with pytest.raises(TypeError, match='async callable'):
        Toolset.dynamic(
            'sync_res',
            [t_a],
            deferred=False,
            resolver=lambda _ctx: ['alpha'],  # type: ignore[arg-type]
            resolve_timeout_seconds=1.0,
        )

    with pytest.raises(ValueError, match='resolve_timeout_seconds is required'):
        Toolset.dynamic('no_timeout', [t_a], deferred=False, resolver=_async_resolver)

    with pytest.raises(ValueError, match='resolve_timeout_seconds'):
        Toolset.dynamic('bad_timeout', [t_a], deferred=False, resolver=_async_resolver, resolve_timeout_seconds=0)

    with pytest.raises(ValueError, match='on_resolve_error'):
        Toolset.dynamic(
            'bad_err_mode',
            [t_a],
            deferred=True,
            on_resolve_error='ignore',  # type: ignore[arg-type]
        )
