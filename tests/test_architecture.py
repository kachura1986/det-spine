"""Architectural isolation tests for det_spine."""
import ast
import importlib.metadata
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import det_spine
import det_spine.domain

SOURCE_ROOT = Path(det_spine.__file__).resolve().parent.parent

GLOBAL_DENYLIST = frozenset({
    'fastapi',
    'starlette',
    'pydantic_settings',
    'uvicorn',
    'structlog',
    'langgraph',
    'langchain',
    'langsmith',
})

CORE_STRICT_DENYLIST = frozenset({
    'openai',
    'httpx',
    'httpx2',
})

RUNTIME_ONLY_PACKAGES = frozenset({
    'pydantic_ai',
})

FORBIDDEN_OS_ENV_ATTRS = frozenset({
    'environ',
    'environb',
    'getenv',
    'getenvb',
})

SUBPROCESS_ENV_ALLOWLIST = frozenset({
    'PATH',
    'SYSTEMROOT',
    'WINDIR',
    'COMSPEC',
    'TEMP',
    'TMP',
    'TMPDIR',
    'LD_LIBRARY_PATH',
    'DYLD_LIBRARY_PATH',
})

_CORE_NON_PROVIDER_FORBIDDEN = frozenset({
    'det_spine.providers',
    'det_spine.runtime',
    'pydantic_ai',
    'openai',
    'httpx',
    'httpx2',
})

_SHARED_INTERNAL_MODULES = frozenset({
    'det_spine._context',
    'det_spine._utils',
    'det_spine._version',
})

LAYER_ISOLATION_RULES: tuple[tuple[str, tuple[str, ...], frozenset[str]], ...] = (
    (
        'shared_internal',
        ('det_spine/_context.py', 'det_spine/_utils.py', 'det_spine/_version.py'),
        _CORE_NON_PROVIDER_FORBIDDEN | frozenset({'det_spine'}),
    ),
    (
        'domain',
        ('det_spine/domain',),
        _CORE_NON_PROVIDER_FORBIDDEN | frozenset({
            'det_spine.context',
            'det_spine.tracing',
            'det_spine.tools',
            'det_spine.service',
            'det_spine.builder',
            'det_spine.config',
        }),
    ),
    (
        'context_tracing_config',
        ('det_spine/context', 'det_spine/tracing', 'det_spine/config.py'),
        _CORE_NON_PROVIDER_FORBIDDEN,
    ),
    (
        'tools',
        ('det_spine/tools',),
        _CORE_NON_PROVIDER_FORBIDDEN | frozenset({
            'det_spine.service',
            'det_spine.builder',
            'det_spine.config',
        }),
    ),
    (
        'application_layer',
        ('det_spine/service.py', 'det_spine/runner.py'),
        _CORE_NON_PROVIDER_FORBIDDEN | frozenset({'det_spine.tools'}),
    ),
    (
        'providers',
        ('det_spine/providers',),
        frozenset({
            'det_spine.runtime',
            'pydantic_ai',
        }),
    ),
    (
        'runtime',
        ('det_spine/runtime',),
        frozenset({
            'det_spine.service',
            'det_spine.builder',
            'httpx',
            'httpx2',
        }),
    ),
    (
        'composition_root',
        ('det_spine/builder.py', 'det_spine/__init__.py'),
        frozenset({
            'pydantic_ai',
            'openai',
            'httpx',
            'httpx2',
        }),
    ),
)


# ---------------------------------------------------------------------------
# Package metadata & version contract
# ---------------------------------------------------------------------------

def test_package_version_matches_pyproject_and_metadata() -> None:
    """det_spine.__version__ is exported in __all__ and matches pyproject.toml and installed package metadata."""
    assert '__version__' in det_spine.__all__
    assert isinstance(det_spine.__version__, str)
    assert re.fullmatch(r'\d+\.\d+\.\d+(?:[a-zA-Z0-9.+-]*)?', det_spine.__version__)

    pyproject_path = Path(__file__).resolve().parent.parent / 'pyproject.toml'
    pyproject = tomllib.loads(pyproject_path.read_text(encoding='utf-8'))
    assert det_spine.__version__ == pyproject['project']['version']
    assert det_spine.__version__ == importlib.metadata.version('det-spine')


def test_public_exports_resolve_without_duplicates() -> None:
    """det_spine.__all__ and det_spine.domain.__all__ have no duplicates and resolve every exported public symbol."""
    assert len(det_spine.__all__) == len(set(det_spine.__all__))

    expected_root_exports = {
        # Streaming & events
        'AgentEvent',
        'AgentEventStream',
        'DEFAULT_EVENT_QUEUE_PUT_TIMEOUT_SECONDS',
        'DEFAULT_EVENT_QUEUE_SIZE',
        'DEFAULT_EVENT_SINK_TIMEOUT_SECONDS',
        'EVENT_SCHEMA_VERSION',
        'EventSink',
        'FinalizingEvent',
        'FinishedEvent',
        'PostconditionCheckedEvent',
        'RunStartedEvent',
        'StepStartedEvent',
        'StreamingAgentRunner',
        'ToolFinishedEvent',
        'ToolStartedEvent',
        'emit_agent_event',
        'validate_event_sink',
        # Postconditions
        'AsyncPostcondition',
        'PostconditionFn',
        'PostconditionInput',
        'PostconditionSpec',
        'evaluate_postcondition_async',
        'validate_postcondition_input',
        # Context limits & tool logging
        'DEFAULT_MAX_ATTACHMENT_BYTES',
        'TemporaryFailureLogLevel',
        'snapshot_initial_messages_async',
        'validate_initial_messages',
        # Tracing
        'TRACE_SCHEMA_VERSION',
    }
    missing_root = expected_root_exports - set(det_spine.__all__)
    assert not missing_root, f'Missing expected exports in det_spine.__all__: {sorted(missing_root)}'

    for name in det_spine.__all__:
        assert hasattr(det_spine, name), f'det_spine.{name} could not be resolved'

    assert len(det_spine.domain.__all__) == len(set(det_spine.domain.__all__))

    expected_domain_exports = {
        'DEFAULT_EVENT_SINK_TIMEOUT_SECONDS',
        'EVENT_SCHEMA_VERSION',
        'LARGE_MUTABLE_BUFFER_THRESHOLD_BYTES',
        'StagedMessagesSnapshot',
        'emit_agent_event',
        'guard_event_sink',
        'parse_user_content_mapping',
        'resolve_postcondition_name',
        'stage_initial_messages',
        'unpack_postcondition',
        'validate_event_sink',
        'validate_initial_messages',
    }
    missing_domain = expected_domain_exports - set(det_spine.domain.__all__)
    assert not missing_domain, f'Missing exports in det_spine.domain.__all__: {sorted(missing_domain)}'

    for name in det_spine.domain.__all__:
        assert hasattr(det_spine.domain, name), f'det_spine.domain.{name} could not be resolved'


# ---------------------------------------------------------------------------
# Smoke test without environment variables (Subprocess)
# ---------------------------------------------------------------------------

def test_core_imports_and_runs_without_env_vars() -> None:
    """det_spine imports lazily and executes a full run in a minimal clean environment without host app env vars."""
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k.upper() in SUBPROCESS_ENV_ALLOWLIST
    }
    clean_env['PYTHONIOENCODING'] = 'utf-8'
    existing_pythonpath = os.environ.get('PYTHONPATH')
    clean_env['PYTHONPATH'] = (
        f"{SOURCE_ROOT}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(SOURCE_ROOT)
    )

    script = """
import asyncio
import importlib
import pkgutil
import sys
from types import SimpleNamespace

import det_spine

lazy_runtime_modules = {'pydantic_ai', 'openai', 'httpx', 'httpx2'}
eagerly_loaded = sorted(
    m for m in sys.modules
    if m in lazy_runtime_modules or m.startswith((
        'pydantic_ai.', 'openai.', 'httpx.', 'httpx2.',
    ))
)
assert not eagerly_loaded, f'import det_spine eagerly loaded runtime/provider modules: {eagerly_loaded}'

for mod_info in pkgutil.walk_packages(det_spine.__path__, prefix='det_spine.'):
    importlib.import_module(mod_info.name)

forbidden_loaded = {
    'fastapi', 'starlette', 'pydantic_settings', 'uvicorn', 'structlog',
    'langgraph', 'langchain', 'langsmith',
}
leaked = sorted(
    m for m in sys.modules
    if m in forbidden_loaded or m.startswith((
        'fastapi.', 'starlette.', 'pydantic_settings.', 'uvicorn.', 'structlog.',
        'langgraph.', 'langchain.', 'langsmith.',
    ))
)
assert not leaked, f'Forbidden third-party modules leaked into sys.modules: {leaked}'

from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RequestUsage

from det_spine import (
    AgentConfig,
    AgentPolicy,
    BudgetLimits,
    ModelSettings,
    TariffRates,
    TerminationReason,
    ToolSettings,
    build_agent_services,
)

assert det_spine.__all__, 'det_spine.__all__ must not be empty'
for export_name in det_spine.__all__:
    assert hasattr(det_spine, export_name), f'Missing public export in det_spine: {export_name}'

def _fake_model(_settings):
    return FunctionModel(
        lambda _msgs, _info: ModelResponse(
            parts=[TextPart(content='isolated-ok')],
            usage=RequestUsage(input_tokens=5, output_tokens=2),
        ),
        model_name='fake-isolated',
    )

cfg = AgentConfig(
    model=ModelSettings(
        model_name='fake-isolated',
        temperature=0.0,
        reasoning_effort=None,
        max_tokens=256,
        tariff=TariffRates(
            input_cost_per_million=0.0,
            output_cost_per_million=0.0,
        ),
    ),
    policy=AgentPolicy(empty_limit=2, repeat_limit=2),
    budget=BudgetLimits(max_steps=3, max_seconds=10.0, max_tokens=2000, max_cost=0.0),
    tool_defaults=ToolSettings(timeout_seconds=5.0, max_output_chars=1000),
    system_prompt='You are an isolated test agent.',
)

services = build_agent_services(
    {'default_agent': cfg},
    model_factory=_fake_model,
    trace_writer=None,
    max_concurrent_runs=1,
)

result = asyncio.run(
    services['default_agent'].run([SimpleNamespace(role='user', content='ping')])
)
assert result.reason == TerminationReason.DONE_UNVERIFIED
assert result.answer == 'isolated-ok'
assert result.trace_path is None
"""

    proc = subprocess.run(
        [sys.executable, '-c', script],
        cwd=SOURCE_ROOT,
        env=clean_env,
        capture_output=True,
        text=True,
        encoding='utf-8',
        timeout=30,
    )

    assert proc.returncode == 0, (
        f"Subprocess failed with exit code {proc.returncode}.\n"
        f"STDOUT:\n{proc.stdout}\n"
        f"STDERR:\n{proc.stderr}"
    )


# ---------------------------------------------------------------------------
# Import isolation tests (AST-guard)
# ---------------------------------------------------------------------------

def _iter_imported_modules(py_file: Path) -> list[tuple[int, str]]:
    """Extract (line_number, resolved_dotted_module_path) for every import in ``py_file``."""
    source = py_file.read_text(encoding='utf-8')
    tree = ast.parse(source, filename=str(py_file))
    rel_parts = py_file.relative_to(SOURCE_ROOT).parts
    pkg_parts = list(rel_parts[:-1])

    imported: list[tuple[int, str]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.append((node.lineno, alias.name))

        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                if node.module:
                    imported.append((node.lineno, node.module))
                    for alias in node.names:
                        imported.append((node.lineno, f"{node.module}.{alias.name}"))
            else:
                up = node.level - 1
                if up > len(pkg_parts):
                    imported.append((node.lineno, '<escaped-source-root>'))
                    continue
                base = pkg_parts[: len(pkg_parts) - up]
                if node.module:
                    mod_path = '.'.join(base + node.module.split('.'))
                    imported.append((node.lineno, mod_path))
                    for alias in node.names:
                        imported.append((node.lineno, f"{mod_path}.{alias.name}"))
                else:
                    for alias in node.names:
                        imported.append((node.lineno, '.'.join(base + [alias.name])))

    return imported


def _iter_imported_roots(py_file: Path) -> list[tuple[int, str]]:
    """Extract unique (line_number, top_level_module_name) pairs for every import in ``py_file``."""
    return list(
        dict.fromkeys(
            (lineno, mod_path.split('.', 1)[0])
            for lineno, mod_path in _iter_imported_modules(py_file)
        )
    )


def _iter_os_env_accesses(py_file: Path) -> list[tuple[int, str]]:
    """Extract (line_number, description) for any ``os.environ`` / ``os.getenv`` usage in ``py_file``."""
    source = py_file.read_text(encoding='utf-8')
    tree = ast.parse(source, filename=str(py_file))

    os_aliases: set[str] = set()
    accesses: list[tuple[int, str]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == 'os':
                    os_aliases.add(alias.asname or alias.name)

        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module == 'os':
                for alias in node.names:
                    if alias.name in FORBIDDEN_OS_ENV_ATTRS:
                        accesses.append((node.lineno, f"imports forbidden env accessor 'os.{alias.name}'"))

    if os_aliases:
        for node in ast.walk(tree):
            if (
                    isinstance(node, ast.Attribute)
                    and isinstance(node.value, ast.Name)
                    and node.value.id in os_aliases
                    and node.attr in FORBIDDEN_OS_ENV_ATTRS
            ):
                accesses.append((node.lineno, f"accesses forbidden env attribute '{node.value.id}.{node.attr}'"))

    return sorted(accesses)


def _is_private_symbol(name: str) -> bool:
    """Return True for single-underscore private symbols (excluding dunder names)."""
    return name.startswith('_') and not (name.startswith('__') and name.endswith('__'))


def _resolve_import_from_target(py_file: Path, node: ast.ImportFrom) -> str | None:
    """Resolve the dotted module path targeted by an ``ast.ImportFrom`` node."""
    if node.level == 0:
        return node.module

    rel_parts = py_file.relative_to(SOURCE_ROOT).parts
    pkg_parts = list(rel_parts[:-1])
    up = node.level - 1
    if up > len(pkg_parts):
        return None
    base = pkg_parts[: len(pkg_parts) - up]
    if node.module:
        return '.'.join(base + node.module.split('.'))
    return '.'.join(base)


def _collect_top_level_defined_symbols(py_file: Path) -> set[str]:
    """Return top-level symbol names defined by assignments, functions, or classes in ``py_file``."""
    tree = ast.parse(py_file.read_text(encoding='utf-8'), filename=str(py_file))
    defined: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(stmt.name)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            defined.add(stmt.target.id)
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    defined.add(target.id)
    return defined


def _package_layer_scope(mod_path: str) -> str | None:
    """Return the top-level subpackage or root module scope for a ``det_spine`` dotted path."""
    if mod_path == 'det_spine':
        return 'det_spine'
    if not mod_path.startswith('det_spine.'):
        return None
    parts = mod_path.split('.')
    return '.'.join(parts[:2])


def _file_layer_scope(py_file: Path) -> str:
    """Return the top-level subpackage or root module scope for a ``det_spine`` source file."""
    parts = py_file.relative_to(SOURCE_ROOT).with_suffix('').parts
    if len(parts) >= 2 and parts[1] == '__init__':
        return parts[0]
    return '.'.join(parts[:2])


def test_core_import_isolation_ast_guard() -> None:
    """Static AST check: det_spine isolates provider/runtime SDKs and never imports forbidden libs or reads os env."""
    core_dir = SOURCE_ROOT / 'det_spine'
    providers_dir = core_dir / 'providers'
    runtime_dir = core_dir / 'runtime'
    runtime_models_file = runtime_dir / 'models.py'
    assert core_dir.is_dir(), f"Expected directory not found: {core_dir}"

    violations: list[str] = []
    for py_file in sorted(core_dir.rglob('*.py')):
        rel_path = py_file.relative_to(SOURCE_ROOT)
        if providers_dir in py_file.parents:
            denylist = GLOBAL_DENYLIST | RUNTIME_ONLY_PACKAGES
        elif py_file == runtime_models_file:
            denylist = GLOBAL_DENYLIST | (CORE_STRICT_DENYLIST - {'openai'})
        elif runtime_dir in py_file.parents:
            denylist = GLOBAL_DENYLIST | CORE_STRICT_DENYLIST
        else:
            denylist = GLOBAL_DENYLIST | CORE_STRICT_DENYLIST | RUNTIME_ONLY_PACKAGES

        for lineno, root_mod in _iter_imported_roots(py_file):
            if root_mod in denylist:
                violations.append(f"{rel_path}:{lineno} imports forbidden module '{root_mod}'")

        for lineno, detail in _iter_os_env_accesses(py_file):
            violations.append(f"{rel_path}:{lineno} {detail}")

    assert not violations, "Import isolation violations:\n" + "\n".join(violations)


def test_layer_isolation_rules_cover_all_source_files() -> None:
    """Every Python source file under src/det_spine/ must belong to exactly one LAYER_ISOLATION_RULES entry."""
    covered_files: set[Path] = set()
    duplicates: list[str] = []

    for layer_name, targets, _ in LAYER_ISOLATION_RULES:
        layer_files: list[Path] = []
        for rel_target in targets:
            path = SOURCE_ROOT / rel_target
            if path.is_dir():
                layer_files.extend(sorted(path.rglob('*.py')))
            else:
                assert path.is_file(), f"Expected module not found: {path}"
                layer_files.append(path)

        for py_file in layer_files:
            if py_file in covered_files:
                duplicates.append(f"{py_file.relative_to(SOURCE_ROOT)} (duplicate in layer '{layer_name}')")
            covered_files.add(py_file)

    all_source_files = set((SOURCE_ROOT / 'det_spine').rglob('*.py'))
    assert not duplicates, "Duplicate LAYER_ISOLATION_RULES entries:\n" + "\n".join(sorted(duplicates))
    assert covered_files == all_source_files, (
        "LAYER_ISOLATION_RULES must cover every .py file under src/det_spine/.\n"
        f"Uncovered: {sorted(str(p.relative_to(SOURCE_ROOT)) for p in all_source_files - covered_files)}\n"
        f"Unexpected: {sorted(str(p.relative_to(SOURCE_ROOT)) for p in covered_files - all_source_files)}"
    )


@pytest.mark.parametrize(
    ('layer_name', 'targets', 'forbidden'),
    LAYER_ISOLATION_RULES,
    ids=[rule[0] for rule in LAYER_ISOLATION_RULES],
)
def test_layer_import_isolation_matrix(
        layer_name: str,
        targets: tuple[str, ...],
        forbidden: frozenset[str],
) -> None:
    """Static AST check: enforce directional import boundaries across det_spine architectural layers."""
    target_files: list[Path] = []
    for rel_target in targets:
        path = SOURCE_ROOT / rel_target
        if path.is_dir():
            target_files.extend(sorted(path.rglob('*.py')))
        else:
            assert path.is_file(), f"Expected module not found: {path}"
            target_files.append(path)

    assert target_files, f"No Python files found for layer '{layer_name}'"

    forbidden_prefixes = tuple(f"{pkg}." for pkg in forbidden)
    violations: list[str] = []

    for py_file in target_files:
        rel_path = py_file.relative_to(SOURCE_ROOT)
        for lineno, mod_path in _iter_imported_modules(py_file):
            if mod_path in forbidden or mod_path.startswith(forbidden_prefixes):
                violations.append(f"{rel_path}:{lineno} imports forbidden module '{mod_path}'")

    assert not violations, f"Layer '{layer_name}' isolation violations:\n" + "\n".join(violations)


def test_runtime_private_imports_hygiene_ast_guard() -> None:
    """Static AST check: runtime/ modules import cross-module private symbols only via _internal.py, and every _internal symbol is shared."""
    runtime_dir = SOURCE_ROOT / 'det_spine' / 'runtime'
    history_dir = runtime_dir / 'history'
    internal_file = runtime_dir / '_internal.py'
    assert internal_file.is_file(), f"Expected module not found: {internal_file}"

    internal_symbols = _collect_top_level_defined_symbols(internal_file)
    assert internal_symbols, 'det_spine/runtime/_internal.py must define shared private symbols'

    internal_tree = ast.parse(internal_file.read_text(encoding='utf-8'), filename=str(internal_file))
    internally_loaded = {
        node.id
        for node in ast.walk(internal_tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in internal_symbols
    }

    symbol_users: dict[str, set[Path]] = {
        sym: ({internal_file} if sym in internally_loaded else set())
        for sym in internal_symbols
    }
    violations: list[str] = []

    for py_file in sorted(runtime_dir.rglob('*.py')):
        rel_path = py_file.relative_to(SOURCE_ROOT)
        tree = ast.parse(py_file.read_text(encoding='utf-8'), filename=str(py_file))

        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue

            target_mod = _resolve_import_from_target(py_file, node)
            if target_mod is None:
                continue

            if target_mod == 'det_spine.runtime._internal':
                for alias in node.names:
                    if alias.name in symbol_users:
                        symbol_users[alias.name].add(py_file)
                continue

            if target_mod != 'det_spine.runtime' and not target_mod.startswith('det_spine.runtime.'):
                continue

            in_history_subpkg = (
                    py_file.parent == history_dir
                    and target_mod.startswith('det_spine.runtime.history.')
            )

            for alias in node.names:
                if target_mod == 'det_spine.runtime' and alias.name == '_internal':
                    continue
                if _is_private_symbol(alias.name) and not in_history_subpkg:
                    violations.append(
                        f"{rel_path}:{node.lineno} imports private symbol '{alias.name}' from '{target_mod}'"
                    )

    underused = sorted(
        f"{sym} (used by {len(users)} module(s): {sorted(str(p.relative_to(SOURCE_ROOT)) for p in users)})"
        for sym, users in symbol_users.items()
        if len(users) < 2
    )

    assert not violations, "Cross-module private import violations in det_spine/runtime:\n" + "\n".join(violations)
    assert not underused, (
            "Symbols in det_spine/runtime/_internal.py must be shared by at least 2 runtime modules:\n"
            + "\n".join(underused)
    )


def test_cross_layer_private_imports_ast_guard() -> None:
    """Static AST check: forbid importing private symbols or private submodules across det_spine subpackages/layers."""
    core_dir = SOURCE_ROOT / 'det_spine'
    assert core_dir.is_dir(), f"Expected directory not found: {core_dir}"

    violations: list[str] = []

    for py_file in sorted(core_dir.rglob('*.py')):
        rel_path = py_file.relative_to(SOURCE_ROOT)
        file_scope = _file_layer_scope(py_file)
        tree = ast.parse(py_file.read_text(encoding='utf-8'), filename=str(py_file))

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    target_scope = _package_layer_scope(alias.name)
                    if target_scope is None or target_scope == file_scope:
                        continue
                    if alias.name in _SHARED_INTERNAL_MODULES:
                        continue
                    if any(_is_private_symbol(part) for part in alias.name.split('.')[1:]):
                        violations.append(
                            f"{rel_path}:{node.lineno} imports private module '{alias.name}' across layers"
                        )

            elif isinstance(node, ast.ImportFrom):
                target_mod = _resolve_import_from_target(py_file, node)
                if target_mod is None or (target_mod != 'det_spine' and not target_mod.startswith('det_spine.')):
                    continue

                if target_mod in _SHARED_INTERNAL_MODULES:
                    for alias in node.names:
                        if _is_private_symbol(alias.name):
                            violations.append(
                                f"{rel_path}:{node.lineno} imports private symbol '{alias.name}' from '{target_mod}'"
                            )
                    continue

                mod_has_private_segment = any(_is_private_symbol(part) for part in target_mod.split('.')[1:])

                for alias in node.names:
                    full_path = f"{target_mod}.{alias.name}"
                    target_scope = (
                        _package_layer_scope(full_path)
                        if target_mod == 'det_spine'
                        else _package_layer_scope(target_mod)
                    )
                    if target_scope is None or target_scope == file_scope:
                        continue
                    if target_mod == 'det_spine' and full_path in _SHARED_INTERNAL_MODULES:
                        continue
                    if mod_has_private_segment:
                        violations.append(
                            f"{rel_path}:{node.lineno} imports '{alias.name}' from private module '{target_mod}' across layers"
                        )
                    elif _is_private_symbol(alias.name):
                        violations.append(
                            f"{rel_path}:{node.lineno} imports private symbol '{alias.name}' from '{target_mod}' across layers"
                        )

    assert not violations, "Cross-layer private import violations in det_spine:\n" + "\n".join(violations)
