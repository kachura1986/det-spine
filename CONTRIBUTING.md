# Contributing to `det_spine`

Thank you for contributing to `det_spine`. This guide covers the local
development workflow, required checks, architectural invariants, and contract
evolution rules enforced by CI.

## Development Environment

`det_spine` supports **Python 3.12+** (CI tests Python `3.12` and `3.13` on
both `ubuntu-latest` and `windows-latest`) and uses [`uv`](https://docs.astral.sh/uv/)
for dependency management.

```bash
# Install core + dev (lint, typecheck, test) dependencies
uv sync --frozen --group dev

# Optional: include FastAPI for example 07 SSE integration tests
uv sync --frozen --group dev --group examples
```

## Required Local Checks

Run the same checks that `.github/workflows/ci.yml` executes before opening a
pull request:

```bash
# 1. Lint (ruff: line-length=120, quote-style="preserve", BLE001 enabled in src/ and tests/)
uv run --frozen ruff check .

# 2. Static type checking (strict disallow_untyped_defs in src/, pydantic.mypy plugin)
uv run --frozen mypy src

# 3. Default test suite (unit, contract, SQLite crash-recovery, adversarial eval,
#    ENOSPC/EIO fault-injection, Hypothesis invariants/stateful, stress, AST guards)
uv run --frozen pytest

# 4. FastAPI SSE integration tests (requires the `examples` dependency group)
uv run --frozen --group dev --group examples pytest tests/contract/test_streaming_fastapi.py
```

### Targeted Test Markers & Packaging Smoke Check

```bash
# Property-based, stateful (RuleBasedStateMachine), and fuzz tests (Hypothesis)
uv run --frozen pytest -m invariant

# High-concurrency stress tests (semaphores, ToolConcurrencyGate, TraceWriter)
uv run --frozen pytest -m stress

# Opt-in benchmarks (excluded from default pytest via `-m "not benchmark"`)
uv run --frozen pytest -m benchmark -s

# Build wheel + sdist and verify metadata before release/packaging changes
uv build
uvx twine check --strict dist/*
```

## Code Style & Testing Conventions

- **Formatting & linting:** Follow `[tool.ruff]` in `pyproject.toml`
  (`target-version = "py312"`, `line-length = 120`, `quote-style = "preserve"`).
  Because `BLE` (`flake8-blind-except`) is enabled across both `src/` and
  `tests/`, any intentional broad `except Exception` / `except BaseException`
  must carry `# noqa: BLE001`.
- **Typing:** All code under `src/det_spine/` must pass `mypy src` with
  `disallow_untyped_defs = true`. Keep Python `3.12` compatibility (do not use
  Python `3.13+`-only stdlib features such as `@warnings.deprecated` or PEP 696
  single-argument `AsyncGenerator[str]`).
- **Warnings as errors:** `pyproject.toml` sets
  `filterwarnings = ["error", "ignore::DeprecationWarning"]`. Tests must close
  `Trace`, `TraceWriter`, and `AgentEventStream` cleanly without leaking
  `ResourceWarning` or unawaited-coroutine `RuntimeWarning`.
- **Cross-platform tests:** Avoid POSIX-only primitives (such as `/dev/full`)
  in tests so `windows-latest` stays green alongside `ubuntu-latest`.
- **Docstrings & inline comments:** Keep in-code documentation concise and avoid
  duplicating `docs/adr/` or `docs/manual.md`:
  - *Public API:* one-line summary + concise `CONTRACT:` (1–4 lines of caller
    invariants + a link to `docs/adr/` or `docs/manual.md#...`). Document only
    non-obvious parameters and non-trivial exceptions in `Raises:` (omit
    mechanical type/range checks), and delegate shared parameters in wrappers.
  - *`INTERNAL` modules & cross-layer helpers:* keep the `INTERNAL` marker (per
    `docs/deprecation-policy.md` §1) and limit docstrings to 1–3 lines of intent
    and critical local invariants without `Args:` / `Returns:` / `Raises:`.
  - *Private (`_`-prefixed) modules & functions:* at most a one-line docstring
    (or none for obvious predicates), keeping short inline "why" comments that
    guard against subtle regressions.
  - *Markup & schema hygiene:* use single backticks (`` `symbol` ``) instead of
    Sphinx/RST roles (`:func:`, `:class:`, `:meth:`, `:mod:`, `:attr:`, `:data:`)
    or double backticks. Do not alter `Field(description=...)` on Pydantic
    models or tool prompt descriptions (`Tool.description` and tool `args_model`
    fields) during docstring cleanup.

## Architectural Invariants

Changes to `src/det_spine/` must preserve the following contracts (enforced by
`tests/test_architecture.py` and the ADRs in `docs/adr/`):

1. **Layered import boundaries:** Respect `LAYER_ISOLATION_RULES`,
   `GLOBAL_DENYLIST` (no `fastapi`, `structlog`, `langgraph`, `langchain`, etc.),
   and `RUNTIME_ONLY_PACKAGES` (`pydantic_ai` is allowed only inside
   `det_spine/runtime/`). `test_layer_isolation_rules_cover_all_source_files`
   enforces complete, duplicate-free coverage of every `.py` file under
   `src/det_spine/`, so any new root module or subpackage must be explicitly
   assigned to a layer in `LAYER_ISOLATION_RULES`. Do not read `os.environ` /
   `os.getenv` anywhere in `src/det_spine/`.
2. **Lazy runtime imports:** `import det_spine` must not eagerly load
   `pydantic_ai`, `openai`, `httpx`, or `httpx2` (verified in a clean
   subprocess by `test_core_imports_and_runs_without_env_vars`).
3. **Private import hygiene:** Never import `_`-prefixed symbols or private
   submodules across `det_spine` layers. Each root module (`det_spine.service`,
   `det_spine.runner`, `det_spine.builder`, `det_spine.config`,
   `det_spine.__init__`) forms its own scope, so root-to-root private imports
   are forbidden. Cross-layer internal helpers belong in
   `_SHARED_INTERNAL_MODULES` (`det_spine._context`, `det_spine._utils`,
   `det_spine._version`), from which other layers may import only public
   (non-`_`-prefixed) symbols. Shared private helpers inside
   `det_spine/runtime/` belong in `det_spine/runtime/_internal.py` and must be
   used by at least two runtime modules.
4. **Core ADRs:**
   - [ADR 0001: Financially Safe Retries](./docs/adr/0001-financially-safe-retries.md)
   - [ADR 0002: Zero-PII Trace Boundary](./docs/adr/0002-zero-pii-trace-boundary.md)
     — never write raw prompts, answers, tool argument values/outputs,
     `Task.metadata`, or raw `str(exc)` into JSONL traces.
   - [ADR 0003: Verify-Before-Delivery and Result Invariant](./docs/adr/0003-verify-before-delivery.md)
   - [ADR 0004: External Durable Orchestration](./docs/adr/0004-external-durable-orchestration.md)
   - [ADR 0005: PydanticAI Integration Contract](./docs/adr/0005-pydantic-ai-integration-contract.md)
     — when upgrading `pydantic-ai-slim`, verify all canary tests in
     `tests/runtime/test_external_agent.py`, `tests/runtime/test_models.py`,
     `tests/runtime/test_toolset.py`, and `tests/runtime/test_errors.py`.

## Contract Evolution & Documentation

- **Backward compatibility & deprecations:** Follow
  [docs/deprecation-policy.md](./docs/deprecation-policy.md). Never relax
  `frozen=True, extra='forbid'` on Pydantic config models during migrations;
  emit `warnings.warn(..., DeprecationWarning, skip_file_prefixes=...)` for at
  least one minor release before removing a public symbol or field, and cover
  each deprecation with `pytest.warns(DeprecationWarning, match=...)`.
- **Versioned wire schemas:** Bump `TRACE_SCHEMA_VERSION` or
  `EVENT_SCHEMA_VERSION` only for breaking wire-schema changes; document
  additive fields in `docs/manual.md` and `CHANGELOG.md`.
- **Keep docs synchronized:** Update `docs/manual.md`, `README.md`, and the
  corresponding concise `CONTRACT:` summaries (linking to `docs/adr/` or
  `docs/manual.md` rather than duplicating full prose) in the same pull request
  whenever public behavior, defaults, or limits change.