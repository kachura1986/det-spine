# Deprecation and Contract Evolution Policy

This document defines the rules governing changes to the public API, YAML configuration models, versioned wire schemas, and behavioral defaults of `det_spine` across the `0.x` release series on the path to `1.0.0`.

> **Effective baseline:** The runtime `DeprecationWarning` cycle in this policy applies to changes introduced **after** the `0.11.x` baseline (starting with `0.12.0+`). No public-API runtime `DeprecationWarning` was emitted in `0.11.x`.

## 1. Public Contract Boundary

### Covered by Backward-Compatibility Guarantees

* **Public Python API:** all symbols exported in `det_spine.__all__` and the `__all__` lists of public subpackages (`det_spine.domain`, `det_spine.context`, `det_spine.tools`, `det_spine.tracing`, `det_spine.providers`, and `det_spine.runtime`); documented public classes and helpers in root modules (`det_spine.builder`, `det_spine.config`, `det_spine.runner`, and `det_spine.service`) as well as explicitly documented public runtime primitives such as `det_spine.runtime.gate.ToolConcurrencyGate` (also re-exported as `det_spine.runtime.toolset.ToolConcurrencyGate`).
* **YAML Configuration (`agents.yaml`):** the field structure and validation rules of `AgentConfig` and its nested `frozen=True, extra='forbid'` Pydantic models.
* **Versioned Data Schemas:** the `AgentEvent` streaming wire contract (`EVENT_SCHEMA_VERSION`) and the Zero-PII JSONL trace record format (`Trace` / `TraceWriter`, `TRACE_SCHEMA_VERSION`).
* **Documented Behavioral Invariants:** contracts explicitly stated in `docs/manual.md`, `docs/adr/`, and public docstring `CONTRACT:` blocks. In code, a `CONTRACT:` block states only the concise normative invariant for callers and links to the canonical section in `docs/adr/` or `docs/manual.md` rather than duplicating the full specification.

### Excluded from Compatibility Guarantees

* Modules, classes, functions, attributes, and parameters prefixed with a leading underscore (e.g., `det_spine._version`, `det_spine._context`, `det_spine._utils`, `det_spine.tracing._tracker`, `det_spine.domain._snapshot`, `det_spine.tools._datetime`, `det_spine.runtime._internal`, and private runner or instrumentation attributes).
* Internal subpackages and non-re-exported runtime modules explicitly marked `INTERNAL` in their module docstrings (such as `det_spine.runtime.history` and internal helpers in `det_spine.runtime.*` outside `det_spine.runtime.__all__`).
* Internal state inspected solely by white-box tests inside this repository.

## 2. Minimum Deprecation Cycle

Across `0.x` minor releases, any breaking change to the public contract—removing or renaming an exported symbol, relocating a YAML configuration field, tightening validation on previously accepted inputs, or changing a behavioral default—must go through **at least one minor release** with a runtime deprecation warning:

1. **Transition release (`0.N`):** the legacy symbol, field, or behavior continues to work and emits a `DeprecationWarning` naming the replacement and the exact target version (`0.N+1`) in which the legacy path will be removed.
2. **Target release (`0.N+1`):** the deprecated path is removed or switched to fail-fast validation (`ValidationError`, `ValueError`, or `TypeError`).

> **Exception:** security fixes, Zero-PII boundary leaks, or bugs that violate financial safety invariants may take effect immediately and must be highlighted in `CHANGELOG.md`.

## 3. Warning Mechanism for Python `>=3.12`

* All runtime deprecations must use the standard library `warnings.warn()` helper:

  ```python
  warnings.warn(
      "<what is deprecated>; use <replacement> instead. "
      "Scheduled for removal in 0.<N+1>.0.",
      DeprecationWarning,
      stacklevel=...,
  )
  ```

* Every warning message must state **what** is deprecated, **what** replaces it, and **which minor version** removes it.
* Do **not** use `@warnings.deprecated` (PEP 702): it was introduced in the Python 3.13 standard library, whereas `det_spine` supports `requires-python = ">=3.12"` without adding external backport dependencies for decorators.
* When emitting warnings from inside Pydantic validators—where intermediate `pydantic` / `pydantic_core` frames make fixed `stacklevel` brittle—prefer `skip_file_prefixes` (supported in Python 3.12+) so the warning points to user code or `load_agent_configs()`.
* Because `pyproject.toml` configures `filterwarnings = ["error", "ignore::DeprecationWarning"]` for default test runs, every newly introduced deprecation must be covered by dedicated tests asserting emission via `pytest.warns(DeprecationWarning, match=...)`.

## 4. Migration Pattern for Pydantic Models with `frozen=True, extra='forbid'`

All configuration models in `det_spine` enforce `ConfigDict(frozen=True, extra='forbid')` so accidental mutation is prevented and typos in `agents.yaml` fail fast at startup. **Relaxing `extra='forbid'` to `extra='ignore'` during migrations is prohibited.**

### 4.1. Relocating a Field Between Configuration Models

1. **Transition release (`0.N`):**
   * Add the field to the destination model with its target default.
   * Keep the legacy field declared on the source model as optional.
   * Emit `DeprecationWarning` both when the source model is constructed directly in Python with the legacy field (for callers passing nested models like `ContextLimits` directly to `build_pydantic_runner()` / `PydanticAgentRunner()`) and when reconciling the parent `AgentConfig`:
     * inspect `model_fields_set` on the source and destination models inside a parent validator;
     * because configuration models are `frozen=True`, do not mutate nested instances via attribute assignment—rebuild the destination model via `model_copy(update={...})` and bind it on the frozen parent via `object.__setattr__(self, ...)` (or normalize inside `@model_validator(mode='before')`);
     * if only the legacy field is set, emit a `DeprecationWarning` (deduplicated per validation pass) and propagate the value to the destination field;
     * if both legacy and new fields are set to equal values, emit a `DeprecationWarning` instructing the user to remove the legacy key;
     * if both are set to conflicting values, fail fast with `ValueError`.
2. **Target release (`0.N+1`):**
   * Delete the legacy field from the source model.
   * `extra='forbid'` automatically rejects unmigrated YAML configurations and keyword arguments with `ValidationError`.

### 4.2. Tightening Accepted Values on an Existing Field

1. **Transition release (`0.N`):** preserve existing runtime behavior for values that will become invalid, and emit a `DeprecationWarning` stating the accepted values or prefix syntax and the version where fail-fast validation takes effect.
2. **Target release (`0.N+1`):** reject unrecognized or legacy values immediately with `ValidationError` / `ValueError`.

## 5. Evolution of Versioned Wire Schemas

* **Breaking schema changes** (removing or renaming an existing field, or changing a field's type or semantics) require incrementing `TRACE_SCHEMA_VERSION` or `EVENT_SCHEMA_VERSION`.
* **Additive changes** (introducing new fields with backward-compatible defaults while preserving the meaning of all existing fields) are permitted within the current schema version and must be documented in `docs/manual.md` and `CHANGELOG.md`.
* Downstream consumers and contract tests should assert against the exported `TRACE_SCHEMA_VERSION` and `EVENT_SCHEMA_VERSION` constants rather than hard-coded integer literals.