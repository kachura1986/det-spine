"""Fail-fast registration, validation, strict-schema, and fingerprinting tests for Tool and ToolRegistry."""
from typing import Any

import pytest
from _testing import EchoArgs, echo_fn
from pydantic import BaseModel, ConfigDict

from det_spine.tools import (
    Tool,
    ToolRegistry,
    ToolStatus,
)
from det_spine.tools.tool import normalize_strict_json_schema


class _EmptyStrictArgs(BaseModel):
    model_config = ConfigDict(extra='forbid')


class _StrictNestedItem(BaseModel):
    model_config = ConfigDict(extra='forbid')

    code: str
    note: str | None


class _ValidStrictArgs(BaseModel):
    model_config = ConfigDict(extra='forbid')

    query: str
    optional_note: str | None
    items: list[_StrictNestedItem]


class _NoForbidArgs(BaseModel):
    query: str


class _LooseNestedItem(BaseModel):
    code: str


class _StrictWithLooseNestedArgs(BaseModel):
    model_config = ConfigDict(extra='forbid')

    item: _LooseNestedItem


class _StrictWithLooseListItemArgs(BaseModel):
    model_config = ConfigDict(extra='forbid')

    items: list[_LooseNestedItem]


class _StrictWithFreeDictArgs(BaseModel):
    model_config = ConfigDict(extra='forbid')

    payload: dict[str, Any]


class _StrictTupleArgs(BaseModel):
    model_config = ConfigDict(extra='forbid')

    pair: tuple[_StrictNestedItem, str]


class _StrictWithLooseTupleItemArgs(BaseModel):
    model_config = ConfigDict(extra='forbid')

    pair: tuple[dict[str, Any], str]


# ---------------------------------------------------------------------------
# ToolRegistry.__init__: rejects non-Tool items, sync callables, and accepts async callable objects
# ---------------------------------------------------------------------------

def _sync_fn(value: str = "ok"):
    return value


def _sync_returning_coro(value: str = "ok"):
    return echo_fn(value)


@pytest.mark.parametrize(
    "bad_tools",
    [
        [echo_fn],
        ["not-a-tool"],
        [Tool(name="good", description="", fn=echo_fn, args_model=EchoArgs), object()],
    ],
    ids=["raw_async_fn", "str_item", "non_tool_after_valid_tool"],
)
def test_registry_rejects_non_tool_items_at_registration(bad_tools):
    """Non-Tool items in the tools iterable fail fast with TypeError."""
    with pytest.raises(TypeError, match="Tool instances"):
        ToolRegistry(bad_tools, default_timeout_seconds=5.0, max_output_chars=1000)


@pytest.mark.parametrize(
    "tools,expected_bad_name",
    [
        (
                [Tool(name="sync", description="", fn=_sync_fn, args_model=EchoArgs)],
                "sync",
        ),
        (
                [
                    Tool(name="good", description="", fn=echo_fn, args_model=EchoArgs),
                    Tool(name="bad", description="", fn=_sync_fn, args_model=EchoArgs),
                ],
                "bad",
        ),
        (
                [Tool(name="sync_coro", description="", fn=_sync_returning_coro, args_model=EchoArgs)],
                "sync_coro",
        ),
    ],
    ids=["single_sync", "alongside_async", "sync_returning_awaitable"],
)
def test_registry_rejects_sync_callables_at_registration(tools, expected_bad_name):
    """Sync tools (alone, alongside async tools, or merely returning an awaitable) fail loud at construction."""
    with pytest.raises(TypeError, match=r"must be an async callable") as exc_info:
        ToolRegistry(tools, default_timeout_seconds=30.0, max_output_chars=15000)

    assert expected_bad_name in str(exc_info.value)
    assert "async" in str(exc_info.value).lower()


async def test_registry_accepts_async_callable_object():
    """A callable instance defining ``async def __call__`` is accepted and invokable."""

    class _AsyncCallableTool:
        async def __call__(self, value: str = "ok") -> str:
            return f"called:{value}"

    registry = ToolRegistry(
        [Tool(name="callable_obj", description="", fn=_AsyncCallableTool(), args_model=EchoArgs)],
        default_timeout_seconds=30.0,
        max_output_chars=15000,
    )

    res = await registry.invoke({"name": "callable_obj", "arguments": {"value": "hi"}})
    assert res.status is ToolStatus.OK
    assert res.content == "called:hi"


# ---------------------------------------------------------------------------
# Tool/Registry limit, bool flag, strict schema, duplicate name, and fingerprint contracts
# ---------------------------------------------------------------------------

def test_registry_requires_fallback_limits_when_non_empty_and_allows_none_when_empty():
    """Empty ToolRegistry allows None fallback limits; non-empty registry requires both."""
    empty = ToolRegistry([], default_timeout_seconds=None, max_output_chars=None)
    assert empty._tools == {}

    tool = Tool(name="echo", description="", fn=echo_fn, args_model=EchoArgs)
    with pytest.raises(ValueError, match="default_timeout_seconds is required"):
        ToolRegistry([tool], default_timeout_seconds=None, max_output_chars=1000)

    with pytest.raises(ValueError, match="max_output_chars is required"):
        ToolRegistry([tool], default_timeout_seconds=5.0, max_output_chars=None)


@pytest.mark.parametrize(
    "default_timeout_seconds,max_output_chars,expected_param",
    [
        (0, 1000, "default_timeout_seconds"),
        (5.0, 0, "max_output_chars"),
    ],
    ids=["timeout_0", "max_chars_0"],
)
def test_registry_rejects_non_positive_limits(
        default_timeout_seconds,
        max_output_chars,
        expected_param: str,
):
    """ToolRegistry.__init__ fails fast on invalid default_timeout_seconds or max_output_chars."""
    with pytest.raises(ValueError, match=expected_param):
        ToolRegistry([], default_timeout_seconds=default_timeout_seconds, max_output_chars=max_output_chars)


@pytest.mark.parametrize(
    "bad_name",
    ["", "   ", "\n\t ", None, 123, ["echo"]],
    ids=["empty", "spaces", "whitespace", "none", "int", "list"],
)
def test_tool_rejects_invalid_name_first(bad_name: Any):
    """Tool.__post_init__ rejects blank or non-string name with ValueError before validating other fields."""
    with pytest.raises(ValueError, match="Tool name must be a non-empty string"):
        Tool(
            name=bad_name,
            description=123,  # type: ignore[arg-type]
            fn=echo_fn,
            args_model=object(),  # type: ignore[arg-type]
            truncate="false",  # type: ignore[arg-type]
            concurrency_safe=1,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "bad_description",
    [None, 123, ["desc"], b"desc"],
    ids=["none", "int", "list", "bytes"],
)
def test_tool_validates_description_type_and_allows_empty_str(bad_description: Any):
    """Tool.__post_init__ allows empty string description and rejects non-str values with TypeError."""
    empty_desc_tool = Tool(name="empty_desc", description="", fn=echo_fn, args_model=EchoArgs)
    assert empty_desc_tool.description == ""

    with pytest.raises(TypeError, match="description must be a str"):
        Tool(
            name="bad_desc",
            description=bad_description,
            fn=echo_fn,
            args_model=EchoArgs,
        )


@pytest.mark.parametrize(
    "bad_args_model",
    [EchoArgs(), None, "EchoArgs", 123, object(), dict, int, object],
    ids=[
        "model_instance",
        "none",
        "str",
        "int_value",
        "object_instance",
        "dict_type",
        "int_type",
        "object_type",
    ],
)
@pytest.mark.parametrize("strict_mode", [None, False], ids=["strict_none", "strict_false"])
def test_tool_rejects_invalid_args_model(bad_args_model: Any, strict_mode: bool | None):
    """Tool.__post_init__ rejects BaseModel instances and non-BaseModel types/objects even when strict is None or False."""
    with pytest.raises(TypeError, match="args_model must be a Pydantic BaseModel subclass"):
        Tool(
            name="bad_args_model",
            description="",
            fn=echo_fn,
            args_model=bad_args_model,
            strict=strict_mode,
        )


@pytest.mark.parametrize(
    "kwargs,expected_param",
    [
        ({"timeout_seconds": 0}, "timeout_seconds"),
        ({"max_output_chars": 0}, "max_output_chars"),
    ],
    ids=["timeout_0", "max_chars_0"],
)
def test_tool_rejects_invalid_limits(kwargs, expected_param: str):
    """Tool.__post_init__ fails fast on non-positive, non-finite, or wrong-type limits."""
    with pytest.raises(ValueError, match=expected_param):
        Tool(name="bad", description="", fn=echo_fn, args_model=EchoArgs, **kwargs)


@pytest.mark.parametrize(
    ("flag_name", "bad_value", "expected_match"),
    [
        ("truncate", 1, "truncate must be a bool"),
        ("truncate", 0, "truncate must be a bool"),
        ("truncate", "true", "truncate must be a bool"),
        ("truncate", "false", "truncate must be a bool"),
        ("truncate", None, "truncate must be a bool"),
        ("concurrency_safe", 1, "concurrency_safe must be a bool"),
        ("concurrency_safe", 0, "concurrency_safe must be a bool"),
        ("concurrency_safe", "true", "concurrency_safe must be a bool"),
        ("concurrency_safe", None, "concurrency_safe must be a bool"),
        ("takes_context", 1, "takes_context must be a bool"),
        ("takes_context", 0, "takes_context must be a bool"),
        ("takes_context", "true", "takes_context must be a bool"),
        ("takes_context", None, "takes_context must be a bool"),
        ("strict", 1, "strict must be a bool or None"),
        ("strict", 0, "strict must be a bool or None"),
        ("strict", "true", "strict must be a bool or None"),
    ],
    ids=[
        "truncate_int_1",
        "truncate_int_0",
        "truncate_str_true",
        "truncate_str_false",
        "truncate_none",
        "concurrency_safe_int_1",
        "concurrency_safe_int_0",
        "concurrency_safe_str",
        "concurrency_safe_none",
        "takes_context_int_1",
        "takes_context_int_0",
        "takes_context_str",
        "takes_context_none",
        "strict_int_1",
        "strict_int_0",
        "strict_str",
    ],
)
def test_tool_rejects_non_bool_flags(flag_name: str, bad_value: Any, expected_match: str):
    """Tool.__post_init__ rejects non-bool truncate, concurrency_safe, takes_context, and strict flags with TypeError."""
    default_tool = Tool(name="default_tool", description="", fn=echo_fn, args_model=EchoArgs)
    expected_default = True if flag_name == "truncate" else (None if flag_name == "strict" else False)
    assert getattr(default_tool, flag_name) is expected_default

    with pytest.raises(TypeError, match=expected_match):
        Tool(
            name="bad_flag",
            description="",
            fn=echo_fn,
            args_model=_EmptyStrictArgs,
            **{flag_name: bad_value},  # type: ignore[arg-type]
        )


def test_tool_strict_accepts_valid_schemas_and_none_or_false():
    """Tool.strict defaults to None, accepts strict=False on relaxed models, and accepts strict=True on EmptyArgs and required nullable schemas."""
    default_tool = Tool(name="default_strict", description="", fn=echo_fn, args_model=EchoArgs)
    assert default_tool.strict is None

    relaxed_false = Tool(name="relaxed_false", description="", fn=echo_fn, args_model=_NoForbidArgs, strict=False)
    assert relaxed_false.strict is False

    empty_strict = Tool(name="empty_strict", description="", fn=echo_fn, args_model=_EmptyStrictArgs, strict=True)
    valid_strict = Tool(name="valid_strict", description="", fn=echo_fn, args_model=_ValidStrictArgs, strict=True)

    registry = ToolRegistry(
        [default_tool, relaxed_false, empty_strict, valid_strict],
        default_timeout_seconds=5.0,
        max_output_chars=1000,
    )
    assert list(registry._tools) == ["default_strict", "relaxed_false", "empty_strict", "valid_strict"]


@pytest.mark.parametrize(
    ("args_model", "expected_match"),
    [
        (_NoForbidArgs, "additionalProperties=false"),
        (EchoArgs, "optional properties not listed in 'required'"),
        (_StrictWithLooseNestedArgs, "additionalProperties=false"),
        (_StrictWithLooseListItemArgs, "additionalProperties=false"),
        (_StrictWithFreeDictArgs, "additionalProperties=false"),
    ],
    ids=[
        "missing_extra_forbid",
        "optional_default_field",
        "nested_model_missing_extra_forbid",
        "list_nested_model_missing_extra_forbid",
        "free_form_dict_field",
    ],
)
def test_tool_rejects_incompatible_strict_schemas(args_model: type[BaseModel], expected_match: str):
    """Tool(strict=True) fails fast on OpenAI-incompatible JSON schemas."""
    with pytest.raises(ValueError, match=expected_match):
        Tool(name="bad_schema", description="", fn=echo_fn, args_model=args_model, strict=True)


def test_tool_strict_walks_prefix_items_and_draft7_definitions():
    """Tool(strict=True) and normalize_strict_json_schema traverse tuple prefixItems and JSON Schema draft-7 definitions."""
    # (A) Valid tuple[...] schema with prefixItems
    valid_tuple_schema = _StrictTupleArgs.model_json_schema()
    assert "prefixItems" in valid_tuple_schema["properties"]["pair"]
    valid_tuple_tool = Tool(
        name="strict_tuple",
        description="",
        fn=echo_fn,
        args_model=_StrictTupleArgs,
        strict=True,
    )
    assert valid_tuple_tool.strict is True

    # (B) Inline non-strict object directly inside prefixItems[0] is rejected by _walk_json_schema
    loose_tuple_schema = _StrictWithLooseTupleItemArgs.model_json_schema()
    assert "prefixItems" in loose_tuple_schema["properties"]["pair"]
    assert "$defs" not in loose_tuple_schema
    with pytest.raises(ValueError, match=r"prefixItems\[0\].*additionalProperties=false"):
        Tool(
            name="bad_tuple",
            description="",
            fn=echo_fn,
            args_model=_StrictWithLooseTupleItemArgs,
            strict=True,
        )

    # (C) JSON Schema draft-7 'definitions' (valid, missing additionalProperties, and missing required)
    class _Draft7ValidDefinitionsArgs(BaseModel):
        @classmethod
        def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:
            del args, kwargs
            return {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "pair": {
                        "type": "array",
                        "prefixItems": [
                            {"type": "object", "additionalProperties": False, "properties": {}},
                            {"$ref": "#/definitions/StrictItem"},
                        ],
                    },
                },
                "required": ["pair"],
                "definitions": {
                    "StrictItem": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {"code": {"type": "string"}},
                        "required": ["code"],
                    },
                    "EmptyDef": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {},
                    },
                },
            }

    class _Draft7LooseDefinitionsArgs(BaseModel):
        @classmethod
        def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:
            del args, kwargs
            return {
                "type": "object",
                "additionalProperties": False,
                "properties": {"item": {"$ref": "#/definitions/LooseItem"}},
                "required": ["item"],
                "definitions": {
                    "LooseItem": {
                        "type": "object",
                        "properties": {"code": {"type": "string"}},
                        "required": ["code"],
                    },
                },
            }

    class _Draft7OptionalDefinitionsArgs(BaseModel):
        @classmethod
        def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:
            del args, kwargs
            return {
                "type": "object",
                "additionalProperties": False,
                "properties": {"item": {"$ref": "#/definitions/OptItem"}},
                "required": ["item"],
                "definitions": {
                    "OptItem": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {"code": {"type": "string"}},
                    },
                },
            }

    draft7_tool = Tool(
        name="draft7_valid",
        description="",
        fn=echo_fn,
        args_model=_Draft7ValidDefinitionsArgs,
        strict=True,
    )
    raw_draft7 = draft7_tool.parameters
    normalized_draft7 = normalize_strict_json_schema(raw_draft7)
    assert normalized_draft7["properties"]["pair"]["prefixItems"][0]["required"] == []
    assert normalized_draft7["definitions"]["EmptyDef"]["required"] == []
    assert "required" not in raw_draft7["definitions"]["EmptyDef"]

    with pytest.raises(ValueError, match=r"definitions\.LooseItem.*additionalProperties=false"):
        Tool(
            name="draft7_loose",
            description="",
            fn=echo_fn,
            args_model=_Draft7LooseDefinitionsArgs,
            strict=True,
        )

    with pytest.raises(ValueError, match=r"definitions\.OptItem.*optional properties not listed in 'required'"):
        Tool(
            name="draft7_optional",
            description="",
            fn=echo_fn,
            args_model=_Draft7OptionalDefinitionsArgs,
            strict=True,
        )


def test_registry_rejects_duplicate_tool_names_and_preserves_order():
    """Direct ToolRegistry.__init__ rejects duplicate names; distinct tools keep registration order."""
    t_first = Tool(name="alpha", description="first", fn=echo_fn, args_model=EchoArgs)
    t_second = Tool(name="beta", description="second", fn=echo_fn, args_model=EchoArgs)
    t_dup = Tool(name="alpha", description="duplicate", fn=echo_fn, args_model=EchoArgs)

    registry = ToolRegistry([t_first, t_second], default_timeout_seconds=5.0, max_output_chars=1000)
    assert list(registry._tools) == ['alpha', 'beta']

    with pytest.raises(ValueError, match="Duplicate tool name: 'alpha'"):
        ToolRegistry([t_first, t_dup], default_timeout_seconds=5.0, max_output_chars=1000)


@pytest.mark.parametrize("malformed_call", [
    "not-a-mapping",
    None,
    123,
    {},
    {"arguments": {"value": "x"}},
    {"name": None, "arguments": {}},
    {"name": 42, "arguments": {}},
    {"name": "echo"},
    {"name": "echo", "arguments": None},
    {"name": "echo", "arguments": object()},
    {"name": "echo", "arguments": {1: "a", "b": 2}},  # incomparable keys trigger TypeError in sort_keys=True
])
def test_fingerprint_tolerates_malformed_calls_and_is_deterministic(malformed_call):
    """fingerprint() returns a 12-char hex digest for any malformed input and normalizes valid argument key order."""
    import re

    fp = ToolRegistry.fingerprint(malformed_call)
    assert re.fullmatch(r"[0-9a-f]{12}", fp)

    fp_a = ToolRegistry.fingerprint({"name": "echo", "arguments": {"a": 1, "b": 2}})
    fp_b = ToolRegistry.fingerprint({"name": "echo", "arguments": {"b": 2, "a": 1}})
    assert fp_a == fp_b
    assert re.fullmatch(r"[0-9a-f]{12}", fp_a)
