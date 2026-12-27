import json
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import BaseModel

from det_spine.tools.truncation import MAX_DEPTH, TRUNCATED_FIELDS_KEY, TRUNCATED_LIST_KEY, truncate_for_model

# ---------------------------------------------------------------------------
# Passthrough & lists
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("value,expected", [
    (None, None),
    (True, True),
    (False, False),
    (42, 42),
    (3.14, 3.14),
    ("hello", "hello"),
    ("café", "café"),
    ([], []),
    ({}, {}),
    ({"id": 1, "name": "test"}, {"id": 1, "name": "test"}),
])
def test_small_values_roundtrip(value, expected):
    content, truncated = truncate_for_model(value, 1000)
    assert not truncated
    assert json.loads(content) == expected


def test_none_max_chars_disables_truncation():
    data = {"items": [{"id": i, "text": "x" * 100} for i in range(50)]}
    content, truncated = truncate_for_model(data, None)
    assert not truncated
    assert json.loads(content) == data


@pytest.mark.parametrize(
    "items,max_chars,expected_total,expected_first",
    [
        (list(range(100)), 200, 100, 0),
        ([{"id": i, "name": f"item-{i}"} for i in range(50)], 300, 50, {"id": 0, "name": "item-0"}),
    ],
    ids=["ints", "dicts"],
)
def test_list_truncated_from_end(items, max_chars, expected_total, expected_first):
    content, truncated = truncate_for_model(items, max_chars)
    assert truncated
    assert len(content) <= max_chars
    parsed = json.loads(content)
    assert isinstance(parsed, list)
    assert parsed[-1][TRUNCATED_LIST_KEY] is True
    assert parsed[-1]["total"] == expected_total
    assert parsed[-1]["returned"] == len(parsed) - 1
    assert parsed[0] == expected_first


def test_list_stays_list_in_fallback():
    """Regression: the minimal fallback used to return a dict instead of a list."""
    content, truncated = truncate_for_model(list(range(100)), 40)
    assert truncated
    assert len(content) <= 40
    parsed = json.loads(content)
    assert isinstance(parsed, list)


def test_truncated_total_preserved_on_reduction():
    content, _ = truncate_for_model(list(range(100)), 200)
    parsed = json.loads(content)
    assert parsed[-1]["total"] == 100

    content2, truncated2 = truncate_for_model(parsed, 100)
    assert truncated2
    assert len(content2) <= 100
    parsed2 = json.loads(content2)
    assert isinstance(parsed2, list) and parsed2
    assert isinstance(parsed2[-1], dict)
    assert parsed2[-1][TRUNCATED_LIST_KEY] is True
    assert parsed2[-1]["total"] == 100


# ---------------------------------------------------------------------------
# Dictionaries, markers & termination regressions
# ---------------------------------------------------------------------------

def test_dict_with_nested_list_truncated():
    data = {"total": 100, "items": [{"id": i} for i in range(100)]}
    content, truncated = truncate_for_model(data, 400)
    assert truncated
    assert len(content) <= 400
    parsed = json.loads(content)
    assert parsed["total"] == 100
    assert isinstance(parsed["items"], list)
    assert parsed["items"][-1][TRUNCATED_LIST_KEY] is True


def test_dict_with_nested_dict_truncated():
    data = {
        "meta": {"version": 1, "source": "catalog"},
        "payload": {f"k{i}": "x" * 100 for i in range(50)},
    }
    content, truncated = truncate_for_model(data, 300)
    assert truncated
    assert len(content) <= 300
    parsed = json.loads(content)
    assert parsed["meta"]["version"] == 1


def test_nested_list_preserves_type():
    """Regression: a list field must not be converted into a string."""
    data = {"items": list(range(100))}
    content, truncated = truncate_for_model(data, 100)
    assert truncated
    parsed = json.loads(content)
    assert "items" in parsed
    assert isinstance(parsed["items"], list)


def test_dict_with_long_string_truncated():
    data = {"id": 1, "description": "x" * 5000, "price": 99.5}
    content, truncated = truncate_for_model(data, 300)
    assert truncated
    assert len(content) <= 300
    parsed = json.loads(content)
    assert parsed["id"] == 1
    assert parsed["price"] == 99.5
    assert "truncated" in parsed["description"]


@pytest.mark.parametrize(
    ("data", "max_chars", "require_truncated_fields"),
    [
        ({f"k{i}": "v" * 200 for i in range(20)}, 200, True),
        ({"a": "x" * 1000, "b": "y" * 1000}, 60, False),
        ({f"k{i}": "v" * 50 for i in range(30)}, 100, False),
        ({f"k{i}": "v" * 30 for i in range(50)}, 100, True),
    ],
    ids=[
        "fields_dropped_recorded",
        "all_fields_dropped_tiny_budget",
        "many_small_fields_no_hang",
        "truncated_fields_compressed",
    ],
)
def test_dict_field_dropping_preserves_valid_dict_under_budget(
        data: dict[str, Any],
        max_chars: int,
        require_truncated_fields: bool,
):
    content, truncated = truncate_for_model(data, max_chars)
    assert truncated
    assert len(content) <= max_chars
    parsed = json.loads(content)
    assert isinstance(parsed, dict)
    if require_truncated_fields:
        assert TRUNCATED_FIELDS_KEY in parsed
        assert isinstance(parsed[TRUNCATED_FIELDS_KEY], list)
        assert len(parsed[TRUNCATED_FIELDS_KEY]) > 0


def test_marker_key_collision_with_non_list_value():
    """A non-list `_truncated_fields` value in input data is not overwritten by the marker."""
    data: dict[str, Any] = {f"k{i}": "v" * 200 for i in range(20)}
    data[TRUNCATED_FIELDS_KEY] = "original"

    content, truncated = truncate_for_model(data, 200)
    assert truncated
    assert len(content) <= 200
    parsed = json.loads(content)
    assert parsed[TRUNCATED_FIELDS_KEY] == "original"


def test_marker_key_append_to_existing_list():
    data: dict[str, Any] = {f"k{i}": "v" * 200 for i in range(20)}
    data[TRUNCATED_FIELDS_KEY] = ["prior"]

    content, truncated = truncate_for_model(data, 200)
    assert truncated
    assert len(content) <= 200
    parsed = json.loads(content)
    assert isinstance(parsed[TRUNCATED_FIELDS_KEY], list)
    assert "prior" in parsed[TRUNCATED_FIELDS_KEY]


def test_single_field_string_does_not_hang():
    """Regression: a single long string field must not cause an infinite loop."""
    data = {"only": "z" * 5000}
    content, truncated = truncate_for_model(data, 80)
    assert truncated
    assert len(content) <= 80
    parsed = json.loads(content)
    assert "only" in parsed or TRUNCATED_FIELDS_KEY in parsed


# ---------------------------------------------------------------------------
# Non-standard types, cycles & budget boundaries
# ---------------------------------------------------------------------------

class _Product(BaseModel):
    id: int
    name: str
    price: float


@dataclass
class _Point:
    x: int
    y: int


@pytest.mark.parametrize(
    "obj,expected",
    [
        (_Product(id=1, name="t", price=9.5), {"id": 1, "name": "t", "price": 9.5}),
        (_Point(1, 2), {"x": 1, "y": 2}),
        ({"price": Decimal("19.99")}, {"price": pytest.approx(19.99, abs=0.01)}),
        (
                {"nan": float("nan"), "inf": float("inf"), "neg": float("-inf")},
                {"nan": "nan", "inf": "inf", "neg": "-inf"},
        ),
        (b"hi", "hi"),
        ({3, 1, 2}, [1, 2, 3]),
        ((1, 2, 3), [1, 2, 3]),
    ],
    ids=["pydantic", "dataclass", "decimal", "nan_infinity", "bytes", "set", "tuple"],
)
def test_non_standard_types_serialized_to_json(obj, expected):
    content, truncated = truncate_for_model(obj, 1000)
    assert not truncated
    assert json.loads(content) == expected


def test_cycle_handling():
    cyclic_dict: dict = {}
    cyclic_dict["self"] = cyclic_dict
    content_dict, _ = truncate_for_model(cyclic_dict, 1000)
    assert json.loads(content_dict)["self"] == "<cycle>"

    cyclic_list: list = [1, 2]
    cyclic_list.append(cyclic_list)
    content_list, _ = truncate_for_model(cyclic_list, 1000)
    assert json.loads(content_list)[2] == "<cycle>"


def test_deeply_nested_depth_marker():
    data: dict = {}
    cur = data
    for _ in range(MAX_DEPTH + 10):
        cur["child"] = {}
        cur = cur["child"]
    content, _ = truncate_for_model(data, 5000)
    assert "<max-depth>" in content


def test_huge_int_returns_valid_fallback():
    big = 10 ** 2000
    content, truncated = truncate_for_model({"n": big}, 20)
    assert truncated
    assert len(content) <= 20
    assert isinstance(json.loads(content), dict)


def test_bool_cannot_be_partially_truncated():
    content, truncated = truncate_for_model(True, 3)
    assert truncated
    assert len(content) <= 3
    json.loads(content)


@pytest.mark.parametrize("max_chars", [50, 100, 200, 500, 1000, 5000])
def test_always_valid_json_for_reasonable_limits(max_chars):
    data = {
        "items": [{"id": i, "desc": "x" * 100} for i in range(100)],
        "note": "y" * 500,
    }
    content, truncated = truncate_for_model(data, max_chars)
    assert truncated is True
    assert len(content) <= max_chars
    assert isinstance(json.loads(content), dict)


@pytest.mark.parametrize(
    "payload,max_chars,allowed_outputs",
    [
        ({"a": 1}, 0, ("",)),
        ("hello", 1, ("0",)),
        ({"a": 1}, 2, ("{}",)),
        ([1], 2, ("[]",)),
    ],
    ids=["zero", "one_char", "two_chars_dict", "two_chars_list"],
)
def test_tiny_max_chars_boundaries(payload, max_chars, allowed_outputs):
    """Tiny budgets preserve the outer JSON container type at max_chars >= 2 ('{}' / '[]'), '0' at 1, and '' at 0."""
    content, truncated = truncate_for_model(payload, max_chars)
    assert truncated
    assert len(content) <= max_chars
    assert content in allowed_outputs
    if max_chars >= 1:
        json.loads(content)


# ---------------------------------------------------------------------------
# Property-based tests (Hypothesis)
# ---------------------------------------------------------------------------

_JSON_SCALARS = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-(10 ** 12), max_value=10 ** 12),
    st.floats(allow_nan=False, allow_infinity=False, min_value=-1e12, max_value=1e12),
    st.text(max_size=120),
)


def _json_values(*, exclude_marker_keys: bool = False) -> st.SearchStrategy[Any]:
    """Build bounded-depth JSON-compatible payloads within ``MAX_DEPTH``."""
    keys = st.text(max_size=30)
    if exclude_marker_keys:
        keys = keys.filter(lambda k: k not in {TRUNCATED_LIST_KEY, TRUNCATED_FIELDS_KEY})

    strategy: st.SearchStrategy[Any] = _JSON_SCALARS
    for _ in range(max(1, MAX_DEPTH - 2)):
        strategy = st.one_of(
            _JSON_SCALARS,
            st.lists(strategy, max_size=12),
            st.dictionaries(keys, strategy, max_size=12),
        )
    return strategy


def _assert_valid_truncation_markers(node: Any) -> None:
    """Recursively verify structural invariants of synthetic truncation markers."""
    if isinstance(node, dict):
        if TRUNCATED_FIELDS_KEY in node:
            dropped = node[TRUNCATED_FIELDS_KEY]
            assert isinstance(dropped, list)
            assert all(isinstance(field, str) for field in dropped)

        if node.get(TRUNCATED_LIST_KEY) is True:
            total = node.get("total")
            assert isinstance(total, int)
            assert total >= 0
            if "returned" in node:
                returned = node["returned"]
                assert isinstance(returned, int)
                assert total >= returned >= 0

        for val in node.values():
            _assert_valid_truncation_markers(val)

    elif isinstance(node, list):
        if node and isinstance(node[-1], dict) and node[-1].get(TRUNCATED_LIST_KEY) is True:
            marker = node[-1]
            if "returned" in marker:
                assert marker["total"] >= marker["returned"]
                assert marker["returned"] == len(node) - 1
            else:
                # Minimal list fallback omits 'returned' when the full marker does not fit max_chars
                assert len(node) == 1
                assert marker["total"] >= 0

        for item in node:
            _assert_valid_truncation_markers(item)


@pytest.mark.invariant
@settings(max_examples=150, deadline=500)
@given(
    value=_json_values(),
    max_chars=st.integers(min_value=0, max_value=4000),
)
def test_property_truncate_budget_valid_json_and_lossless_roundtrip(value: Any, max_chars: int) -> None:
    content, truncated = truncate_for_model(value, max_chars)

    assert len(content) <= max_chars

    if max_chars == 0:
        assert content == ""
        assert truncated is True
        return

    parsed = json.loads(content)
    if not truncated:
        assert parsed == json.loads(json.dumps(value))


@pytest.mark.invariant
@settings(max_examples=100, deadline=500)
@given(
    value=_json_values(),
    first_budget=st.integers(min_value=1, max_value=2000),
    second_budget=st.integers(min_value=0, max_value=2000),
)
def test_property_truncate_recompression_is_stable_under_budget(
        value: Any,
        first_budget: int,
        second_budget: int,
) -> None:
    first_content, _ = truncate_for_model(value, first_budget)
    first_parsed = json.loads(first_content)

    second_content, second_truncated = truncate_for_model(first_parsed, second_budget)

    assert len(second_content) <= second_budget
    if second_budget == 0:
        assert second_content == ""
        assert second_truncated is True
    else:
        json.loads(second_content)


@pytest.mark.invariant
@settings(max_examples=100, deadline=500)
@given(
    value=_json_values(exclude_marker_keys=True),
    max_chars=st.integers(min_value=1, max_value=1500),
)
def test_property_truncate_markers_maintain_schema_without_key_collisions(value: Any, max_chars: int) -> None:
    content, _ = truncate_for_model(value, max_chars)
    parsed = json.loads(content)
    _assert_valid_truncation_markers(parsed)
