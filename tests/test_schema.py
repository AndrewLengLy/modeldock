import math

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from modeldock import Schema, SchemaError
from modeldock.schema import FeatureSpec, to_builtin

from .conftest import invoice_frame


def test_infers_each_dtype():
    frame, _ = invoice_frame()
    specs = {f.name: f for f in Schema.infer(frame).features}
    assert specs["amount"].dtype == "float"
    assert specs["days_open"].dtype == "int"
    assert specs["region"].dtype == "category"
    assert specs["region"].categories == ("central", "east", "west")
    assert specs["recurring"].dtype == "bool"
    assert specs["discount rate"].nullable is True
    assert specs["amount"].nullable is False
    assert specs["amount"].min == pytest.approx(frame["amount"].min())
    assert specs["days_open"].max == int(frame["days_open"].max())


def test_round_trips_through_dict():
    frame, _ = invoice_frame()
    schema = Schema.infer(frame)
    assert Schema.from_dict(schema.to_dict()) == schema


def test_keeps_column_order():
    frame = pd.DataFrame({"b": [1.0, 2.0], "a": [3.0, 4.0]})
    assert Schema.infer(frame).names == ["b", "a"]


@pytest.mark.parametrize(
    ("frame", "message"),
    [
        (pd.DataFrame(), "no rows"),
        (pd.DataFrame({"x": [np.inf, 1.0]}), "infinite"),
        (pd.DataFrame({"x": [np.nan, np.nan]}), "no non-null"),
        (pd.DataFrame({"x": [None, None]}, dtype=object), "no non-null"),
        (pd.DataFrame({"x": pd.to_datetime(["2026-01-01"])}), "unsupported dtype"),
        (pd.DataFrame({0: [1.0]}), "non-empty string"),
    ],
)
def test_rejects_unusable_training_data(frame, message):
    with pytest.raises(SchemaError, match=message):
        Schema.infer(frame)


def test_rejects_duplicate_columns():
    frame = pd.DataFrame([[1.0, 2.0]], columns=["a", "a"])
    with pytest.raises(SchemaError, match="unique"):
        Schema.infer(frame)


def test_rejects_numpy_arrays():
    with pytest.raises(SchemaError, match="DataFrame"):
        Schema.infer(np.zeros((3, 2)))


def test_caps_category_count():
    frame = pd.DataFrame({"id": [f"c{i}" for i in range(60)]})
    with pytest.raises(SchemaError, match="60 distinct values"):
        Schema.infer(frame)
    assert Schema.infer(frame, max_categories=100).features[0].dtype == "category"


def test_unknown_dtype_in_manifest():
    with pytest.raises(SchemaError, match="unknown dtype"):
        FeatureSpec.from_dict({"name": "x", "dtype": "complex"})


def test_empty_schema_in_manifest():
    with pytest.raises(SchemaError, match="no features"):
        Schema.from_dict({"features": []})


@pytest.fixture
def row_model():
    frame, _ = invoice_frame()
    return Schema.infer(frame).row_model()


GOOD = {
    "amount": 120.5,
    "days_open": 10,
    "region": "west",
    "recurring": True,
    "discount rate": None,
}


def test_accepts_valid_row(row_model):
    row = row_model.model_validate(GOOD).model_dump(by_alias=True)
    assert row == GOOD


def test_accepts_int_for_float(row_model):
    row = row_model.model_validate({**GOOD, "amount": 120}).model_dump(by_alias=True)
    assert row["amount"] == 120.0
    assert isinstance(row["amount"], float)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("amount", True),
        ("amount", "120"),
        ("amount", math.nan),
        ("amount", math.inf),
        ("amount", None),
        ("days_open", 1.5),
        ("days_open", "3"),
        ("days_open", False),
        ("region", "north"),
        ("region", 1),
        ("recurring", "yes"),
        ("recurring", 1),
    ],
)
def test_rejects_bad_values(row_model, field, value):
    with pytest.raises(ValidationError):
        row_model.model_validate({**GOOD, field: value})


def test_rejects_missing_and_extra_fields(row_model):
    missing = {k: v for k, v in GOOD.items() if k != "amount"}
    with pytest.raises(ValidationError):
        row_model.model_validate(missing)
    with pytest.raises(ValidationError):
        row_model.model_validate({**GOOD, "note": "x"})


def test_nullable_field_is_still_required(row_model):
    without = {k: v for k, v in GOOD.items() if k != "discount rate"}
    with pytest.raises(ValidationError):
        row_model.model_validate(without)


def test_range_warnings():
    frame, _ = invoice_frame()
    schema = Schema.infer(frame)
    rows = [GOOD, {**GOOD, "amount": 1e9, "days_open": -5}]
    warnings = schema.range_warnings(rows)
    assert {(w["index"], w["feature"]) for w in warnings} == {(1, "amount"), (1, "days_open")}


def test_to_frame_matches_training_dtypes():
    frame, _ = invoice_frame()
    schema = Schema.infer(frame)
    rebuilt = schema.to_frame([GOOD, {**GOOD, "discount rate": 0.1}])
    assert list(rebuilt.columns) == schema.names
    assert rebuilt["days_open"].dtype == "int64"
    assert rebuilt["recurring"].dtype == "bool"
    assert np.isnan(rebuilt["discount rate"].iloc[0])


def test_to_builtin():
    assert to_builtin(np.int64(3)) == 3
    assert isinstance(to_builtin(np.float32(1.5)), float)
    assert to_builtin(np.nan) is None
    assert to_builtin(pd.NA) is None
    assert to_builtin("x") == "x"
