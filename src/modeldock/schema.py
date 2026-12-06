"""Infer an input schema from training data and turn it into request validators.

The schema is the contract between a model and the people calling it. It is
inferred once, from the frame the model was trained on, and stored in the
bundle manifest so the service can reject bad input before it reaches the model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    create_model,
)

from .errors import SchemaError

DTypes = ("float", "int", "bool", "category")
DEFAULT_MAX_CATEGORIES = 50


def _finite_number(value: Any) -> float:
    # JSON integers are fine where a float is expected. Booleans and numeric
    # strings are not, because silently coercing them hides bugs in the caller.
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"expected a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError("expected a finite number")
    return float(value)


FiniteNumber = Annotated[float, BeforeValidator(_finite_number)]


def to_builtin(value: Any) -> Any:
    """Convert numpy and pandas scalars to plain Python values for JSON."""
    if value is None:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    if value is pd.NA or value is pd.NaT:
        return None
    return value


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    dtype: str
    nullable: bool = False
    min: float | None = None
    max: float | None = None
    categories: tuple[str, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "dtype": self.dtype, "nullable": self.nullable}
        if self.dtype in ("float", "int"):
            out["min"] = self.min
            out["max"] = self.max
        if self.dtype == "category":
            out["categories"] = list(self.categories or ())
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FeatureSpec:
        dtype = data.get("dtype")
        if dtype not in DTypes:
            raise SchemaError(f"feature {data.get('name')!r} has unknown dtype {dtype!r}")
        categories = data.get("categories")
        return cls(
            name=str(data["name"]),
            dtype=dtype,
            nullable=bool(data.get("nullable", False)),
            min=data.get("min"),
            max=data.get("max"),
            categories=tuple(categories) if categories is not None else None,
        )

    def python_type(self) -> Any:
        if self.dtype == "float":
            base: Any = FiniteNumber
        elif self.dtype == "int":
            base = StrictInt
        elif self.dtype == "bool":
            base = StrictBool
        else:
            base = Literal[tuple(self.categories or ())]  # type: ignore[valid-type]
        return base | None if self.nullable else base


@dataclass(frozen=True)
class Schema:
    features: tuple[FeatureSpec, ...]

    @property
    def names(self) -> list[str]:
        return [f.name for f in self.features]

    def to_dict(self) -> dict[str, Any]:
        return {"features": [f.to_dict() for f in self.features]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Schema:
        features = tuple(FeatureSpec.from_dict(f) for f in data.get("features", []))
        if not features:
            raise SchemaError("schema has no features")
        return cls(features)

    @classmethod
    def infer(cls, frame: pd.DataFrame, max_categories: int = DEFAULT_MAX_CATEGORIES) -> Schema:
        if not isinstance(frame, pd.DataFrame):
            raise SchemaError(
                "training data must be a pandas DataFrame so feature names are kept; "
                f"got {type(frame).__name__}"
            )
        if frame.empty:
            raise SchemaError("training data has no rows")
        names = list(frame.columns)
        if not all(isinstance(n, str) and n for n in names):
            raise SchemaError("every column name must be a non-empty string")
        if len(set(names)) != len(names):
            raise SchemaError("column names must be unique")

        specs = []
        for name in names:
            col = frame[name]
            nullable = bool(col.isna().any())
            values = col.dropna()
            if pd.api.types.is_bool_dtype(col):
                specs.append(FeatureSpec(name, "bool", nullable))
            elif pd.api.types.is_integer_dtype(col) or pd.api.types.is_float_dtype(col):
                dtype = "int" if pd.api.types.is_integer_dtype(col) else "float"
                if values.empty:
                    raise SchemaError(f"column {name!r} has no non-null values")
                if dtype == "float" and not np.isfinite(values.to_numpy(dtype=float)).all():
                    raise SchemaError(f"column {name!r} contains infinite values")
                specs.append(
                    FeatureSpec(
                        name,
                        dtype,
                        nullable,
                        min=to_builtin(values.min()),
                        max=to_builtin(values.max()),
                    )
                )
            elif (
                pd.api.types.is_object_dtype(col)
                or isinstance(col.dtype, pd.CategoricalDtype)
                or pd.api.types.is_string_dtype(col)
            ):
                categories = sorted({str(v) for v in values})
                if not categories:
                    raise SchemaError(f"column {name!r} has no non-null values")
                if len(categories) > max_categories:
                    raise SchemaError(
                        f"column {name!r} has {len(categories)} distinct values, more than "
                        f"max_categories={max_categories}; "
                        "encode it before packing or raise the limit"
                    )
                specs.append(FeatureSpec(name, "category", nullable, categories=tuple(categories)))
            else:
                raise SchemaError(f"column {name!r} has unsupported dtype {col.dtype}")
        return cls(tuple(specs))

    def row_model(self) -> type[BaseModel]:
        """Build a pydantic model that validates one instance.

        Feature names can contain characters Python identifiers cannot, such as
        ``od280/od315``, so each field gets a safe internal name and keeps the
        real feature name as its alias.
        """
        fields: dict[str, Any] = {}
        for i, spec in enumerate(self.features):
            fields[f"f{i}"] = (spec.python_type(), Field(..., alias=spec.name))
        return create_model(
            "Instance",
            __config__=ConfigDict(extra="forbid", populate_by_name=False),
            **fields,
        )

    def to_frame(self, rows: list[dict[str, Any]]) -> pd.DataFrame:
        """Build a frame with training column order and dtypes from validated rows."""
        data: dict[str, Any] = {}
        for spec in self.features:
            column = [row.get(spec.name) for row in rows]
            if spec.dtype == "float" or (spec.dtype == "int" and spec.nullable):
                data[spec.name] = pd.Series(
                    [np.nan if v is None else v for v in column], dtype="float64"
                )
            elif spec.dtype == "int":
                data[spec.name] = pd.Series(column, dtype="int64")
            elif spec.dtype == "bool":
                data[spec.name] = pd.Series(column, dtype="object" if spec.nullable else "bool")
            else:
                data[spec.name] = pd.Series(column, dtype="object")
        return pd.DataFrame(data, columns=self.names)

    def range_warnings(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """List numeric values that fall outside what the model saw in training.

        These are allowed through, because extrapolation is sometimes fine, but
        the caller gets told so a quiet drift in inputs shows up early.
        """
        out = []
        numeric = [f for f in self.features if f.dtype in ("float", "int")]
        for index, row in enumerate(rows):
            for spec in numeric:
                value = row.get(spec.name)
                if value is None or spec.min is None or spec.max is None:
                    continue
                if value < spec.min or value > spec.max:
                    out.append(
                        {
                            "index": index,
                            "feature": spec.name,
                            "value": value,
                            "min": spec.min,
                            "max": spec.max,
                        }
                    )
        return out
