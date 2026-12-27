"""Single source of truth for schema normalization, aliases, validation, and feature engineering."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

CURRENT_YEAR: int = 2026

REQUIRED_RAW_COLUMNS: tuple[str, ...] = (
    "Brand",
    "Model_Year",
    "Mileage",
    "Transmission",
)

NUMERIC_FEATURES: list[str] = ["car_age", "km_per_year"]
CATEGORICAL_FEATURES: list[str] = ["Brand", "Transmission"]
FEATURE_COLUMNS: list[str] = ["Brand", "car_age", "km_per_year", "Transmission"]

# Explicit alias mapping from normalized (lowercase, underscore-separated) keys
# to canonical raw column names.
ALIASES: dict[str, str] = {
    "brand": "Brand",
    "make": "Brand",
    "car_brand": "Brand",
    "manufacturer": "Brand",
    "model_year": "Model_Year",
    "year": "Model_Year",
    "manufacture_year": "Model_Year",
    "mileage": "Mileage",
    "km": "Mileage",
    "kms": "Mileage",
    "kilometers": "Mileage",
    "kilometres": "Mileage",
    "odometer": "Mileage",
    "transmission": "Transmission",
    "gearbox": "Transmission",
    "transmission_type": "Transmission",
}


def _normalize_key(key: Any) -> str:
    """Normalize a column name or dict key for case- and whitespace-safe matching."""
    cleaned = str(key).strip().lower()
    return re.sub(r"[\s\-]+", "_", cleaned)


def _coerce_input_to_dataframe(raw_input: dict[str, Any] | pd.DataFrame) -> pd.DataFrame:
    """Convert a dict or DataFrame input into a copied DataFrame."""
    if isinstance(raw_input, dict):
        if not raw_input:
            return pd.DataFrame()
        return pd.DataFrame([raw_input])
    if isinstance(raw_input, pd.DataFrame):
        return raw_input.copy()
    raise TypeError(
        f"Expected dict or pandas.DataFrame, got {type(raw_input).__name__}."
    )


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename recognized columns/aliases to canonical names and reject conflicts."""
    renamed_columns: list[str] = []
    seen_canonical: dict[str, str] = {}

    for original_col in df.columns:
        norm_key = _normalize_key(original_col)
        canonical = ALIASES.get(norm_key, str(original_col).strip())

        if canonical in REQUIRED_RAW_COLUMNS:
            if canonical in seen_canonical:
                raise ValueError(
                    f"Conflicting columns mapped to '{canonical}': "
                    f"'{seen_canonical[canonical]}' and '{original_col}'."
                )
            seen_canonical[canonical] = str(original_col)

        renamed_columns.append(canonical)

    normalized = df.copy()
    normalized.columns = renamed_columns
    return normalized


def _validate_required_columns(df: pd.DataFrame) -> None:
    """Ensure all required raw columns are present."""
    missing = [col for col in REQUIRED_RAW_COLUMNS if col not in df.columns]
    if missing:
        missing_str = ", ".join(missing)
        raise ValueError(
            f"Missing required field(s): {missing_str}. "
            f"Required fields are: {', '.join(REQUIRED_RAW_COLUMNS)}."
        )


def _parse_numeric_column(series: pd.Series, column_name: str) -> pd.Series:
    """Convert a column to numeric values, raising a clear ValueError on invalid text."""
    try:
        numeric = pd.to_numeric(series, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Column '{column_name}' must contain numeric values."
        ) from exc
    return numeric.astype(float)


def _clean_categorical_column(series: pd.Series, column_name: str) -> pd.Series:
    """Strip whitespace from categorical values while preserving missing entries."""
    cleaned = series.copy()
    non_null_mask = cleaned.notna()
    cleaned.loc[non_null_mask] = (
        cleaned.loc[non_null_mask].astype(str).str.strip()
    )
    empty_mask = non_null_mask & (cleaned == "")
    if empty_mask.any():
        raise ValueError(f"Column '{column_name}' cannot contain empty strings.")
    return cleaned


def prepare_features(raw_input: dict[str, Any] | pd.DataFrame) -> pd.DataFrame:
    """Normalize raw car attributes, validate schema, and engineer model features.

    Args:
        raw_input: A dictionary representing one car or a DataFrame of cars.

    Returns:
        A DataFrame containing only ``FEATURE_COLUMNS`` in exact model order.

    Raises:
        TypeError: If ``raw_input`` is neither a ``dict`` nor a ``pd.DataFrame``.
        ValueError: If required fields are missing, aliases conflict, or numeric
            fields contain invalid values.
    """
    df = _coerce_input_to_dataframe(raw_input)
    df = _normalize_columns(df)
    _validate_required_columns(df)

    if df.empty:
        return pd.DataFrame(columns=FEATURE_COLUMNS)

    model_year = _parse_numeric_column(df["Model_Year"], "Model_Year")
    mileage = _parse_numeric_column(df["Mileage"], "Mileage")

    if (mileage.dropna() < 0).any():
        raise ValueError("Column 'Mileage' cannot contain negative values.")

    brand = _clean_categorical_column(df["Brand"], "Brand")
    transmission = _clean_categorical_column(df["Transmission"], "Transmission")

    car_age = (CURRENT_YEAR - model_year).clip(lower=0)
    km_per_year = mileage / car_age.clip(lower=1)

    features = pd.DataFrame(
        {
            "Brand": brand,
            "car_age": car_age,
            "km_per_year": km_per_year,
            "Transmission": transmission,
        },
        index=df.index,
    )

    return features[FEATURE_COLUMNS].copy()
