"""Standalone training script for the Car Price Prediction pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from model.predict import MODEL_PATH
from model.preprocess import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    prepare_features,
)

DEFAULT_DATA_PATH: Path = Path(__file__).resolve().parent / "data" / "cars_dataset.csv"


def build_pipeline() -> Pipeline:
    """Construct the scikit-learn preprocessing and regression Pipeline."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                HistGradientBoostingRegressor(
                    max_iter=200,
                    learning_rate=0.08,
                    random_state=42,
                ),
            ),
        ]
    )


def train_and_save(
    data_path: Path = DEFAULT_DATA_PATH,
    target_column: str = "Price",
    output_path: Path = MODEL_PATH,
) -> Path:
    """Load the CSV dataset, fit the pipeline, and save the serialized artifact."""
    resolved_data_path = Path(data_path).expanduser().resolve()
    if not resolved_data_path.is_file():
        raise FileNotFoundError(
            f"Training dataset not found at '{resolved_data_path}'. "
            "Provide a valid CSV path via --data."
        )

    raw_df = pd.read_csv(resolved_data_path)
    if target_column not in raw_df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found in '{resolved_data_path}'. "
            f"Available columns: {list(raw_df.columns)}"
        )

    y = pd.to_numeric(raw_df[target_column], errors="raise").astype(float)
    X = prepare_features(raw_df.drop(columns=[target_column]))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    eval_pipeline = build_pipeline()
    eval_pipeline.fit(X_train, y_train)
    preds = eval_pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    print(f"Dataset: {resolved_data_path} ({len(raw_df)} rows)")
    print(f"Holdout MAE: ${mae:,.2f} | R^2: {r2:.4f}")

    final_pipeline = build_pipeline()
    final_pipeline.fit(X, y)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, output_path)
    print(f"Saved trained pipeline to: {output_path}")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and serialize the Car Price Prediction pipeline."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help=f"Path to the training CSV dataset (default: {DEFAULT_DATA_PATH}).",
    )
    parser.add_argument(
        "--target",
        type=str,
        default="Price",
        help="Name of the target price column in the CSV (default: Price).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=MODEL_PATH,
        help=f"Output path for the serialized model (default: {MODEL_PATH}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_and_save(
        data_path=args.data,
        target_column=args.target,
        output_path=args.output,
    )
