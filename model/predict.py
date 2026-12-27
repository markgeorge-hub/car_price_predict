"""Model loading and inference helpers for car price prediction."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from model.preprocess import prepare_features

MODEL_PATH: Path = Path(__file__).resolve().parent / "predict_price.pkl"
MODEL_ENV_VAR: str = "PREDICT_PRICE_MODEL_PATH"

_MODEL_LOCK = threading.Lock()
_CACHED_MODEL: Any = None
_CACHED_MODEL_PATH: Path | None = None


def get_model_path() -> Path:
    """Resolve the model artifact path, honoring ``PREDICT_PRICE_MODEL_PATH`` if set."""
    override = os.environ.get(MODEL_ENV_VAR, "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return MODEL_PATH


def clear_model_cache() -> None:
    """Clear the cached pipeline (primarily useful in tests)."""
    global _CACHED_MODEL, _CACHED_MODEL_PATH
    with _MODEL_LOCK:
        _CACHED_MODEL = None
        _CACHED_MODEL_PATH = None


def load_model() -> Any:
    """Lazily load and cache the serialized scikit-learn pipeline."""
    global _CACHED_MODEL, _CACHED_MODEL_PATH
    target_path = get_model_path()

    with _MODEL_LOCK:
        if _CACHED_MODEL is not None and _CACHED_MODEL_PATH == target_path:
            return _CACHED_MODEL

        if not target_path.is_file():
            raise FileNotFoundError(
                f"Trained model artifact not found at '{target_path}'. "
                "Please run 'python train.py' to train and save the model first."
            )

        _CACHED_MODEL = joblib.load(target_path)
        _CACHED_MODEL_PATH = target_path
        return _CACHED_MODEL


def predict_price(raw_input: dict[str, Any]) -> float:
    """Predict the price for a single car described by ``raw_input``."""
    if not isinstance(raw_input, dict):
        raise TypeError(
            f"predict_price expects a dict, got {type(raw_input).__name__}."
        )
    features = prepare_features(raw_input)
    model = load_model()
    prediction = model.predict(features)[0]
    return float(prediction)


def predict_dataframe(df: pd.DataFrame) -> pd.Series:
    """Predict prices for all rows in a DataFrame."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"predict_dataframe expects a pandas.DataFrame, got {type(df).__name__}."
        )
    features = prepare_features(df)
    if features.empty:
        return pd.Series(dtype=float, index=df.index, name="predicted_price")

    model = load_model()
    predictions = model.predict(features)
    return pd.Series(predictions, index=df.index, name="predicted_price", dtype=float)
