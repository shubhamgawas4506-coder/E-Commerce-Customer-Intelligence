
from pathlib import Path
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from scipy.special import expit, logit
from threadpoolctl import threadpool_limits


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "models" / "final"

SUPPORTED_DATASETS = ("cosmetics", "retail")

FEATURE_COLUMNS = [
    "total_events_7d",
    "views_7d",
    "carts_7d",
    "purchases_7d",
    "active_days_7d",
    "avg_daily_products_7d",
    "recency_hours",
    "cart_view_ratio",
    "purchase_event_ratio",
    "events_per_active_day",
    "day_of_week"
]


@lru_cache(maxsize=2)
def load_model(source):

    if source not in SUPPORTED_DATASETS:
        raise ValueError("Unsupported dataset.")

    path = MODEL_DIR / f"{source}_purchase_propensity.joblib"

    if not path.is_file():
        raise FileNotFoundError(
            f"Model artifact unavailable: {path.name}"
        )

    bundle = joblib.load(path)

    if bundle["feature_columns"] != FEATURE_COLUMNS:
        raise RuntimeError("Model feature schema mismatch.")

    if bundle["dataset"] != source:
        raise RuntimeError("Model dataset mismatch.")

    if not 0 <= bundle["threshold"] <= 1:
        raise RuntimeError("Invalid model threshold.")

    return bundle


def validate_features(data):

    if isinstance(data, dict):
        data = pd.DataFrame([data])

    elif isinstance(data, list):
        data = pd.DataFrame(data)

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Unsupported input format.")

    if data.empty:
        raise ValueError("Input data is empty.")

    if data.columns.duplicated().any():
        raise ValueError("Duplicate feature names.")

    missing = [
        column for column in FEATURE_COLUMNS
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required features: {missing}"
        )

    X = data[FEATURE_COLUMNS].to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(X).all():
        raise ValueError(
            "Features must contain finite values."
        )

    if (X < 0).any():
        raise ValueError(
            "Negative feature values are not allowed."
        )

    def feature(name):
        return X[:, FEATURE_COLUMNS.index(name)]

    total = feature("total_events_7d")
    views = feature("views_7d")
    carts = feature("carts_7d")
    purchases = feature("purchases_7d")
    active_days = feature("active_days_7d")
    recency = feature("recency_hours")
    weekday = feature("day_of_week")

    integer_features = [
        total,
        views,
        carts,
        purchases,
        active_days,
        weekday
    ]

    for values in integer_features:

        if not np.equal(
            values, np.floor(values)
        ).all():

            raise ValueError(
                "Count features must contain integers."
            )

    if (total < 1).any():
        raise ValueError(
            "At least one interaction is required."
        )

    if ((active_days < 1) | (active_days > 7)).any():
        raise ValueError(
            "Active days must be between 1 and 7."
        )

    if (active_days > total).any():
        raise ValueError(
            "Active days cannot exceed total interactions."
        )

    if (recency > 24).any():
        raise ValueError(
            "Eligible customers require recency within 24 hours."
        )

    if not np.isin(weekday, np.arange(1, 8)).all():
        raise ValueError(
            "Day of week must be between 1 and 7."
        )

    if (views + carts + purchases > total).any():
        raise ValueError(
            "Event counts exceed total interactions."
        )

    expected_intensity = total / active_days

    derived_features = {
        "cart_view_ratio": carts / np.maximum(views, 1),

        "purchase_event_ratio": purchases / total,

        "events_per_active_day": expected_intensity
    }

    for name, expected in derived_features.items():

        if not np.allclose(
            feature(name),
            expected,
            rtol=1e-4,
            atol=1e-4
        ):

            raise ValueError(
                f"Inconsistent derived feature: {name}"
            )

    avg_products = feature("avg_daily_products_7d")

    if (
        (avg_products < 1)
        | (avg_products > expected_intensity + 1e-4)
    ).any():

        raise ValueError(
            "Invalid average daily product count."
        )

    X = X.astype(np.float32)

    if not np.isfinite(X).all():
        raise ValueError("Feature values exceed supported range.")

    return X


def predict_purchase(source, data):

    source = source.lower().strip()

    bundle = load_model(source)

    X = validate_features(data)

    with threadpool_limits(limits=1):

        raw_probabilities = bundle[
            "model"
        ].predict_proba(X)[:, 1]

    raw_probabilities = raw_probabilities.astype(
        np.float32
    )

    priors = bundle["class_priors"]

    adjustment = (
        logit(priors["original"])
        - logit(priors["sampled"])
    )

    probabilities = expit(
        logit(
            np.clip(
                raw_probabilities,
                1e-7,
                1 - 1e-7
            )
        ) + adjustment
    )

    method = bundle["calibration_method"]

    if method == "Sigmoid":

        calibration_input = logit(
            np.clip(
                probabilities,
                1e-7,
                1 - 1e-7
            )
        ).reshape(-1, 1)

        probabilities = bundle[
            "calibrator"
        ].predict_proba(
            calibration_input
        )[:, 1]

    elif method != "Prior adjustment":

        raise RuntimeError(
            "Unsupported calibration method."
        )

    threshold = float(bundle["threshold"])

    predictions = (
        probabilities >= threshold
    ).astype(np.int8)

    return pd.DataFrame({
        "Raw Probability": raw_probabilities,

        "Purchase Probability": probabilities,

        "Decision Threshold": threshold,

        "Prediction": predictions,

        "Predicted Outcome": np.where(
            predictions == 1,
            "Purchase",
            "No Purchase"
        )
    })


def get_model_information(source):

    bundle = load_model(source)

    return {
        "Dataset": source.title(),

        "Model": bundle["model_name"],

        "Configuration": bundle["configuration"],

        "Features": len(bundle["feature_columns"]),

        "Observation Days": bundle["observation_days"],

        "Prediction Days": bundle["prediction_days"],

        "Threshold": bundle["threshold"],

        "Calibration": bundle["calibration_method"]
    }
