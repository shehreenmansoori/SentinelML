"""Synthetic data generation for the drift monitoring pipeline."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


FEATURE_COLS = [
    "credit_score",
    "age",
    "tenure",
    "balance",
    "products_number",
    "estimated_salary",
    "credit_card",
    "active_member",
    "gender_encoded",
    "country_Germany",
    "country_Spain",
]

REFERENCE_SIZE = 2000
BATCH_SIZE = 200
N_BATCHES = 30
RANDOM_STATE = 42
REFERENCE_PATH = Path("data/reference/reference_data.csv")
BATCHES_DIR = Path("data/batches")
PROBABILITY_MIN = 0.01
PROBABILITY_MAX = 0.99
CREDIT_SCORE_MIN = 300.0
CREDIT_SCORE_MAX = 900.0

FEATURE_DISTRIBUTIONS: dict[str, dict[str, Any]] = {
    "credit_score": {"type": "normal", "mean": 650.0, "std": 97.0, "clip": (300, 900)},
    "age": {"type": "normal", "mean": 38.9, "std": 10.5, "clip": (18, 92)},
    "tenure": {"type": "randint", "low": 0, "high": 11},
    "balance": {"type": "normal", "mean": 76485.0, "std": 62397.0, "clip": (0, 250000)},
    "products_number": {
        "type": "choice",
        "values": [1, 2, 3, 4],
        "weights": [0.475, 0.459, 0.044, 0.022],
    },
    "estimated_salary": {
        "type": "normal",
        "mean": 100090.0,
        "std": 57510.0,
        "clip": (11.58, 199992.0),
    },
    "credit_card": {"type": "bernoulli", "p": 0.706},
    "active_member": {"type": "bernoulli", "p": 0.515},
    "gender_encoded": {"type": "bernoulli", "p": 0.545},
    "country_Germany": {"type": "bernoulli", "p": 0.253},
    "country_Spain": {"type": "bernoulli", "p": 0.247},
}

DRIFT_SCHEDULE = {
    "credit_score": (10, 30, -1.5),
    "age": (10, 30, 0.4),
    "balance": (15, 30, -800.0),
    "active_member": (20, 30, -0.008),
    "country_Germany": (18, 30, 0.005),
}


def _sample_feature(
    rng: np.random.Generator,
    dist: dict[str, Any],
    size: int,
) -> np.ndarray:
    """Sample one feature according to its distribution specification.

    Args:
        rng: Seeded NumPy random generator.
        dist: Distribution configuration.
        size: Number of rows to sample.

    Returns:
        Array containing sampled feature values.

    Raises:
        ValueError: If the distribution type is unsupported.
    """
    dist_type = dist["type"]
    if dist_type == "normal":
        values = rng.normal(dist["mean"], dist["std"], size)
        low, high = dist["clip"]
        return np.clip(values, low, high)
    if dist_type == "randint":
        return rng.integers(dist["low"], dist["high"], size)
    if dist_type == "bernoulli":
        return rng.binomial(1, dist["p"], size)
    if dist_type == "choice":
        return rng.choice(dist["values"], size=size, p=dist["weights"])
    raise ValueError(f"Unsupported distribution type: {dist_type}")


def generate_batch(
    batch_number: int,
    rng: np.random.Generator,
    drift_params: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Generate a single production batch.

    Args:
        batch_number: One-indexed batch number.
        rng: Seeded NumPy random generator.
        drift_params: Feature distributions after applying drift for the batch.

    Returns:
        DataFrame with columns in `FEATURE_COLS` order.

    Raises:
        ValueError: If `batch_number` is outside the configured batch range.
    """
    if batch_number < 1 or batch_number > N_BATCHES:
        raise ValueError(f"batch_number must be between 1 and {N_BATCHES}.")

    data = {
        feature: _sample_feature(rng, drift_params[feature], BATCH_SIZE)
        for feature in FEATURE_COLS
    }
    df = pd.DataFrame(data)[FEATURE_COLS].copy()
    conflict_mask = (df["country_Germany"] == 1) & (df["country_Spain"] == 1)
    df.loc[conflict_mask, "country_Spain"] = 0
    return df


def compute_drift_params(batch_number: int) -> dict[str, dict[str, Any]]:
    """Compute distribution parameters for a production batch.

    Args:
        batch_number: One-indexed batch number.

    Returns:
        Deep copy of feature distributions with gradual drift applied.

    Raises:
        ValueError: If `batch_number` is outside the configured batch range.
    """
    if batch_number < 1 or batch_number > N_BATCHES:
        raise ValueError(f"batch_number must be between 1 and {N_BATCHES}.")

    params = deepcopy(FEATURE_DISTRIBUTIONS)
    for feature, (start_batch, end_batch, delta) in DRIFT_SCHEDULE.items():
        if batch_number < start_batch:
            continue
        steps = min(batch_number, end_batch) - start_batch + 1
        feature_params = params[feature]
        if "mean" in feature_params:
            new_mean = float(feature_params["mean"]) + (steps * delta)
            if feature == "credit_score":
                new_mean = float(np.clip(new_mean, CREDIT_SCORE_MIN, CREDIT_SCORE_MAX))
            feature_params["mean"] = new_mean
        elif "p" in feature_params:
            new_p = float(feature_params["p"]) + (steps * delta)
            feature_params["p"] = float(np.clip(new_p, PROBABILITY_MIN, PROBABILITY_MAX))
    return params


def generate_reference(rng: np.random.Generator) -> pd.DataFrame:
    """Generate the stable reference dataset.

    Args:
        rng: Seeded NumPy random generator.

    Returns:
        Reference DataFrame with columns in `FEATURE_COLS` order.
    """
    data = {
        feature: _sample_feature(rng, FEATURE_DISTRIBUTIONS[feature], REFERENCE_SIZE)
        for feature in FEATURE_COLS
    }
    df = pd.DataFrame(data)[FEATURE_COLS].copy()
    conflict_mask = (df["country_Germany"] == 1) & (df["country_Spain"] == 1)
    df.loc[conflict_mask, "country_Spain"] = 0
    return df


def save_reference(df: pd.DataFrame) -> None:
    """Save the reference dataset to disk.

    Args:
        df: Reference DataFrame to save.

    Returns:
        None.
    """
    REFERENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(REFERENCE_PATH, index=False, lineterminator="\n")
    print(f"Saved: {REFERENCE_PATH}")


def save_batch(df: pd.DataFrame, batch_number: int) -> None:
    """Save one production batch to disk.

    Args:
        df: Batch DataFrame to save.
        batch_number: One-indexed batch number.

    Returns:
        None.
    """
    BATCHES_DIR.mkdir(parents=True, exist_ok=True)
    batch_path = BATCHES_DIR / f"batch_{batch_number:03d}.csv"
    df.to_csv(batch_path, index=False, lineterminator="\n")
    print(f"Saved: {batch_path}")


def run() -> None:
    """Generate and save the reference data and all production batches.

    Returns:
        None.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    reference_df = generate_reference(rng)
    save_reference(reference_df)

    for batch_number in range(1, N_BATCHES + 1):
        drift_params = compute_drift_params(batch_number)
        batch_df = generate_batch(batch_number, rng, drift_params)
        save_batch(batch_df, batch_number)

    total_rows = N_BATCHES * BATCH_SIZE
    print(
        f"Reference: {REFERENCE_SIZE} rows | "
        f"{N_BATCHES} batches x {BATCH_SIZE} rows = {total_rows} production rows"
    )


if __name__ == "__main__":
    run()
