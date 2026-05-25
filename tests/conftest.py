"""Session-scoped test fixtures for drift detector unit tests."""

import numpy as np
import pandas as pd
import pytest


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


@pytest.fixture(scope="session")
def reference_df() -> pd.DataFrame:
    """Create a stable reference DataFrame for tests.

    Returns:
        Seeded reference DataFrame with all feature columns.
    """
    rng = np.random.default_rng(42)
    data = {
        "credit_score": np.clip(rng.normal(650, 97, 200), 300, 900),
        "age": np.clip(rng.normal(38.9, 10.5, 200), 18, 92),
        "tenure": rng.integers(0, 11, 200).astype(float),
        "balance": np.clip(rng.normal(76485, 62397, 200), 0, 250000),
        "products_number": rng.choice(
            [1, 2, 3, 4],
            200,
            p=[0.475, 0.459, 0.044, 0.022],
        ).astype(float),
        "estimated_salary": np.clip(rng.normal(100090, 57510, 200), 0, 200000),
        "credit_card": rng.binomial(1, 0.706, 200).astype(float),
        "active_member": rng.binomial(1, 0.515, 200).astype(float),
        "gender_encoded": rng.binomial(1, 0.545, 200).astype(float),
        "country_Germany": rng.binomial(1, 0.253, 200).astype(float),
        "country_Spain": rng.binomial(1, 0.247, 200).astype(float),
    }
    return pd.DataFrame(data).loc[:, FEATURE_COLS].copy()


@pytest.fixture(scope="session")
def drifted_df() -> pd.DataFrame:
    """Create a drifted batch DataFrame for tests.

    Returns:
        Seeded drifted DataFrame with all feature columns.
    """
    rng = np.random.default_rng(99)
    data = {
        "credit_score": np.clip(rng.normal(590, 97, 200), 300, 900),
        "age": np.clip(rng.normal(47, 10.5, 200), 18, 92),
        "tenure": rng.integers(0, 11, 200).astype(float),
        "balance": np.clip(rng.normal(62000, 62397, 200), 0, 250000),
        "products_number": rng.choice(
            [1, 2, 3, 4],
            200,
            p=[0.475, 0.459, 0.044, 0.022],
        ).astype(float),
        "estimated_salary": np.clip(rng.normal(100090, 57510, 200), 0, 200000),
        "credit_card": rng.binomial(1, 0.706, 200).astype(float),
        "active_member": rng.binomial(1, 0.515, 200).astype(float),
        "gender_encoded": rng.binomial(1, 0.545, 200).astype(float),
        "country_Germany": rng.binomial(1, 0.253, 200).astype(float),
        "country_Spain": rng.binomial(1, 0.247, 200).astype(float),
    }
    return pd.DataFrame(data).loc[:, FEATURE_COLS].copy()


@pytest.fixture(scope="session")
def stable_df() -> pd.DataFrame:
    """Create a stable production batch DataFrame for tests.

    Returns:
        Seeded stable DataFrame with all feature columns.
    """
    rng = np.random.default_rng(123)
    data = {
        "credit_score": np.clip(rng.normal(650, 97, 200), 300, 900),
        "age": np.clip(rng.normal(38.9, 10.5, 200), 18, 92),
        "tenure": rng.integers(0, 11, 200).astype(float),
        "balance": np.clip(rng.normal(76485, 62397, 200), 0, 250000),
        "products_number": rng.choice(
            [1, 2, 3, 4],
            200,
            p=[0.475, 0.459, 0.044, 0.022],
        ).astype(float),
        "estimated_salary": np.clip(rng.normal(100090, 57510, 200), 0, 200000),
        "credit_card": rng.binomial(1, 0.706, 200).astype(float),
        "active_member": rng.binomial(1, 0.515, 200).astype(float),
        "gender_encoded": rng.binomial(1, 0.545, 200).astype(float),
        "country_Germany": rng.binomial(1, 0.253, 200).astype(float),
        "country_Spain": rng.binomial(1, 0.247, 200).astype(float),
    }
    return pd.DataFrame(data).loc[:, FEATURE_COLS].copy()
