"""Pure unit tests for drift_detector.py."""

import numpy as np
import pandas as pd
import pytest

from src.drift_detector import (
    build_drift_result,
    classify_psi_status,
    compute_psi,
    run_ks_tests,
    run_psi_tests,
)


def test_psi_identical_distributions() -> None:
    """PSI of a distribution against itself must be near zero."""
    rng = np.random.default_rng(42)
    arr = rng.normal(0, 1, 500)
    psi = compute_psi(arr, arr.copy())
    assert psi < 0.01, f"Expected PSI near 0 for identical distributions, got {psi}"


def test_psi_identical_distributions_float() -> None:
    """PSI return type must be float."""
    arr = np.array([1.0, 2.0, 3.0, 4.0, 5.0] * 40)
    result = compute_psi(arr, arr.copy())
    assert isinstance(result, float)


def test_psi_large_shift_is_high() -> None:
    """PSI must exceed alert threshold when distributions are separated."""
    rng = np.random.default_rng(7)
    reference = rng.normal(0, 1, 1000)
    production = rng.normal(5, 1, 1000)
    psi = compute_psi(reference, production)
    assert psi >= 0.20, f"Expected PSI >= 0.20 for large shift, got {psi}"


def test_psi_moderate_shift() -> None:
    """PSI for a shifted distribution should be positive."""
    rng = np.random.default_rng(13)
    reference = rng.normal(0, 1, 1000)
    production = rng.normal(1, 1, 1000)
    psi = compute_psi(reference, production)
    assert psi > 0.0, f"Expected PSI > 0 for shifted distribution, got {psi}"


def test_psi_non_negative() -> None:
    """PSI must always be non-negative."""
    rng = np.random.default_rng(55)
    reference = rng.uniform(0, 10, 500)
    production = rng.uniform(2, 12, 500)
    psi = compute_psi(reference, production)
    assert psi >= 0.0


def test_psi_empty_input_raises() -> None:
    """compute_psi must raise ValueError on empty arrays."""
    with pytest.raises(ValueError, match="non-empty"):
        compute_psi(np.array([]), np.array([1.0, 2.0]))


def test_classify_psi_ok() -> None:
    """PSI below 0.10 has status ok."""
    assert classify_psi_status(0.05) == "ok"


def test_classify_psi_warn() -> None:
    """PSI between 0.10 and 0.20 has status warn."""
    assert classify_psi_status(0.15) == "warn"


def test_classify_psi_alert() -> None:
    """PSI at or above 0.20 has status alert."""
    assert classify_psi_status(0.25) == "alert"


def test_classify_psi_boundary_warn() -> None:
    """PSI exactly 0.10 has status warn."""
    assert classify_psi_status(0.10) == "warn"


def test_classify_psi_boundary_alert() -> None:
    """PSI exactly 0.20 has status alert."""
    assert classify_psi_status(0.20) == "alert"


def test_ks_stable_no_drift(reference_df: pd.DataFrame, stable_df: pd.DataFrame) -> None:
    """KS test on stable data must not strongly flag credit_score."""
    results = run_ks_tests(reference_df, stable_df)
    assert results["credit_score"]["p_value"] > 0.01, (
        f"Stable batch falsely flagged: p={results['credit_score']['p_value']}"
    )


def test_ks_drifted_detected(reference_df: pd.DataFrame, drifted_df: pd.DataFrame) -> None:
    """KS test must detect a 60-point credit_score mean shift."""
    results = run_ks_tests(reference_df, drifted_df)
    assert results["credit_score"]["drifted"] is True


def test_ks_result_schema(reference_df: pd.DataFrame, stable_df: pd.DataFrame) -> None:
    """KS results must contain statistic, p_value, and drifted."""
    results = run_ks_tests(reference_df, stable_df)
    for result in results.values():
        assert "statistic" in result
        assert "p_value" in result
        assert "drifted" in result
        assert isinstance(result["statistic"], float)
        assert isinstance(result["p_value"], float)
        assert isinstance(result["drifted"], bool)


def test_psi_stable_low(reference_df: pd.DataFrame, stable_df: pd.DataFrame) -> None:
    """PSI on stable data must be low for products_number."""
    results = run_psi_tests(reference_df, stable_df)
    assert results["products_number"]["psi"] < 0.10


def test_psi_result_schema(reference_df: pd.DataFrame, drifted_df: pd.DataFrame) -> None:
    """PSI results must contain psi and status."""
    results = run_psi_tests(reference_df, drifted_df)
    for result in results.values():
        assert "psi" in result
        assert "status" in result
        assert isinstance(result["psi"], float)
        assert result["status"] in {"ok", "warn", "alert"}


def test_build_drift_result_schema(
    reference_df: pd.DataFrame,
    drifted_df: pd.DataFrame,
) -> None:
    """build_drift_result must return all required schema keys."""
    ks_results = run_ks_tests(reference_df, drifted_df)
    psi_results = run_psi_tests(reference_df, drifted_df)
    result = build_drift_result(1, ks_results, psi_results)
    required_keys = {
        "batch_number",
        "batch_file",
        "ks_results",
        "psi_results",
        "drift_detected",
        "drifted_features",
        "n_ks_drifted",
        "n_psi_warned",
        "n_psi_alerted",
    }
    assert required_keys.issubset(result.keys())


def test_build_drift_result_types(
    reference_df: pd.DataFrame,
    drifted_df: pd.DataFrame,
) -> None:
    """build_drift_result must return concrete Python value types."""
    ks_results = run_ks_tests(reference_df, drifted_df)
    psi_results = run_psi_tests(reference_df, drifted_df)
    result = build_drift_result(5, ks_results, psi_results)
    assert isinstance(result["drift_detected"], bool)
    assert isinstance(result["drifted_features"], list)
    assert isinstance(result["n_ks_drifted"], int)
