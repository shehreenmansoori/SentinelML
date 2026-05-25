"""Drift detection using KS tests, PSI, and MLflow tracking.

KS test is non-parametric: it compares the full empirical CDF of two samples
without assuming any distributional form. For continuous features like
credit_score or balance, this is more honest than PSI, which requires manual
binning and is sensitive to bin choice.

PSI is preferred for categorical or ordinal features because it measures
population shift in a way that aligns with risk management frameworks used in
banking model validation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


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

KS_FEATURES = ["credit_score", "age", "balance", "estimated_salary"]
PSI_FEATURES = [
    "tenure",
    "products_number",
    "credit_card",
    "active_member",
    "gender_encoded",
    "country_Germany",
    "country_Spain",
]

KS_ALPHA = 0.05
PSI_WARN_THRESHOLD = 0.10
PSI_ALERT_THRESHOLD = 0.20
N_BATCHES = 30
PSI_BINS = 10
PSI_EPSILON = 1e-6

REFERENCE_PATH = Path("data/reference/reference_data.csv")
BATCHES_DIR = Path("data/batches")
DRIFT_LOG_PATH = Path("reports/drift_log.json")
MODELS_DIR = Path("models")
DRIFT_THRESHOLDS_PATH = MODELS_DIR / "drift_thresholds.json"


def _validate_columns(df: pd.DataFrame, path: Path) -> None:
    """Validate that a dataset contains all expected feature columns.

    Args:
        df: DataFrame loaded from disk.
        path: Path used in error messages.

    Returns:
        None.

    Raises:
        ValueError: If any required feature column is missing.
    """
    missing = [feature for feature in FEATURE_COLS if feature not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")


def load_reference() -> pd.DataFrame:
    """Load the reference dataset from disk.

    Returns:
        Reference DataFrame containing `FEATURE_COLS`.

    Raises:
        FileNotFoundError: If the reference dataset has not been generated.
        ValueError: If required columns are missing.
    """
    if not REFERENCE_PATH.exists():
        raise FileNotFoundError(
            f"{REFERENCE_PATH} not found. Run: python -m src.pipeline"
        )
    df = pd.read_csv(REFERENCE_PATH)
    _validate_columns(df, REFERENCE_PATH)
    return df.loc[:, FEATURE_COLS].copy()


def load_batch(batch_number: int) -> pd.DataFrame:
    """Load one production batch from disk.

    Args:
        batch_number: One-indexed batch number.

    Returns:
        Batch DataFrame containing `FEATURE_COLS`.

    Raises:
        FileNotFoundError: If the batch file is missing.
        ValueError: If required columns are missing.
    """
    batch_path = BATCHES_DIR / f"batch_{batch_number:03d}.csv"
    if not batch_path.exists():
        raise FileNotFoundError(
            f"Batch {batch_number:03d} not found at {batch_path}. "
            "Run: python -m src.pipeline"
        )
    df = pd.read_csv(batch_path)
    _validate_columns(df, batch_path)
    return df.loc[:, FEATURE_COLS].copy()


def compute_psi(
    reference: np.ndarray,
    production: np.ndarray,
    n_bins: int = PSI_BINS,
    epsilon: float = PSI_EPSILON,
) -> float:
    """Compute Population Stability Index from scratch.

    PSI measures how much a feature's distribution has shifted between
    reference and production.

    Args:
        reference: One-dimensional array of reference feature values.
        production: One-dimensional array of production feature values.
        n_bins: Number of equal-width bins derived from reference.
        epsilon: Small constant to avoid division by zero or log of zero.

    Returns:
        PSI value as a non-negative float.

    Raises:
        ValueError: If either input array is empty.
    """
    if len(reference) == 0 or len(production) == 0:
        raise ValueError("Reference and production arrays must be non-empty.")

    # PSI = sum((actual_pct - expected_pct) * log(actual_pct / expected_pct)).
    # Expected is the reference distribution; actual is the production batch.
    # Bins are fixed from reference data to avoid leaking production shape.
    _, bin_edges = np.histogram(reference, bins=n_bins)
    ref_counts, _ = np.histogram(reference, bins=bin_edges)
    prod_counts, _ = np.histogram(production, bins=bin_edges)

    ref_pct = ref_counts / len(reference)
    prod_pct = prod_counts / len(production)

    ref_pct = np.clip(ref_pct, epsilon, None)
    prod_pct = np.clip(prod_pct, epsilon, None)

    psi_per_bin = (prod_pct - ref_pct) * np.log(prod_pct / ref_pct)
    return float(np.sum(psi_per_bin))


def classify_psi_status(psi_value: float) -> str:
    """Classify a PSI value into a monitoring status.

    Args:
        psi_value: Computed PSI value.

    Returns:
        One of `ok`, `warn`, or `alert`.
    """
    if psi_value >= PSI_ALERT_THRESHOLD:
        return "alert"
    if psi_value >= PSI_WARN_THRESHOLD:
        return "warn"
    return "ok"


def run_ks_tests(reference_df: pd.DataFrame, batch_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Run KS tests for all continuous features.

    Args:
        reference_df: Reference DataFrame.
        batch_df: Production batch DataFrame.

    Returns:
        Mapping of feature names to KS statistic, p-value, and drift flag.
    """
    results: dict[str, dict[str, Any]] = {}
    for feature in KS_FEATURES:
        reference_values = reference_df.loc[:, feature].to_numpy(copy=True)
        production_values = batch_df.loc[:, feature].to_numpy(copy=True)
        ks_result = ks_2samp(reference_values, production_values)
        p_value = float(ks_result.pvalue)
        results[feature] = {
            "statistic": float(ks_result.statistic),
            "p_value": p_value,
            "drifted": bool(p_value < KS_ALPHA),
        }
    return results


def run_psi_tests(reference_df: pd.DataFrame, batch_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Run PSI tests for all categorical, ordinal, and binary features.

    Args:
        reference_df: Reference DataFrame.
        batch_df: Production batch DataFrame.

    Returns:
        Mapping of feature names to PSI value and monitoring status.
    """
    results: dict[str, dict[str, Any]] = {}
    for feature in PSI_FEATURES:
        reference_values = reference_df.loc[:, feature].to_numpy(copy=True)
        production_values = batch_df.loc[:, feature].to_numpy(copy=True)
        psi_value = compute_psi(reference_values, production_values)
        results[feature] = {
            "psi": psi_value,
            "status": classify_psi_status(psi_value),
        }
    return results


def build_drift_result(
    batch_number: int,
    ks_results: dict[str, dict[str, Any]],
    psi_results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Assemble the structured drift result for one batch.

    Args:
        batch_number: One-indexed batch number.
        ks_results: KS result mapping by feature.
        psi_results: PSI result mapping by feature.

    Returns:
        Drift result dictionary matching the project schema.
    """
    ks_drifted = [
        feature for feature, result in ks_results.items() if bool(result["drifted"])
    ]
    psi_warned = [
        feature for feature, result in psi_results.items() if result["status"] == "warn"
    ]
    psi_alerted = [
        feature for feature, result in psi_results.items() if result["status"] == "alert"
    ]
    drifted_features = sorted(set(ks_drifted + psi_warned + psi_alerted))
    batch_file = BATCHES_DIR / f"batch_{batch_number:03d}.csv"
    return {
        "batch_number": int(batch_number),
        "batch_file": str(batch_file),
        "ks_results": ks_results,
        "psi_results": psi_results,
        "drift_detected": bool(drifted_features),
        "drifted_features": drifted_features,
        "n_ks_drifted": int(len(ks_drifted)),
        "n_psi_warned": int(len(psi_warned)),
        "n_psi_alerted": int(len(psi_alerted)),
    }


def log_batch_to_mlflow(result: dict[str, Any]) -> str:
    """Log one batch drift result to MLflow.

    Args:
        result: Drift result dictionary.

    Returns:
        MLflow run ID.
    """
    mlflow.set_experiment("drift-monitor")
    batch_number = int(result["batch_number"])
    with mlflow.start_run(run_name=f"batch_{batch_number:03d}") as run:
        mlflow.log_param("batch_number", batch_number)
        mlflow.log_param("batch_file", result["batch_file"])
        for feature, feature_result in result["ks_results"].items():
            mlflow.log_metric(f"ks_stat_{feature}", feature_result["statistic"])
            mlflow.log_metric(f"ks_pval_{feature}", feature_result["p_value"])
        for feature, feature_result in result["psi_results"].items():
            mlflow.log_metric(f"psi_{feature}", feature_result["psi"])
        mlflow.log_metric("n_drifted_features", len(result["drifted_features"]))
        mlflow.log_metric("drift_detected", int(result["drift_detected"]))
        return str(run.info.run_id)


def run_all_batches(n_batches: int = N_BATCHES) -> list[dict[str, Any]]:
    """Run drift detection and MLflow logging for all configured batches.

    Args:
        n_batches: Number of one-indexed batches to process.

    Returns:
        List of drift result dictionaries.
    """
    reference_df = load_reference()
    results: list[dict[str, Any]] = []
    for batch_number in range(1, n_batches + 1):
        batch_df = load_batch(batch_number)
        ks_results = run_ks_tests(reference_df, batch_df)
        psi_results = run_psi_tests(reference_df, batch_df)
        result = build_drift_result(batch_number, ks_results, psi_results)
        log_batch_to_mlflow(result)
        results.append(result)
        n_features = len(result["drifted_features"])
        print(f"Batch {batch_number:03d}/{n_batches:03d} - {n_features} features drifted")
    return results


def save_drift_log(results: list[dict[str, Any]]) -> None:
    """Save all drift results to JSON.

    Args:
        results: List of batch drift result dictionaries.

    Returns:
        None.
    """
    DRIFT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    DRIFT_LOG_PATH.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    print(f"Saved: {DRIFT_LOG_PATH}")


def save_drift_thresholds() -> None:
    """Save drift thresholds used by the detector.

    Returns:
        None.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    thresholds = {
        "ks_alpha": KS_ALPHA,
        "psi_warn": PSI_WARN_THRESHOLD,
        "psi_alert": PSI_ALERT_THRESHOLD,
    }
    DRIFT_THRESHOLDS_PATH.write_text(
        json.dumps(thresholds, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    print(f"Saved: {DRIFT_THRESHOLDS_PATH}")


def main() -> list[dict[str, Any]]:
    """Run drift detection for all batches and save detector artifacts.

    Returns:
        List of drift result dictionaries.
    """
    results = run_all_batches()
    save_drift_log(results)
    save_drift_thresholds()

    drifted_batches = [result for result in results if result["drift_detected"]]
    first_drifted = drifted_batches[0]["batch_number"] if drifted_batches else "none"
    print(
        f"Drift detected in {len(drifted_batches)} of {len(results)} batches. "
        f"First drifted batch: {first_drifted}"
    )
    return results


if __name__ == "__main__":
    main()
