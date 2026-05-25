"""Generate Evidently HTML reports for drifted batches."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report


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

REFERENCE_PATH = Path("data/reference/reference_data.csv")
BATCHES_DIR = Path("data/batches")
EVIDENTLY_DIR = Path("reports/evidently")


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
    """Load the reference dataset for Evidently.

    Returns:
        Reference DataFrame containing `FEATURE_COLS`.

    Raises:
        FileNotFoundError: If the reference dataset is missing.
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
    """Load a production batch for Evidently.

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


def generate_report(
    reference_df: pd.DataFrame,
    batch_df: pd.DataFrame,
    batch_number: int,
) -> Path:
    """Generate an Evidently DataDrift HTML report for a single batch.

    Args:
        reference_df: Reference DataFrame.
        batch_df: Production batch DataFrame.
        batch_number: One-indexed batch number.

    Returns:
        Path to the generated HTML report.
    """
    EVIDENTLY_DIR.mkdir(parents=True, exist_ok=True)
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference_df, current_data=batch_df)
    out_path = EVIDENTLY_DIR / f"drift_report_batch_{batch_number:03d}.html"
    report.save_html(str(out_path))
    html_content = out_path.read_text(encoding="utf-8")
    out_path.write_text(html_content, encoding="utf-8", newline="\n")
    return out_path


def run_for_drifted_batches(drift_results: list[dict[str, Any]]) -> list[Path]:
    """Generate Evidently reports for batches flagged as drifted.

    Args:
        drift_results: List of detector result dictionaries.

    Returns:
        List of generated HTML report paths.
    """
    drifted_results = [result for result in drift_results if result["drift_detected"]]
    if not drifted_results:
        print("No drift detected in any batch. No reports generated.")
        return []

    reference_df = load_reference()
    report_paths: list[Path] = []
    for result in drifted_results:
        batch_number = int(result["batch_number"])
        batch_df = load_batch(batch_number)
        report_path = generate_report(reference_df, batch_df, batch_number)
        report_paths.append(report_path)
        print(f"Report: {report_path}")
    return report_paths


def main(drift_results: list[dict[str, Any]]) -> list[Path]:
    """Run Evidently reporting for all drifted batches.

    Args:
        drift_results: List of detector result dictionaries.

    Returns:
        List of generated HTML report paths.
    """
    return run_for_drifted_batches(drift_results)
