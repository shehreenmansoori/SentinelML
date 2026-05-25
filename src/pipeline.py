"""Orchestrate the full drift monitoring pipeline.

CLI usage:
    python -m src.pipeline
    python -m src.pipeline --skip-simulation
    python -m src.pipeline --skip-llm
"""

from __future__ import annotations

import argparse
from typing import Any

from tabulate import tabulate

from src import drift_detector, evidently_reporter, llm_explainer, simulate_data


def print_step(step_number: int, total_steps: int, label: str) -> None:
    """Print a readable pipeline step banner.

    Args:
        step_number: Current step number.
        total_steps: Total number of steps.
        label: Human-readable step name.

    Returns:
        None.
    """
    line = "=" * 72
    print(f"\n{line}\n  STEP {step_number}/{total_steps} - {label}\n{line}")


def run_pipeline(skip_simulation: bool = False, skip_llm: bool = False) -> dict[str, Any]:
    """Run the full drift monitoring pipeline.

    Args:
        skip_simulation: If true, assumes reference and batch files already exist.
        skip_llm: If true, skips OpenRouter remediation generation.

    Returns:
        Summary dictionary with batch, drift, and LLM status.
    """
    if not skip_simulation:
        print_step(1, 4, "Data Simulation")
        simulate_data.run()
    else:
        print_step(1, 4, "Data Simulation Skipped")

    print_step(2, 4, "Drift Detection")
    drift_results = drift_detector.main()

    print_step(3, 4, "Evidently Reports")
    evidently_reporter.main(drift_results)

    llm_status = "skipped"
    if not skip_llm:
        print_step(4, 4, "LLM Remediation")
        llm_result = llm_explainer.main(drift_results)
        llm_status = "error" if "error" in llm_result else "ok"
    else:
        print_step(4, 4, "LLM Remediation Skipped")

    n_drifted = sum(1 for result in drift_results if result["drift_detected"])
    return {
        "n_batches": len(drift_results),
        "n_drifted": n_drifted,
        "llm_status": llm_status,
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed argparse namespace.
    """
    parser = argparse.ArgumentParser(description="Run the drift monitor pipeline.")
    parser.add_argument(
        "--skip-simulation",
        action="store_true",
        help="Skip synthetic data generation and use existing CSV files.",
    )
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Skip OpenRouter remediation generation.",
    )
    return parser.parse_args()


def main() -> None:
    """Parse CLI arguments, run the pipeline, and print a summary table.

    Returns:
        None.
    """
    args = parse_args()
    summary = run_pipeline(
        skip_simulation=args.skip_simulation,
        skip_llm=args.skip_llm,
    )
    table = [["Batches", summary["n_batches"]], ["Drifted", summary["n_drifted"]]]
    table.append(["LLM Status", summary["llm_status"]])
    print("\nFinal Summary")
    print(tabulate(table, headers=["Metric", "Value"], tablefmt="github"))


if __name__ == "__main__":
    main()
