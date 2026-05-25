"""Verify required drift monitor artifacts before launching the dashboard."""

from pathlib import Path
import sys


REQUIRED_FILES = [
    Path("data/reference/reference_data.csv"),
    Path("data/batches/batch_001.csv"),
    Path("data/batches/batch_030.csv"),
    Path("reports/drift_log.json"),
    Path("models/drift_thresholds.json"),
]


def main() -> None:
    """Check required artifacts and exit with an appropriate status code.

    Returns:
        None.
    """
    missing = []
    for path in REQUIRED_FILES:
        if path.exists():
            print(f"FOUND   : {path}")
        else:
            print(f"MISSING : {path}")
            missing.append(path)

    if missing:
        print("\nMissing artifacts. Run: python -m src.pipeline\n")
        sys.exit(1)

    print("\nAll artifacts verified. Safe to run: streamlit run app/streamlit_app.py\n")
    sys.exit(0)


if __name__ == "__main__":
    main()
