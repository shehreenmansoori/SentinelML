"""Convenience entry point for the drift monitoring pipeline.

Usage:
    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --skip-simulation
    python scripts/run_pipeline.py --skip-llm
"""

import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import main


if __name__ == "__main__":
    main()
