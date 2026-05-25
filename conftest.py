import sys
from pathlib import Path

# Required for pytest to resolve `src` as a top-level package.
sys.path.insert(0, str(Path(__file__).resolve().parent))
