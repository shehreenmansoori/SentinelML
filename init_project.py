"""Create the local directory structure for the drift monitor project."""

from pathlib import Path


REQUIRED_DIRS = [
    Path("data/reference"),
    Path("data/batches"),
    Path("reports/evidently"),
    Path("models"),
    Path("logs"),
    Path("src"),
    Path("app"),
    Path("tests"),
    Path("scripts"),
    Path(".streamlit"),
]


def create_directory(path: Path) -> None:
    """Create a directory when it does not already exist.

    Args:
        path: Directory path to create.

    Returns:
        None.
    """
    if not path.exists():
        path.mkdir(parents=True, exist_ok=True)
        print(f"Created: {path}")


def write_empty_init(path: Path) -> None:
    """Create an empty package marker file if it does not already exist.

    Args:
        path: Path to the `__init__.py` file.

    Returns:
        None.
    """
    if not path.exists():
        path.write_text("", encoding="utf-8", newline="\n")
        print(f"Created: {path}")


def run() -> None:
    """Create all required directories and package marker files.

    Returns:
        None.
    """
    for directory in REQUIRED_DIRS:
        create_directory(directory)

    write_empty_init(Path("src/__init__.py"))
    write_empty_init(Path("tests/__init__.py"))
    print("Project initialized.")


if __name__ == "__main__":
    run()
