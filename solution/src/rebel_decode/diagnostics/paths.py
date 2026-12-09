"""Convenience path discovery for notebooks opened within the project."""

from pathlib import Path


def find_data_dir(start: str | Path | None = None) -> Path:
    """Find the repository's ``RR/out`` directory from a starting location."""
    current = Path.cwd() if start is None else Path(start)
    current = current.resolve()
    if current.is_file():
        current = current.parent

    for candidate in (current, *current.parents):
        data_dir = candidate / "RR" / "out"
        if data_dir.is_dir():
            return data_dir
    raise FileNotFoundError(f"Could not find RR/out from {current}")