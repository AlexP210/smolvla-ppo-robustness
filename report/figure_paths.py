"""Output location shared by report plotting scripts."""
from pathlib import Path


def figure_path(filename):
    directory = Path(__file__).resolve().parent / "figures"
    directory.mkdir(exist_ok=True)
    return directory / filename
