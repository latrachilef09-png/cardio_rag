"""The extracted text, hence every chunk_id, depends on the PyMuPDF version."""

import re
from importlib.metadata import version
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def test_pymupdf_is_the_pinned_version():
    pin = re.search(r'"pymupdf==([^"]+)"', PYPROJECT.read_text("utf-8"))
    assert pin, "pyproject.toml must pin pymupdf with =="
    assert version("pymupdf") == pin.group(1), (
        "Wrong PyMuPDF version: chunk_id values would differ between machines. "
        'Run: python -m pip install -e ".[dev]"'
    )
