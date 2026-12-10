"""Grading fixtures live next to the evaluation package (never in the corpus)."""

from pathlib import Path

FIXTURES_DIR = Path(__file__).resolve().parent / "test_criteria"