"""Keep the tests that require the supplied research inputs opt-in for public copies."""

import json
from pathlib import Path

import pytest


SUPPLIED_INPUT_TESTS = {
    ("test_exact.py", "test_verify_records_independent_and_supplied_results"),
    ("test_simulation.py", "test_validation_cache_checks_matching_evidence_without_sampling"),
}


def pytest_collection_modifyitems(items):
    inputs = Path(__file__).resolve().parents[1] / "inputs"
    files = json.loads((inputs / "manifest.json").read_bytes())["files"]
    if all((inputs / name).is_file() for name in files):
        return
    skip = pytest.mark.skip(reason="requires the original supplied research attachments")
    for item in items:
        if (item.path.name, item.originalname) in SUPPLIED_INPUT_TESTS:
            item.add_marker(skip)
