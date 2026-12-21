"""Shared fixtures: the checkout under test and the main checkout.

Storm lists are tracked, so they are read from the checkout under test (this
tree). data/ and models/ are gitignored and exist only in the main checkout,
which scripts/check.py passes in as HC_MAIN_ROOT; run directly, it is found
from git's common dir.

With HC_MAIN_ROOT set (check.py FAST and --full), missing data is an error, never a skip. Without it (plain
pytest, or check.py --portable) a clone that has no data/ skips the tests that read it and runs the rest.
"""
import os
import subprocess
from pathlib import Path

import pytest

CHECKOUT_ROOT = Path(__file__).resolve().parents[1]


def pytest_report_header(config):
    import hurricane_intensity
    return f"hurricane_intensity: {hurricane_intensity.__file__}"


def find_main_root():
    env = os.environ.get("HC_MAIN_ROOT")
    if env:
        return Path(env).resolve()
    common = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=CHECKOUT_ROOT, capture_output=True, text=True, check=True,
    ).stdout.strip()
    return Path(common).parent


@pytest.fixture(scope="session")
def checkout_root():
    return CHECKOUT_ROOT


@pytest.fixture(scope="session")
def main_root():
    root = find_main_root()
    if not (root / "data" / "processed").is_dir():
        if not os.environ.get("HC_MAIN_ROOT"):
            pytest.skip(f"needs the gitignored data/ folder, absent from {root}")
        raise FileNotFoundError(f"{root / 'data' / 'processed'} does not exist; is {root} the main checkout?")
    return root


@pytest.fixture(scope="session")
def real_atlantic():
    """The real protected Atlantic HURDAT2 cache, for tests that only check it is never touched. None in a clone
    without data/ (nothing there to touch), unless HC_MAIN_ROOT is set, which makes a missing file an error."""
    path = find_main_root() / "data" / "interim" / "hurdat2_atlantic.txt"
    if not path.is_file():
        if os.environ.get("HC_MAIN_ROOT"):
            raise FileNotFoundError(f"{path}: the protected Atlantic HURDAT2 cache is missing")
        return None
    return path
