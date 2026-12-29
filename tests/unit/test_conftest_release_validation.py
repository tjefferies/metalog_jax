"""Tests of the ``--release-validation`` option that ``tests/conftest.py`` adds.

Each test runs pytest in a fresh interpreter on a small test file in a temporary
directory, with ``tests/conftest.py`` loaded as a plugin and unknown markers
refused, and reads the outcome from pytest's summary.
"""
# Copyright: Travis Jefferies 2026

import subprocess
import sys
import tempfile
from pathlib import Path

from absl.testing import absltest

# The repository root, from which ``tests.conftest`` imports
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]

_MARKED_TEST_FILE = """
import pytest

@pytest.mark.release_validation
def test_marked():
    pass

def test_unmarked():
    pass
"""


def _run_pytest(directory: str, *arguments: str) -> str:
    """Run pytest with ``tests/conftest.py`` as a plugin and return its output.

    Args:
        directory: The directory pytest collects from and treats as its root.
        *arguments: Further command-line arguments for pytest.

    Returns:
        What pytest wrote to standard output.
    """
    command = [
        sys.executable,
        "-m",
        "pytest",
        directory,
        "--rootdir",
        directory,
        "-p",
        "tests.conftest",
        "-p",
        "no:cacheprovider",
        "-p",
        "no:sugar",
        "--strict-markers",
        "-rs",
        *arguments,
    ]
    result = subprocess.run(
        command, capture_output=True, text=True, check=False, cwd=_REPOSITORY_ROOT
    )
    return result.stdout


class ReleaseValidationOptionTest(absltest.TestCase):
    """Tests that marked tests run only when pytest is given the option."""

    def setUp(self):
        """Write a test file with one marked and one unmarked test."""
        super().setUp()
        self.directory = self.enterContext(tempfile.TemporaryDirectory())
        (Path(self.directory) / "test_marked.py").write_text(_MARKED_TEST_FILE)

    def test_marked_test_is_skipped_without_the_option(self):
        """Without the option the marked test is skipped, with the reason."""
        output = _run_pytest(self.directory)

        self.assertIn("1 passed, 1 skipped", output)
        self.assertIn(
            "needs --release-validation; local validation only, never in CI", output
        )

    def test_marked_test_runs_with_the_option(self):
        """With the option both tests run and pass."""
        output = _run_pytest(self.directory, "--release-validation")

        self.assertIn("2 passed", output)
        self.assertNotIn("skipped", output)

    def test_marker_is_registered(self):
        """``pytest --markers`` lists the marker."""
        output = _run_pytest(self.directory, "--markers")

        self.assertIn("@pytest.mark.release_validation:", output)


if __name__ == "__main__":
    absltest.main()
