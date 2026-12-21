# Copyright: Travis Jefferies 2026
"""Regression test: a failed save leaves the existing file alone (defect D6).

``MetalogBase.save`` opened the file for writing before it serialized the
model, so a save that failed had already emptied whatever was at the path
(spec.md, Background, D6). A save that fails must now leave that file
byte-for-byte unchanged and leave no temporary file beside it (FR-014,
SC-005). An unfitted metalog, one without coefficients, is a model that
cannot be written: its save raises ``NotFittedError``, the library's error
for a model that hasn't been fitted. Its ``dumps`` raises the same error, so
no text the library writes is one its loaders refuse (SC-004): a text without
coefficients, ``"a": []``, is the invalid-file error on load.
"""

import os
import tempfile
from pathlib import Path

import jax.numpy as jnp
from absl.testing import absltest, parameterized

from metalog_jax.utils import NotFittedError
from tests.unit.base import saved_metalogs

_FILE_NAME = "model.json"


def _save_error(metalog, path):
    """Save a metalog, and return the NotFittedError the save raised.

    Args:
        metalog: The metalog to save.
        path: Where to save it.

    Returns:
        NotFittedError | None: The error, or None if the save returned.
    """
    try:
        metalog.save(path)
    except NotFittedError as error:
        return error
    return None


class FailedSaveTest(parameterized.TestCase):
    """A save that raises changes nothing in the destination's folder."""

    @parameterized.named_parameters(
        saved_metalogs.named_cases(loader=tuple(saved_metalogs.METALOG_LOADERS))
    )
    def test_an_unfitted_save_leaves_the_existing_file_unchanged(self, loader):
        """The earlier file keeps its bytes, and no other file appears."""
        folder = Path(self.enter_context(tempfile.TemporaryDirectory()))
        path = folder / _FILE_NAME
        existing = saved_metalogs.saved_text(loader).encode()
        path.write_bytes(existing)
        fitted = saved_metalogs.FITTED_METALOGS[loader]()
        error = _save_error(fitted.replace(a=jnp.array([])), path)
        self.assertEqual(path.read_bytes(), existing)
        self.assertEqual(os.listdir(folder), [_FILE_NAME])
        self.assertIsInstance(error, NotFittedError)


class UnfittedDumpsTest(parameterized.TestCase):
    """An unfitted metalog has no text: dumps refuses it as save does."""

    @parameterized.named_parameters(
        saved_metalogs.named_cases(loader=tuple(saved_metalogs.METALOG_LOADERS))
    )
    def test_dumps_of_an_unfitted_metalog_raises_not_fitted_error(self, loader):
        """An unfitted metalog's dumps raises NotFittedError, not ``"a": []``."""
        fitted = saved_metalogs.FITTED_METALOGS[loader]()
        with self.assertRaises(NotFittedError):
            fitted.replace(a=jnp.array([])).dumps()


if __name__ == "__main__":
    absltest.main()
