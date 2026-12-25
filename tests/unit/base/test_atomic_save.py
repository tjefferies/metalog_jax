# Copyright: Travis Jefferies 2026
"""Regression test: a failed save leaves the existing file alone.

``MetalogBase.save`` opened the file for writing before it serialized the
model, so a save that failed had already emptied whatever was at the path. A
save that fails must now leave that file byte-for-byte unchanged and leave no
temporary file beside it. An unfitted metalog, one without coefficients, is a
model that cannot be written: its save raises ``NotFittedError``, the
library's error for a model that hasn't been fitted. Its ``dumps`` raises the
same error, so no text the library writes is one its loaders refuse: a text
without coefficients, ``"a": []``, is the invalid-file error on load.

A save can also fail after it has written its temporary file, when the
operating system refuses to put that file in the destination's place. The tests
stand in for that refusal by replacing ``os.replace``.
"""

import errno
import os
import tempfile
from pathlib import Path
from unittest import mock

import jax.numpy as jnp
from absl.testing import absltest, parameterized

from metalog_jax.utils import NotFittedError
from tests.unit.base import saved_metalogs

_FILE_NAME = "model.json"
# What an earlier file held; any bytes a save would replace
_EARLIER_TEXT = b"earlier file"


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

    @parameterized.named_parameters(
        saved_metalogs.named_cases(loader=tuple(saved_metalogs.METALOG_LOADERS))
    )
    def test_a_refused_replacement_leaves_the_existing_file_unchanged(self, loader):
        """The operating system's error is raised, and no temporary file is left."""
        folder = Path(self.enter_context(tempfile.TemporaryDirectory()))
        path = folder / _FILE_NAME
        path.write_bytes(_EARLIER_TEXT)
        refusal = OSError(errno.EIO, os.strerror(errno.EIO))
        with (
            mock.patch.object(os, "replace", side_effect=refusal),
            self.assertRaises(OSError) as raised,
        ):
            saved_metalogs.FITTED_METALOGS[loader]().save(path)
        self.assertIs(raised.exception, refusal)
        self.assertEqual(path.read_bytes(), _EARLIER_TEXT)
        self.assertEqual(os.listdir(folder), [_FILE_NAME])

    def test_a_temporary_file_that_cannot_be_removed_does_not_hide_the_error(self):
        """The error raised is the save's own, not the one from cleaning up."""
        folder = Path(self.enter_context(tempfile.TemporaryDirectory()))
        refusal = OSError(errno.EIO, os.strerror(errno.EIO))
        fitted = saved_metalogs.FITTED_METALOGS["metalog"]()
        with (
            mock.patch.object(os, "replace", side_effect=refusal),
            mock.patch.object(os, "unlink", side_effect=PermissionError),
            self.assertRaises(OSError) as raised,
        ):
            fitted.save(folder / _FILE_NAME)
        self.assertIs(raised.exception, refusal)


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
