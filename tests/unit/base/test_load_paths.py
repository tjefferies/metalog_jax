# Copyright: Travis Jefferies 2026
"""Path and encoding errors of the metalog loaders (FR-014b).

A failure that isn't in the file's text has a fixed outcome. ``load`` from a
path that is missing, unreadable or a folder raises the operating system's
error unchanged: ``FileNotFoundError``, ``PermissionError`` or
``IsADirectoryError``. Files are read as UTF-8, and bytes that aren't UTF-8
raise the invalid-file error, from ``load`` and from ``loads`` alike.
``loads`` given an argument that is neither text nor bytes raises
``TypeError``. These hold for ``Metalog`` and ``SPTMetalog`` before the
loaders' stricter validation, and the tests guard them;
tests/property/test_serialization_fuzz_properties.py states the same for all
four loaders.
"""

import os
import tempfile
from pathlib import Path

from absl.testing import absltest, parameterized

from tests.unit.base import saved_metalogs

_LOADERS = tuple(saved_metalogs.METALOG_LOADERS)
# Arguments to loads that are neither text nor bytes, by label
_NOT_TEXT = {"integer": 12, "none": None, "list": ["{}"]}
# No permission at all: a file its owner can't read
_UNREADABLE = 0o000


class LoadPathTest(parameterized.TestCase):
    """load raises the operating system's error for a path it can't read."""

    def _path(self):
        """A path in a new temporary folder, which holds nothing yet."""
        return Path(self.enter_context(tempfile.TemporaryDirectory())) / "model.json"

    @parameterized.named_parameters(saved_metalogs.named_cases(loader=_LOADERS))
    def test_a_missing_path_raises_file_not_found_error(self, loader):
        """A path that names nothing raises FileNotFoundError."""
        with self.assertRaises(FileNotFoundError):
            saved_metalogs.METALOG_LOADERS[loader].load(self._path())

    @parameterized.named_parameters(saved_metalogs.named_cases(loader=_LOADERS))
    def test_a_folder_raises_is_a_directory_error(self, loader):
        """A path that names a folder raises IsADirectoryError."""
        path = self._path()
        path.mkdir()
        with self.assertRaises(IsADirectoryError):
            saved_metalogs.METALOG_LOADERS[loader].load(path)

    @parameterized.named_parameters(saved_metalogs.named_cases(loader=_LOADERS))
    def test_an_unreadable_file_raises_permission_error(self, loader):
        """A file without read permission raises PermissionError."""
        path = self._path()
        path.write_text(saved_metalogs.saved_text(loader))
        path.chmod(_UNREADABLE)
        if os.access(path, os.R_OK):
            self.skipTest("this process may read the file anyway, as a root user may")
        with self.assertRaises(PermissionError):
            saved_metalogs.METALOG_LOADERS[loader].load(path)

    @parameterized.named_parameters(saved_metalogs.named_cases(loader=_LOADERS))
    def test_a_file_that_is_not_utf8_raises_the_invalid_file_error(self, loader):
        """A saved file with a byte that isn't UTF-8 raises the invalid-file error."""
        path = self._path()
        path.write_bytes(saved_metalogs.not_utf8(saved_metalogs.saved_text(loader)))
        saved_metalogs.assert_invalid_file_error(
            self, saved_metalogs.METALOG_LOADERS[loader].load, path
        )


class LoadsArgumentTest(parameterized.TestCase):
    """loads takes text or UTF-8 bytes, and nothing else."""

    @parameterized.named_parameters(saved_metalogs.named_cases(loader=_LOADERS))
    def test_utf8_bytes_load(self, loader):
        """The saved text's UTF-8 bytes load to the same model."""
        text = saved_metalogs.saved_text(loader)
        loaded = saved_metalogs.METALOG_LOADERS[loader].loads(text.encode("utf-8"))
        self.assertEqual(loaded.dumps(), text)

    @parameterized.named_parameters(saved_metalogs.named_cases(loader=_LOADERS))
    def test_bytes_that_are_not_utf8_raise_the_invalid_file_error(self, loader):
        """Bytes with a byte that isn't UTF-8 raise the invalid-file error."""
        saved_metalogs.assert_invalid_file_error(
            self,
            saved_metalogs.METALOG_LOADERS[loader].loads,
            saved_metalogs.not_utf8(saved_metalogs.saved_text(loader)),
        )

    @parameterized.named_parameters(
        saved_metalogs.named_cases(loader=_LOADERS, argument=_NOT_TEXT)
    )
    def test_an_argument_that_is_not_text_raises_type_error(self, loader, argument):
        """An argument that is neither text nor bytes raises TypeError."""
        with self.assertRaises(TypeError):
            saved_metalogs.METALOG_LOADERS[loader].loads(argument)


if __name__ == "__main__":
    absltest.main()
