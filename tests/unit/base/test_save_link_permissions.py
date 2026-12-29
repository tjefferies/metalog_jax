# Copyright: Travis Jefferies 2026
"""A successful save keeps permission bits and writes through a link.

A save that writes into the existing file, as ``MetalogBase.save`` did, keeps
the file's permission bits and, when the path is a symbolic link, writes the
link's target and leaves the link in place; a save that creates the file gives
it the bits any ordinary write gives a new file. A save that writes a
temporary file and replaces the path with it does none of these unless it
takes care to (a temporary file is created owner-only), so these tests hold
the atomic save to what writing into the file did. They pass before the save
is made atomic.

A save also keeps what writing into the file did in the less common cases: a
file whose bits forbid this process to write it is refused with
``PermissionError`` and left as it was, rather than replaced; a chain of links
writes the last link's target; a link whose target doesn't exist yet creates
the target, and the link then reaches it; and a loop of links raises the
operating system's error and creates nothing.
"""

import errno
import os
import stat
import tempfile
from pathlib import Path
from unittest import mock

from absl.testing import absltest, parameterized

from tests.unit.base import saved_metalogs

_FILE_NAME = "model.json"
# A file written the ordinary way beside a new save, whose bits the save's file
# must match: 0o666 less the process's umask
_ORDINARY_NAME = "ordinary.json"
_TARGET_FOLDER = "data"
_TARGET_NAME = "target.json"
# Permission bits other than the 0o644 a new file gets under the usual umask of
# 0o022, so a save that drops them shows: owner-only, and group-writable. Each
# keeps the owner's write bit, so writing into the file is allowed.
_FILE_MODES = {"owner_only": 0o600, "group_read": 0o640, "group_write": 0o664}
# What an earlier file held; any bytes the save replaces
_EARLIER_TEXT = b"earlier file"
# Bits that forbid even the owner to write the file
_READ_ONLY_FILE = 0o444
# The middle link of a chain, and the two links of a loop
_MIDDLE_LINK = "middle.json"
_LOOP_LINKS = ("first.json", "second.json")


def _link_text(folder, kind):
    """The text of a symbolic link to the target, relative or absolute.

    Args:
        folder: The folder that holds the link.
        kind: "relative" or "absolute".

    Returns:
        str: The path the link stores.
    """
    relative = os.path.join(_TARGET_FOLDER, _TARGET_NAME)
    return relative if kind == "relative" else str(folder / relative)


class SuccessfulSaveTest(parameterized.TestCase):
    """A save replaces what the path names and keeps how it is reached."""

    def _folder(self):
        """A new temporary folder, removed when the test ends."""
        return Path(self.enter_context(tempfile.TemporaryDirectory()))

    @parameterized.named_parameters(
        saved_metalogs.named_cases(
            loader=tuple(saved_metalogs.METALOG_LOADERS), mode=_FILE_MODES
        )
    )
    def test_a_save_keeps_the_permission_bits(self, loader, mode):
        """The saved file holds the new text and keeps its permission bits."""
        folder = self._folder()
        path = folder / _FILE_NAME
        path.write_bytes(_EARLIER_TEXT)
        path.chmod(mode)
        metalog = saved_metalogs.FITTED_METALOGS[loader]()
        metalog.save(path)
        self.assertEqual(path.read_text(), metalog.dumps())
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), mode)
        self.assertEqual(os.listdir(folder), [_FILE_NAME])

    def test_a_save_keeps_the_bits_where_only_a_path_can_set_them(self):
        """A platform that can't set an open file's bits, such as Windows."""
        folder = self._folder()
        path = folder / _FILE_NAME
        path.write_bytes(_EARLIER_TEXT)
        path.chmod(_FILE_MODES["owner_only"])
        metalog = saved_metalogs.FITTED_METALOGS["metalog"]()
        with mock.patch.object(os, "supports_fd", os.supports_fd - {os.chmod}):
            metalog.save(path)
        self.assertEqual(path.read_text(), metalog.dumps())
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), _FILE_MODES["owner_only"])
        self.assertEqual(os.listdir(folder), [_FILE_NAME])

    @parameterized.named_parameters(
        saved_metalogs.named_cases(loader=tuple(saved_metalogs.METALOG_LOADERS))
    )
    def test_a_new_file_gets_the_bits_of_an_ordinary_write(self, loader):
        """A save that creates the file gives it what writing a new file does."""
        folder = self._folder()
        ordinary = folder / _ORDINARY_NAME
        ordinary.write_bytes(_EARLIER_TEXT)
        path = folder / _FILE_NAME
        metalog = saved_metalogs.FITTED_METALOGS[loader]()
        metalog.save(path)
        self.assertEqual(path.read_text(), metalog.dumps())
        self.assertEqual(
            stat.S_IMODE(path.stat().st_mode), stat.S_IMODE(ordinary.stat().st_mode)
        )
        self.assertCountEqual(os.listdir(folder), [_FILE_NAME, _ORDINARY_NAME])

    @parameterized.named_parameters(
        saved_metalogs.named_cases(
            loader=tuple(saved_metalogs.METALOG_LOADERS),
            link=("relative", "absolute"),
        )
    )
    def test_a_save_to_a_link_writes_its_target(self, loader, link):
        """The target holds the new text, and the link still points to it."""
        folder = self._folder()
        target = folder / _TARGET_FOLDER / _TARGET_NAME
        target.parent.mkdir()
        target.write_bytes(_EARLIER_TEXT)
        path = folder / _FILE_NAME
        path.symlink_to(_link_text(folder, link))
        metalog = saved_metalogs.FITTED_METALOGS[loader]()
        metalog.save(path)
        self.assertEqual(target.read_text(), metalog.dumps())
        self.assertTrue(path.is_symlink())
        self.assertEqual(os.readlink(path), _link_text(folder, link))
        self.assertCountEqual(os.listdir(folder), [_FILE_NAME, _TARGET_FOLDER])
        self.assertEqual(os.listdir(target.parent), [_TARGET_NAME])


class LessCommonDestinationTest(parameterized.TestCase):
    """A save treats a read-only file and unusual links as writing into it did."""

    def _folder(self):
        """A new temporary folder, removed when the test ends."""
        return Path(self.enter_context(tempfile.TemporaryDirectory()))

    @parameterized.named_parameters(
        saved_metalogs.named_cases(loader=tuple(saved_metalogs.METALOG_LOADERS))
    )
    def test_a_read_only_file_is_refused_and_left_unchanged(self, loader):
        """A file this process may not write raises PermissionError, unreplaced."""
        folder = self._folder()
        path = folder / _FILE_NAME
        path.write_bytes(_EARLIER_TEXT)
        path.chmod(_READ_ONLY_FILE)
        if os.access(path, os.W_OK):
            self.skipTest("this process may write the file anyway, as a root user may")
        with self.assertRaises(PermissionError):
            saved_metalogs.FITTED_METALOGS[loader]().save(path)
        self.assertEqual(path.read_bytes(), _EARLIER_TEXT)
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), _READ_ONLY_FILE)
        self.assertEqual(os.listdir(folder), [_FILE_NAME])

    @parameterized.named_parameters(
        saved_metalogs.named_cases(loader=tuple(saved_metalogs.METALOG_LOADERS))
    )
    def test_a_chain_of_links_writes_the_last_target(self, loader):
        """Both links stay, and the file at the end of the chain holds the text."""
        folder = self._folder()
        target = folder / _TARGET_NAME
        target.write_bytes(_EARLIER_TEXT)
        (folder / _MIDDLE_LINK).symlink_to(_TARGET_NAME)
        path = folder / _FILE_NAME
        path.symlink_to(_MIDDLE_LINK)
        metalog = saved_metalogs.FITTED_METALOGS[loader]()
        metalog.save(path)
        self.assertEqual(target.read_text(), metalog.dumps())
        self.assertEqual(os.readlink(path), _MIDDLE_LINK)
        self.assertEqual(os.readlink(folder / _MIDDLE_LINK), _TARGET_NAME)
        self.assertCountEqual(
            os.listdir(folder), [_FILE_NAME, _MIDDLE_LINK, _TARGET_NAME]
        )

    @parameterized.named_parameters(
        saved_metalogs.named_cases(loader=tuple(saved_metalogs.METALOG_LOADERS))
    )
    def test_a_link_to_a_missing_file_creates_its_target(self, loader):
        """The target is created, with an ordinary write's bits, and the link stays."""
        folder = self._folder()
        ordinary = folder / _ORDINARY_NAME
        ordinary.write_bytes(_EARLIER_TEXT)
        target = folder / _TARGET_NAME
        path = folder / _FILE_NAME
        path.symlink_to(_TARGET_NAME)
        metalog = saved_metalogs.FITTED_METALOGS[loader]()
        metalog.save(path)
        self.assertEqual(target.read_text(), metalog.dumps())
        self.assertEqual(os.readlink(path), _TARGET_NAME)
        self.assertEqual(
            stat.S_IMODE(target.stat().st_mode), stat.S_IMODE(ordinary.stat().st_mode)
        )
        self.assertCountEqual(
            os.listdir(folder), [_FILE_NAME, _ORDINARY_NAME, _TARGET_NAME]
        )

    @parameterized.named_parameters(
        saved_metalogs.named_cases(loader=tuple(saved_metalogs.METALOG_LOADERS))
    )
    def test_a_loop_of_links_raises_and_creates_nothing(self, loader):
        """The operating system's ELOOP is raised, and both links stay links."""
        folder = self._folder()
        first, second = (folder / name for name in _LOOP_LINKS)
        first.symlink_to(_LOOP_LINKS[1])
        second.symlink_to(_LOOP_LINKS[0])
        with self.assertRaises(OSError) as caught:
            saved_metalogs.FITTED_METALOGS[loader]().save(first)
        self.assertEqual(caught.exception.errno, errno.ELOOP)
        self.assertTrue(first.is_symlink())
        self.assertTrue(second.is_symlink())
        self.assertCountEqual(os.listdir(folder), list(_LOOP_LINKS))


if __name__ == "__main__":
    absltest.main()
