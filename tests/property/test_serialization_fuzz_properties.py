"""Property-based tests of saved files: mutated files, failed saves, path errors.

- P-X3: a valid saved file changed by one mutation of FR-041
  (``strategies.saved_file_mutations``) loads within the time limit, either to
  a usable model whose saved text, parsed, equals the mutated file, parsed, or
  with a documented error of its loader (FR-011 to FR-013a, FR-041, SC-004).
- P-X10: a save of a metalog, a joint model or a scenario that fails leaves
  the existing file byte-for-byte unchanged and no temporary file, whether the
  model can't be written, the folder is missing or has no write permission, or
  the write fails part-way; a save that succeeds keeps the file's permission
  bits and writes through a symbolic link, and a save that creates the file
  gives it the bits of an ordinary write (FR-014, FR-014a, SC-005).
- P-X14: for each of the four loaders, on a fixed list of inputs, ``load``
  from a path that is missing, a folder or unreadable raises the operating
  system's error unchanged; bytes that aren't UTF-8 raise the invalid-file
  error, from a file or given to ``loads``; and ``loads`` given an argument
  that is neither text nor bytes raises ``TypeError`` (FR-014b).

The property names follow contracts/property-catalogue.md, section X, of the
property-contracts spec. A failure shrinks to a minimal counterexample; pin it
with ``@example`` and, if it's a real bug, add a regression test in
tests/unit/base or tests/unit/copula.
"""
# Copyright: Travis Jefferies 2026

import contextlib
import errno
import functools
import json
import os
import resource
import signal
import stat
import tempfile
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from hypothesis import assume, example, given
from hypothesis import strategies as st

from metalog_jax.copula import ConditionalMetalogCopula, MetalogCopula
from metalog_jax.utils import NotFittedError
from tests.property import strategies
from tests.property.copula_helpers import FEW
from tests.property.strategies import SavedFileMutation
from tests.unit.base import saved_metalogs
from tests.unit.copula import saved_models

# The spec's time limit for one load, in seconds (spec.md, Assumptions)
_LOAD_TIME_LIMIT_SECONDS = 5.0
# A usable model is evaluated at its own quantiles at these probabilities (spec
# Terms, "Usable model")
_USABLE_PROBABILITIES = (0.1, 0.5, 0.9)
# The term counts that hung or ended the process in the review (research R13)
_HANGING_TERM_COUNTS = (2000, 4000, 10**30)
_MARGINAL_TERM_COUNT_PATH = ("marginals", 0, "model", "metalog_params", "num_terms")


class _RepeatedFields(tuple):
    """A parsed JSON object with a repeated key, kept as its (key, value) pairs.

    No saved text holds one, so it equals no parsed ``dumps()``.
    """

    __slots__ = ()


def _parsed_object(pairs):
    """A parsed object as a dict, or as _RepeatedFields if a key repeats."""
    keys = [key for key, _ in pairs]
    if len(set(keys)) == len(keys):
        return dict(pairs)
    return _RepeatedFields(pairs)


def _parsed_fields(text):
    """The text parsed field for field, or None if it isn't JSON.

    Args:
        text: A saved or mutated text.

    Returns:
        object: The parsed value, with each object that repeats a key as a
            _RepeatedFields; None for text that isn't JSON.
    """
    try:
        return json.loads(text, object_pairs_hook=_parsed_object)
    except ValueError:
        return None


def _is_number(value):
    """Whether a parsed JSON value is a number; true and false aren't."""
    return isinstance(value, int | float) and not isinstance(value, bool)


def _same_fields(saved, expected):
    """Whether two parsed values hold the same fields, numbers compared by value.

    A whole number equals the real number of the same value (SC-004). A
    boolean equals only a boolean, and NaN equals nothing, so a model that
    loaded a non-finite or wrongly typed value never matches its file.

    Args:
        saved: The parsed ``dumps()`` of the loaded model.
        expected: The parsed mutated file.

    Returns:
        bool: True if every field matches.
    """
    if isinstance(saved, dict) and type(expected) is dict:
        return saved.keys() == expected.keys() and all(
            _same_fields(saved[key], expected[key]) for key in saved
        )
    if isinstance(saved, list) and isinstance(expected, list):
        return len(saved) == len(expected) and all(map(_same_fields, saved, expected))
    if _is_number(saved) and _is_number(expected):
        return float(saved) == float(expected)
    return type(saved) is type(expected) and saved == expected


@functools.cache
def _compile_certificate(name):
    """Load the unmutated saved file once, before any load is timed.

    The time limit doesn't count the one-time compilation of the certificate
    for the file's term count and term order (spec.md, Assumptions).

    Args:
        name: A key of strategies.SAVED_FILE_LOADERS.
    """
    strategies.SAVED_FILE_LOADERS[name].loads(strategies.saved_file_text(name))


def _usable_evaluations(model):
    """The density or log density at the model's own quantiles (spec Terms).

    Args:
        model: A loaded metalog, joint model or scenario.

    Returns:
        np.ndarray: A metalog's density at its quantiles at
            _USABLE_PROBABILITIES; a joint model's or scenario's log density at
            the points whose coordinates are its marginals' quantiles there.
    """
    probabilities = jnp.asarray(_USABLE_PROBABILITIES)
    if not isinstance(model, MetalogCopula | ConditionalMetalogCopula):
        return np.asarray(model.d(model.ppf(probabilities)))
    joint = model if isinstance(model, MetalogCopula) else model.parent
    points = jnp.stack([m.ppf(probabilities) for m in joint.marginals], axis=1)
    return np.asarray(model.logpdf(points))


def _lacks_a_top_level_field(text):
    """Whether the text parses to an object without a metalog's top-level field."""
    parsed = _parsed_fields(text)
    return isinstance(parsed, dict) and not set(
        saved_metalogs.TOP_LEVEL_FIELDS
    ).issubset(parsed)


class SavedFileMutationTest(absltest.TestCase):
    """P-X3: a mutated saved file loads to a usable model or a documented error."""

    def _assert_documented(self, name, text, error):
        """Assert the error is one the loader documents for the text (FR-012).

        Args:
            name: The saved file, a key of strategies.SAVED_FILE_LOADERS.
            text: The mutated text.
            error: What loading it raised.
        """
        message = f"{type(error).__name__}: {error}"
        metalog_loader = name in saved_metalogs.METALOG_LOADERS
        if isinstance(error, KeyError):
            # Only the metalog loaders, and only for a missing top-level field
            self.assertTrue(metalog_loader, msg=message)
            self.assertTrue(_lacks_a_top_level_field(text), msg=message)
        elif isinstance(error, NotImplementedError):
            # Only the joint-model and scenario loaders, for a family they name
            self.assertFalse(metalog_loader, msg=message)
        else:
            # The invalid-file error, or the infeasibility error, which is one
            self.assertIsInstance(error, ValueError, msg=message)

    def _assert_usable(self, name, model, text):
        """Assert the loaded model is usable and holds what the file held.

        Args:
            name: The saved file, a key of strategies.SAVED_FILE_LOADERS.
            model: The loaded model.
            text: The mutated text it was loaded from.
        """
        self.assertFalse(np.isnan(_usable_evaluations(model)).any())
        saved = model.dumps()
        reloaded = strategies.SAVED_FILE_LOADERS[name].loads(saved)
        self.assertEqual(reloaded.dumps(), saved)
        self.assertTrue(
            _same_fields(json.loads(saved), _parsed_fields(text)),
            msg=f"the model saved\n{saved}\nfrom the file\n{text}",
        )

    @FEW
    @given(mutation=strategies.saved_file_mutations())
    @example(
        mutation=SavedFileMutation(
            "metalog", "change_count", ("metalog_params", "num_terms"), 2000
        )
    )
    @example(
        mutation=SavedFileMutation(
            "metalog", "change_count", ("metalog_params", "num_terms"), 4000
        )
    )
    @example(
        mutation=SavedFileMutation(
            "metalog", "change_count", ("metalog_params", "num_terms"), 10**30
        )
    )
    @example(
        mutation=SavedFileMutation(
            "joint_empirical_beta", "change_count", _MARGINAL_TERM_COUNT_PATH, 2000
        )
    )
    @example(
        mutation=SavedFileMutation(
            "joint_empirical_beta", "change_count", _MARGINAL_TERM_COUNT_PATH, 4000
        )
    )
    @example(
        mutation=SavedFileMutation(
            "joint_empirical_beta", "change_count", _MARGINAL_TERM_COUNT_PATH, 10**30
        )
    )
    def test_a_mutated_file_loads_to_a_usable_model_or_a_documented_error(
        self, mutation
    ):
        """Within the time limit, the load returns a usable model or raises."""
        _compile_certificate(mutation.name)
        text = mutation.apply(strategies.saved_file_text(mutation.name))
        loader = strategies.SAVED_FILE_LOADERS[mutation.name]
        start = time.perf_counter()
        try:
            model = loader.loads(text)
        except Exception as error:  # every error is checked below
            self.assertLess(time.perf_counter() - start, _LOAD_TIME_LIMIT_SECONDS)
            self._assert_documented(mutation.name, text, error)
            return
        self.assertLess(time.perf_counter() - start, _LOAD_TIME_LIMIT_SECONDS)
        self._assert_usable(mutation.name, model, text)


# P-X10's models: a metalog, and each family's joint model and scenario
_SAVED_KINDS = ("metalog", "joint", "scenario")
# The ways a save over an existing file fails (FR-014): a model that can't be
# written, a folder without write permission, and a write that fails part-way.
# A save into a missing folder, where no file exists, has its own test.
_SAVE_FAILURES = ("unwritable_model", "read_only_folder", "write_fails")
_FILE_NAME = "model.json"
_LINK_NAME = "link.json"
# A file written the ordinary way beside a save that creates its file: the new
# file must get the same bits, 0o666 less the umask (FR-014a)
_ORDINARY_NAME = "ordinary.json"
# Each keeps the owner's write bit, so writing into the file is allowed and a
# failure comes only from the case drawn
_FILE_MODES = (0o600, 0o640, 0o644, 0o664)
# A folder its owner can read and enter but not write
_READ_ONLY_FOLDER = 0o500
_WRITABLE_FOLDER = 0o700
# What an earlier file at the path held: any bytes, up to this many
_MAX_EXISTING_BYTES = 64


def _saveable_model(kind, family):
    """The fitted metalog, or the family's joint model or scenario.

    Args:
        kind: One of _SAVED_KINDS.
        family: The CopulaFamily of a joint model or scenario.

    Returns:
        The model, which saves.
    """
    if kind == "metalog":
        return saved_metalogs.fitted_metalog()
    return saved_models.SAVED_MODELS[kind](family)


def _unwritable_model(kind, family):
    """A model whose save raises, and the error it raises (FR-014).

    Args:
        kind: One of _SAVED_KINDS.
        family: The CopulaFamily of a joint model or scenario.

    Returns:
        tuple[object, type]: An unfitted metalog and NotFittedError, or a batch
            of two joint models or scenarios and the ValueError of ``dumps``.
    """
    if kind == "metalog":
        return saved_metalogs.fitted_metalog().replace(a=jnp.array([])), NotFittedError
    model = _saveable_model(kind, family)
    return jax.tree.map(lambda leaf: jnp.stack([leaf, leaf]), model), ValueError


def _save_error(model, path, error_type):
    """Save a model, and return the error of the given type the save raised.

    Args:
        model: The model to save.
        path: Where to save it.
        error_type: The exception type to catch.

    Returns:
        BaseException | None: The error, or None if the save returned.
    """
    try:
        model.save(path)
    except error_type as error:
        return error
    return None


@contextlib.contextmanager
def _file_size_limit(limit):
    """Make a write that takes a file past ``limit`` bytes fail, as a full disk does.

    The process's file size limit is lowered, with the signal that the kernel
    sends past it ignored, so the write raises ``OSError`` with ``EFBIG``
    however the save writes. Both are restored on exit.

    Args:
        limit: The largest size, in bytes, any file may grow to.

    Yields:
        None: While the limit holds.
    """
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    previous = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (limit, hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
        signal.signal(signal.SIGXFSZ, previous)


@contextlib.contextmanager
def _read_only(folder):
    """Take the write permission from a folder, and give it back on exit.

    Args:
        folder: The folder.

    Yields:
        None: While the folder is read-only.
    """
    folder.chmod(_READ_ONLY_FOLDER)
    try:
        yield
    finally:
        folder.chmod(_WRITABLE_FOLDER)


class SaveTest(absltest.TestCase):
    """P-X10: a failed save changes nothing; a successful one keeps the file's ways."""

    def _destination_error(self, failure, model, path):
        """Make a save of a writable model fail at its destination.

        Args:
            failure: "read_only_folder" or "write_fails".
            model: A model that saves.
            path: The existing file's path.

        Returns:
            tuple[type, BaseException | None]: The error the save must raise,
                and what it raised.
        """
        if failure == "read_only_folder":
            with _read_only(path.parent):
                # Skipped where the process may write anyway, as a root user may
                assume(not os.access(path.parent, os.W_OK))
                return PermissionError, _save_error(model, path, PermissionError)
        with _file_size_limit(len(model.dumps()) // 2):
            return OSError, _save_error(model, path, OSError)

    @given(
        kind=st.sampled_from(_SAVED_KINDS),
        family=strategies.copula_families(),
        failure=st.sampled_from(_SAVE_FAILURES),
        existing=st.binary(max_size=_MAX_EXISTING_BYTES),
        mode=st.sampled_from(_FILE_MODES),
    )
    def test_a_failed_save_leaves_the_existing_file_unchanged(
        self, kind, family, failure, existing, mode
    ):
        """The earlier file keeps its bytes and no other file appears."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / _FILE_NAME
            path.write_bytes(existing)
            path.chmod(mode)
            if failure == "unwritable_model":
                model, expected = _unwritable_model(kind, family)
                error = _save_error(model, path, expected)
            else:
                expected, error = self._destination_error(
                    failure, _saveable_model(kind, family), path
                )
            self.assertEqual(path.read_bytes(), existing)
            self.assertEqual(os.listdir(folder), [_FILE_NAME])
        self.assertIsInstance(error, expected)
        if failure == "write_fails":
            # The operating system's error, raised unchanged
            self.assertEqual(error.errno, errno.EFBIG)

    @given(kind=st.sampled_from(_SAVED_KINDS), family=strategies.copula_families())
    def test_a_save_to_a_missing_folder_creates_nothing(self, kind, family):
        """The save raises FileNotFoundError and leaves the parent folder empty."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "missing" / _FILE_NAME
            with self.assertRaises(FileNotFoundError):
                _saveable_model(kind, family).save(path)
            self.assertEqual(os.listdir(folder), [])

    @given(
        kind=st.sampled_from(_SAVED_KINDS),
        family=strategies.copula_families(),
        existing=st.binary(max_size=_MAX_EXISTING_BYTES),
        mode=st.sampled_from(_FILE_MODES),
        through_link=st.booleans(),
    )
    def test_a_successful_save_keeps_the_permission_bits_and_the_link(
        self, kind, family, existing, mode, through_link
    ):
        """The file holds the new text, keeps its bits, and a link stays a link."""
        model = _saveable_model(kind, family)
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / _FILE_NAME
            target.write_bytes(existing)
            target.chmod(mode)
            path = Path(folder) / _LINK_NAME if through_link else target
            if through_link:
                path.symlink_to(_FILE_NAME)
            model.save(path)
            self.assertEqual(target.read_text(encoding="utf-8"), model.dumps())
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), mode)
            self.assertEqual(path.is_symlink(), through_link)
            self.assertCountEqual(os.listdir(folder), {_FILE_NAME, path.name})

    @given(kind=st.sampled_from(_SAVED_KINDS), family=strategies.copula_families())
    def test_a_save_that_creates_the_file_gives_it_an_ordinary_writes_bits(
        self, kind, family
    ):
        """A new file gets the bits a file written the ordinary way gets."""
        model = _saveable_model(kind, family)
        with tempfile.TemporaryDirectory() as folder:
            ordinary = Path(folder) / _ORDINARY_NAME
            ordinary.write_bytes(b"")
            path = Path(folder) / _FILE_NAME
            model.save(path)
            self.assertEqual(path.read_text(encoding="utf-8"), model.dumps())
            self.assertEqual(
                stat.S_IMODE(path.stat().st_mode),
                stat.S_IMODE(ordinary.stat().st_mode),
            )
            self.assertCountEqual(os.listdir(folder), {_FILE_NAME, _ORDINARY_NAME})


# P-X14's saved files: one per loader, and one per family for the joint-model
# and scenario loaders
_LOADER_CASES = saved_metalogs.named_cases(name=tuple(strategies.SAVED_FILE_LOADERS))


class PathAndEncodingTest(parameterized.TestCase):
    """P-X14: errors that aren't in the file's text have fixed outcomes."""

    def _path(self):
        """A path in a new temporary folder, which holds nothing yet."""
        folder = self.enter_context(tempfile.TemporaryDirectory())
        return Path(folder) / _FILE_NAME

    @parameterized.named_parameters(_LOADER_CASES)
    def test_a_missing_path_raises_file_not_found_error(self, name):
        """A path that names nothing raises FileNotFoundError."""
        with self.assertRaises(FileNotFoundError):
            strategies.SAVED_FILE_LOADERS[name].load(self._path())

    @parameterized.named_parameters(_LOADER_CASES)
    def test_a_folder_raises_is_a_directory_error(self, name):
        """A path that names a folder raises IsADirectoryError."""
        path = self._path()
        path.mkdir()
        with self.assertRaises(IsADirectoryError):
            strategies.SAVED_FILE_LOADERS[name].load(path)

    @parameterized.named_parameters(_LOADER_CASES)
    def test_an_unreadable_file_raises_permission_error(self, name):
        """A file without read permission raises PermissionError."""
        path = self._path()
        path.write_text(strategies.saved_file_text(name), encoding="utf-8")
        path.chmod(saved_metalogs.UNREADABLE_MODE)
        if os.access(path, os.R_OK):
            self.skipTest("this process may read the file anyway, as a root user may")
        with self.assertRaises(PermissionError):
            strategies.SAVED_FILE_LOADERS[name].load(path)

    @parameterized.named_parameters(_LOADER_CASES)
    def test_a_file_that_is_not_utf8_raises_the_invalid_file_error(self, name):
        """A saved file with a byte that isn't UTF-8 raises the invalid-file error."""
        path = self._path()
        path.write_bytes(saved_metalogs.not_utf8(strategies.saved_file_text(name)))
        saved_metalogs.assert_invalid_file_error(
            self, strategies.SAVED_FILE_LOADERS[name].load, path
        )

    @parameterized.named_parameters(_LOADER_CASES)
    def test_bytes_that_are_not_utf8_raise_the_invalid_file_error(self, name):
        """Bytes with a byte that isn't UTF-8 raise the invalid-file error."""
        saved_metalogs.assert_invalid_file_error(
            self,
            strategies.SAVED_FILE_LOADERS[name].loads,
            saved_metalogs.not_utf8(strategies.saved_file_text(name)),
        )

    @parameterized.named_parameters(
        saved_metalogs.named_cases(
            name=tuple(strategies.SAVED_FILE_LOADERS),
            argument=saved_metalogs.NOT_TEXT_ARGUMENTS,
        )
    )
    def test_an_argument_that_is_not_text_raises_type_error(self, name, argument):
        """An argument that is neither text nor bytes raises TypeError."""
        with self.assertRaises(TypeError):
            strategies.SAVED_FILE_LOADERS[name].loads(argument)


if __name__ == "__main__":
    absltest.main()
