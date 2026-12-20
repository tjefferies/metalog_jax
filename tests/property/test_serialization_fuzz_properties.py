"""Property-based tests of saved files: mutated files, failed saves, path errors.

- P-X3: a valid saved file changed by one mutation of FR-041
  (``strategies.saved_file_mutations``) loads within the time limit, either to
  a usable model whose saved text, parsed, equals the mutated file, parsed, or
  with a documented error of its loader (FR-011 to FR-013a, FR-041, SC-004).

The property names follow contracts/property-catalogue.md, section X, of the
property-contracts spec. A failure shrinks to a minimal counterexample; pin it
with ``@example`` and, if it's a real bug, add a regression test in
tests/unit/base or tests/unit/copula.
"""
# Copyright: Travis Jefferies 2026

import functools
import json
import time

import jax.numpy as jnp
import numpy as np
from absl.testing import absltest
from hypothesis import example, given

from metalog_jax.copula import ConditionalMetalogCopula, MetalogCopula
from tests.property import strategies
from tests.property.copula_helpers import FEW
from tests.property.strategies import SavedFileMutation
from tests.unit.base import saved_metalogs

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


if __name__ == "__main__":
    absltest.main()
