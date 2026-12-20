# Copyright: Travis Jefferies 2026
"""The time limit for loading a joint-model file (SC-004; FR-011b).

One load of a file of at most 1 MB that holds at most 100 marginals ends
within 5 seconds, with a model or with an error, not counting the one-time
compilation of the certificate for its term count and term order (spec.md,
Assumptions). The file here is the largest the limit covers: an empirical
beta joint model of 100 marginals, each the same 30-term metalog under its
own variable ID, with as many valid rank rows as keep the file within 1 MB.

The marginal is a logistic distribution, the first two coefficients 0 and 1,
padded with zeros to 30 terms, which the certificate accepts in both term
orders; each order is tested, after an earlier load has compiled the
certificate for it. The same file with one malformed field, its last rank,
is refused with the invalid-file error within the limit, before any marginal
is certified (research.md R17).
"""

import json
import tempfile
import time
from pathlib import Path

import jax.numpy as jnp
from absl.testing import absltest, parameterized

from metalog_jax.copula import CopulaFamily, MetalogCopula
from metalog_jax.feasibility import TermOrder
from metalog_jax.metalog import Metalog
from tests.unit.base import saved_metalogs
from tests.unit.copula import saved_models

# The spec's time limit for one load, in seconds
_LOAD_TIME_LIMIT_SECONDS = 5.0
# The largest file and the most marginals the time limit covers
_MAX_FILE_BYTES = 1_000_000
_NUM_MARGINALS = 100
# The term limit, and a logistic metalog's coefficients before the zeros
_NUM_TERMS = 30
_LOGISTIC_COEFFICIENTS = (0.0, 1.0)
# A rank row count the search for the largest file starts above
_MAX_RANK_ROWS = 10_000
# What the malformed file holds in place of its last rank: text, not a number
_MALFORMED_RANK = "1.0"
_FILE_NAME = "model.json"


def _marginal_entry(term_order):
    """The saved entry of the 30-term logistic metalog, in a term order.

    Args:
        term_order: The TermOrder of its coefficients.

    Returns:
        dict: The entry a joint-model file holds for the marginal.
    """
    padding = (0.0,) * (_NUM_TERMS - len(_LOGISTIC_COEFFICIENTS))
    metalog = Metalog(
        metalog_params=saved_metalogs.METALOG_PARAMS.replace(
            num_terms=_NUM_TERMS, term_order=term_order
        ),
        a=jnp.asarray(_LOGISTIC_COEFFICIENTS + padding),
    )
    return {"type": type(metalog).__name__, "model": json.loads(metalog.dumps())}


def _joint_document(term_order, num_rows):
    """A parsed empirical beta joint-model file of _NUM_MARGINALS marginals.

    The envelope comes from the shared saved model's file; every marginal is
    the logistic metalog, and the variable IDs are 0 to 99. Column j's rank
    in row i is (i + j) mod n + 1, so each column holds the ranks 1 to n
    once, as a fit to data without ties writes them.

    Args:
        term_order: The TermOrder of the marginals' coefficients.
        num_rows: The number of rank rows, n.

    Returns:
        dict: The parsed file.
    """
    document = json.loads(saved_models.saved_text(CopulaFamily.EMPIRICAL_BETA, "joint"))
    document["variable_ids"] = list(range(_NUM_MARGINALS))
    document["marginals"] = [_marginal_entry(term_order)] * _NUM_MARGINALS
    document["parameters"] = {
        "num_rows": num_rows,
        "ranks": [
            [float((row + column) % num_rows + 1) for column in range(_NUM_MARGINALS)]
            for row in range(num_rows)
        ],
        "row_stream_id": _NUM_MARGINALS,
    }
    return document


def _largest_document(term_order):
    """The joint-model file with the most rank rows that keep it within 1 MB.

    Args:
        term_order: The TermOrder of the marginals' coefficients.

    Returns:
        dict: The parsed file, whose JSON is at most _MAX_FILE_BYTES long.
    """
    low, high = 1, _MAX_RANK_ROWS
    while low < high:
        middle = (low + high + 1) // 2
        size = len(json.dumps(_joint_document(term_order, middle)))
        low, high = (middle, high) if size <= _MAX_FILE_BYTES else (low, middle - 1)
    return _joint_document(term_order, low)


def _malformed(document):
    """The file with its last rank written as text, in a copy.

    Args:
        document: A parsed joint-model file.

    Returns:
        dict: The copy, which the loader refuses.
    """
    malformed = json.loads(json.dumps(document))
    malformed["parameters"]["ranks"][-1][-1] = _MALFORMED_RANK
    return malformed


class LoadTimeTest(parameterized.TestCase):
    """A file of 100 marginals and nearly 1 MB loads or is refused in time."""

    def _path(self, document):
        """Write a parsed file as JSON to a new temporary folder.

        Args:
            document: The parsed file.

        Returns:
            Path: The file's path.
        """
        path = Path(self.enter_context(tempfile.TemporaryDirectory())) / _FILE_NAME
        path.write_text(json.dumps(document), encoding="utf-8")
        return path

    @parameterized.named_parameters(saved_metalogs.named_cases(term_order=TermOrder))
    def test_the_file_is_as_large_as_the_limit_covers(self, term_order):
        """The file holds 100 marginals and is within 1 MB, but only just."""
        document = _largest_document(term_order)
        self.assertLen(document["marginals"], _NUM_MARGINALS)
        self.assertLessEqual(len(json.dumps(document)), _MAX_FILE_BYTES)
        one_row_more = _joint_document(
            term_order, document["parameters"]["num_rows"] + 1
        )
        self.assertGreater(len(json.dumps(one_row_more)), _MAX_FILE_BYTES)

    @parameterized.named_parameters(saved_metalogs.named_cases(term_order=TermOrder))
    def test_a_valid_file_loads_within_the_limit(self, term_order):
        """After a load has compiled the certificate, the next load is in time."""
        path = self._path(_largest_document(term_order))
        MetalogCopula.load(path)
        start = time.perf_counter()
        model = MetalogCopula.load(path)
        elapsed = time.perf_counter() - start
        self.assertLess(elapsed, _LOAD_TIME_LIMIT_SECONDS)
        self.assertEqual(model.dim, _NUM_MARGINALS)
        self.assertEqual(model.marginals[0].term_order, term_order)

    @parameterized.named_parameters(saved_metalogs.named_cases(term_order=TermOrder))
    def test_a_malformed_file_is_refused_within_the_limit(self, term_order):
        """One malformed field is the invalid-file error, in time, compiled or not."""
        path = self._path(_malformed(_largest_document(term_order)))
        start = time.perf_counter()
        saved_metalogs.assert_invalid_file_error(self, MetalogCopula.load, path)
        self.assertLess(time.perf_counter() - start, _LOAD_TIME_LIMIT_SECONDS)


if __name__ == "__main__":
    absltest.main()
