# Copyright: Travis Jefferies 2026
"""Tests for the private rank helpers in metalog_jax.copula._ranks.

The helpers turn a data matrix into what both copula families fit from
(research.md R4 and R5):

- ``padded_row_count(num_rows)`` is the static padded row count n_pad: the next
  power of two at or above max(n, ``_RankPadding.MIN_ROWS``).
- ``pad_rows(data, num_padded_rows)`` pads an (n, d) matrix to (n_pad, d), real
  rows first, and returns it with a boolean row mask.
- ``average_ranks(padded, num_rows)`` gives each column's average ranks over
  the real rows, with 0 in the padded rows.
- ``kendall_tau_b(padded, num_rows)`` gives the (d, d) matrix of exact Kendall
  tau-b over the real rows, symmetric with a unit diagonal.

n_pad is static, and the true row count n is traced, so two row counts in one
power-of-two band run through one compiled function. Ranks are checked against
``scipy.stats.rankdata(method="average")``, and tau-b against
``scipy.stats.kendalltau(variant="b")``, on fixed seeded data.
"""

import itertools
import logging

import jax
import numpy as np
from absl.testing import absltest, parameterized
from scipy import stats

from metalog_jax.copula._ranks import (
    average_ranks,
    kendall_tau_b,
    pad_rows,
    padded_row_count,
)
from metalog_jax.copula.enums import _RankPadding

# Tau-b is (n_c - n_d) / sqrt((n_0 - n_1)(n_0 - n_2)). Every count is an exact
# integer in float64 (n_0 is about 5e9 even at n = 1e5, far below 2**53), so
# only the final square root, product and division round, both here and in
# scipy, which takes the same formula in a different order. That is a few ulps
# (about 1e-15 relative); an independent O(n^2) count agrees with scipy within
# 5e-16 on these data. 1e-13 leaves a wide margin and still catches any wrong
# count, which moves tau-b by at least 1 / n_0, about 1e-4 here.
_TAU_RTOL = 1e-13

_SEED = 20261210
_NUM_COLUMNS = 4


def _correlated_normals(rng, num_rows):
    """Continuous data, so no ties, with a different correlation in each pair."""
    correlation = np.array(
        [
            [1.0, 0.6, -0.3, 0.1],
            [0.6, 1.0, 0.2, -0.2],
            [-0.3, 0.2, 1.0, 0.4],
            [0.1, -0.2, 0.4, 1.0],
        ]
    )
    cholesky = np.linalg.cholesky(correlation)
    return rng.standard_normal((num_rows, _NUM_COLUMNS)) @ cholesky.T


def _heavily_tied(rng, num_rows):
    """Correlated data rounded onto a few levels, so most pairs tie in x, y or both.

    Each column keeps at least two levels, because a constant column has no
    tau-b.
    """
    levels = np.array([2.0, 3.0, 4.0, 2.0])
    return np.floor(levels * stats.norm.cdf(_correlated_normals(rng, num_rows)))


# Each case: the data's kind and its row count. 128 is a power of two above
# _RankPadding.MIN_ROWS in its initial value, 64, so it fills its band; 100 and
# 37 leave padded rows.
_DATA_CASES = (
    {"testcase_name": "untied", "kind": _correlated_normals, "num_rows": 128},
    {"testcase_name": "heavily_tied", "kind": _heavily_tied, "num_rows": 128},
    {"testcase_name": "padded", "kind": _correlated_normals, "num_rows": 100},
    {"testcase_name": "padded_heavily_tied", "kind": _heavily_tied, "num_rows": 37},
)


def _data(kind, num_rows):
    """The case's fixed data, the same on every run."""
    return kind(np.random.default_rng(_SEED), num_rows)


def _scipy_tau_b(data):
    """The (d, d) tau-b matrix from scipy, one column pair at a time."""
    num_columns = data.shape[1]
    tau = np.eye(num_columns)
    for i, j in itertools.combinations(range(num_columns), 2):
        tau[i, j] = tau[j, i] = stats.kendalltau(
            data[:, i], data[:, j], variant="b"
        ).statistic
    return tau


class PaddedRowCountTest(parameterized.TestCase):
    """The padded row count is the next power of two at or above the minimum."""

    @parameterized.named_parameters(
        ("one_row", lambda m: 1, lambda m: m),
        ("just_below_minimum", lambda m: m - 1, lambda m: m),
        ("at_minimum", lambda m: m, lambda m: m),
        ("just_above_minimum", lambda m: m + 1, lambda m: 2 * m),
        ("at_twice_minimum", lambda m: 2 * m, lambda m: 2 * m),
        ("just_above_twice_minimum", lambda m: 2 * m + 1, lambda m: 4 * m),
        ("three_times_minimum", lambda m: 3 * m, lambda m: 4 * m),
    )
    def test_padded_row_count(self, num_rows, expected):
        """Row counts are rounded up to a power of two, never below MIN_ROWS."""
        minimum = _RankPadding.MIN_ROWS.value

        self.assertEqual(padded_row_count(num_rows(minimum)), expected(minimum))

    def test_minimum_is_a_power_of_two(self):
        """The minimum is itself a band, so padding never rounds past it."""
        minimum = _RankPadding.MIN_ROWS.value

        self.assertEqual(minimum & (minimum - 1), 0)


class PadRowsTest(parameterized.TestCase):
    """Padding keeps the real rows first and marks them in the mask."""

    @parameterized.named_parameters(*_DATA_CASES)
    def test_real_rows_come_first(self, kind, num_rows):
        """The padded matrix starts with the data, unchanged and in order."""
        data = _data(kind, num_rows)
        num_padded_rows = padded_row_count(num_rows)

        padded, _ = pad_rows(data, num_padded_rows)

        self.assertEqual(padded.shape, (num_padded_rows, _NUM_COLUMNS))
        np.testing.assert_array_equal(np.asarray(padded)[:num_rows], data)

    @parameterized.named_parameters(*_DATA_CASES)
    def test_mask_marks_the_real_rows(self, kind, num_rows):
        """The mask is True for the first n rows and False for the padded rows."""
        data = _data(kind, num_rows)
        num_padded_rows = padded_row_count(num_rows)

        _, mask = pad_rows(data, num_padded_rows)

        expected = np.arange(num_padded_rows) < num_rows
        self.assertEqual(np.asarray(mask).dtype, np.bool_)
        np.testing.assert_array_equal(mask, expected)


class AverageRanksTest(parameterized.TestCase):
    """Average ranks over the real rows, identical to scipy's."""

    @parameterized.named_parameters(*_DATA_CASES)
    def test_ranks_are_identical_to_scipy(self, kind, num_rows):
        """Real rows hold scipy's average ranks; ties share the mean of their ranks.

        Average ranks are multiples of 1/2 below 2**52, so they are exact in
        float64 and bit equality is the right check.
        """
        data = _data(kind, num_rows)
        padded, _ = pad_rows(data, padded_row_count(num_rows))

        ranks = np.asarray(average_ranks(padded, num_rows))

        expected = stats.rankdata(data, method="average", axis=0)
        np.testing.assert_array_equal(ranks[:num_rows], expected)

    @parameterized.named_parameters(*_DATA_CASES)
    def test_padded_rows_have_rank_zero(self, kind, num_rows):
        """Padded rows take no rank, so they can't shift the real rows' ranks."""
        data = _data(kind, num_rows)
        padded, _ = pad_rows(data, padded_row_count(num_rows))

        ranks = np.asarray(average_ranks(padded, num_rows))

        np.testing.assert_array_equal(ranks[num_rows:], 0.0)

    def test_heavy_ties_give_half_ranks(self):
        """The tied case does exercise ties: some ranks fall on a half."""
        data = _data(_heavily_tied, 128)
        padded, _ = pad_rows(data, padded_row_count(128))

        ranks = np.asarray(average_ranks(padded, 128))

        self.assertTrue(np.any(ranks != np.floor(ranks)))


class KendallTauBTest(parameterized.TestCase):
    """Exact tau-b over the real rows, for every pair of columns."""

    @parameterized.named_parameters(*_DATA_CASES)
    def test_tau_b_matches_scipy_for_every_pair(self, kind, num_rows):
        """Each of the d(d-1)/2 pairs matches scipy's tau-b."""
        data = _data(kind, num_rows)
        padded, _ = pad_rows(data, padded_row_count(num_rows))

        tau = np.asarray(kendall_tau_b(padded, num_rows))

        expected = _scipy_tau_b(data)
        self.assertEqual(tau.shape, (_NUM_COLUMNS, _NUM_COLUMNS))
        for i, j in itertools.combinations(range(_NUM_COLUMNS), 2):
            with self.subTest(pair=(i, j)):
                np.testing.assert_allclose(
                    tau[i, j], expected[i, j], rtol=_TAU_RTOL, atol=0.0
                )

    @parameterized.named_parameters(*_DATA_CASES)
    def test_tau_b_matrix_is_symmetric_with_unit_diagonal(self, kind, num_rows):
        """tau-b(x, y) is tau-b(y, x), and a column against itself is 1."""
        data = _data(kind, num_rows)
        padded, _ = pad_rows(data, padded_row_count(num_rows))

        tau = np.asarray(kendall_tau_b(padded, num_rows))

        np.testing.assert_array_equal(tau, tau.T)
        np.testing.assert_array_equal(np.diag(tau), 1.0)


class TracedRowCountTest(absltest.TestCase):
    """Two row counts in one power-of-two band share one compiled function."""

    def test_one_band_compiles_once(self):
        """With n traced, a second row count in the band compiles nothing new.

        Both results are still right for their own row count, so the traced n
        is the one each call used.
        """
        small, large = 100, 120
        num_padded_rows = padded_row_count(small)
        self.assertEqual(padded_row_count(large), num_padded_rows)
        rank_and_tau = jax.jit(
            lambda padded, num_rows: (
                average_ranks(padded, num_rows),
                kendall_tau_b(padded, num_rows),
            )
        )

        for num_rows in (small, large):
            with self.subTest(num_rows=num_rows):
                data = _data(_heavily_tied, num_rows)
                padded, _ = pad_rows(data, num_padded_rows)

                ranks, tau = rank_and_tau(padded, num_rows)

                np.testing.assert_array_equal(
                    np.asarray(ranks)[:num_rows],
                    stats.rankdata(data, method="average", axis=0),
                )
                np.testing.assert_allclose(
                    tau, _scipy_tau_b(data), rtol=_TAU_RTOL, atol=0.0
                )
        self.assertEqual(rank_and_tau._cache_size(), 1)


class EagerCompilationTest(absltest.TestCase):
    """Eager calls of the rank kernels reuse what a first call compiled."""

    def test_eager_calls_in_one_band_compile_once(self):
        """After one eager call, new values and a new n in the band compile nothing."""
        first, same_band = 100, 120
        num_padded_rows = padded_row_count(first)
        self.assertEqual(padded_row_count(same_band), num_padded_rows)

        def padded_data(kind, num_rows):
            return pad_rows(_data(kind, num_rows), num_padded_rows)[0]

        inputs = (
            (padded_data(_correlated_normals, first), first),
            (padded_data(_heavily_tied, first), first),
            (padded_data(_correlated_normals, same_band), same_band),
        )
        messages = []
        handler = logging.Handler()
        handler.emit = lambda record: messages.append(record.getMessage())
        logger = logging.getLogger("jax")
        logger.addHandler(handler)
        self.addCleanup(logger.removeHandler, handler)

        average_ranks(*inputs[0])
        kendall_tau_b(*inputs[0])
        with jax.log_compiles():
            for padded, num_rows in inputs[1:]:
                average_ranks(padded, num_rows)
                kendall_tau_b(padded, num_rows)

        compiled = [m for m in messages if m.startswith("Compiling ")]
        self.assertEqual(compiled, [])


if __name__ == "__main__":
    absltest.main()
