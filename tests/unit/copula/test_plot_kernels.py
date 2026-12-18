# Copyright: Travis Jefferies 2026
"""Tests for the plot kernels in metalog_jax.copula._plot_kernels.

The kernel under test:

- ``empirical_beta_margin(ranks, num_rows, probabilities)`` is the empirical
  beta copula's one-variable cumulative margin of each plotted variable,
  C_j(u) = (1/n) sum_i I_u(R_ij, n + 1 - R_ij), at a vector of grid lines.
  ``ranks`` is the (n_pad, k) float64 matrix of padded average ranks, real rows
  first and 0 in the padded rows, as a fitted model stores them, with only the
  plotted columns. ``num_rows`` is the true row count n. ``probabilities`` is
  the (m,) float64 vector of grid lines on the copula scale. The result is a
  (k, m) float64 array: row j is C_j at the grid lines. A grid step's
  probability is the difference of two neighboring values along a row, and the
  copula-scale density drawn on a diagonal panel is that difference over the
  grid spacing.

n_pad and the number of grid lines are static and the true row count n is
traced, so two row counts in one power-of-two band run through one compiled
function. The reference is the mean over the rows of
``scipy.special.betainc``, from ``tests/unit/copula/reference.py``. The grid
lines are those of a pair panel at the default resolution: the probabilities
that split ``_PlotCurve.WINDOW`` into ``_PlotResolution.RESOLUTION`` equal
steps, ends included.

The kernel module is imported inside a helper, so this module still collects
while the kernel module doesn't exist.
"""

import functools
import importlib
import logging
from collections.abc import Callable
from typing import Any

import jax
import numpy as np
from absl.testing import absltest, parameterized
from scipy import stats

from metalog_jax.copula._ranks import pad_rows, padded_row_count
from metalog_jax.copula.enums import _PlotCurve, _PlotResolution
from tests.unit.copula import reference

# The margin is a mean over the rows of I_u(R, n + 1 - R). The copula's rank
# lattice gives each of those within a relative 1e-10 of scipy's betainc, and
# none is above 1, so each is within an absolute 1e-10 and so is their mean.
# A wrong beta parameter, a padded row counted as a real one or a division by
# n_pad in place of n moves the margin by far more.
_MARGIN_ATOL = 1e-10

# A grid step's probability is the difference of the margin at two neighboring
# grid lines, each within an absolute 1e-10 of the reference, so the
# difference is within 2e-10 of the reference's difference.
_STEP_ATOL = 2e-10

_SEED = 20261218
_NUM_COLUMNS = 2

# Rounding standard normal data to multiples of 1/4 leaves about 30 distinct
# values per column, so every row count here has ties, and half ranks.
_TIE_GRID = 4.0

# The smallest, a middle and the design-scale row count.
_ROW_COUNTS = (50, 5_000, 100_000)

# Two row counts in the power-of-two band that pads to 8,192 rows.
_BAND_ROW_COUNTS = (5_000, 6_000)

_COMPILE_MESSAGE = "Compiling "


def _margin_kernel() -> Callable[..., Any]:
    """Return the margin kernel, importing its module on first use.

    Returns:
        Callable[..., Any]: ``_plot_kernels.empirical_beta_margin``.
    """
    module = importlib.import_module("metalog_jax.copula._plot_kernels")
    return module.empirical_beta_margin


def _grid_lines() -> np.ndarray:
    """The grid lines of a pair panel at the default resolution.

    Returns:
        np.ndarray: The (G + 1,) float64 probabilities that split the plotted
        window into G equal steps, both ends included.
    """
    low, high = _PlotCurve.WINDOW.value
    resolution = _PlotResolution.RESOLUTION.value
    return low + np.arange(resolution + 1) * (high - low) / resolution


@functools.cache
def _ranks(num_rows: int, ties: bool) -> np.ndarray:
    """Average ranks of fixed data with two correlated columns, unpadded.

    Args:
        num_rows: The number of rows n.
        ties: Whether to round the data so that it has ties.

    Returns:
        np.ndarray: scipy's average ranks, column by column, (n, 2).
    """
    rng = np.random.default_rng(_SEED)
    shared = rng.standard_normal((num_rows, 1))
    data = 0.6 * shared + 0.8 * rng.standard_normal((num_rows, _NUM_COLUMNS))
    if ties:
        data = np.round(data * _TIE_GRID) / _TIE_GRID
    return stats.rankdata(data, axis=0)


@functools.cache
def _reference_margin(num_rows: int, ties: bool) -> np.ndarray:
    """The reference margin at the grid lines, laid out as the kernel's.

    Args:
        num_rows: The number of rows n.
        ties: Whether the data has ties.

    Returns:
        np.ndarray: (k, G + 1): row j is variable j's margin at the grid lines.
    """
    ranks = _ranks(num_rows, ties)
    return reference.empirical_beta_margin_cdf(ranks, _grid_lines()).T


def _padded_ranks(num_rows: int, ties: bool) -> jax.Array:
    """The ranks padded as a fitted model stores them.

    Args:
        num_rows: The number of rows n.
        ties: Whether the data has ties.

    Returns:
        jax.Array: (n_pad, k) float64 ranks, real rows first, 0 in the padded
        rows.
    """
    return pad_rows(_ranks(num_rows, ties), padded_row_count(num_rows))[0]


def _margin(num_rows: int, ties: bool) -> np.ndarray:
    """The kernel's margin at the grid lines.

    Args:
        num_rows: The number of rows n.
        ties: Whether the data has ties.

    Returns:
        np.ndarray: The kernel's result as a NumPy array.
    """
    margin = _margin_kernel()(_padded_ranks(num_rows, ties), num_rows, _grid_lines())
    return np.asarray(margin)


def _reference_cases() -> list[tuple[str, int, bool]]:
    """Every row count, with and without ties.

    Returns:
        list[tuple[str, int, bool]]: (name, num_rows, ties) named parameters.
    """
    return [
        (f"n{num_rows}_{'tied' if ties else 'tie_free'}", num_rows, ties)
        for num_rows in _ROW_COUNTS
        for ties in (False, True)
    ]


class EmpiricalBetaMarginTest(parameterized.TestCase):
    """The empirical beta copula's one-variable margin at the grid lines."""

    @parameterized.named_parameters(*_reference_cases())
    def test_margin_matches_reference(self, num_rows: int, ties: bool) -> None:
        """Each variable's margin at each grid line matches the row-by-row mean."""
        expected = _reference_margin(num_rows, ties)
        actual = _margin(num_rows, ties)
        # Only the tied fixtures exercise half ranks.
        self.assertEqual(bool(np.any(_ranks(num_rows, ties) % 1 == 0.5)), ties)
        self.assertEqual(actual.dtype, np.float64)
        self.assertEqual(actual.shape, expected.shape)
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=_MARGIN_ATOL)

    @parameterized.named_parameters(*_reference_cases())
    def test_step_probabilities_match_reference(
        self, num_rows: int, ties: bool
    ) -> None:
        """Each grid step's probability matches the reference's difference."""
        expected = np.diff(_reference_margin(num_rows, ties), axis=1)
        actual = np.diff(_margin(num_rows, ties), axis=1)
        self.assertEqual(actual.shape[1], _PlotResolution.RESOLUTION.value)
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=_STEP_ATOL)

    def test_row_counts_in_one_band_share_one_compilation(self) -> None:
        """A second row count in a power-of-two band compiles nothing new."""
        first, same_band = _BAND_ROW_COUNTS
        self.assertEqual(padded_row_count(first), padded_row_count(same_band))
        kernel = _margin_kernel()
        lines = _grid_lines()
        inputs = (
            (_padded_ranks(first, ties=False), first),
            (_padded_ranks(first, ties=True), first),
            (_padded_ranks(same_band, ties=False), same_band),
        )
        messages: list[str] = []
        handler = logging.Handler()
        handler.emit = lambda record: messages.append(record.getMessage())
        logger = logging.getLogger("jax")
        logger.addHandler(handler)
        self.addCleanup(logger.removeHandler, handler)

        kernel(*inputs[0], lines)
        with jax.log_compiles():
            for ranks, num_rows in inputs[1:]:
                kernel(ranks, num_rows, lines)

        compiled = [m for m in messages if m.startswith(_COMPILE_MESSAGE)]
        self.assertEqual(compiled, [])


if __name__ == "__main__":
    absltest.main()
