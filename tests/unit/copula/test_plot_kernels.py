# Copyright: Travis Jefferies 2026
"""Tests for the plot kernels in metalog_jax.copula._plot_kernels and _bivariate_t.

The kernels under test:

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
- ``empirical_beta_pair_grid(ranks, num_rows, probabilities, *, row_tile=...)``
  takes the same three arguments and returns every pair of plotted variables'
  margin on the product of the grid lines, as an object with four float64
  array attributes. With F_ri the CDF of Beta(R_ri, n + 1 - R_ri):

  - ``cumulative``, (k, k, m, m): entry [i, j, a, b] is
    (1/n) sum_r F_ri(u_a) F_rj(u_b), the probability that variable i is at or
    below grid line a and variable j at or below grid line b.
  - ``survival``, (k, k, m, m): (1/n) sum_r (1 - F_ri(u_a)) (1 - F_rj(u_b)),
    the probability that both exceed their grid lines.
  - ``cell_probability``, (k, k, m - 1, m - 1): entry [i, j, a, b] is the
    probability of the cell between grid lines a and a + 1 of variable i and b
    and b + 1 of variable j: the second difference of ``cumulative``, floored
    at 0.
  - ``margin``, (k, m): what ``empirical_beta_margin`` returns.

  Entry [i, i] is a variable paired with itself, not its margin. The keyword
  ``row_tile`` is the static number of rows the kernel sums at a time,
  ``_PlotKernel.ROW_TILE`` unless given; at or above n_pad it makes the kernel
  sum every row in one tile.

- ``bivariate_t_grid(rho, df, probabilities, *, nodes=...)`` is one pair
  margin of a Student-t copula on the product of the grid lines: the bivariate
  t copula C with the pair's correlation ``rho`` and the model's degrees of
  freedom ``df``, both float64 scalars. ``probabilities`` is the (m,) vector of
  grid lines. The result is an object with three float64 array attributes:

  - ``cumulative``, (m, m): entry [a, b] is C(u_a, u_b), the probability that
    the first variable is at or below grid line a and the second at or below
    grid line b.
  - ``survival``, (m, m): entry [a, b] is C(1 - u_a, 1 - u_b), the probability
    that both exceed their grid lines.
  - ``cell_probability``, (m - 1, m - 1): the second difference of
    ``cumulative``, floored at 0.

  The keyword ``nodes`` is the static number of quadrature nodes on each
  segment between neighboring grid lines, ``_PlotKernel.BVT_NODES`` unless
  given. The number of grid lines and ``nodes`` are static; ``rho``, ``df`` and
  the grid lines' values are traced, so every pair of every model shares one
  compiled function per resolution.

- ``student_t_dependence(correlation, variables)`` is Kendall's tau of every
  pair of the chosen variables of a Student-t copula: (2/pi) arcsin(rho), with
  rho the pair's entry of ``correlation``, the model's whole (d, d) float64
  correlation matrix. ``variables`` is a tuple of k distinct column indexes.
  The result is a (k, k) float64 array whose entry [a, b] belongs to
  variables[a] and variables[b]: exactly symmetric, with a diagonal of
  exactly 1.
- ``empirical_beta_dependence(ranks, num_rows, variables)`` is Kendall's tau-b
  of every pair of the chosen columns of an empirical beta copula's ranks.
  ``ranks`` is the model's whole (n_pad, d) float64 matrix of padded average
  ranks, ``num_rows`` the true row count n and ``variables`` a tuple of k
  distinct column indexes. The result is laid out as
  ``student_t_dependence``'s: (k, k) float64, exactly symmetric, with a
  diagonal of exactly 1.

For the empirical beta kernels n_pad, the number of plotted variables and the
number of grid lines are static and the true row count n is traced, so two row
counts in one power-of-two band run through one compiled function. Their
references are the row-by-row means of ``scipy.special.betainc`` and
``betaincc``. The bivariate t grid's references are the Dunnett-Sobel closed
form at an integer ``df`` and ``scipy.integrate.dblquad`` of the pair's density
at any ``df`` of at least 1. The dependence values' references are
(2/pi) arcsin(rho) in NumPy and ``scipy.stats.kendalltau``, one pair of
columns at a time. All are in ``tests/unit/copula/reference.py``. The
grid lines are those of a pair panel at the default resolution, unless a test
says otherwise: the probabilities that split ``_PlotCurve.WINDOW`` into
``_PlotResolution.RESOLUTION`` equal steps, ends included.

The kernel module is imported inside a helper, so this module still collects
while the kernel module doesn't exist.
"""

import functools
import importlib
import itertools
import logging
from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from scipy import stats

from metalog_jax.base import MetalogBoundedness, MetalogFitMethod, MetalogParameters
from metalog_jax.copula._ranks import pad_rows, padded_row_count
from metalog_jax.copula.base import MetalogCopula
from metalog_jax.copula.enums import (
    DegreesOfFreedomMethod,
    _PlotCurve,
    _PlotKernel,
    _PlotResolution,
)
from metalog_jax.copula.fit import fit_copula
from metalog_jax.copula.student_t import StudentTMetalogCopula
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

# A pair value is a mean over the rows of a product of two beta CDFs, or of two
# of their complements. The rank lattice gives each factor within a relative
# 1e-10 of scipy's, so a product is within a relative 2e-10 and, at worst, a
# pair value within an absolute 2e-10: above this tolerance. The tolerance
# therefore rests on the lattice's errors being smaller than their bound, which
# is why the largest error measured over every case of
# ``_pair_cases`` is recorded here.
#
# LARGEST MEASURED ERROR (absolute, against the row-by-row reference):
#     cumulative: 1.68e-12, at n = 100,000 with ties, 4 variables, negative
#                 dependence: a variable paired with itself at the grid line
#                 0.4064375, where the value is 0.449
#     survival:   1.62e-12, at n = 100,000 with ties, 4 variables,
#                 independence: a variable paired with itself at the grid line
#                 0.5935625, where the value is 0.450
_PAIR_ATOL = 1e-10

# In the upper tail a joint exceedance probability is far below 1, and
# 1 - F_i - F_j + F_ij would leave it with the rounding error of numbers near
# 1: an absolute 1e-16, a relative error of 1e-6 or worse for the values of the
# negatively dependent cases. Each complement comes from the lattice within a
# relative 1e-10, so a product of two, and a mean of such products, is within a
# relative 2e-10.
_UPPER_TAIL_RTOL = 2e-10

# What the rank lattice drops outside its window is below 1e-30 a factor, so
# an exceedance probability this small is compared absolutely.
_UPPER_TAIL_ATOL = 1e-28

# The grid lines at or above 0.9: the upper tail of both variables.
_UPPER_TAIL_START = 0.9

# A cell's probability combines four cumulative values, each within an absolute
# 2e-10 of the reference at worst, so it is within 8e-10: inside 1e-8. The
# floor at 0 moves a cell by no more than that.
_CELL_ATOL = 1e-8

# A panel's cells telescope to its cumulative values at the window's four
# corners, so the two differ by rounding and by what the floor at 0 removed,
# far inside 1e-6. A cell dropped or counted twice moves the sum by about
# 1e-3, a cell's typical probability.
_CELL_SUM_ATOL = 1e-6

# Two orders of the same handful of additions of numbers no larger than 1
# differ by a few units of 1e-16. 1e-14 allows that and nothing else.
_ROUNDING_ATOL = 1e-14

# Summing the rows in one tile or in several changes only the order of the
# additions of a mean of numbers no larger than 1: about 1e-16. 1e-13 allows
# that; a row dropped, masked wrongly or counted twice at a tile's edge moves
# a value by about 1/n, 2e-4 here.
_TILE_ATOL = 1e-13

# Neighboring values along a grid axis may step the wrong way by the absolute
# tolerance of the values themselves, 1e-10, and no more.
_MONOTONE_ATOL = 1e-10

_PAIR_COLUMN_COUNTS = (2, 4)

# The correlation of the data's first two columns: independent columns, a
# strong positive and a moderate negative dependence.
_DEPENDENCES = (("independent", 0.0), ("positive", 0.8), ("negative", -0.6))

# The fitted model the pair grid is checked against: 4 columns and 300 rows.
_MODEL_ROW_COUNT = 300
_MODEL_IDS = (101, 205, 330, 412)
_MODEL_SUPPORT = (-10.0, 10.0)
# A value above every marginal's support, where its CDF is 1.
_ABOVE_SUPPORT = 11.0

# A second window of grid lines, with as many lines as the first.
_OTHER_WINDOW = (0.01, 0.99)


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


class _PairCase(NamedTuple):
    """One dataset the pair grid is checked on.

    Attributes:
        num_columns: The number of columns d, all of them plotted.
        dependence: The correlation of the first two columns.
        num_rows: The number of rows n.
        ties: Whether the data is rounded so that it has ties.
    """

    num_columns: int
    dependence: float
    num_rows: int
    ties: bool


class _PairGrid(NamedTuple):
    """The pair-grid kernel's result as NumPy arrays.

    Attributes:
        cumulative: (k, k, m, m) cumulative probabilities.
        survival: (k, k, m, m) joint exceedance probabilities.
        cell_probability: (k, k, m - 1, m - 1) cell probabilities.
        margin: (k, m) one-variable cumulative margins.
    """

    cumulative: np.ndarray
    survival: np.ndarray
    cell_probability: np.ndarray
    margin: np.ndarray


def _pair_grid_kernel() -> Callable[..., Any]:
    """Return the pair-grid kernel, importing its module on first use.

    Returns:
        Callable[..., Any]: ``_plot_kernels.empirical_beta_pair_grid``.
    """
    module = importlib.import_module("metalog_jax.copula._plot_kernels")
    return module.empirical_beta_pair_grid


def _as_numpy(result: Any) -> _PairGrid:
    """Read the four arrays of a kernel result by their attribute names.

    Args:
        result: What the pair-grid kernel returned.

    Returns:
        _PairGrid: The arrays as NumPy arrays.
    """
    return _PairGrid(
        np.asarray(result.cumulative),
        np.asarray(result.survival),
        np.asarray(result.cell_probability),
        np.asarray(result.margin),
    )


@functools.cache
def _pair_data(case: _PairCase) -> np.ndarray:
    """Fixed data whose columns share one factor.

    Column j is sign_j sqrt(|rho|) z + sqrt(1 - |rho|) e_j with z and the e_j
    independent standard normals and rho the case's dependence. Every sign is
    +1 when rho is positive. When it is negative the signs alternate, so
    columns 0 and 1 have correlation rho and columns 0 and 2 have -rho.

    Args:
        case: The dataset's shape, dependence and whether it has ties.

    Returns:
        np.ndarray: The (n, d) data.
    """
    rng = np.random.default_rng(_SEED)
    shared = rng.standard_normal((case.num_rows, 1))
    noise = rng.standard_normal((case.num_rows, case.num_columns))
    odd_column = np.arange(case.num_columns) % 2 == 1
    signs = np.where(odd_column & (case.dependence < 0.0), -1.0, 1.0)
    strength = abs(case.dependence)
    data = signs * np.sqrt(strength) * shared + np.sqrt(1.0 - strength) * noise
    if case.ties:
        data = np.round(data * _TIE_GRID) / _TIE_GRID
    return data


@functools.cache
def _pair_ranks(case: _PairCase) -> np.ndarray:
    """Average ranks of a case's data, unpadded.

    Args:
        case: The dataset.

    Returns:
        np.ndarray: scipy's average ranks, column by column, (n, d).
    """
    return stats.rankdata(_pair_data(case), axis=0)


def _pad(ranks: np.ndarray) -> jax.Array:
    """Pad ranks as a fitted model stores them.

    Args:
        ranks: The (n, k) average ranks.

    Returns:
        jax.Array: (n_pad, k) float64 ranks, real rows first, 0 in the padded
        rows.
    """
    return pad_rows(ranks, padded_row_count(ranks.shape[0]))[0]


@functools.cache
def _reference_pair_grid(case: _PairCase) -> tuple[np.ndarray, np.ndarray]:
    """The reference cumulative and survival values of a case, at the grid lines.

    Args:
        case: The dataset.

    Returns:
        tuple[np.ndarray, np.ndarray]: ``cumulative`` and ``survival``, each
        (d, d, G + 1, G + 1) and indexed as the kernel's.
    """
    return reference.empirical_beta_pair_grid(_pair_ranks(case), _grid_lines())


@functools.cache
def _pair_grid(case: _PairCase) -> _PairGrid:
    """The kernel's pair grid of a case, at the grid lines.

    Args:
        case: The dataset.

    Returns:
        _PairGrid: The kernel's four arrays.
    """
    kernel = _pair_grid_kernel()
    return _as_numpy(kernel(_pad(_pair_ranks(case)), case.num_rows, _grid_lines()))


def _pair_cases() -> list[tuple[str, _PairCase]]:
    """Every column count, dependence and row count, with and without ties.

    Returns:
        list[tuple[str, _PairCase]]: (name, case) named parameters.
    """
    return [
        (
            f"d{num_columns}_{name}_n{num_rows}_{'tied' if ties else 'tie_free'}",
            _PairCase(num_columns, dependence, num_rows, ties),
        )
        for num_columns in _PAIR_COLUMN_COUNTS
        for name, dependence in _DEPENDENCES
        for num_rows in _ROW_COUNTS
        for ties in (False, True)
    ]


def _second_differences(cumulative: np.ndarray) -> np.ndarray:
    """Each cell's probability from the cumulative values at its four corners.

    Args:
        cumulative: (..., m, m) cumulative values on a product grid.

    Returns:
        np.ndarray: (..., m - 1, m - 1) second differences, not floored.
    """
    return np.diff(np.diff(cumulative, axis=-2), axis=-1)


def _window_probability(cumulative: np.ndarray) -> np.ndarray:
    """The probability of the whole window, by inclusion-exclusion.

    Args:
        cumulative: (..., m, m) cumulative values on a product grid.

    Returns:
        np.ndarray: (...) the cumulative values at the window's four corners,
        combined as upper-upper - lower-upper - upper-lower + lower-lower.
    """
    return (
        cumulative[..., -1, -1]
        - cumulative[..., 0, -1]
        - cumulative[..., -1, 0]
        + cumulative[..., 0, 0]
    )


def _swap_pair(values: np.ndarray) -> np.ndarray:
    """Exchange the two variables of every pair.

    Args:
        values: (k, k, a, a) values indexed [i, j, line of i, line of j].

    Returns:
        np.ndarray: The values indexed [j, i, line of j, line of i].
    """
    return values.transpose(1, 0, 3, 2)


@functools.cache
def _fitted_model() -> MetalogCopula:
    """A 4-variable empirical beta model fitted to 300 rows.

    The marginals are bounded, so a value above the upper bound is above a
    marginal's support.

    Returns:
        MetalogCopula: The fitted model.
    """
    lower, upper = _MODEL_SUPPORT
    marginal = MetalogParameters(
        boundedness=MetalogBoundedness.BOUNDED,
        method=MetalogFitMethod.Feasible,
        lower_bound=lower,
        upper_bound=upper,
        num_terms=5,
    )
    case = _PairCase(len(_MODEL_IDS), -0.6, _MODEL_ROW_COUNT, ties=False)
    return fit_copula(jnp.asarray(_pair_data(case)), marginal, _MODEL_IDS)


def _model_pair_cdf(model: MetalogCopula, lines: np.ndarray) -> np.ndarray:
    """Every pair's cumulative values from the model's own joint CDF.

    Variables i and j sit at their marginal quantiles of the grid lines and
    every other variable above its support, where its marginal CDF is 1 and it
    drops out of the copula.

    Args:
        model: The fitted model, of d variables.
        lines: The (m,) grid lines on the copula scale.

    Returns:
        np.ndarray: (d, d, m, m) values indexed as the kernel's. An entry
        [i, i] has every variable above its support and isn't a pair's value.
    """
    quantiles = [np.asarray(marginal.ppf(lines)) for marginal in model.marginals]
    dim, count = len(quantiles), lines.shape[0]
    points = np.full((dim, dim, count, count, dim), _ABOVE_SUPPORT)
    for first, second in itertools.permutations(range(dim), 2):
        points[first, second, :, :, first] = quantiles[first][:, None]
        points[first, second, :, :, second] = quantiles[second][None, :]
    return np.asarray(model.cdf(points))


def _record_jax_log(test: absltest.TestCase) -> list[str]:
    """Collect the messages JAX logs until the test ends.

    Args:
        test: The running test, which removes the handler when it ends.

    Returns:
        list[str]: The list the messages are appended to.
    """
    messages: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda record: messages.append(record.getMessage())
    logger = logging.getLogger("jax")
    logger.addHandler(handler)
    test.addCleanup(logger.removeHandler, handler)
    return messages


# The degrees of freedom at which the bivariate t grid is compared with the
# Dunnett-Sobel closed form, which needs an integer, and those at which it is
# compared with dblquad of the pair's density. Together they span 1 to 50, the
# range in which a Student-t panel holds its tolerance.
_T_CLOSED_FORM_DFS = (1, 2, 5, 10, 30, 50)
_T_QUADRATURE_DFS = (1.5, 3.7, 25.2)

# The pair correlations, out to the +-0.999 the tolerance holds to.
_T_CORRELATIONS = (-0.999, -0.95, -0.6, 0.0, 0.3, 0.8, 0.99, 0.999)

# A Student-t panel's cumulative and survival values are within an absolute
# 1e-9 of the pair margin's, for df from 1 to 50 and correlations within
# +-0.999. The closed form is good to 3e-15 and dblquad to 4e-14 over that
# range, so the tolerance measures the kernel alone. The kernel's error is its
# quadrature rule's, which is set by the node count on each segment between
# grid lines, ``_PlotKernel.BVT_NODES``, which the change that adds the kernel
# sets from the sweep below.
#
# NODE COUNT SWEEP: the largest absolute error against these references, over
# every case of ``_t_cases`` (the closed form on all 33 x 33 grid points, the
# quadrature on its 121 sampled points), with the kernel's static ``nodes``
# argument at each count tried. Everything else is fixed by ``_PlotKernel``:
# 48 sub-intervals graded into each tail, 32 sub-interval ends graded on each
# side of each column's step, and a grading ratio of 2. Measured on the kernel
# as built (the worst case is df = 1, rho = 0.3 up to 8 nodes; from 12 on the
# error is the references' and rounding's):
#     nodes   cumulative   survival
#         1   1.7e-2       1.7e-2
#         2   6.8e-4       6.8e-4
#         4   8.9e-7       8.9e-7
#         6   9.4e-10      9.4e-10
#         8   8.8e-13      8.8e-13     <- _PlotKernel.BVT_NODES
#        12   6.6e-15      6.6e-15
#        16   6.6e-15      6.6e-15
_T_ATOL = 1e-9

# Two kernel values that the same true value stands behind, each within 1e-9
# of it, are within 2e-9 of each other.
_T_PAIR_ATOL = 2e-9

# A cell's probability is within an absolute 1e-8 of the pair margin's. It
# combines four cumulative values, each within 1e-9, so it is within 4e-9
# before the floor at 0, and the floor moves it towards the true value, which
# is not negative.
_T_CELL_ATOL = 1e-8

# A panel's cells sum to the pair margin's probability of the window within an
# absolute 1e-6. Before the floor the cells telescope to inclusion-exclusion at
# the window's four corners, so the two differ by rounding and by the sum of
# what the floor removed. A strongly correlated pair has thousands of cells
# whose true probability is far below the cumulative values' error, and each
# can be computed below 0, so this tolerance bounds the cumulative values'
# error in those cells far below 1e-9: at resolution 128 there are 16,384 cells.
#
# LARGEST FLOOR APPLIED: the most negative second difference set to 0, and the
# largest total a panel's floor removed, over every case of ``_t_cases``.
# Measured on the kernel as built, at the default node count (each at
# rho = -0.999, df = 10 or 50):
#     resolution   largest floor   largest total in a panel
#             32   2.2e-16         5.8e-15
#            128   2.2e-16         3.2e-14
_T_CELL_SUM_ATOL = 1e-6

# Neighboring values along a grid axis may step the wrong way by the absolute
# tolerance of the values themselves, 1e-9, and no more.
_T_MONOTONE_ATOL = 1e-9

# The finest resolution a panel can have, 128 cells along each axis.
_T_FINE_RESOLUTION = _PlotResolution.MAX_RESOLUTION.value

# dblquad takes 1 to 20 ms a point, so it is asked for the 11 x 11 = 121 points
# on these grid lines of the default resolution, not all 33 x 33. The lines are
# the window's ends, its middle and a line a quarter of the way in from each
# end, each with a neighbor, so the points include 6 x 6 = 36 whole cells: on
# the diagonal, where a positively correlated pair's probability lies, on the
# other diagonal, where a negatively correlated pair's lies, and off both. The
# set is its own mirror image about the window's middle.
_T_SAMPLE_LINES = (0, 1, 8, 9, 15, 16, 17, 23, 24, 31, 32)

# The window's grid lines mirror each other about 1/2 up to rounding: 1 - u_a
# and u_(G - a) differ by a few units of 1e-16, and a copula's value moves by
# no more than its arguments do.
_T_MIRROR_ATOL = 1e-15

# scipy.stats.multivariate_t's CDF is randomized quasi-Monte Carlo, a coarse
# check that the kernel and the references aren't wrong in the same way. With
# 100,000 points and this seed its largest error against dblquad, over these
# degrees of freedom and correlations at the 25 points checked, was measured
# at 6.7e-6 (at df = 2, rho = -0.95). 2e-5 is three times that. At 1,000,000
# points it was 6.9e-7, at eight times the time; at rho = -0.999 it was 6.6e-5
# and 5.8e-6, which is why the check stops at -0.95.
_T_SCIPY_ATOL = 2e-5
_T_SCIPY_MAXPTS = 100_000
_T_SCIPY_SEED = 1
_T_SCIPY_DFS = (2, 3.7, 30)
_T_SCIPY_CORRELATIONS = (-0.95, 0.3, 0.99)
_T_SCIPY_LINES = (1, 8, 16, 24, 31)

# The model's joint CDF is a lattice rule good to an absolute 1e-4 for 2 to 20
# variables, far coarser than the grid, so this tolerance is the reference's.
# A pair read from the wrong entry of the correlation matrix moves a value by
# 1e-2 or more.
_T_MODEL_ATOL = 1e-4
_T_MODEL_DF = 3.7
# The model's CDF takes about 5 ms a point, so the pairs are compared on every
# fourth grid line: 9 x 9 points for each of the 6 ordered pairs.
_T_MODEL_LINE_STEP = 4
_T_MODEL_CORRELATION = ((1.0, 0.8, -0.6), (0.8, 1.0, -0.3), (-0.6, -0.3, 1.0))

# Outside df from 1 to 50 and correlations within +-0.999 a panel is
# best-effort, with no reference below df = 1, but must stay valid.
_T_OUTSIDE_CASES = (
    ("heavy_tails_near_comonotone", 0.5, 0.9999),
    ("heavy_tails_near_countermonotone", 0.5, -0.9999),
    ("heavy_tails_moderate_correlation", 0.5, 0.3),
    ("light_tails_near_comonotone", 80.0, 0.9999),
)

# The case the node count matters most to among the closed form's: the
# integrand steps over a width of about sqrt(1 - rho^2) of the t scale.
_T_HARD_DF = 2
_T_HARD_CORRELATION = -0.999


class _TCase(NamedTuple):
    """One bivariate t copula the grid is checked on.

    Attributes:
        df: The degrees of freedom nu.
        rho: The pair's correlation.
    """

    df: float
    rho: float


class _TGrid(NamedTuple):
    """The bivariate t grid kernel's result as NumPy arrays.

    Attributes:
        cumulative: (m, m) cumulative probabilities.
        survival: (m, m) joint exceedance probabilities.
        cell_probability: (m - 1, m - 1) cell probabilities.
    """

    cumulative: np.ndarray
    survival: np.ndarray
    cell_probability: np.ndarray


class _TQuadrature(NamedTuple):
    """dblquad's cumulative values on the sampled grid lines.

    Attributes:
        cumulative: (s, s) values: entry [i, j] is at sampled lines i and j.
        error: (s, s) dblquad's absolute error estimates of them.
    """

    cumulative: np.ndarray
    error: np.ndarray


def _t_kernel() -> Callable[..., Any]:
    """Return the bivariate t grid kernel, importing its module on first use.

    Returns:
        Callable[..., Any]: ``_bivariate_t.bivariate_t_grid``.
    """
    module = importlib.import_module("metalog_jax.copula._bivariate_t")
    return module.bivariate_t_grid


def _window_lines(resolution: int) -> np.ndarray:
    """The grid lines of a pair panel at a resolution.

    Args:
        resolution: The number of cells G along each axis.

    Returns:
        np.ndarray: The (G + 1,) float64 probabilities that split the plotted
        window into G equal steps, both ends included. At the default
        resolution they are ``_grid_lines``'s.
    """
    low, high = _PlotCurve.WINDOW.value
    return low + np.arange(resolution + 1) * (high - low) / resolution


def _t_grid_as_numpy(result: Any) -> _TGrid:
    """Read the three arrays of a kernel result by their attribute names.

    Args:
        result: What the bivariate t grid kernel returned.

    Returns:
        _TGrid: The arrays as NumPy arrays.
    """
    return _TGrid(
        np.asarray(result.cumulative),
        np.asarray(result.survival),
        np.asarray(result.cell_probability),
    )


@functools.cache
def _t_grid(case: _TCase, resolution: int = _PlotResolution.RESOLUTION.value) -> _TGrid:
    """The kernel's grid of a case, with the default node count.

    Args:
        case: The degrees of freedom and the correlation.
        resolution: The number of cells along each axis.

    Returns:
        _TGrid: The kernel's three arrays.
    """
    lines = _window_lines(resolution)
    return _t_grid_as_numpy(_t_kernel()(case.rho, case.df, lines))


def _product_points(lines: np.ndarray) -> np.ndarray:
    """Every pair of grid lines as copula-scale points.

    Args:
        lines: The (m,) grid lines.

    Returns:
        np.ndarray: (m * m, 2) points: row a * m + b is (lines[a], lines[b]).
    """
    return np.stack(np.meshgrid(lines, lines, indexing="ij"), axis=-1).reshape(-1, 2)


@functools.cache
def _t_closed_form(case: _TCase) -> tuple[np.ndarray, np.ndarray]:
    """The closed form's cumulative and survival values of an integer-df case.

    The survival value at (u, v) is the copula at (1 - u, 1 - v), because a t
    distribution is symmetric about 0.

    Args:
        case: The degrees of freedom, an integer, and the correlation.

    Returns:
        tuple[np.ndarray, np.ndarray]: ``cumulative`` and ``survival`` at the
        default resolution's grid lines, each (G + 1, G + 1) and indexed as
        the kernel's.
    """
    lines = _grid_lines()
    shape = (lines.shape[0], lines.shape[0])
    cumulative, survival = (
        reference.bivariate_t_copula_cdf(
            _product_points(points), case.rho, int(case.df)
        ).reshape(shape)
        for points in (lines, 1.0 - lines)
    )
    return cumulative, survival


@functools.cache
def _t_quadrature(case: _TCase) -> _TQuadrature:
    """The cumulative values of a case from dblquad, on the sampled grid lines.

    Args:
        case: The degrees of freedom, at least 1, and the correlation.

    Returns:
        _TQuadrature: The values and their error estimates.
    """
    lines = _grid_lines()[list(_T_SAMPLE_LINES)]
    shape = (lines.shape[0], lines.shape[0])
    cumulative, error = reference.bivariate_t_copula_cdf_quad(
        _product_points(lines), case.rho, case.df
    )
    return _TQuadrature(cumulative.reshape(shape), error.reshape(shape))


def _t_label(value: float) -> str:
    """A number spelled so that it can be part of a test's name.

    Args:
        value: A degrees of freedom or a correlation.

    Returns:
        str: The number with "minus" for its sign and "p" for its point.
    """
    return str(value).replace("-", "minus").replace(".", "p")


def _t_cases(*dfs: float) -> list[tuple[str, _TCase]]:
    """Every correlation at each of the degrees of freedom given.

    Args:
        *dfs: The degrees of freedom.

    Returns:
        list[tuple[str, _TCase]]: (name, case) named parameters.
    """
    return [
        (f"df_{_t_label(df)}_rho_{_t_label(rho)}", _TCase(df, rho))
        for df in dfs
        for rho in _T_CORRELATIONS
    ]


def _t_scipy_cases() -> list[tuple[str, _TCase]]:
    """The cases compared with scipy's multivariate t CDF.

    Returns:
        list[tuple[str, _TCase]]: (name, case) named parameters.
    """
    return [
        (f"df_{_t_label(df)}_rho_{_t_label(rho)}", _TCase(df, rho))
        for df in _T_SCIPY_DFS
        for rho in _T_SCIPY_CORRELATIONS
    ]


@functools.cache
def _t_model() -> StudentTMetalogCopula:
    """A 3-variable Student-t model with bounded marginals.

    The marginals are the first three of the fitted empirical beta model, so
    a value above their upper bound is above their support.

    Returns:
        StudentTMetalogCopula: The model.
    """
    dim = len(_T_MODEL_CORRELATION)
    return StudentTMetalogCopula.from_correlation(
        correlation=np.array(_T_MODEL_CORRELATION),
        df=_T_MODEL_DF,
        df_method=DegreesOfFreedomMethod.FIXED,
        projected=False,
        marginals=_fitted_model().marginals[:dim],
        variable_ids=_MODEL_IDS[:dim],
    )


# A Student-t dependence value is (2/pi) arcsin of one stored number, and an
# empirical beta one is a ratio of exact integer counts of pairs of rows, so
# the kernel and the reference differ only by the rounding of an arcsine, or of
# a division and two square roots: a few units of 1e-16. 1e-12 allows that and
# nothing else: a pair read from the wrong columns, tau-a in place of tau-b or
# a padded row counted as a real one moves a value by 1e-3 or more.
_DEPENDENCE_ATOL = 1e-12

# Two variables, the most a pair grid draws, and the design-scale 20.
_DEPENDENCE_COLUMN_COUNTS = (2, 12, 20)

# Selections that drop columns and don't keep their order, by column count.
_DEPENDENCE_SELECTIONS = {2: (1, 0), 12: (7, 0, 3), 20: (19, 4, 11, 0)}

# The smallest row count and one in a larger power-of-two band.
_DEPENDENCE_ROW_COUNTS = (50, 5_000)

# Correlations next to the ends of the arcsine's domain, where it is steepest.
_T_DEPENDENCES = (*_DEPENDENCES, ("nearly_one", 0.999), ("nearly_minus_one", -0.999))

# A second Student-t correlation's strength, for the compilation count.
_OTHER_STRENGTH = 0.3


class _DependenceCase(NamedTuple):
    """One dataset the empirical beta dependence values are checked on.

    Attributes:
        num_columns: The number of columns d.
        dependence: The correlation of the data's first two columns.
        num_rows: The number of rows n.
        ties: Whether the data is rounded to whole numbers, which leaves about
            7 distinct values a column, so a large share of the pairs of rows
            is tied in a column.
    """

    num_columns: int
    dependence: float
    num_rows: int
    ties: bool


def _t_dependence_kernel() -> Callable[..., Any]:
    """Return the Student-t dependence kernel, importing its module on first use.

    Returns:
        Callable[..., Any]: ``_plot_kernels.student_t_dependence``.
    """
    module = importlib.import_module("metalog_jax.copula._plot_kernels")
    return module.student_t_dependence


def _beta_dependence_kernel() -> Callable[..., Any]:
    """Return the empirical beta dependence kernel, importing its module on first use.

    Returns:
        Callable[..., Any]: ``_plot_kernels.empirical_beta_dependence``.
    """
    module = importlib.import_module("metalog_jax.copula._plot_kernels")
    return module.empirical_beta_dependence


def _factor_correlation(num_columns: int, dependence: float) -> np.ndarray:
    """A one-factor correlation matrix whose pairs all differ.

    Entry [i, j] is a_i a_j off the diagonal, with
    a_j = sign_j sqrt(|rho|) (1 - j / (2 d)) and rho the dependence. Every
    sign is +1 when rho is positive. When it is negative the signs alternate,
    so the matrix has entries of both signs. The loadings shrink along the
    columns, so no two pairs of a row share a value and a column read from the
    wrong place shows.

    Args:
        num_columns: The number of variables d.
        dependence: rho, the correlation the first pair is close to.

    Returns:
        np.ndarray: The (d, d) float64 matrix, exactly symmetric with a
        diagonal of exactly 1.
    """
    columns = np.arange(num_columns)
    signs = np.where((columns % 2 == 1) & (dependence < 0.0), -1.0, 1.0)
    loadings = signs * np.sqrt(abs(dependence)) * (1.0 - columns / (2 * num_columns))
    correlation = np.outer(loadings, loadings)
    np.fill_diagonal(correlation, 1.0)
    return correlation


def _arcsine_tau(correlation: np.ndarray) -> np.ndarray:
    """Kendall's tau of an elliptical copula's pairs, (2/pi) arcsin(rho).

    Args:
        correlation: Correlations rho, of any shape.

    Returns:
        np.ndarray: The values of tau, in the same shape.
    """
    return 2.0 / np.pi * np.arcsin(correlation)


def _all_columns(num_columns: int) -> tuple[int, ...]:
    """The selection of every column, in the model's order.

    Args:
        num_columns: The number of columns d.

    Returns:
        tuple[int, ...]: 0 to d - 1.
    """
    return tuple(range(num_columns))


def _t_dependence_cases() -> list[tuple[str, int, float]]:
    """Every column count with every correlation strength.

    Returns:
        list[tuple[str, int, float]]: (name, num_columns, dependence) named
        parameters.
    """
    return [
        (f"d{num_columns}_{name}", num_columns, dependence)
        for num_columns in _DEPENDENCE_COLUMN_COUNTS
        for name, dependence in _T_DEPENDENCES
    ]


@functools.cache
def _dependence_ranks(case: _DependenceCase) -> np.ndarray:
    """Average ranks of a case's data, unpadded.

    Args:
        case: The dataset.

    Returns:
        np.ndarray: scipy's average ranks, column by column, (n, d).
    """
    tie_free = _PairCase(case.num_columns, case.dependence, case.num_rows, ties=False)
    data = _pair_data(tie_free)
    return stats.rankdata(np.round(data) if case.ties else data, axis=0)


def _reference_tau_b(columns: np.ndarray) -> np.ndarray:
    """Kendall's tau-b of every pair of columns, one scipy call a pair.

    Args:
        columns: The (n, d) data or average ranks.

    Returns:
        np.ndarray: The (d, d) matrix, with 1 on the diagonal.
    """
    num_columns = columns.shape[1]
    tau = np.eye(num_columns)
    for first, second in itertools.combinations(range(num_columns), 2):
        value = reference.kendall_tau_b(columns[:, first], columns[:, second])
        tau[first, second] = tau[second, first] = value
    return tau


@functools.cache
def _reference_dependence(case: _DependenceCase) -> np.ndarray:
    """The reference tau-b matrix of every column of a case.

    Args:
        case: The dataset.

    Returns:
        np.ndarray: The (d, d) matrix.
    """
    return _reference_tau_b(_dependence_ranks(case))


def _beta_dependence(case: _DependenceCase, variables: tuple[int, ...]) -> np.ndarray:
    """The kernel's tau-b matrix of a case's chosen columns.

    Args:
        case: The dataset.
        variables: The chosen columns.

    Returns:
        np.ndarray: The kernel's result as a NumPy array.
    """
    kernel = _beta_dependence_kernel()
    ranks = _pad(_dependence_ranks(case))
    return np.asarray(kernel(ranks, case.num_rows, variables))


def _dependence_case_name(case: _DependenceCase, dependence_name: str) -> str:
    """The name of a dataset's named parameter.

    Args:
        case: The dataset.
        dependence_name: The name of its dependence.

    Returns:
        str: The column count, dependence, row count and whether it has ties.
    """
    ties = "tied" if case.ties else "tie_free"
    return f"d{case.num_columns}_{dependence_name}_n{case.num_rows}_{ties}"


def _dependence_cases() -> list[tuple[str, _DependenceCase]]:
    """Every column count, dependence and row count, with and without ties.

    Returns:
        list[tuple[str, _DependenceCase]]: (name, case) named parameters.
    """
    cases = [
        (name, _DependenceCase(num_columns, dependence, num_rows, ties))
        for num_columns in _DEPENDENCE_COLUMN_COUNTS
        for name, dependence in _DEPENDENCES
        for num_rows in _DEPENDENCE_ROW_COUNTS
        for ties in (False, True)
    ]
    return [(_dependence_case_name(case, name), case) for name, case in cases]


def _selection_cases() -> list[tuple[str, _DependenceCase]]:
    """A tied and a tie-free dataset of mixed signs for every column count.

    Returns:
        list[tuple[str, _DependenceCase]]: (name, case) named parameters.
    """
    cases = [
        _DependenceCase(num_columns, -0.6, _DEPENDENCE_ROW_COUNTS[0], ties)
        for num_columns in _DEPENDENCE_COLUMN_COUNTS
        for ties in (False, True)
    ]
    return [(_dependence_case_name(case, "negative"), case) for case in cases]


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


class EmpiricalBetaPairGridTest(parameterized.TestCase):
    """Every pair margin of the empirical beta copula on the grid lines."""

    @parameterized.named_parameters(*_pair_cases())
    def test_pair_values_match_reference(self, case: _PairCase) -> None:
        """Cumulative and survival values match the row-by-row means."""
        expected_cumulative, expected_survival = _reference_pair_grid(case)
        actual = _pair_grid(case)
        # Only the tied fixtures exercise half ranks.
        self.assertEqual(bool(np.any(_pair_ranks(case) % 1 == 0.5)), case.ties)
        for values, expected in (
            (actual.cumulative, expected_cumulative),
            (actual.survival, expected_survival),
        ):
            self.assertEqual(values.dtype, np.float64)
            self.assertEqual(values.shape, expected.shape)
            np.testing.assert_allclose(values, expected, rtol=0.0, atol=_PAIR_ATOL)

    @parameterized.named_parameters(*_pair_cases())
    def test_margin_matches_reference(self, case: _PairCase) -> None:
        """Each variable's margin matches the row-by-row mean."""
        expected = reference.empirical_beta_margin_cdf(
            _pair_ranks(case), _grid_lines()
        ).T
        actual = _pair_grid(case).margin
        self.assertEqual(actual.dtype, np.float64)
        self.assertEqual(actual.shape, expected.shape)
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=_MARGIN_ATOL)

    @parameterized.named_parameters(*_pair_cases())
    def test_upper_tail_survival_keeps_relative_accuracy(self, case: _PairCase) -> None:
        """Small joint exceedance probabilities aren't lost to cancellation."""
        tail = _grid_lines() >= _UPPER_TAIL_START
        corner = np.ix_(tail, tail)
        expected = _reference_pair_grid(case)[1][:, :, *corner]
        actual = _pair_grid(case).survival[:, :, *corner]
        self.assertGreater(expected.shape[-1], 1)
        np.testing.assert_allclose(
            actual, expected, rtol=_UPPER_TAIL_RTOL, atol=_UPPER_TAIL_ATOL
        )

    @parameterized.named_parameters(*_pair_cases())
    def test_cells_match_reference_differences(self, case: _PairCase) -> None:
        """Each cell's probability matches the reference's second difference."""
        expected = _second_differences(_reference_pair_grid(case)[0])
        actual = _pair_grid(case).cell_probability
        resolution = _PlotResolution.RESOLUTION.value
        self.assertEqual(actual.dtype, np.float64)
        self.assertEqual(actual.shape[2:], (resolution, resolution))
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=_CELL_ATOL)

    @parameterized.named_parameters(*_pair_cases())
    def test_cells_sum_to_window_probability(self, case: _PairCase) -> None:
        """A panel's cells sum to inclusion-exclusion at the window's corners."""
        grid = _pair_grid(case)
        np.testing.assert_allclose(
            grid.cell_probability.sum(axis=(2, 3)),
            _window_probability(grid.cumulative),
            rtol=0.0,
            atol=_CELL_SUM_ATOL,
        )

    @parameterized.named_parameters(*_pair_cases())
    def test_cells_are_floored_second_differences(self, case: _PairCase) -> None:
        """A cell is the second difference of the cumulative values, or 0."""
        grid = _pair_grid(case)
        differences = _second_differences(grid.cumulative)
        self.assertGreaterEqual(grid.cell_probability.min(), 0.0)
        np.testing.assert_allclose(
            grid.cell_probability,
            np.maximum(differences, 0.0),
            rtol=0.0,
            atol=_ROUNDING_ATOL,
        )
        # The floor removes no more than a cell's tolerance.
        self.assertGreaterEqual(differences.min(), -_CELL_ATOL)

    @parameterized.named_parameters(*_pair_cases())
    def test_exchanged_pair_is_the_transpose(self, case: _PairCase) -> None:
        """Pair (j, i)'s panel is the transpose of pair (i, j)'s."""
        grid = _pair_grid(case)
        for values in (grid.cumulative, grid.survival, grid.cell_probability):
            np.testing.assert_allclose(
                values, _swap_pair(values), rtol=0.0, atol=_ROUNDING_ATOL
            )

    @parameterized.named_parameters(*_pair_cases())
    def test_values_are_monotone_probabilities(self, case: _PairCase) -> None:
        """Cumulative values rise and survival values fall along both axes."""
        grid = _pair_grid(case)
        for values in grid:
            self.assertTrue(np.all((values >= 0.0) & (values <= 1.0)))
        for axis in (2, 3):
            rise = np.diff(grid.cumulative, axis=axis)
            fall = np.diff(grid.survival, axis=axis)
            self.assertGreaterEqual(rise.min(), -_MONOTONE_ATOL)
            self.assertLessEqual(fall.max(), _MONOTONE_ATOL)
        self.assertGreaterEqual(np.diff(grid.margin, axis=1).min(), -_MONOTONE_ATOL)

    def test_cumulative_matches_model_cdf(self) -> None:
        """A pair's values equal the 4-variable model's CDF with the rest above."""
        kernel = _pair_grid_kernel()
        model = _fitted_model()
        lines = _grid_lines()
        expected = _model_pair_cdf(model, lines)
        actual = np.asarray(kernel(model.ranks, model.num_rows, lines).cumulative)
        pairs = ~np.eye(model.dim, dtype=bool)
        self.assertGreater(model.dim, _NUM_COLUMNS)
        # The model reads the same beta CDFs from the same lattice, one query
        # at a time, so the two agree far inside the absolute 1e-10 that each
        # holds against scipy.
        np.testing.assert_allclose(
            actual[pairs], expected[pairs], rtol=0.0, atol=_PAIR_ATOL
        )

    def test_many_row_tiles_match_one_tile(self) -> None:
        """More rows than one tile holds give what one tile of all rows gives."""
        kernel = _pair_grid_kernel()
        case = _PairCase(_NUM_COLUMNS, 0.8, _BAND_ROW_COUNTS[0], ties=True)
        num_padded_rows = padded_row_count(case.num_rows)
        # The second default tile is part real rows and part padded rows.
        self.assertGreater(case.num_rows, _PlotKernel.ROW_TILE.value)
        self.assertLess(case.num_rows, num_padded_rows)
        ranks = _pad(_pair_ranks(case))
        lines = _grid_lines()
        tiled = _as_numpy(kernel(ranks, case.num_rows, lines))
        whole = _as_numpy(kernel(ranks, case.num_rows, lines, row_tile=num_padded_rows))
        for actual, expected in zip(tiled, whole, strict=True):
            np.testing.assert_allclose(actual, expected, rtol=0.0, atol=_TILE_ATOL)

    def test_new_inputs_in_one_band_compile_nothing(self) -> None:
        """New ranks, variables, grid lines or a row count in the band reuse it."""
        first, same_band = _BAND_ROW_COUNTS
        self.assertEqual(padded_row_count(first), padded_row_count(same_band))
        kernel = _pair_grid_kernel()
        lines = _grid_lines()
        low, high = _OTHER_WINDOW
        other_lines = np.linspace(low, high, lines.shape[0])
        wide = len(_MODEL_IDS)
        ranks = _pair_ranks(_PairCase(wide, 0.8, first, ties=False))
        tied = _pair_ranks(_PairCase(wide, 0.8, first, ties=True))
        more = _pair_ranks(_PairCase(wide, 0.8, same_band, ties=False))
        inputs = (
            (_pad(ranks[:, (0, 1)]), first, lines),
            (_pad(tied[:, (0, 1)]), first, lines),
            (_pad(ranks[:, (3, 1)]), first, lines),
            (_pad(ranks[:, (0, 1)]), first, other_lines),
            (_pad(more[:, (0, 1)]), same_band, lines),
        )
        messages = _record_jax_log(self)

        kernel(*inputs[0])
        with jax.log_compiles():
            for arguments in inputs[1:]:
                kernel(*arguments)

        compiled = [m for m in messages if m.startswith(_COMPILE_MESSAGE)]
        self.assertEqual(compiled, [])


class BivariateTGridTest(parameterized.TestCase):
    """One pair margin of a Student-t copula on the grid lines."""

    def _assert_valid(self, grid: _TGrid) -> None:
        """Assert that a grid's values are valid probabilities.

        Args:
            grid: The kernel's three arrays.
        """
        for values in grid:
            self.assertTrue(np.all(np.isfinite(values)))
            self.assertGreaterEqual(values.min(), 0.0)
            self.assertLessEqual(values.max(), 1.0)
        for axis in (0, 1):
            rise = np.diff(grid.cumulative, axis=axis)
            fall = np.diff(grid.survival, axis=axis)
            self.assertGreaterEqual(rise.min(), -_T_MONOTONE_ATOL)
            self.assertLessEqual(fall.max(), _T_MONOTONE_ATOL)

    @parameterized.named_parameters(*_t_cases(*_T_CLOSED_FORM_DFS))
    def test_values_match_closed_form(self, case: _TCase) -> None:
        """Cumulative and survival values match Dunnett and Sobel's series."""
        actual = _t_grid(case)
        expected_cumulative, expected_survival = _t_closed_form(case)
        for values, expected in (
            (actual.cumulative, expected_cumulative),
            (actual.survival, expected_survival),
        ):
            self.assertEqual(values.dtype, np.float64)
            self.assertEqual(values.shape, expected.shape)
            np.testing.assert_allclose(values, expected, rtol=0.0, atol=_T_ATOL)

    @parameterized.named_parameters(*_t_cases(*_T_QUADRATURE_DFS))
    def test_values_match_quadrature(self, case: _TCase) -> None:
        """At a df that isn't an integer, the values match dblquad's."""
        actual = _t_grid(case)
        expected = _t_quadrature(case)
        lines = _grid_lines()
        sample = np.array(_T_SAMPLE_LINES)
        points = np.ix_(sample, sample)
        # The survival value at (u_a, u_b) is the copula at their mirror
        # images, which are sampled lines too: the reference read backwards.
        np.testing.assert_array_equal(sample, sample[-1] - sample[::-1])
        np.testing.assert_allclose(
            1.0 - lines, lines[::-1], rtol=0.0, atol=_T_MIRROR_ATOL
        )
        self.assertLess(expected.error.max(), _T_ATOL)
        self.assertEqual(actual.cumulative.shape, (lines.shape[0], lines.shape[0]))
        self.assertEqual(actual.survival.shape, actual.cumulative.shape)
        np.testing.assert_allclose(
            actual.cumulative[points], expected.cumulative, rtol=0.0, atol=_T_ATOL
        )
        np.testing.assert_allclose(
            actual.survival[points],
            expected.cumulative[::-1, ::-1],
            rtol=0.0,
            atol=_T_ATOL,
        )

    @parameterized.named_parameters(*_t_cases(*_T_CLOSED_FORM_DFS))
    def test_cells_match_closed_form_differences(self, case: _TCase) -> None:
        """Every cell's probability matches the closed form's difference."""
        actual = _t_grid(case).cell_probability
        expected = _second_differences(_t_closed_form(case)[0])
        self.assertEqual(actual.dtype, np.float64)
        self.assertEqual(actual.shape, expected.shape)
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=_T_CELL_ATOL)

    @parameterized.named_parameters(*_t_cases(*_T_CLOSED_FORM_DFS, *_T_QUADRATURE_DFS))
    def test_cells_match_quadrature(self, case: _TCase) -> None:
        """A sample of cells matches dblquad's values differenced at their corners."""
        actual = _t_grid(case).cell_probability
        quadrature = _t_quadrature(case)
        sample = np.array(_T_SAMPLE_LINES)
        # A sampled line whose next grid line is sampled too starts a cell.
        starts_cell = np.diff(sample) == 1
        cells = sample[:-1][starts_cell]
        expected = _second_differences(quadrature.cumulative)[
            np.ix_(starts_cell, starts_cell)
        ]
        self.assertGreater(cells.shape[0], 1)
        # A cell's reference combines dblquad's values at its four corners.
        self.assertLess(4 * quadrature.error.max(), _T_CELL_ATOL)
        np.testing.assert_allclose(
            actual[np.ix_(cells, cells)], expected, rtol=0.0, atol=_T_CELL_ATOL
        )

    @parameterized.named_parameters(*_t_cases(*_T_CLOSED_FORM_DFS, *_T_QUADRATURE_DFS))
    def test_cells_sum_to_window_probability(self, case: _TCase) -> None:
        """A panel's cells sum to inclusion-exclusion at the window's corners."""
        for resolution in (_PlotResolution.RESOLUTION.value, _T_FINE_RESOLUTION):
            grid = _t_grid(case, resolution)
            self.assertEqual(grid.cell_probability.shape, (resolution, resolution))
            np.testing.assert_allclose(
                grid.cell_probability.sum(),
                _window_probability(grid.cumulative),
                rtol=0.0,
                atol=_T_CELL_SUM_ATOL,
                err_msg=f"resolution {resolution}",
            )

    @parameterized.named_parameters(*_t_cases(*_T_CLOSED_FORM_DFS, *_T_QUADRATURE_DFS))
    def test_cells_are_floored_second_differences(self, case: _TCase) -> None:
        """A cell is the second difference of the cumulative values, or 0."""
        for resolution in (_PlotResolution.RESOLUTION.value, _T_FINE_RESOLUTION):
            grid = _t_grid(case, resolution)
            differences = _second_differences(grid.cumulative)
            self.assertGreaterEqual(grid.cell_probability.min(), 0.0)
            np.testing.assert_allclose(
                grid.cell_probability,
                np.maximum(differences, 0.0),
                rtol=0.0,
                atol=_ROUNDING_ATOL,
            )
            # The floor removes no more than a cell's tolerance.
            self.assertGreaterEqual(differences.min(), -_T_CELL_ATOL)

    @parameterized.named_parameters(*_t_cases(*_T_CLOSED_FORM_DFS, *_T_QUADRATURE_DFS))
    def test_survival_is_the_mirrored_cumulative(self, case: _TCase) -> None:
        """The survival value at (u, v) is the copula at (1 - u, 1 - v)."""
        grid = _t_grid(case)
        lines = _grid_lines()
        np.testing.assert_allclose(
            1.0 - lines, lines[::-1], rtol=0.0, atol=_T_MIRROR_ATOL
        )
        np.testing.assert_allclose(
            grid.survival, grid.cumulative[::-1, ::-1], rtol=0.0, atol=_T_PAIR_ATOL
        )
        # Both exceed their lines with probability 1 - u - v + C(u, v).
        exceedance = 1.0 - lines[:, None] - lines[None, :] + grid.cumulative
        np.testing.assert_allclose(
            grid.survival, exceedance, rtol=0.0, atol=_T_PAIR_ATOL
        )

    @parameterized.named_parameters(*_t_cases(*_T_CLOSED_FORM_DFS, *_T_QUADRATURE_DFS))
    def test_exchanged_variables_give_the_transpose(self, case: _TCase) -> None:
        """C(u, v) = C(v, u): the two variables of a pair are exchangeable."""
        grid = _t_grid(case)
        for values in (grid.cumulative, grid.survival):
            np.testing.assert_allclose(values, values.T, rtol=0.0, atol=_T_PAIR_ATOL)
        # A cell combines four values, so two cells differ by twice as much
        # as a cell's own tolerance at most.
        np.testing.assert_allclose(
            grid.cell_probability,
            grid.cell_probability.T,
            rtol=0.0,
            atol=2 * _T_CELL_ATOL,
        )

    @parameterized.named_parameters(*_t_cases(*_T_CLOSED_FORM_DFS, *_T_QUADRATURE_DFS))
    def test_values_are_monotone_probabilities(self, case: _TCase) -> None:
        """Cumulative values rise and survival values fall along both axes."""
        for resolution in (_PlotResolution.RESOLUTION.value, _T_FINE_RESOLUTION):
            self._assert_valid(_t_grid(case, resolution))

    @parameterized.named_parameters(*_T_OUTSIDE_CASES)
    def test_values_stay_valid_outside_the_accurate_range(
        self, df: float, rho: float
    ) -> None:
        """Beyond df 1 to 50 or correlations of +-0.999 a grid is still valid."""
        for resolution in (_PlotResolution.RESOLUTION.value, _T_FINE_RESOLUTION):
            grid = _t_grid(_TCase(df, rho), resolution)
            self.assertEqual(grid.cumulative.shape[0], resolution + 1)
            self._assert_valid(grid)

    @parameterized.named_parameters(*_t_scipy_cases())
    def test_values_match_scipy_multivariate_t(self, case: _TCase) -> None:
        """The cumulative values agree with scipy's CDF, a coarse check."""
        actual = _t_grid(case).cumulative
        chosen = np.array(_T_SCIPY_LINES)
        quantiles = stats.t.ppf(_grid_lines()[chosen], case.df)
        distribution = stats.multivariate_t(
            shape=[[1.0, case.rho], [case.rho, 1.0]], df=case.df
        )
        expected = np.array(
            [
                [
                    distribution.cdf(
                        [first, second],
                        maxpts=_T_SCIPY_MAXPTS,
                        random_state=_T_SCIPY_SEED,
                    )
                    for second in quantiles
                ]
                for first in quantiles
            ]
        )
        np.testing.assert_allclose(
            actual[np.ix_(chosen, chosen)], expected, rtol=0.0, atol=_T_SCIPY_ATOL
        )

    def test_pair_values_match_three_variable_model_cdf(self) -> None:
        """A pair's values equal the 3-variable model's CDF with the third above."""
        kernel = _t_kernel()
        model = _t_model()
        lines = _grid_lines()
        chosen = np.arange(0, lines.shape[0], _T_MODEL_LINE_STEP)
        expected = _model_pair_cdf(model, lines[chosen])
        self.assertGreater(model.dim, _NUM_COLUMNS)
        for first, second in itertools.permutations(range(model.dim), 2):
            grid = kernel(model.correlation[first, second], model.df, lines)
            np.testing.assert_allclose(
                np.asarray(grid.cumulative)[np.ix_(chosen, chosen)],
                expected[first, second],
                rtol=0.0,
                atol=_T_MODEL_ATOL,
            )

    def test_node_count_sets_the_accuracy(self) -> None:
        """More nodes hold the tolerance, and one node a segment doesn't."""
        kernel = _t_kernel()
        case = _TCase(_T_HARD_DF, _T_HARD_CORRELATION)
        lines = _grid_lines()
        default = _PlotKernel.BVT_NODES.value
        expected = _t_closed_form(case)[0]
        doubled = np.asarray(
            kernel(case.rho, case.df, lines, nodes=2 * default).cumulative
        )
        single = np.asarray(kernel(case.rho, case.df, lines, nodes=1).cumulative)
        np.testing.assert_allclose(doubled, expected, rtol=0.0, atol=_T_ATOL)
        # A one-point rule can't follow the integrand's step, so its error
        # shows that the argument reaches the rule.
        self.assertGreater(np.abs(single - expected).max(), _T_ATOL)

    def test_new_parameters_compile_nothing(self) -> None:
        """A new correlation, df or set of grid lines reuses the compilation."""
        kernel = _t_kernel()
        lines = _grid_lines()
        low, high = _OTHER_WINDOW
        other_lines = np.linspace(low, high, lines.shape[0])
        inputs = (
            (0.3, 5.0, lines),
            (-0.95, 5.0, lines),
            (0.3, 25.2, lines),
            (0.3, 5.0, other_lines),
        )
        messages = _record_jax_log(self)

        kernel(*inputs[0])
        with jax.log_compiles():
            for arguments in inputs[1:]:
                kernel(*arguments)

        compiled = [m for m in messages if m.startswith(_COMPILE_MESSAGE)]
        self.assertEqual(compiled, [])


class DependenceTest(parameterized.TestCase):
    """Kendall's tau of every pair of chosen variables, for both families."""

    def _assert_tau_matrix(self, tau: np.ndarray, size: int) -> None:
        """Assert that a result is a matrix of Kendall's tau values.

        A figure's lower triangle must mirror its upper one and a variable's
        tau with itself is 1 by definition, so both are compared exactly, not
        within a tolerance.

        Args:
            tau: The kernel's result.
            size: The number of chosen variables k.
        """
        self.assertEqual(tau.dtype, np.float64)
        self.assertEqual(tau.shape, (size, size))
        np.testing.assert_array_equal(tau, tau.T)
        np.testing.assert_array_equal(np.diag(tau), np.ones(size))
        self.assertTrue(np.all((tau >= -1.0) & (tau <= 1.0)))

    @parameterized.named_parameters(*_t_dependence_cases())
    def test_student_t_values_match_arcsine(
        self, num_columns: int, dependence: float
    ) -> None:
        """Every pair's value is (2/pi) arcsin of the pair's correlation."""
        correlation = _factor_correlation(num_columns, dependence)
        kernel = _t_dependence_kernel()
        actual = np.asarray(kernel(correlation, _all_columns(num_columns)))
        self._assert_tau_matrix(actual, num_columns)
        np.testing.assert_allclose(
            actual, _arcsine_tau(correlation), rtol=0.0, atol=_DEPENDENCE_ATOL
        )
        # tau has the sign of the correlation, and is 0 exactly where it is.
        np.testing.assert_array_equal(np.sign(actual), np.sign(correlation))

    @parameterized.named_parameters(*_t_dependence_cases())
    def test_student_t_selection_keeps_its_order(
        self, num_columns: int, dependence: float
    ) -> None:
        """A selection's matrix holds its variables' pairs, in its order."""
        correlation = _factor_correlation(num_columns, dependence)
        variables = _DEPENDENCE_SELECTIONS[num_columns]
        kernel = _t_dependence_kernel()
        actual = np.asarray(kernel(correlation, variables))
        expected = _arcsine_tau(correlation[np.ix_(variables, variables)])
        self._assert_tau_matrix(actual, len(variables))
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=_DEPENDENCE_ATOL)

    def test_student_t_values_come_from_a_model_correlation(self) -> None:
        """A model's stored correlation gives the model's pairs' values."""
        model = _t_model()
        kernel = _t_dependence_kernel()
        actual = np.asarray(kernel(model.correlation, _all_columns(model.dim)))
        expected = _arcsine_tau(np.array(_T_MODEL_CORRELATION))
        self._assert_tau_matrix(actual, model.dim)
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=_DEPENDENCE_ATOL)

    def test_student_t_new_values_compile_nothing(self) -> None:
        """A new correlation or selection of the same size reuses the compilation."""
        kernel = _t_dependence_kernel()
        num_columns = _DEPENDENCE_COLUMN_COUNTS[1]
        variables = _DEPENDENCE_SELECTIONS[num_columns]
        correlation = _factor_correlation(num_columns, -0.6)
        inputs = (
            (correlation, variables),
            (_factor_correlation(num_columns, _OTHER_STRENGTH), variables),
            (correlation, variables[::-1]),
        )
        messages = _record_jax_log(self)

        kernel(*inputs[0])
        with jax.log_compiles():
            for arguments in inputs[1:]:
                kernel(*arguments)

        compiled = [m for m in messages if m.startswith(_COMPILE_MESSAGE)]
        self.assertEqual(compiled, [])

    @parameterized.named_parameters(*_dependence_cases())
    def test_empirical_beta_values_match_reference(self, case: _DependenceCase) -> None:
        """Every pair's value is scipy's tau-b of the two rank columns."""
        ranks = _dependence_ranks(case)
        actual = _beta_dependence(case, _all_columns(case.num_columns))
        # Only the tied fixtures exercise half ranks, and theirs are heavy: a
        # column has fewer distinct ranks than a fifth of its rows.
        self.assertEqual(bool(np.any(ranks % 1 == 0.5)), case.ties)
        if case.ties:
            self.assertLess(np.unique(ranks[:, 0]).size, case.num_rows / 5)
        self._assert_tau_matrix(actual, case.num_columns)
        np.testing.assert_allclose(
            actual, _reference_dependence(case), rtol=0.0, atol=_DEPENDENCE_ATOL
        )

    @parameterized.named_parameters(*_selection_cases())
    def test_empirical_beta_selection_keeps_its_order(
        self, case: _DependenceCase
    ) -> None:
        """A selection's matrix holds its columns' pairs, in its order."""
        variables = _DEPENDENCE_SELECTIONS[case.num_columns]
        actual = _beta_dependence(case, variables)
        expected = _reference_dependence(case)[np.ix_(variables, variables)]
        self._assert_tau_matrix(actual, len(variables))
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=_DEPENDENCE_ATOL)

    def test_empirical_beta_values_come_from_a_model_ranks(self) -> None:
        """A fitted model's stored ranks give the tau-b of the data it was fit to."""
        model = _fitted_model()
        kernel = _beta_dependence_kernel()
        variables = _all_columns(model.dim)
        actual = np.asarray(kernel(model.ranks, model.num_rows, variables))
        data = _pair_data(_PairCase(model.dim, -0.6, _MODEL_ROW_COUNT, ties=False))
        self._assert_tau_matrix(actual, model.dim)
        # Ranking is increasing, so the ranks' tau-b is the data's.
        np.testing.assert_allclose(
            actual, _reference_tau_b(data), rtol=0.0, atol=_DEPENDENCE_ATOL
        )

    def test_empirical_beta_new_values_in_one_band_compile_nothing(self) -> None:
        """New ranks, a new selection or a row count in the band reuse it."""
        first, same_band = _BAND_ROW_COUNTS
        self.assertEqual(padded_row_count(first), padded_row_count(same_band))
        kernel = _beta_dependence_kernel()
        num_columns = _DEPENDENCE_COLUMN_COUNTS[1]
        variables = _DEPENDENCE_SELECTIONS[num_columns]
        ranks, tied, more = (
            _pad(_dependence_ranks(_DependenceCase(num_columns, 0.8, num_rows, ties)))
            for num_rows, ties in ((first, False), (first, True), (same_band, False))
        )
        inputs = (
            (ranks, first, variables),
            (tied, first, variables),
            (ranks, first, variables[::-1]),
            (more, same_band, variables),
        )
        messages = _record_jax_log(self)

        kernel(*inputs[0])
        with jax.log_compiles():
            for arguments in inputs[1:]:
                kernel(*arguments)

        compiled = [m for m in messages if m.startswith(_COMPILE_MESSAGE)]
        self.assertEqual(compiled, [])


if __name__ == "__main__":
    absltest.main()
