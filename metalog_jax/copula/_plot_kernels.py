# Copyright: Travis Jefferies 2026
"""The numerical kernels behind a copula plot's panels.

A copula plot draws the model's own numbers, so an empirical beta copula's
panels come from the same beta CDFs as the model's evaluators. The empirical
beta copula (Segers, Sibuya
& Tsukahara 2017) is the mean over the n rows of data of a product of
Beta(R_ij, n + 1 - R_ij) distributions, R_ij being row i's average rank in
column j. Integrating every variable but j out of it leaves the mean of
column j's beta distributions, so variable j's cumulative margin is

    C_j(u) = (1/n) sum_i I_u(R_ij, n + 1 - R_ij),

which is u when the column has no ties, and not otherwise.

Integrating every variable but i and j out leaves the empirical beta copula of
those two rank columns, so with F_ri the CDF of Beta(R_ri, n + 1 - R_ri) the
pair's cumulative and joint exceedance probabilities on a product grid are

    C_ij(u, v) = (1/n) sum_r F_ri(u) F_rj(v),

    S_ij(u, v) = (1/n) sum_r (1 - F_ri(u)) (1 - F_rj(v)).

Each I_u is read from the copula's rank lattice: one window of the lattice per
grid line holds I_u and 1 - I_u, each summed on its own, at every average rank
near u (n + 1), and a row gathers its values from the window at its rank's
lattice point. The rows go through a kernel in tiles of
``_PlotKernel.ROW_TILE``, so its working memory is the windows, one tile's
values and the sums, whatever n is. The padded row count n_pad, the number of
plotted variables and the number of grid lines are static and the true row
count n is traced, so every n in one power-of-two band runs through one
compiled function.

A pair of variables of a Student-t copula follows the bivariate t copula with
the pair's correlation rho and the model's degrees of freedom nu. Given the
first of two such t variables at x, the second is a t variable with nu + 1
degrees of freedom, location rho x and scale
s(x) = sqrt((1 - rho^2) (nu + x^2) / (nu + 1)) (Kotz & Nadarajah 2004), so
with f and T the t density and CDF, and h and k the nu-degree t quantiles of
u and v,

    C(u, v) = integral over x <= h of f_nu(x) T_(nu+1)((k - rho x) / s(x)) dx.

``bivariate_t_grid`` computes it by Gauss-Legendre quadrature on
sub-intervals that are graded towards the two places the integrand changes
fastest. The number of sub-intervals is fixed and their ends are traced
values, so one compiled function serves every rho, nu and set of grid lines
of one count.

The dependence view shows Kendall's tau of every pair of plotted variables. A
Student-t copula's is the population value its correlation implies,
(2/pi) arcsin(rho), which doesn't depend on the degrees of freedom (Lindskog,
McNeil & Schmock 2003). An empirical beta copula's is the sample's tau-b
(Kendall 1945) of the average ranks it stores, which is that of the data it
was fitted to, because ranking is increasing.

Classes:
    EmpiricalBetaPairGrid: Every pair margin's values on the product grid.
    BivariateTGrid: One Student-t pair margin's values on the product grid.
    _PairSums: The sums over rows a pair grid is built from (private).

Functions:
    empirical_beta_margin: Each variable's cumulative margin at the grid lines.
    empirical_beta_pair_grid: Every pair's cumulative, survival and cell values.
    bivariate_t_grid: A Student-t pair's cumulative, survival and cell values.
    student_t_dependence: Kendall's tau a Student-t correlation implies.
    empirical_beta_dependence: Kendall's tau-b of the chosen rank columns.
    _logits: The logits of probabilities inside (0, 1) (private).
    _lattice_windows: One rank-lattice window per grid line (private).
    _tile_tails: One tile's beta CDFs and complements, 0 on dead rows (private).
    _tile_cdf_sums: One tile's sum over its live rows of each beta CDF (private).
    _pair_products: Every pair's sum over the rows of products (private).
    _tile_pair_sums: One tile's sums for every pair and each variable (private).
    _sum_row_tiles: Sum a tile's values over the tiles that hold a real row (private).
    _floored_cells: Cell probabilities from cumulative values, at least 0 (private).
    _gauss_legendre: A Gauss-Legendre rule's points and weights (private).
    _t_density: The Student-t density (private).
    _conditional_scale: The scale of one t variable given the other (private).
    _tail_edges: Sub-interval ends graded into the t distribution's tails (private).
    _step_edges: Sub-interval ends graded around each column's step (private).
    _segment_edges: Each column's sorted sub-interval ends (private).
    _bivariate_t_cumulative: The bivariate t CDF on a product grid (private).

See Also:
    metalog_jax.copula._lattice: The rank lattice the beta CDFs are read from.
    metalog_jax.copula._ranks: Pads the ranks; ``kendall_tau_b`` is its tau-b.
    metalog_jax.copula._special: ``t_ppf`` and ``t_cdf``, which the t grid uses.
    metalog_jax.copula.enums: ``_PlotKernel``, the tile size and quadrature sizes.
    metalog_jax.copula.empirical_beta: The model whose margins these are.
    metalog_jax.copula.student_t: The model whose pair margins the t grid gives.
    scipy.special.betainc: The reference the tests compare against.

References:
    Segers, J., Sibuya, M., & Tsukahara, H. (2017). The empirical beta copula.
    Journal of Multivariate Analysis, 155, 35-51.
    https://doi.org/10.1016/j.jmva.2016.11.010
    Kotz, S., & Nadarajah, S. (2004). Multivariate t Distributions and Their
    Applications. Cambridge University Press.
    https://doi.org/10.1017/CBO9780511550683
    Genz, A. (2004). Numerical computation of rectangular bivariate and
    trivariate normal and t probabilities. Statistics and Computing, 14(3),
    251-260. https://doi.org/10.1023/B:STCO.0000035304.20635.31
    Dunnett, C. W., & Sobel, M. (1954). A bivariate generalization of
    Student's t-distribution, with tables for certain special cases.
    Biometrika, 41(1-2), 153-169. https://doi.org/10.1093/biomet/41.1-2.153
    Lindskog, F., McNeil, A., & Schmock, U. (2003). Kendall's tau for
    elliptical distributions. In Credit Risk: Measurement, Evaluation and
    Management (pp. 149-156). Physica-Verlag.
    https://doi.org/10.1007/978-3-642-59365-9_8
    Kendall, M. G. (1945). The treatment of ties in ranking problems.
    Biometrika, 33(3), 239-251. https://doi.org/10.1093/biomet/33.3.239
"""

import functools
import math
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.typing import ArrayLike

from metalog_jax.copula import _ranks
from metalog_jax.copula._lattice import (
    LatticeWindow,
    beta_cdf_window,
    gather_ranks,
    lattice_log_norm,
)
from metalog_jax.copula._special import t_cdf, t_ppf
from metalog_jax.copula.enums import _PlotKernel


def _logits(probabilities: jax.Array) -> jax.Array:
    """Return the logits log(p) - log(1 - p) of probabilities inside (0, 1).

    Args:
        probabilities: float64 probabilities strictly between 0 and 1.

    Returns:
        jax.Array: The logits, of the same shape.
    """
    return jnp.log(probabilities) - jnp.log1p(-probabilities)


def _lattice_windows(
    probabilities: jax.Array, num_rows: jax.Array, num_padded_rows: int
) -> LatticeWindow:
    """Return one rank-lattice window per grid line.

    ``beta_cdf_window`` takes one query, so the grid lines go through it under
    ``jax.vmap``; the lattice's constants are computed once for all of them.

    Args:
        probabilities: The (m,) grid lines, strictly between 0 and 1.
        num_rows: The true row count n, traced.
        num_padded_rows: The padded row count n_pad, static.

    Returns:
        LatticeWindow: The windows, each field with a leading axis of m.
    """
    log_norm = lattice_log_norm(num_rows, num_padded_rows)
    return jax.vmap(beta_cdf_window, in_axes=(0, None, None))(
        _logits(probabilities), num_rows, log_norm
    )


class EmpiricalBetaPairGrid(NamedTuple):
    """Every pair margin of an empirical beta copula on the product grid.

    For k plotted variables and m grid lines u_0 < ... < u_(m-1), with F_ri
    the CDF of Beta(R_ri, n + 1 - R_ri). Pair (j, i)'s panel is the transpose
    of pair (i, j)'s, and entry [i, i] is variable i paired with itself, not
    its margin.

    Attributes:
        cumulative: (k, k, m, m) float64. Entry [i, j, a, b] is
            (1/n) sum_r F_ri(u_a) F_rj(u_b): the probability that variable i
            is at or below grid line a and variable j at or below grid line b.
        survival: (k, k, m, m) float64. Entry [i, j, a, b] is
            (1/n) sum_r (1 - F_ri(u_a)) (1 - F_rj(u_b)): the probability that
            both variables exceed their grid lines.
        cell_probability: (k, k, m - 1, m - 1) float64. Entry [i, j, a, b] is
            the probability of the cell between grid lines a and a + 1 of
            variable i and b and b + 1 of variable j: the second difference
            of ``cumulative``, floored at 0.
        margin: (k, m) float64. Row j is variable j's cumulative margin
            (1/n) sum_r F_rj at the grid lines, as ``empirical_beta_margin``
            gives it.
    """

    cumulative: jax.Array
    survival: jax.Array
    cell_probability: jax.Array
    margin: jax.Array


class BivariateTGrid(NamedTuple):
    """One pair margin of a Student-t copula on the product grid.

    For m grid lines u_0 < ... < u_(m-1) and C the bivariate t copula of the
    pair.

    Attributes:
        cumulative: (m, m) float64. Entry [a, b] is C(u_a, u_b): the
            probability that the first variable is at or below grid line a
            and the second at or below grid line b.
        survival: (m, m) float64. Entry [a, b] is C(1 - u_a, 1 - u_b): the
            probability that both variables exceed their grid lines.
        cell_probability: (m - 1, m - 1) float64. Entry [a, b] is the
            probability of the cell between grid lines a and a + 1 of the
            first variable and b and b + 1 of the second: the second
            difference of ``cumulative``, floored at 0.
    """

    cumulative: jax.Array
    survival: jax.Array
    cell_probability: jax.Array


class _PairSums(NamedTuple):
    """The sums over rows that a pair grid is built from, before the 1/n.

    Attributes:
        cumulative: The (k, k, m, m) sums of products of two beta CDFs.
        survival: The (k, k, m, m) sums of products of two complements.
        margin: The (m, k) sums of the beta CDFs.
    """

    cumulative: jax.Array
    survival: jax.Array
    margin: jax.Array


def _tile_tails(
    windows: LatticeWindow, ranks: jax.Array, live: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Return one tile's beta CDFs and their complements, 0 on its dead rows.

    ``gather_ranks`` reads one window at ranks of any shape, so one call per
    grid line, under ``jax.vmap``, gives the tile's values at every grid line.
    The complement is the window's own, summed along the lattice chain from
    the other end, so it keeps its relative accuracy where the CDF is near 1.

    Args:
        windows: The m grid lines' windows, from ``_lattice_windows``.
        ranks: The (tile, k) average ranks of the tile's rows.
        live: The (tile,) row mask: True on a real row that no earlier tile
            covered.

    Returns:
        tuple[jax.Array, jax.Array]: The (m, tile, k) values of
        I_u(R_ij, n + 1 - R_ij) and of 1 - I_u(R_ij, n + 1 - R_ij), one per
        grid line u, row i and variable j, each 0 where the row isn't live.
    """
    cdf, complement = jax.vmap(gather_ranks, in_axes=(0, None))(windows, ranks)
    mask = live[:, None]
    return jnp.where(mask, cdf, 0.0), jnp.where(mask, complement, 0.0)


def _tile_cdf_sums(
    windows: LatticeWindow, ranks: jax.Array, live: jax.Array
) -> jax.Array:
    """Return one tile's sum over its live rows of each row's beta CDFs.

    Args:
        windows: The m grid lines' windows, from ``_lattice_windows``.
        ranks: The (tile, k) average ranks of the tile's rows.
        live: The (tile,) row mask: True on a real row that no earlier tile
            covered.

    Returns:
        jax.Array: The (m, k) sums of I_u(R_ij, n + 1 - R_ij) over the live
        rows i, one per grid line u and variable j.
    """
    cdf, _ = _tile_tails(windows, ranks, live)
    return jnp.sum(cdf, axis=1)


def _pair_products(values: jax.Array) -> jax.Array:
    """Return every pair's sum over the rows of products of two values.

    The values are laid out as one (tile, m k) matrix X, one column per grid
    line and variable, so all k^2 pairs come from the single matrix product
    X^T X: (m k)^2 sums of ``tile`` products each.

    Args:
        values: The (m, tile, k) values, one per grid line, row and variable.

    Returns:
        jax.Array: The (k, k, m, m) sums: entry [i, j, a, b] is the sum over
        the rows r of values[a, r, i] * values[b, r, j].
    """
    num_lines, tile, num_variables = values.shape
    columns = jnp.moveaxis(values, 1, 0).reshape(tile, num_lines * num_variables)
    products = (columns.T @ columns).reshape(
        num_lines, num_variables, num_lines, num_variables
    )
    return jnp.transpose(products, (1, 3, 0, 2))


def _tile_pair_sums(
    windows: LatticeWindow, ranks: jax.Array, live: jax.Array
) -> _PairSums:
    """Return one tile's sums over its live rows for every pair and variable.

    Args:
        windows: The m grid lines' windows, from ``_lattice_windows``.
        ranks: The (tile, k) average ranks of the tile's rows.
        live: The (tile,) row mask: True on a real row that no earlier tile
            covered.

    Returns:
        _PairSums: The tile's sums of products of two beta CDFs, of products
        of two complements, and of the beta CDFs themselves.
    """
    cdf, complement = _tile_tails(windows, ranks, live)
    return _PairSums(
        _pair_products(cdf), _pair_products(complement), jnp.sum(cdf, axis=1)
    )


def _sum_row_tiles[SumsT](
    tile_sums: Callable[[jax.Array, jax.Array], SumsT],
    ranks: jax.Array,
    num_rows: jax.Array,
    init: SumsT,
    row_tile: int,
) -> SumsT:
    """Sum a tile's values over the fixed-size tiles that hold a real row.

    A tile holds min(``row_tile``, n_pad) rows, sliced out of the ranks inside
    a ``lax.fori_loop``, so no temporary grows with n_pad. Real rows come
    first, so only the ceil(n / tile) tiles that hold one run; the trip count
    is traced, so the loop is never unrolled. When the tile size doesn't
    divide n_pad, the last tile ends at the last row, overlapping the one
    before, and its rows that the earlier tile covered are marked dead, so
    each real row is live in exactly one tile.

    Args:
        tile_sums: Maps a tile's (tile, k) ranks and its (tile,) live mask to
            the tile's sums over its live rows: an array, or a tuple of them.
        ranks: The (n_pad, k) padded average ranks, real rows first.
        num_rows: The true row count n, a traced integer.
        init: Zeros of the structure, shapes and dtype ``tile_sums`` returns.
        row_tile: The most rows in a tile, static.

    Returns:
        SumsT: The sums over all n real rows, in the structure of ``init``.
    """
    num_padded_rows = ranks.shape[0]
    tile = min(row_tile, num_padded_rows)
    offsets = jnp.arange(tile)

    def add_tile(index: jax.Array, total: SumsT) -> SumsT:
        first = index * tile
        start = jnp.minimum(first, num_padded_rows - tile)
        rows = start + offsets
        live = (rows >= first) & (rows < num_rows)
        sums = tile_sums(lax.dynamic_slice_in_dim(ranks, start, tile), live)
        return jax.tree.map(jnp.add, total, sums)

    num_tiles = (num_rows + tile - 1) // tile
    return lax.fori_loop(0, num_tiles, add_tile, init)


def _floored_cells(cumulative: jax.Array) -> jax.Array:
    """Return each grid cell's probability from cumulative values, at least 0.

    A cell's probability is the cumulative value at its upper corner, less
    those at the two corners beside it, plus the one at its lower corner: the
    second difference over the last two axes. Rounding can leave a cell of
    almost no probability just below 0, so the result is floored at 0.

    Args:
        cumulative: The (..., m, m) cumulative values on a product grid.

    Returns:
        jax.Array: The (..., m - 1, m - 1) cell probabilities.
    """
    differences = jnp.diff(jnp.diff(cumulative, axis=-2), axis=-1)
    return jnp.maximum(differences, 0.0)


@jax.jit
def empirical_beta_margin(
    ranks: ArrayLike, num_rows: ArrayLike, probabilities: ArrayLike
) -> jax.Array:
    """Return each variable's cumulative margin of the empirical beta copula.

    Variable j's margin at a grid line u is the mean over the n rows of the
    CDF at u of Beta(R_ij, n + 1 - R_ij) (Segers, Sibuya & Tsukahara 2017):
    C_j(u) = (1/n) sum_i I_u(R_ij, n + 1 - R_ij). A column without ties has
    C_j(u) = u; average ranks of tied data give a margin that isn't uniform. A
    grid step's probability is the difference of two neighboring values along
    a row.

    Each I_u comes from the copula's rank lattice, within a relative 1e-10 of
    ``scipy.special.betainc``, so the margin is within an absolute 1e-10 of the
    row-by-row mean. The rows run in tiles of ``_PlotKernel.ROW_TILE``: the
    working memory is the m lattice windows and one tile's m x tile x k beta
    CDFs, and doesn't grow with n.

    The padded row count n_pad, the number of variables k and the number of
    grid lines m are static, through the shapes. The true row count is traced,
    so every row count in one power-of-two band shares one compilation.

    Args:
        ranks: The (n_pad, k) float64 padded average ranks of the plotted
            variables, real rows first, as a fitted model stores them. The
            padded rows are ignored whatever they hold.
        num_rows: The true row count n, an integer of at least 1 and at most
            n_pad.
        probabilities: The (m,) float64 grid lines on the copula scale,
            strictly between 0 and 1.

    Returns:
        jax.Array: The (k, m) float64 margins: row j is C_j at the grid lines.

    Example:
        >>> import jax.numpy as jnp
        >>> from metalog_jax.copula._plot_kernels import empirical_beta_margin
        >>> from metalog_jax.copula._ranks import pad_rows, padded_row_count
        >>> # The second column has a tie: its ranks are 1, 2.5, 2.5 and 4
        >>> ranks = jnp.array([[1.0, 2.5], [2.0, 1.0], [3.0, 2.5], [4.0, 4.0]])
        >>> padded, _ = pad_rows(ranks, padded_row_count(4))
        >>> margin = empirical_beta_margin(padded, 4, jnp.array([0.25, 0.5, 0.75]))
        >>> print([round(float(value), 12) for value in margin[0]])
        [0.25, 0.5, 0.75]
        >>> print([round(float(value), 6) for value in margin[1]])
        [0.235167, 0.5, 0.764833]

    References:
        Segers, J., Sibuya, M., & Tsukahara, H. (2017). The empirical beta
        copula. Journal of Multivariate Analysis, 155, 35-51.
        https://doi.org/10.1016/j.jmva.2016.11.010
    """
    ranks = jnp.asarray(ranks, dtype=jnp.float64)
    probabilities = jnp.asarray(probabilities, dtype=jnp.float64)
    num_rows = jnp.asarray(num_rows)
    windows = _lattice_windows(probabilities, num_rows, ranks.shape[0])

    def tile_sums(tile_ranks: jax.Array, live: jax.Array) -> jax.Array:
        return _tile_cdf_sums(windows, tile_ranks, live)

    init = jnp.zeros((probabilities.shape[0], ranks.shape[1]), dtype=jnp.float64)
    sums = _sum_row_tiles(tile_sums, ranks, num_rows, init, _PlotKernel.ROW_TILE.value)
    return sums.T / num_rows.astype(jnp.float64)


@functools.partial(jax.jit, static_argnames="row_tile")
def empirical_beta_pair_grid(
    ranks: ArrayLike,
    num_rows: ArrayLike,
    probabilities: ArrayLike,
    *,
    row_tile: int = _PlotKernel.ROW_TILE.value,
) -> EmpiricalBetaPairGrid:
    """Return every pair margin of the empirical beta copula on a product grid.

    Integrating all variables but i and j out of the empirical beta copula
    leaves the empirical beta copula of those two rank columns (Segers, Sibuya
    & Tsukahara 2017). With F_ri the CDF of Beta(R_ri, n + 1 - R_ri), its
    cumulative probability at grid lines (u_a, u_b) is
    (1/n) sum_r F_ri(u_a) F_rj(u_b), and the probability that both variables
    exceed them is (1/n) sum_r (1 - F_ri(u_a)) (1 - F_rj(u_b)). One pass over
    the rows gives both for all k^2 ordered pairs, and each variable's margin
    with them.

    Each F_ri and each 1 - F_ri comes from the copula's rank lattice, summed
    separately along the lattice chain, within a relative 1e-10 of
    ``scipy.special.betainc`` and ``betaincc``. A joint exceedance probability
    is therefore a sum of positive products and keeps its relative accuracy in
    the upper tail, where 1 - C_i - C_j + C_ij would cancel. A cell's
    probability is the second difference of the cumulative values, floored at
    0, so a cell shown as 0 has a probability below the values' accuracy, not
    necessarily none.

    The rows run in tiles of ``row_tile``. One tile holds its tile x k x m
    beta CDFs and as many complements, as one (tile, m k) matrix each, and the
    integer lattice positions they were gathered from; a tile adds the two
    matrices' (m k) x (m k) products of columns to the two (k, k, m, m) sums.
    With the m lattice windows, that is all the working memory: about 9 MB a
    matrix at the default tile for 8 variables and 33 grid lines, and nothing
    that grows with n.

    The padded row count n_pad, the number of variables k, the number of grid
    lines m and ``row_tile`` are static. The true row count is traced, so
    every row count in one power-of-two band shares one compilation.

    Args:
        ranks: The (n_pad, k) float64 padded average ranks of the plotted
            variables, real rows first, as a fitted model stores them. The
            padded rows are ignored whatever they hold.
        num_rows: The true row count n, an integer of at least 1 and at most
            n_pad.
        probabilities: The (m,) float64 grid lines on the copula scale,
            strictly between 0 and 1, increasing.
        row_tile: The most rows summed at a time, a static integer of at least
            1. At or above n_pad, every row goes through one tile.

    Returns:
        EmpiricalBetaPairGrid: The pairs' cumulative values, survival values
        and cell probabilities, and the variables' margins.

    Example:
        >>> import jax.numpy as jnp
        >>> from metalog_jax.copula._plot_kernels import empirical_beta_pair_grid
        >>> from metalog_jax.copula._ranks import pad_rows, padded_row_count
        >>> # Two rows that rise together: both variables are low, or both high
        >>> ranks = jnp.array([[1.0, 1.0], [2.0, 2.0]])
        >>> padded, _ = pad_rows(ranks, padded_row_count(2))
        >>> grid = empirical_beta_pair_grid(padded, 2, jnp.array([0.25, 0.75]))
        >>> grid.cumulative.shape, grid.cell_probability.shape
        ((2, 2, 2, 2), (2, 2, 1, 1))
        >>> # ((1 - 0.75^2)^2 + 0.25^4) / 2 at (0.25, 0.25), and above (0.75, 0.75)
        >>> print(round(float(grid.cumulative[0, 1, 0, 0]), 12))
        0.09765625
        >>> print(round(float(grid.survival[0, 1, 1, 1]), 12))
        0.09765625
        >>> # The cell between the grid lines holds a quarter of the probability
        >>> print(round(float(grid.cell_probability[0, 1, 0, 0]), 12))
        0.25
        >>> print([round(float(value), 12) for value in grid.margin[0]])
        [0.25, 0.75]

    References:
        Segers, J., Sibuya, M., & Tsukahara, H. (2017). The empirical beta
        copula. Journal of Multivariate Analysis, 155, 35-51.
        https://doi.org/10.1016/j.jmva.2016.11.010
    """
    ranks = jnp.asarray(ranks, dtype=jnp.float64)
    probabilities = jnp.asarray(probabilities, dtype=jnp.float64)
    num_rows = jnp.asarray(num_rows)
    num_variables, num_lines = ranks.shape[1], probabilities.shape[0]
    windows = _lattice_windows(probabilities, num_rows, ranks.shape[0])

    def tile_sums(tile_ranks: jax.Array, live: jax.Array) -> _PairSums:
        return _tile_pair_sums(windows, tile_ranks, live)

    pairs = jnp.zeros(
        (num_variables, num_variables, num_lines, num_lines), dtype=jnp.float64
    )
    margins = jnp.zeros((num_lines, num_variables), dtype=jnp.float64)
    init = _PairSums(pairs, pairs, margins)
    sums = _sum_row_tiles(tile_sums, ranks, num_rows, init, row_tile)
    count = num_rows.astype(jnp.float64)
    cumulative = sums.cumulative / count
    return EmpiricalBetaPairGrid(
        cumulative,
        sums.survival / count,
        _floored_cells(cumulative),
        sums.margin.T / count,
    )


def _gauss_legendre(nodes: int) -> tuple[jax.Array, jax.Array]:
    """Return a Gauss-Legendre rule's points and weights on [-1, 1].

    Args:
        nodes: The number of points, static.

    Returns:
        tuple[jax.Array, jax.Array]: The (nodes,) points and their weights.
    """
    points, weights = np.polynomial.legendre.leggauss(nodes)
    return jnp.asarray(points), jnp.asarray(weights)


def _t_density(df: jax.Array, x: jax.Array) -> jax.Array:
    """Return the Student-t density, from its logarithm so no power overflows.

    Args:
        df: The degrees of freedom, a positive scalar.
        x: The points.

    Returns:
        jax.Array: The densities, of the shape of ``x``.
    """
    half = 0.5 * (df + 1.0)
    log_norm = lax.lgamma(half) - lax.lgamma(0.5 * df) - 0.5 * jnp.log(df * math.pi)
    return jnp.exp(log_norm - half * jnp.log1p(x * x / df))


def _conditional_scale(rho: jax.Array, df: jax.Array, x: jax.Array) -> jax.Array:
    """Return the scale of one t variable of a pair given the other at x.

    Args:
        rho: The pair's correlation, a scalar inside (-1, 1).
        df: The degrees of freedom of the pair, a positive scalar.
        x: The values of the variable that is given.

    Returns:
        jax.Array: sqrt((1 - rho^2) (df + x^2) / (df + 1)), of the shape of
        ``x``.
    """
    return jnp.sqrt((1.0 - rho * rho) * (df + x * x) / (df + 1.0))


def _tail_edges(df: jax.Array) -> jax.Array:
    """Return sub-interval ends graded into both tails of the t distribution.

    The ends are the t quantiles of the probabilities (1/2) r^-j, with r
    ``_PlotKernel.BVT_GRADING_RATIO`` and j from 0 to
    ``_PlotKernel.BVT_TAIL_LEVELS`` less 1, and their mirror images. Between
    two neighbors the t density changes by a bounded factor whatever the
    degrees of freedom, so a rule of a fixed order integrates it there, and
    the ends reach as far as the distribution's own tails do.

    Args:
        df: The degrees of freedom, a positive scalar.

    Returns:
        jax.Array: The 2 ``BVT_TAIL_LEVELS`` - 1 ends. The smallest is the
        first axis's lower limit of integration.
    """
    levels = jnp.arange(_PlotKernel.BVT_TAIL_LEVELS.value, dtype=jnp.float64)
    ratio = float(_PlotKernel.BVT_GRADING_RATIO.value)
    lower = t_ppf(df, 0.5 * ratio**-levels)
    return jnp.concatenate([lower, -lower[1:]])


def _step_edges(
    rho: jax.Array, df: jax.Array, limits: jax.Array, lower: jax.Array
) -> jax.Array:
    """Return sub-interval ends graded around each column's step.

    Column b's integrand holds the conditional CDF at
    (k_b - rho x) / s(x), which goes from one tail to the other around
    x = k_b / rho, over a width of about s(k_b / rho) / abs(rho): a step when
    rho is near +-1. The ends are that point, clipped into the range of
    integration, and the points at the width times r^j on each side of it,
    with r ``_PlotKernel.BVT_GRADING_RATIO`` and j from 0 to
    ``_PlotKernel.BVT_KINK_LEVELS`` less 1. At rho = 0 there is no step and
    the ends are graded around k_b, where they do no harm.

    Args:
        rho: The pair's correlation, a scalar inside (-1, 1).
        df: The degrees of freedom of the pair, a positive scalar.
        limits: The (m,) t quantiles k_b of the grid lines.
        lower: The lower limit of integration.

    Returns:
        jax.Array: The (m, 2 ``BVT_KINK_LEVELS`` + 1) ends, one row per
        column b. They aren't sorted, and may lie outside the range.
    """
    slope = jnp.where(rho == 0.0, 1.0, rho)
    center = jnp.clip(limits / slope, lower, jnp.max(limits))[:, None]
    width = _conditional_scale(rho, df, center) / jnp.abs(slope)
    levels = jnp.arange(_PlotKernel.BVT_KINK_LEVELS.value, dtype=jnp.float64)
    steps = width * float(_PlotKernel.BVT_GRADING_RATIO.value) ** levels
    return jnp.concatenate([center - steps, center, center + steps], axis=1)


def _segment_edges(rho: jax.Array, df: jax.Array, limits: jax.Array) -> jax.Array:
    """Return each column's sorted sub-interval ends.

    A column's ends are the grid lines' quantiles, the tails' ends and the
    ends around the column's own step, clipped into the range of integration
    and sorted. Clipping and sorting keep their number, so the shape is
    static; an end that is clipped, or equals another, leaves a sub-interval
    of no length, which adds nothing.

    Args:
        rho: The pair's correlation, a scalar inside (-1, 1).
        df: The degrees of freedom of the pair, a positive scalar.
        limits: The (m,) t quantiles of the grid lines.

    Returns:
        jax.Array: The (m, e) ends, row b non-decreasing from the lower limit
        of integration to the largest of ``limits``.
    """
    tails = _tail_edges(df)
    lower = jnp.min(tails)
    shared = jnp.concatenate([limits, tails])
    shared = jnp.broadcast_to(shared, (limits.shape[0], shared.shape[0]))
    edges = jnp.concatenate([shared, _step_edges(rho, df, limits, lower)], axis=1)
    return jnp.sort(jnp.clip(edges, lower, jnp.max(limits)), axis=1)


def _bivariate_t_cumulative(
    rho: jax.Array, df: jax.Array, limits: jax.Array, nodes: int
) -> jax.Array:
    """Return the bivariate t CDF at every pair of the given t quantiles.

    Each column b is the running sum, over its own sub-intervals, of a
    Gauss-Legendre rule applied to f_df(x) T_(df+1)((k_b - rho x) / s(x)),
    read where the running sum reaches each h_a.

    Args:
        rho: The pair's correlation, a scalar inside (-1, 1).
        df: The degrees of freedom of the pair, a positive scalar.
        limits: The (m,) t quantiles of the grid lines, used for both
            variables.
        nodes: The Gauss-Legendre points on each sub-interval, static.

    Returns:
        jax.Array: The (m, m) probabilities: entry [a, b] is that of the
        first variable at or below ``limits[a]`` and the second at or below
        ``limits[b]``.
    """
    points, weights = _gauss_legendre(nodes)
    edges = _segment_edges(rho, df, limits)
    half = 0.5 * jnp.diff(edges, axis=1)
    x = edges[:, :-1, None] + half[:, :, None] * (points + 1.0)
    argument = (limits[:, None, None] - rho * x) / _conditional_scale(rho, df, x)
    integrand = _t_density(df, x) * t_cdf(df + 1.0, argument)
    pieces = half * jnp.sum(integrand * weights, axis=-1)
    running = jnp.pad(jnp.cumsum(pieces, axis=1), ((0, 0), (1, 0)))
    positions = jax.vmap(jnp.searchsorted, in_axes=(0, None))(edges, limits)
    values = jnp.take_along_axis(running, positions, axis=1).T
    return jnp.clip(values, 0.0, 1.0)


@functools.partial(jax.jit, static_argnames="nodes")
def bivariate_t_grid(
    rho: ArrayLike,
    df: ArrayLike,
    probabilities: ArrayLike,
    *,
    nodes: int = _PlotKernel.BVT_NODES.value,
) -> BivariateTGrid:
    """Return one pair margin of a Student-t copula on a product grid.

    Two variables of a Student-t copula follow the bivariate t copula with
    their correlation rho and the model's degrees of freedom nu. Given the
    first t variable at x, the second is a t variable with nu + 1 degrees of
    freedom, location rho x and scale
    s(x) = sqrt((1 - rho^2) (nu + x^2) / (nu + 1)) (Kotz & Nadarajah 2004).
    With h and k the nu-degree t quantiles of u and v, the copula is therefore
    the one-dimensional integral

        C(u, v) = integral over x <= h of f_nu(x) T_(nu+1)((k - rho x) / s(x)) dx,

    of the t density times the conditional t CDF. The probability that both
    variables exceed u and v is C(1 - u, 1 - v), because a t distribution is
    symmetric about 0, and it is computed as that integral, so an upper-tail
    value keeps its accuracy. A cell's probability is the second difference
    of the cumulative values, floored at 0, so a cell shown as 0 has a
    probability below the values' accuracy, not necessarily none.

    The integral is a composite Gauss-Legendre rule of ``nodes`` points a
    sub-interval. A column v_b's sub-intervals end at the grid lines'
    quantiles and at two sets of graded points: the t quantiles of
    probabilities that halve towards 0 and towards 1, which follow the
    density into its tails, and points on each side of x = k_b / rho at
    distances that double from s(k_b / rho) / abs(rho), which follow the
    conditional CDF's step there; the step is what a rule with ungraded
    sub-intervals loses its accuracy to. The number of sub-intervals is fixed
    by ``_PlotKernel``; their ends are traced values, sorted for each column.

    For nu from 1 to 50 and rho within +-0.999 the values are within an
    absolute 1e-9 of the closed form at integer nu (Dunnett & Sobel 1954) and
    of a two-dimensional quadrature otherwise; at the default node count the
    largest error measured was 9e-13. Outside that range the values are
    best-effort: still probabilities that rise along both axes, with no
    stated accuracy. The integral starts at the t quantile of 4e-15, so each
    value leaves out at most that much.

    The number of grid lines m and ``nodes`` are static. ``rho``, ``df`` and
    the grid lines' values are traced, so one compilation serves every pair,
    and the function can be mapped over pairs with ``jax.vmap``.

    Args:
        rho: The pair's correlation, a scalar strictly between -1 and 1.
        df: The degrees of freedom nu, a positive scalar.
        probabilities: The (m,) float64 grid lines on the copula scale,
            strictly between 0 and 1, increasing, used for both variables.
        nodes: The Gauss-Legendre points on each sub-interval, a static
            integer of at least 1. More points lower the error, at a
            proportional cost.

    Returns:
        BivariateTGrid: The pair's cumulative values, survival values and
        cell probabilities.

    Example:
        >>> import jax.numpy as jnp
        >>> from metalog_jax.copula._plot_kernels import bivariate_t_grid
        >>> grid = bivariate_t_grid(0.5, 3.0, jnp.array([0.25, 0.5, 0.75]))
        >>> grid.cumulative.shape, grid.cell_probability.shape
        ((3, 3), (2, 2))
        >>> # Both below their medians: 1/4 + arcsin(rho) / (2 pi), at any df
        >>> print(round(float(grid.cumulative[1, 1]), 9))
        0.333333333
        >>> print(round(float(grid.survival[1, 1]), 9))
        0.333333333
        >>> # The four cells mirror each other about the middle of the grid
        >>> print([round(float(value), 6) for value in grid.cell_probability[0]])
        [0.084341, 0.067527]
        >>> print([round(float(value), 6) for value in grid.cell_probability[1]])
        [0.067527, 0.084341]

    References:
        Kotz, S., & Nadarajah, S. (2004). Multivariate t Distributions and
        Their Applications. Cambridge University Press.
        https://doi.org/10.1017/CBO9780511550683
        Genz, A. (2004). Numerical computation of rectangular bivariate and
        trivariate normal and t probabilities. Statistics and Computing,
        14(3), 251-260. https://doi.org/10.1023/B:STCO.0000035304.20635.31
        Dunnett, C. W., & Sobel, M. (1954). A bivariate generalization of
        Student's t-distribution, with tables for certain special cases.
        Biometrika, 41(1-2), 153-169.
        https://doi.org/10.1093/biomet/41.1-2.153
    """
    rho = jnp.asarray(rho, dtype=jnp.float64)
    df = jnp.asarray(df, dtype=jnp.float64)
    quantiles = t_ppf(df, jnp.asarray(probabilities, dtype=jnp.float64))
    cumulative = _bivariate_t_cumulative(rho, df, quantiles, nodes)
    mirrored = _bivariate_t_cumulative(rho, df, -quantiles[::-1], nodes)
    return BivariateTGrid(cumulative, mirrored[::-1, ::-1], _floored_cells(cumulative))


@jax.jit
def student_t_dependence(
    correlation: ArrayLike, variables: tuple[int, ...]
) -> jax.Array:
    """Return Kendall's tau of every pair of chosen Student-t copula variables.

    Two variables of a Student-t copula with correlation rho have the
    population Kendall's tau (2/pi) arcsin(rho), at any degrees of freedom
    (Lindskog, McNeil & Schmock 2003). It is the value the model implies, not
    a statistic of the data it was fitted to, and it has the sign of rho: a
    correlation of exactly 0 gives exactly 0.

    The pairs above the diagonal are computed and mirrored and the diagonal
    is set to 1, so the matrix equals its transpose exactly whatever rounding
    the stored correlation carries.

    The numbers of variables d and of chosen variables k are static, through
    the shape and the tuple's length. The correlation's values and the chosen
    indexes are traced, so one compilation serves every correlation and every
    selection of one size.

    Args:
        correlation: The model's whole (d, d) float64 correlation matrix,
            entries between -1 and 1.
        variables: The k chosen variables' column indexes, each from 0 to
            d - 1, in the order of the result's rows and columns. They aren't
            checked here: an index outside the range reads the nearest column.

    Returns:
        jax.Array: The (k, k) float64 matrix: entry [a, b] is Kendall's tau of
        ``variables[a]`` and ``variables[b]``, between -1 and 1, with 1 on
        the diagonal.

    Example:
        >>> import jax.numpy as jnp
        >>> from metalog_jax.copula._plot_kernels import student_t_dependence
        >>> correlation = jnp.array(
        ...     [[1.0, 0.5, 0.0], [0.5, 1.0, -1.0], [0.0, -1.0, 1.0]]
        ... )
        >>> # arcsin(0.5) is pi / 6, so the first pair's tau is 1/3
        >>> student_t_dependence(correlation, (0, 1)).round(6).tolist()
        [[1.0, 0.333333], [0.333333, 1.0]]
        >>> # The selection's order is the matrix's: variable 2 comes first
        >>> student_t_dependence(correlation, (2, 0, 1)).round(6).tolist()
        [[1.0, 0.0, -1.0], [0.0, 1.0, 0.333333], [-1.0, 0.333333, 1.0]]

    References:
        Lindskog, F., McNeil, A., & Schmock, U. (2003). Kendall's tau for
        elliptical distributions. In Credit Risk: Measurement, Evaluation and
        Management (pp. 149-156). Physica-Verlag.
        https://doi.org/10.1007/978-3-642-59365-9_8
    """
    correlation = jnp.asarray(correlation, dtype=jnp.float64)
    chosen = jnp.asarray(variables)
    pairs = correlation[chosen[:, None], chosen[None, :]]
    tau = jnp.clip(2.0 / math.pi * jnp.arcsin(pairs), -1.0, 1.0)
    upper = jnp.triu(tau, k=1)
    return upper + upper.T + jnp.eye(chosen.shape[0], dtype=jnp.float64)


@jax.jit
def empirical_beta_dependence(
    ranks: ArrayLike, num_rows: ArrayLike, variables: tuple[int, ...]
) -> jax.Array:
    """Return Kendall's tau-b of every pair of chosen rank columns.

    An empirical beta copula stores the average ranks of the data it was
    fitted to, so its dependence value is the sample's Kendall's tau-b
    (Kendall 1945) of two rank columns, from ``_ranks.kendall_tau_b``: exact
    integer counts of the concordant, discordant and tied pairs of rows.
    Ranking is increasing, so it is the tau-b of the data's own columns. It
    is a statistic of the fitted data, not the Kendall's tau of the smooth
    copula built on the ranks.

    Only the chosen columns are counted, each pair once, so the cost is that
    of k (k - 1) / 2 pairs whatever d is.

    The padded row count n_pad, the number of columns d and the number of
    chosen columns k are static, through the shape and the tuple's length.
    The true row count and the chosen indexes are traced, so one compilation
    serves every selection of one size and every row count in one
    power-of-two band.

    Args:
        ranks: The model's whole (n_pad, d) float64 padded average ranks,
            real rows first, as a fitted model stores them. The padded rows
            are ignored whatever they hold.
        num_rows: The true row count n, an integer of at least 2 and at most
            n_pad.
        variables: The k chosen columns' indexes, each from 0 to d - 1, in
            the order of the result's rows and columns. They aren't checked
            here: an index outside the range reads the nearest column.

    Returns:
        jax.Array: The (k, k) float64 matrix: entry [a, b] is the tau-b of
        columns ``variables[a]`` and ``variables[b]``, between -1 and 1,
        exactly symmetric with 1 on the diagonal. A column whose ranks are
        all equal gives NaN in its row and column, off the diagonal.

    Example:
        >>> import jax.numpy as jnp
        >>> from metalog_jax.copula._plot_kernels import empirical_beta_dependence
        >>> from metalog_jax.copula._ranks import pad_rows, padded_row_count
        >>> # Columns 0 and 2 disagree on one pair of rows in six; 1 reverses 0
        >>> ranks = jnp.array(
        ...     [[1.0, 4.0, 1.0], [2.0, 3.0, 3.0], [3.0, 2.0, 2.0], [4.0, 1.0, 4.0]]
        ... )
        >>> padded, _ = pad_rows(ranks, padded_row_count(4))
        >>> empirical_beta_dependence(padded, 4, (0, 2)).round(6).tolist()
        [[1.0, 0.666667], [0.666667, 1.0]]
        >>> empirical_beta_dependence(padded, 4, (1, 0)).round(6).tolist()
        [[1.0, -1.0], [-1.0, 1.0]]

    References:
        Kendall, M. G. (1945). The treatment of ties in ranking problems.
        Biometrika, 33(3), 239-251. https://doi.org/10.1093/biomet/33.3.239
    """
    ranks = jnp.asarray(ranks, dtype=jnp.float64)
    chosen = ranks[:, jnp.asarray(variables)]
    return jnp.clip(_ranks.kendall_tau_b(chosen, num_rows), -1.0, 1.0)
