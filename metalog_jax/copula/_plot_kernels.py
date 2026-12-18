# Copyright: Travis Jefferies 2026
"""The numerical kernels behind a copula plot's panels.

A copula plot draws the model's own numbers, so its panels come from the same
beta CDFs as the model's evaluators. The empirical beta copula (Segers, Sibuya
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

Classes:
    EmpiricalBetaPairGrid: Every pair margin's values on the product grid.
    _PairSums: The sums over rows a pair grid is built from (private).

Functions:
    empirical_beta_margin: Each variable's cumulative margin at the grid lines.
    empirical_beta_pair_grid: Every pair's cumulative, survival and cell values.
    _logits: The logits of probabilities inside (0, 1) (private).
    _lattice_windows: One rank-lattice window per grid line (private).
    _tile_tails: One tile's beta CDFs and complements, 0 on dead rows (private).
    _tile_cdf_sums: One tile's sum over its live rows of each beta CDF (private).
    _pair_products: Every pair's sum over the rows of products (private).
    _tile_pair_sums: One tile's sums for every pair and each variable (private).
    _sum_row_tiles: Sum a tile's values over the tiles that hold a real row (private).
    _floored_cells: Cell probabilities from cumulative values, at least 0 (private).

See Also:
    metalog_jax.copula._lattice: The rank lattice the beta CDFs are read from.
    metalog_jax.copula._ranks: Pads the ranks into the layout read here.
    metalog_jax.copula.enums: ``_PlotKernel``, the tile size used here.
    metalog_jax.copula.empirical_beta: The model whose margins these are.
    scipy.special.betainc: The reference the tests compare against.

References:
    Segers, J., Sibuya, M., & Tsukahara, H. (2017). The empirical beta copula.
    Journal of Multivariate Analysis, 155, 35-51.
    https://doi.org/10.1016/j.jmva.2016.11.010
"""

import functools
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.typing import ArrayLike

from metalog_jax.copula._lattice import (
    LatticeWindow,
    beta_cdf_window,
    gather_ranks,
    lattice_log_norm,
)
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
