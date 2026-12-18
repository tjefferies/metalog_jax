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

Each I_u is read from the copula's rank lattice: one window of the lattice per
grid line holds I_u at every average rank near u (n + 1), and a row gathers its
value from the window at its rank's lattice point. The rows go through the
kernel in tiles of ``_PlotKernel.ROW_TILE``, so its working memory is the
windows and one tile's values, whatever n is. The padded row count n_pad and
the number of grid lines are static and the true row count n is traced, so
every n in one power-of-two band runs through one compiled function.

Functions:
    empirical_beta_margin: Each variable's cumulative margin at the grid lines.
    _logits: The logits of probabilities inside (0, 1) (private).
    _lattice_windows: One rank-lattice window per grid line (private).
    _tile_cdf_sums: One tile's sum over its live rows of each beta CDF (private).
    _sum_row_tiles: Sum a tile's values over the tiles that hold a real row (private).

See Also:
    metalog_jax.copula._lattice: The rank lattice the beta CDFs are read from.
    metalog_jax.copula._ranks: ``pad_rows`` and ``padded_row_count``, which lay
        the ranks out as this module reads them.
    metalog_jax.copula.enums: ``_PlotKernel``, the tile size used here.
    metalog_jax.copula.empirical_beta: The model whose margins these are.
    scipy.special.betainc: The reference the tests compare against.

References:
    Segers, J., Sibuya, M., & Tsukahara, H. (2017). The empirical beta copula.
    Journal of Multivariate Analysis, 155, 35-51.
    https://doi.org/10.1016/j.jmva.2016.11.010
"""

from collections.abc import Callable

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


def _tile_cdf_sums(
    windows: LatticeWindow, ranks: jax.Array, live: jax.Array
) -> jax.Array:
    """Return one tile's sum over its live rows of each row's beta CDFs.

    ``gather_ranks`` reads one window at ranks of any shape, so one call per
    grid line, under ``jax.vmap``, gives the tile's (m, tile, k) beta CDFs.

    Args:
        windows: The m grid lines' windows, from ``_lattice_windows``.
        ranks: The (tile, k) average ranks of the tile's rows.
        live: The (tile,) row mask: True on a real row that no earlier tile
            covered.

    Returns:
        jax.Array: The (m, k) sums of I_u(R_ij, n + 1 - R_ij) over the live
        rows i, one per grid line u and variable j.
    """
    cdf, _ = jax.vmap(gather_ranks, in_axes=(0, None))(windows, ranks)
    return jnp.sum(jnp.where(live[:, None], cdf, 0.0), axis=1)


def _sum_row_tiles(
    tile_sums: Callable[[jax.Array, jax.Array], jax.Array],
    ranks: jax.Array,
    num_rows: jax.Array,
    init: jax.Array,
) -> jax.Array:
    """Sum a tile's values over the fixed-size tiles that hold a real row.

    A tile holds min(``_PlotKernel.ROW_TILE``, n_pad) rows, sliced out of the
    ranks inside a ``lax.fori_loop``, so no temporary grows with n_pad. Real
    rows come first, so only the ceil(n / tile) tiles that hold one run; the
    trip count is traced, so the loop is never unrolled. When the tile size
    doesn't divide n_pad, the last tile ends at the last row, overlapping the
    one before, and its rows that the earlier tile covered are marked dead, so
    each real row is live in exactly one tile.

    Args:
        tile_sums: Maps a tile's (tile, k) ranks and its (tile,) live mask to
            the tile's sums over its live rows.
        ranks: The (n_pad, k) padded average ranks, real rows first.
        num_rows: The true row count n, a traced integer.
        init: Zeros of the shape and dtype ``tile_sums`` returns.

    Returns:
        jax.Array: The sums over all n real rows.
    """
    num_padded_rows = ranks.shape[0]
    tile = min(_PlotKernel.ROW_TILE.value, num_padded_rows)
    offsets = jnp.arange(tile)

    def add_tile(index: jax.Array, total: jax.Array) -> jax.Array:
        first = index * tile
        start = jnp.minimum(first, num_padded_rows - tile)
        rows = start + offsets
        live = (rows >= first) & (rows < num_rows)
        return total + tile_sums(lax.dynamic_slice_in_dim(ranks, start, tile), live)

    num_tiles = (num_rows + tile - 1) // tile
    return lax.fori_loop(0, num_tiles, add_tile, init)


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
    sums = _sum_row_tiles(tile_sums, ranks, num_rows, init)
    return sums.T / num_rows.astype(jnp.float64)
