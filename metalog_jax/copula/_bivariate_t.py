# Copyright: Travis Jefferies 2026
"""A Student-t copula's pair margin on a product grid.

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

Classes:
    BivariateTGrid: One Student-t pair margin's values on the product grid.

Functions:
    bivariate_t_grid: A Student-t pair's cumulative, survival and cell values.
    _gauss_legendre: A Gauss-Legendre rule's points and weights (private).
    _t_density: The Student-t density (private).
    _conditional_scale: The scale of one t variable given the other (private).
    _tail_edges: Sub-interval ends graded into the t distribution's tails (private).
    _step_edges: Sub-interval ends graded around each column's step (private).
    _segment_edges: Each column's sorted sub-interval ends (private).
    _bivariate_t_cumulative: The bivariate t CDF on a product grid (private).

See Also:
    metalog_jax.copula._plot_kernels: The empirical beta grids and ``_floored_cells``.
    metalog_jax.copula._special: ``t_ppf`` and ``t_cdf``, which the grid uses.
    metalog_jax.copula.enums: ``_PlotKernel``, the quadrature's sizes.
    metalog_jax.copula.student_t: The model whose pair margins this gives.

References:
    Kotz, S., & Nadarajah, S. (2004). Multivariate t Distributions and Their
    Applications. Cambridge University Press.
    https://doi.org/10.1017/CBO9780511550683
    Genz, A. (2004). Numerical computation of rectangular bivariate and
    trivariate normal and t probabilities. Statistics and Computing, 14(3),
    251-260. https://doi.org/10.1023/B:STCO.0000035304.20635.31
    Dunnett, C. W., & Sobel, M. (1954). A bivariate generalization of
    Student's t-distribution, with tables for certain special cases.
    Biometrika, 41(1-2), 153-169. https://doi.org/10.1093/biomet/41.1-2.153
"""

import functools
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.typing import ArrayLike

from metalog_jax.copula._plot_kernels import _floored_cells
from metalog_jax.copula._special import t_cdf, t_ppf
from metalog_jax.copula.enums import _PlotKernel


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
        >>> from metalog_jax.copula._bivariate_t import bivariate_t_grid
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
