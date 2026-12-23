# Copyright: Travis Jefferies 2026
"""Beta CDFs at every point of the rank lattice, by a windowed recurrence.

The empirical beta CDF kernels need I_u(R, n + 1 - R), the CDF of Beta(R,
n + 1 - R) at u, for every average rank R of a column. Average ranks are
multiples of 1/2, so they lie on the lattice a = 1 + j/2, j = 0, ..., 2n - 2:
integer ranks at even j, and the half-integer ranks that ties give at odd j.
Points two apart are linked by I_u(a, b) = I_u(a + 1, b - 1) + T_a(u), with
T_a(u) = u^a (1 - u)^(b - 1) / (a B(a, b)) (DLMF section 8.17(iv)), so I_u at a
lattice point is the sum of the terms above it on its chain plus the chain's
top end, and 1 - I_u is the sum of the terms below it plus the chain's bottom
end. Both are sums of positive numbers, so each keeps its relative accuracy
however small it is.

A Beta(a, n + 1 - a) is sub-Gaussian with variance proxy 1/(4(n + 2)) (Marchal
& Arbel 2017), so lattice points far from a = u(n + 1) have I_u within 1e-30
of 0 or 1. Only a window of ``_RankLattice.WINDOW`` x sqrt(n_pad) points
around u is evaluated, cut from the per-model constants with
``lax.dynamic_slice``; below it I_u reads 1, and above it 0.

The padded row count n_pad is static and the true row count n is traced, so
every n in one power-of-two band runs through one compiled function. The query
comes as a logit t, so log u and log(1 - u) are exact in both tails.

Classes:
    LatticeWindow: One query's beta CDFs over a window of the rank lattice.
    LatticeChain: One query's chain terms over a window, and its ends.

Functions:
    window_size: The static number of lattice points in a window.
    lattice_log_norm: The per-model constants log a + betaln(a, n + 1 - a).
    beta_cdf_window: I_u and 1 - I_u at every lattice point of one query's window.
    beta_window_chain: One query's chain terms T_a(u) and chain ends, unsummed.
    gather_ranks: The pair (I_u, 1 - I_u) at the lattice points of given ranks.

See Also:
    metalog_jax.copula.enums: ``_RankLattice``, the window length used here.
    metalog_jax.copula._special: The forward incomplete beta of the chain ends.
    scipy.special.betainc: The reference the tests compare against.

References:
    NIST Digital Library of Mathematical Functions, section 8.17(iv),
    recurrence relations of the incomplete beta function.
    https://dlmf.nist.gov/8.17.iv
    Marchal, O., & Arbel, J. (2017). On the sub-Gaussianity of the Beta and
    Dirichlet distributions. Electronic Communications in Probability, 22,
    1-14. https://doi.org/10.1214/17-ECP92
    Segers, J., Sibuya, M., & Tsukahara, H. (2017). The empirical beta copula.
    Journal of Multivariate Analysis, 155, 35-51.
    https://doi.org/10.1016/j.jmva.2016.11.010
"""

import functools
import math
from typing import NamedTuple

import chex
import jax
import jax.numpy as jnp
from jax import lax
from jax.typing import ArrayLike

from metalog_jax.copula._special import (
    _HALF_LOG_TWO_PI,
    _betainc_pair,
    _log_pair,
    _map_tiles,
    _stirling_correction,
)
from metalog_jax.copula.enums import _RankLattice


class LatticeWindow(NamedTuple):
    """One query's beta CDFs over a window of the rank lattice.

    Attributes:
        start: The lattice index j of the window's first point, an int32 scalar.
        cdf: I_u(a, n + 1 - a) at the window's points a = 1 + (start + k)/2.
        complement: 1 - I_u(a, n + 1 - a) at the same points, summed
            separately. Points past a = n are padding.
    """

    start: jax.Array
    cdf: jax.Array
    complement: jax.Array


def window_size(num_padded_rows: int) -> int:
    """Return the static number of lattice points in one query's window.

    The window holds ``_RankLattice.WINDOW`` x sqrt(n_pad) points, capped at
    the 2 n_pad points of the padded lattice.

    Args:
        num_padded_rows: The padded row count n_pad, a plain Python integer.

    Returns:
        The window length, a plain Python integer.

    Example:
        >>> from metalog_jax.copula._lattice import window_size
        >>> window_size(64), window_size(4096)
        (128, 1536)
    """
    points = math.ceil(_RankLattice.WINDOW.value * math.sqrt(num_padded_rows))
    return min(2 * num_padded_rows, points)


def _log_beta(a: chex.Array, b: chex.Array) -> chex.Array:
    """Returns betaln(a, b) without subtracting large log Gamma values.

    With s = a + b and the Stirling corrections delta (DLMF section 5.11),
    betaln(a, b) = log(2 pi)/2 - log(s)/2 + (a - 1/2) log(a/s)
    + (b - 1/2) log(b/s) + delta(a) + delta(b) - delta(s). The smaller share
    of a/s and b/s is taken as exact and the other's log comes from log1p, so
    the result stays accurate at shapes near 1e5, where a difference of
    ``lgamma`` values loses about ten digits.

    Args:
        a: First shape parameters, positive.
        b: Second shape parameters, positive.

    Returns:
        betaln(a, b), elementwise.
    """
    total = a + b
    log_a_share, log_b_share = _log_pair(a / total, b / total)
    corrections = (
        _stirling_correction(a) + _stirling_correction(b) - _stirling_correction(total)
    )
    return (
        _HALF_LOG_TWO_PI
        - 0.5 * jnp.log(total)
        + (a - 0.5) * log_a_share
        + (b - 0.5) * log_b_share
        + corrections
    )


@functools.partial(jax.jit, static_argnames="num_padded_rows")
def lattice_log_norm(num_rows: ArrayLike, num_padded_rows: int) -> jax.Array:
    """Return the per-model constants log a + betaln(a, n + 1 - a) on the lattice.

    Entry j is the constant at a = 1 + j/2, for j up to 2n - 2; the entries
    after that are padding, set to 0, that no rank reads. A chain term is
    T_a(u) = exp(a log u + (n - a) log(1 - u) - entry j). The constants are
    computed once at fit and rebuilt at load.

    Args:
        num_rows: The true row count n, possibly traced.
        num_padded_rows: The padded row count n_pad, static.

    Returns:
        The (2 n_pad,) float64 constants.

    Example:
        >>> from metalog_jax.copula._lattice import lattice_log_norm
        >>> log_norm = lattice_log_norm(10, 64)
        >>> print(round(float(log_norm[0]), 12), round(float(log_norm[18]), 12))
        -2.302585092994 0.0

    References:
        DiDonato, A. R., & Morris, A. H. (1992). Algorithm 708: Significant
        digit computation of the incomplete beta function ratios. ACM
        Transactions on Mathematical Software, 18(3), 360-373.
    """
    n = jnp.asarray(num_rows, dtype=jnp.float64)
    a = 1.0 + 0.5 * jnp.arange(2 * num_padded_rows, dtype=jnp.float64)
    real = a <= n
    a = jnp.where(real, a, 1.0)
    b = jnp.where(real, n + 1.0 - a, 1.0)
    return jnp.where(real, jnp.log(a) + _log_beta(a, b), 0.0)


def _window_start(
    u: chex.Array, num_rows: chex.Array, size: int, num_padded_rows: int
) -> chex.Array:
    """Returns the lattice index of the first point of the window for u.

    The window is centred at a = u (n + 1), where I_u is near 1/2, and moved
    inside the real lattice 0, ..., 2n - 2 where it would cross either end;
    a window longer than the real lattice starts at 0.

    Args:
        u: The query point in (0, 1); its rounding only shifts the window.
        num_rows: The true row count n, an integer, possibly traced.
        size: The window length, from ``window_size``.
        num_padded_rows: The padded row count n_pad.

    Returns:
        The window's first lattice index, an int32 scalar.
    """
    centre = 2.0 * (u * (num_rows + 1.0) - 1.0)
    first = jnp.round(centre).astype(jnp.int32) - size // 2
    last = jnp.clip(2 * num_rows - 1 - size, 0, 2 * num_padded_rows - size)
    return jnp.clip(first, 0, last.astype(jnp.int32))


def _betainc_tile(
    a: chex.Array, b: chex.Array, u: chex.Array, v: chex.Array
) -> tuple[chex.Array, chex.Array]:
    """Evaluates one tile of the forward incomplete beta pair.

    Args:
        a: First shape parameters.
        b: Second shape parameters.
        u: Points in (0, 1).
        v: 1 - u, computed separately.

    Returns:
        I_u(a, b) and 1 - I_u(a, b).
    """
    return _betainc_pair(a, b, u, v, jnp.zeros_like(a))


def _half_integer_shapes(
    n: chex.Array,
) -> tuple[tuple[chex.Array, chex.Array], tuple[chex.Array, chex.Array]]:
    """Returns the beta shapes (a, b) of the half-integer chain's two ends.

    Args:
        n: The true row counts, float64.

    Returns:
        (n + 1/2, 1/2) for the top end I_u(a, b), and (3/2, n - 1/2) for the
        bottom end 1 - I_u(a, b), each of the shape of n.
    """
    return (n + 0.5, jnp.full_like(n, 0.5)), (jnp.full_like(n, 1.5), n - 0.5)


def _half_integer_ends_of_batch(
    queries: chex.Array,
) -> tuple[chex.Array, chex.Array]:
    """Returns the half-integer chain's top and bottom ends for a batch of queries.

    The top end is I_u(n + 1/2, 1/2), the point just past the chain's last rank
    n - 1/2, and the bottom end is 1 - I_u(3/2, n - 1/2), what the chain below
    its first rank adds to the complement. Each comes from this package's
    forward incomplete beta with u and 1 - u computed from the logit, so each
    is accurate on its small side, where it matters. The 2B evaluations run in
    fixed tiles, so a query's ends are bit-for-bit the same alone as in a
    batch.

    Args:
        queries: The (B, 2) true row counts n and query logits, float64.

    Returns:
        The (B,) top ends I_u(n + 1/2, 1/2) and bottom ends
        1 - I_u(3/2, n - 1/2).
    """
    n, logit = queries[:, 0], queries[:, 1]
    top, bottom = _half_integer_shapes(n)
    a, b = (jnp.stack(shapes, axis=-1) for shapes in zip(top, bottom, strict=True))
    u = jnp.broadcast_to(jax.nn.sigmoid(logit)[:, None], a.shape)
    v = jnp.broadcast_to(jax.nn.sigmoid(-logit)[:, None], a.shape)
    lower, upper = _map_tiles(_betainc_tile, (a, b, u, v), (1.0, 1.0, 0.5, 0.5))
    return lower[:, 0], upper[:, 1]


@jax.custom_batching.custom_vmap
def _half_integer_ends_of_query(query: chex.Array) -> tuple[chex.Array, chex.Array]:
    """Returns the half-integer chain's top and bottom ends for one packed query.

    Under ``jax.vmap`` the batching rule ``_half_integer_ends_batched`` passes
    the batch whole to ``_half_integer_ends_of_batch``, so B queries share
    tiles and cost about 2B evaluations, not B tiles.

    JAX differentiates this function, not ``_half_integer_ends``, for a
    second derivative forward over reverse inside a loop, where it drops that
    function's derivative rule (``_tied_to_inputs``, in
    ``metalog_jax.base.core``, says why). This function's own derivative is right
    there, in forward mode. JAX batches such a derivative by running the
    batching rule for the arguments whose value and tangent both carry the
    batch, and mapping over the arguments of which only one does. Where one
    argument is of the first kind and another of the second, the results get
    the batch axis twice: a batched row count, whose tangent is a constant 0,
    next to a logit that moves is such a pair. So the query is one array.

    Args:
        query: The true row count n and the query's logit, a (2,) float64
            array.

    Returns:
        The top end I_u(n + 1/2, 1/2) and the bottom end 1 - I_u(3/2, n - 1/2).
    """
    top, bottom = _half_integer_ends_of_batch(query[None])
    return top[0], bottom[0]


@_half_integer_ends_of_query.def_vmap
def _half_integer_ends_batched(
    axis_size: int, in_batched: list[bool], query: chex.Array
) -> tuple[tuple[chex.Array, chex.Array], tuple[bool, bool]]:
    """The batching rule of ``_half_integer_ends_of_query``.

    JAX also calls it with a query that isn't batched, for a derivative of
    which only the value or only the tangent is: the ends are then one
    query's, and the rule says so. Ends broadcast to the batch would get its
    axis a second time when JAX maps over the other one.

    Args:
        axis_size: The batch size B.
        in_batched: Whether the query carries the batch axis.
        query: The (B, 2) queries, or the (2,) query.

    Returns:
        The (B,) top and bottom ends, or one query's, and whether each is
        batched.
    """
    del axis_size
    (batched,) = in_batched
    if batched:
        return _half_integer_ends_of_batch(query), (True, True)
    top, bottom = _half_integer_ends_of_batch(query[None])
    return (top[0], bottom[0]), (False, False)


@jax.custom_jvp
def _half_integer_ends(
    n: chex.Array, logit: chex.Array
) -> tuple[chex.Array, chex.Array]:
    """Returns the half-integer chain's top and bottom ends for one query.

    A batch of queries under ``jax.vmap`` shares tiles
    (``_half_integer_ends_of_query``). JAX's second derivative of a function
    with a batching rule fails where only some of its tangents are batched, so
    this function has a derivative rule of its own, ``_half_integer_ends_jvp``.
    ``_half_integer_ends.fun`` is the evaluation without the rule.

    Args:
        n: The true row count, a float64 scalar.
        logit: The query's logit, a float64 scalar.

    Returns:
        The top end I_u(n + 1/2, 1/2) and the bottom end 1 - I_u(3/2, n - 1/2).
    """
    return _half_integer_ends_of_query(jnp.stack([n, logit]))


@_half_integer_ends.defjvp
def _half_integer_ends_jvp(
    primals: tuple[chex.Array, chex.Array], tangents: tuple[chex.Array, chex.Array]
) -> tuple[tuple[chex.Array, chex.Array], tuple[chex.Array, chex.Array]]:
    """Differentiates the half-integer chain's ends in the logit, in closed form.

    With u = sigmoid(t), dI_u(a, b)/dt is the beta density times du/dt,
    u^a (1 - u)^b / B(a, b), and the bottom end is a complement, so its
    derivative has the other sign. Both are smooth and elementwise. The row
    count is an integer cast to float64, so it has no tangent to read.

    Args:
        primals: The row count n and the logit.
        tangents: Their tangents; n's is ignored.

    Returns:
        The two ends and their tangents.
    """
    n, logit = primals
    _, logit_dot = tangents
    log_u = jax.nn.log_sigmoid(logit)
    log_v = jax.nn.log_sigmoid(-logit)
    top_slope, bottom_slope = (
        jnp.exp(a * log_u + b * log_v - _log_beta(a, b))
        for a, b in _half_integer_shapes(n)
    )
    return _half_integer_ends(n, logit), (
        top_slope * logit_dot,
        -bottom_slope * logit_dot,
    )


def _chain_sums(
    terms: chex.Array, parity: chex.Array, ends: tuple[tuple[chex.Array, ...], ...]
) -> tuple[chex.Array, chex.Array]:
    """Sums each chain's terms into I_u and 1 - I_u over the window.

    On each chain, I_u at a point is its own term plus the terms above it plus
    the chain's top end, and 1 - I_u is the terms strictly below it plus the
    chain's bottom end. The exclusive sum is the inclusive one shifted by one
    point, not a difference, so no rounding is subtracted.

    Args:
        terms: The window's chain terms T_a(u), 0 at padding.
        parity: Each point's lattice index modulo 2, which names its chain.
        ends: (top, bottom) for the integer chain, then the half-integer chain.

    Returns:
        I_u and 1 - I_u at each point of the window.
    """
    cdf = jnp.zeros_like(terms)
    complement = jnp.zeros_like(terms)
    for chain, (top, bottom) in enumerate(ends):
        on_chain = parity == chain
        chain_terms = jnp.where(on_chain, terms, 0.0)
        above = lax.cumsum(chain_terms, reverse=True)
        inclusive = lax.cumsum(chain_terms)
        below = jnp.concatenate([jnp.zeros(1), inclusive[:-1]])
        cdf = jnp.where(on_chain, above + top, cdf)
        complement = jnp.where(on_chain, below + bottom, complement)
    return cdf, complement


class LatticeChain(NamedTuple):
    """One query's chain terms over a window of the rank lattice, and its ends.

    Attributes:
        start: The lattice index j of the window's first point, an int32 scalar.
        terms: T_a(u) = u^a (1 - u)^(n - a) / (a B(a, n + 1 - a)) at the
            window's points a = 1 + (start + k)/2; 0 past a = n.
        ends: (top, bottom) for the integer chain, then the half-integer
            chain: what each chain adds above its last point to I_u, and
            below its first point to 1 - I_u.
    """

    start: jax.Array
    terms: jax.Array
    ends: tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]


@jax.jit
def beta_window_chain(
    logit: ArrayLike, num_rows: ArrayLike, log_norm: jax.Array
) -> LatticeChain:
    """Return one query's chain terms and chain ends, before they are summed.

    The window is ``beta_cdf_window``'s. On each chain, I_u at a point is its
    own term, the terms above it and the chain's top end, and 1 - I_u is the
    terms below it and the chain's bottom end, so a caller that needs only
    weighted sums of I_u over the window can sum by parts, with no sum per
    point. A term times a / u is the density of Beta(a, n + 1 - a) at u.

    Args:
        logit: The query's logit, a float64 scalar.
        num_rows: The true row count n, possibly traced.
        log_norm: The (2 n_pad,) constants from ``lattice_log_norm``.

    Returns:
        The query's ``LatticeChain``.

    Example:
        >>> from metalog_jax.copula._lattice import (
        ...     beta_window_chain,
        ...     lattice_log_norm,
        ... )
        >>> chain = beta_window_chain(0.0, 2, lattice_log_norm(2, 64))
        >>> # At u = 1/2, T_1 = 1/2 and T_2 = 1/4: densities T a / u = 1 and 1
        >>> print([round(float(chain.terms[j]), 12) for j in (0, 2)])
        [0.5, 0.25]
        >>> print(round(float(chain.ends[0][1]), 12))  # (1 - 1/2)^2
        0.25

    References:
        NIST Digital Library of Mathematical Functions, section 8.17(iv).
    """
    logit = jnp.asarray(logit, dtype=jnp.float64)
    num_padded_rows = log_norm.shape[0] // 2
    size = window_size(num_padded_rows)
    n = jnp.asarray(num_rows, dtype=jnp.float64)
    log_u = jax.nn.log_sigmoid(logit)
    log_v = jax.nn.log_sigmoid(-logit)
    start = _window_start(jax.nn.sigmoid(logit), num_rows, size, num_padded_rows)
    a = 1.0 + 0.5 * (start + jnp.arange(size, dtype=jnp.int32))
    exponent = (
        a * log_u + (n - a) * log_v - lax.dynamic_slice(log_norm, (start,), (size,))
    )
    terms = jnp.exp(jnp.where(a <= n, exponent, -jnp.inf))
    ends = ((jnp.zeros_like(n), jnp.exp(n * log_v)), _half_integer_ends(n, logit))
    return LatticeChain(start, terms, ends)


@jax.jit
def beta_cdf_window(
    logit: ArrayLike, num_rows: ArrayLike, log_norm: jax.Array
) -> LatticeWindow:
    """Return I_u and 1 - I_u at every lattice point of one query's window.

    The query is u = sigmoid(logit). The window holds ``window_size(n_pad)``
    lattice points a = 1 + j/2 around a = u (n + 1); the lattice points it
    leaves out have I_u within 1e-30 of 1 below it and of 0 above it. Each
    chain term is exp(a log u + (n - a) log(1 - u) - ``log_norm[j]``). The
    integer chain ends exactly: its top term is u^n and its bottom end is
    (1 - u)^n. The half-integer chain's ends are I_u(n + 1/2, 1/2) and
    1 - I_u(3/2, n - 1/2). Against ``scipy.special.betainc`` and ``betaincc``
    the values agree to a relative 1e-10, plus an absolute 1e-30 for what the
    window drops.

    The function is pure and works under ``jax.vmap`` over the logit; a query
    gives bit-for-bit the same window alone as in a batch, on one backend.

    Args:
        logit: The query's logit, a float64 scalar.
        num_rows: The true row count n, possibly traced.
        log_norm: The (2 n_pad,) constants from ``lattice_log_norm``.

    Returns:
        The query's ``LatticeWindow``.

    Example:
        >>> from metalog_jax.copula._lattice import (
        ...     beta_cdf_window,
        ...     lattice_log_norm,
        ... )
        >>> window = beta_cdf_window(0.0, 10, lattice_log_norm(10, 64))
        >>> int(window.start), window.cdf.shape
        (0, (128,))
        >>> print(round(float(window.complement[0]), 12))  # (1 - 1/2)^10
        0.0009765625

    References:
        NIST Digital Library of Mathematical Functions, section 8.17(iv).
        Marchal, O., & Arbel, J. (2017). On the sub-Gaussianity of the Beta
        and Dirichlet distributions. Electronic Communications in
        Probability, 22, 1-14.
    """
    chain = beta_window_chain(logit, num_rows, log_norm)
    index = chain.start + jnp.arange(chain.terms.shape[-1], dtype=jnp.int32)
    cdf, complement = _chain_sums(chain.terms, index % 2, chain.ends)
    return LatticeWindow(chain.start, cdf, complement)


@jax.jit
def gather_ranks(
    window: LatticeWindow, ranks: ArrayLike
) -> tuple[jax.Array, jax.Array]:
    """Return (I_u, 1 - I_u) at the lattice points of an array of average ranks.

    A rank R sits at lattice index j = 2 (R - 1). Inside the window the pair is
    the window's own values; below it, exactly (1, 0); above it, exactly
    (0, 1).

    Args:
        window: One query's window, from ``beta_cdf_window``.
        ranks: Average ranks, multiples of 1/2 from 1 to n.

    Returns:
        I_u and 1 - I_u, each of the shape of ``ranks``.

    Example:
        >>> import jax.numpy as jnp
        >>> from metalog_jax.copula._lattice import (
        ...     beta_cdf_window,
        ...     gather_ranks,
        ...     lattice_log_norm,
        ... )
        >>> window = beta_cdf_window(0.0, 10, lattice_log_norm(10, 64))
        >>> cdf, _ = gather_ranks(window, jnp.array([1.0, 10.0]))
        >>> print([round(float(value), 12) for value in cdf])  # 1 - 2^-10, 2^-10
        [0.9990234375, 0.0009765625]
    """
    ranks = jnp.asarray(ranks, dtype=jnp.float64)
    size = window.cdf.shape[-1]
    offset = jnp.round(2.0 * (ranks - 1.0)).astype(jnp.int32) - window.start
    inside = (offset >= 0) & (offset < size)
    position = jnp.clip(offset, 0, size - 1)
    below = (offset < 0).astype(jnp.float64)
    cdf = jnp.where(inside, window.cdf[position], below)
    complement = jnp.where(inside, window.complement[position], 1.0 - below)
    return cdf, complement
