# Copyright: Travis Jefferies 2026
"""Feasibility, modes and exact moments of an (unbounded) metalog.

All functions are ``jit``/``vmap``/``grad`` compatible once the engine is fixed.
For bounded metalogs these statements apply to the underlying unbounded metalog
fitted to the transformed quantiles; feasibility is preserved by the monotone
back-transform, but the moment formulas are not.

References:
    Baucells, M., Chrisman, L., Keelin, T. W., & Xu, Z. S. (2025). On the
    Properties of the Metalog Distribution. Darden Business School Working
    Paper No. 5279416. https://doi.org/10.2139/ssrn.5279416
"""

from enum import Enum, unique
from functools import partial
from math import comb

import chex
import jax
import jax.numpy as jnp
from flax import struct

from metalog_jax.feasibility._exact import i_matrix
from metalog_jax.feasibility.engine import (
    EPS,
    TINY,
    UMAX,
    Engine,
    _horner,
    _horner_abs,
    _poly_der,
    inflection_points,
)


@struct.dataclass
class FeasibilityReport:
    """Result of :func:`check_feasibility`.

    Attributes:
        feasible: ``M'(y) >= 0`` on (0, 1) (interior and both tails).
        interior_feasible: ``M' >= 0`` at every root of ``M''``, and no decrease
            beyond rounding next to a root where the sign of ``M'`` is unresolved.
        tail_feasible_zero: Proposition 5 condition at y -> 0.
        tail_feasible_one: Proposition 5 condition at y -> 1.
        roots: Roots of ``M''`` as probabilities, NaN-padded.
        slopes: ``M'`` at each root, NaN-padded.
        is_mode: True where the root is a mode of the density (``M''' >= 0``).
    """

    feasible: chex.Array
    interior_feasible: chex.Array
    tail_feasible_zero: chex.Array
    tail_feasible_one: chex.Array
    roots: chex.Array
    slopes: chex.Array
    is_mode: chex.Array


def feasibility_function(
    engine: Engine, a: chex.Array, u: chex.Numeric
) -> chex.Numeric:
    """``G(y) = y(1-y) M'(y)`` at ``y = sigmoid(u)`` (``u = -/+inf`` gives s(0), s(1))."""
    mu, s = engine.split(a)
    return engine.level(1, mu, s, u)


def zero_test_width(tol: float = 0.0) -> chex.Numeric:
    """Width of the zero tests, in machine epsilons of the terms' magnitude.

    A value counts as zero when ``|v| <= width * eps * magnitude``, where
    ``magnitude`` is the sum of the absolute values of the terms that produced ``v``
    (a running bound on its rounding error). ``tol`` adds slack relative to the same
    magnitude; ``tol = 0`` decides every sign exactly up to rounding.
    """
    return 64.0 + tol / EPS


def _sign(v: chex.Numeric, mag: chex.Numeric, width: chex.Numeric) -> chex.Numeric:
    """Sign of ``v``, or 0 when ``|v|`` is within ``width * eps * mag``."""
    return jnp.where(jnp.abs(v) <= width * EPS * mag, 0.0, jnp.sign(v))


def tail_feasibility(
    engine: Engine, a: chex.Array, tol: float = 0.0
) -> tuple[chex.Array, chex.Array]:
    """Proposition 5 tail conditions at y -> 0 and y -> 1.

    Each of ``s``, ``s'`` and ``mu'`` at the edge counts as zero only within its own
    rounding error (see :func:`zero_test_width`), so a small but resolved ``s(0) > 0``
    is tail feasible whatever the scale of ``a``.

    Args:
        engine: Engine for the coefficient layout.
        a: Coefficients, shape (k,).
        tol: Extra zero-test slack, relative to the terms' magnitude.

    Returns:
        ``(feasible at y -> 0, feasible at y -> 1)``.
    """
    width = zero_test_width(tol)
    mu, s = engine.split(a)
    ds, dmu = _poly_der(s, 1), _poly_der(mu, 1)
    out = []
    for x0, sgn in ((-0.5, -1.0), (0.5, 1.0)):
        s0 = _sign(_horner(s, x0), _horner_abs(s, x0), width)
        s1 = _sign(_horner(ds, x0), _horner_abs(ds, x0), width)
        m1 = _sign(_horner(dmu, x0), _horner_abs(dmu, x0), width)
        zero = s0 == 0
        out.append((s0 > 0) | (zero & (sgn * s1 > 0)) | (zero & (s1 == 0) & (m1 >= 0)))
    return out[0], out[1]


@unique
class _DecreaseSearch(Enum):
    """Settings of the search for a decrease next to a root of ``M''``.

    ``@unique`` stops two members with equal values from becoming aliases.

    Attributes:
        POINTS: Points probed in the piece next to a root, each half as far from
            the root as the one before. In a piece as wide as the whole logit
            bracket [-UMAX, UMAX], the 16th is 0.022 logit from the root. Any
            closer, ``y(1-y)`` is within 2.2% of its value at the root, so ``G_1``
            is hardly better resolved than at the root itself. In scans of
            coefficient vectors with an edge zero, the 9th point or an earlier one
            found every decrease that 64 points found.
    """

    POINTS = 16


def _decrease_next_to_roots(
    engine: Engine, mu: chex.Array, s: chex.Array, u: chex.Array, width: chex.Numeric
) -> chex.Array:
    """Whether ``M'`` is negative beyond rounding next to each root of ``M''``.

    The verdict reads the sign of ``G_1 = y(1-y) M'`` at the roots of ``M''``,
    where ``M'`` has its extremes. Near an edge where the scale polynomial is zero
    or within rounding of it, a root can lie where that sign is unresolved: the
    rounding bound of ``G_1`` keeps the size of the terms of ``s(edge)`` while
    ``G_1`` shrinks with ``y(1-y)``, so the sign reads 0 where ``M'`` is clearly
    negative. ``M'`` is monotone between consecutive roots of ``M''``, so a
    decrease at such a root reaches into the piece on the median's side of it,
    where ``G_1`` is larger and resolved. This probes that piece at
    ``_DecreaseSearch.POINTS`` points: its midpoint, then the point halfway from the
    root to the point before, and so on toward the root. A point where ``G_1`` is
    negative beyond rounding is a decrease of ``M``, so the search never reports
    one that isn't there.

    Args:
        engine: Engine for the coefficient layout.
        mu: Ascending coefficients of the location polynomial.
        s: Ascending coefficients of the scale polynomial.
        u: Sorted roots of ``M''`` in logit, padded with ``UMAX``.
        width: Zero-test width of the sign of ``G_1`` (see :func:`zero_test_width`).

    Returns:
        One boolean per entry of ``u``: True where ``M' < 0`` beyond rounding at
        one of the points probed.
    """
    following = jnp.concatenate([u[1:], jnp.array([UMAX])])
    preceding = jnp.concatenate([jnp.array([-UMAX]), u[:-1]])
    far_end = jnp.where(u < 0, following, preceding)

    def falls(v):
        return engine.level_sign(1, mu, s, v, width) < 0

    def halve(_, state):
        point, found = state
        point = 0.5 * (u + point)
        return point, found | jax.vmap(falls)(point)

    start = (far_end, jnp.zeros(u.shape, bool))
    _, found = jax.lax.fori_loop(0, _DecreaseSearch.POINTS.value, halve, start)
    return found


def _normalized(a: chex.Array) -> tuple[chex.Array, chex.Numeric]:
    """Divide ``a`` by its largest magnitude, which keeps Algorithm 1 in range.

    The sign tests are scale-free, so this changes no verdict. The divisor is a
    whole vector behind an optimization barrier: XLA rewrites a division by a
    broadcast scalar as a product with the scalar's reciprocal in some programs (a
    batch under ``jax.vmap``) and not in others (one vector alone), and the two
    round differently. A division by a vector XLA can't see into stays the same
    division in every program.

    Args:
        a: Coefficients, shape (k,).

    Returns:
        ``(a / scale, scale)``, where ``scale`` is the largest ``|a_i|``, or
        ``TINY`` if that is smaller.
    """
    scale = jnp.maximum(jnp.max(jnp.abs(a)), TINY)
    divisor = jax.lax.optimization_barrier(jnp.broadcast_to(scale, a.shape))
    return a / divisor, scale


@partial(jax.jit, static_argnames=("engine",))
def check_feasibility(
    engine: Engine, a: chex.Array, tol: float = 0.0
) -> FeasibilityReport:
    """Air-tight feasibility test (Proposition 5 with Algorithm 1).

    Unlike a grid test this cannot miss a negative-density region: ``M'`` is checked
    at every root of ``M''`` (its local extrema) plus both tails. Where the sign of
    ``M'`` at a root is unresolved, the piece next to it is searched for a resolved
    decrease (see :func:`_decrease_next_to_roots`). Every sign is decided exactly
    up to rounding (see :func:`zero_test_width`), so the verdict does not depend on
    the scale of ``a``.

    The verdict also holds at an edge zero, where the scale polynomial ``s`` is zero
    at y = 0 or y = 1, exactly or within rounding. No root of ``M''`` is placed at
    the edge itself, and the roots and both tail verdicts take the same rounding
    test of ``s(edge)``, so they agree on whether ``s`` vanishes there. A root may
    then be reported at the edge of what float64 resolves (a logit of about 30 to
    37 in absolute value) when the sign change of ``M''`` lies deeper in the tail,
    and ``interior_feasible`` can be False through a decrease found next to a root
    whose ``M'`` reads as zero.

    A vector gets the same report, bit for bit, alone and as a row of a batch of
    any size under ``jax.vmap``, with or without ``jax.jit``. The verdict reads
    values within a few ulps of its zero band, so the arithmetic must not depend
    on the batch: every sum is added in a fixed order (see
    ``engine._sum_in_order``), every product is rounded before it is added (see
    ``engine._rounded``), and the normalization is a true division in every
    program (see :func:`_normalized`).

    Args:
        engine: Engine for the coefficient layout.
        a: Coefficients, shape (k,).
        tol: Extra zero-test slack, relative to the terms' magnitude (0: exact up
            to rounding).

    Returns:
        FeasibilityReport.

    Example:
        This scale polynomial is zero at y = 0. Both tails pass, but ``M'`` is
        negative at the root of ``M''`` near y = 0.40, so the metalog decreases:

        >>> import jax.numpy as jnp
        >>> from metalog_jax.feasibility import check_feasibility, get_engine
        >>> a = jnp.array(
        ...     [-0.671875, -0.2890625, 0.828125, 0.65625, -0.65625, 2.8125]
        ... )
        >>> report = check_feasibility(get_engine(6), a)
        >>> bool(report.feasible), bool(report.interior_feasible)
        (False, False)
        >>> bool(report.tail_feasible_zero), bool(report.tail_feasible_one)
        (True, True)
        >>> round(float(report.roots[0]), 2), round(float(report.slopes[0]), 2)
        (0.4, -0.75)

    References:
        Baucells, M., Chrisman, L., Keelin, T. W., & Xu, Z. S. (2025). On the
        Properties of the Metalog Distribution. Darden Business School Working
        Paper No. 5279416. https://doi.org/10.2139/ssrn.5279416
    """
    width = zero_test_width(tol)
    an, scale = _normalized(a)
    mu, s = engine.split(an)
    u, m = inflection_points(engine, an)
    g = jax.vmap(lambda uu: engine.level(1, mu, s, uu, reproducible=True))(u)
    g_sign = jax.vmap(lambda uu: engine.level_sign(1, mu, s, uu, width))(u)
    w = jax.nn.sigmoid(u) * jax.nn.sigmoid(-u)
    m3 = jax.vmap(lambda uu: engine.level_sign(3, mu, s, uu))(u)
    unresolved = m & (g_sign == 0)
    decrease = unresolved & _decrease_next_to_roots(engine, mu, s, u, width)
    interior = jnp.all(jnp.where(m, g_sign >= 0, True)) & ~jnp.any(decrease)
    t0, t1 = tail_feasibility(engine, an, tol)
    nan = jnp.nan
    return FeasibilityReport(
        feasible=interior & t0 & t1,
        interior_feasible=interior,
        tail_feasible_zero=t0,
        tail_feasible_one=t1,
        roots=jnp.where(m, jax.nn.sigmoid(u), nan),
        slopes=jnp.where(m, g / w * scale, nan),
        is_mode=m & (m3 >= 0),
    )


@partial(jax.jit, static_argnames=("engine",))
def is_feasible(engine: Engine, a: chex.Array, tol: float = 0.0) -> chex.Array:
    """Shorthand for ``check_feasibility(engine, a, tol).feasible``."""
    return check_feasibility(engine, a, tol).feasible


@partial(jax.jit, static_argnames=("engine",))
def highest_mode(
    engine: Engine, a: chex.Array
) -> tuple[chex.Numeric, chex.Numeric, chex.Array]:
    """Highest-density interior mode of a feasible unbounded metalog (Algorithm 1).

    The density is ``1 / M'(y)``, so among the modes (roots of ``M''`` where the
    third derivative is non-negative) the highest has the smallest slope. A binding
    mode of a best feasible fit, where ``M'(y)`` is close to 0, has the highest
    density.

    Args:
        engine: Engine for the coefficient layout.
        a: Coefficients of a feasible unbounded metalog, shape (k,).

    Returns:
        ``(x, y, found)``: the mode's quantile ``M(y)``, its probability ``y``, and
        whether an interior mode exists (a uniform metalog, for example, has none).

    References:
        Baucells, M., Chrisman, L., Keelin, T. W., & Xu, Z. S. (2025). On the
        Properties of the Metalog Distribution. Darden Business School Working
        Paper No. 5279416. https://doi.org/10.2139/ssrn.5279416
    """
    scale = jnp.maximum(jnp.max(jnp.abs(a)), 1e-300)
    u, m = inflection_points(engine, a / scale)
    mu, s = engine.split(a)
    w = jnp.maximum(jax.nn.sigmoid(u) * jax.nn.sigmoid(-u), 1e-300)
    slope = jax.vmap(lambda uu: engine.level(1, mu, s, uu))(u) / w
    up = jax.vmap(lambda uu: engine.level_sign(3, mu, s, uu))(u) >= 0
    is_mode = m & up
    i = jnp.argmin(jnp.where(is_mode, slope, jnp.inf))
    x = 0.5 * jnp.tanh(0.5 * u[i])
    value = _horner(mu, x) + _horner(s, x) * u[i]
    return value, jax.nn.sigmoid(u[i]), jnp.any(is_mode)


# ----------------------------------------------------------------------------------
# Exact moments (Lemma 1 / Proposition 3)
# ----------------------------------------------------------------------------------
def _poly_pow(c: chex.Array, n: int, length: int) -> chex.Array:
    """Return ascending coefficients of ``c**n``, truncated to ``length``."""
    out = jnp.zeros(length).at[0].set(1.0)
    for _ in range(n):
        out = jnp.convolve(out, c)[:length]
    return out


def moment_table(engine: Engine, max_order: int = 4) -> chex.Array:
    """Float table ``I(m, u)`` large enough for moments up to ``max_order``."""
    mmax = max_order * max(engine.num_mu, engine.num_s)
    return jnp.array(i_matrix(mmax, max_order))


def raw_moment(
    engine: Engine, a: chex.Array, p: int, table: chex.Array | None = None
) -> chex.Numeric:
    """Exact ``E[X^p] = int_0^1 M(y)^p dy`` for an unbounded metalog (Proposition 3).

    Expands ``(mu + s L)^p = sum_n C(p, n) mu^(p-n) s^n L^n`` by polynomial
    convolution and integrates each monomial with the exact ``I(m, n)``.

    References:
        Baucells, M., Chrisman, L., Keelin, T. W., & Xu, Z. S. (2025). On the
        Properties of the Metalog Distribution. Darden Business School Working
        Paper No. 5279416. https://doi.org/10.2139/ssrn.5279416
    """
    table = moment_table(engine, p) if table is None else table
    mu, s = engine.split(a)
    length = table.shape[0]
    total = 0.0
    for n in range(p + 1):
        poly = jnp.convolve(_poly_pow(mu, p - n, length), _poly_pow(s, n, length))[
            :length
        ]
        total = total + comb(p, n) * poly @ table[:, n]
    return total


@partial(jax.jit, static_argnames=("engine",))
def mean_and_variance(
    engine: Engine, a: chex.Array
) -> tuple[chex.Numeric, chex.Numeric]:
    """Exact mean and variance of an unbounded metalog (Lemma 1, Proposition 3).

    Args:
        engine: Engine for the coefficient layout.
        a: Coefficients, shape (k,).

    Returns:
        ``(mean, variance)``.

    References:
        Baucells, M., Chrisman, L., Keelin, T. W., & Xu, Z. S. (2025). On the
        Properties of the Metalog Distribution. Darden Business School Working
        Paper No. 5279416. https://doi.org/10.2139/ssrn.5279416
    """
    table = moment_table(engine, 2)
    mean = raw_moment(engine, a, 1, table)
    return mean, raw_moment(engine, a.at[engine.mu_idx[0]].add(-mean), 2, table)


@partial(jax.jit, static_argnames=("engine",))
def summary_stats(engine: Engine, a: chex.Array) -> dict[str, chex.Numeric]:
    """Exact mean, variance, standard deviation, skewness and kurtosis.

    Central moments are the raw moments of the metalog shifted by its mean, which
    avoids the cancellation of expanding ``E[(X - m)^p]``.

    Args:
        engine: Engine for the coefficient layout.
        a: Coefficients of a feasible unbounded metalog.

    Returns:
        Dict with keys ``mean``, ``variance``, ``std``, ``skewness``, ``kurtosis``.
        The kurtosis is Pearson's (not excess): 3 for a normal, 4.2 for the
        logistic (the 2-term metalog).

    References:
        Baucells, M., Chrisman, L., Keelin, T. W., & Xu, Z. S. (2025). On the
        Properties of the Metalog Distribution. Darden Business School Working
        Paper No. 5279416. https://doi.org/10.2139/ssrn.5279416
    """
    table = moment_table(engine, 4)
    mean = raw_moment(engine, a, 1, table)
    shifted = a.at[engine.mu_idx[0]].add(-mean)
    m2, m3, m4 = (raw_moment(engine, shifted, p, table) for p in (2, 3, 4))
    sd = jnp.sqrt(m2)
    return dict(
        mean=mean, variance=m2, std=sd, skewness=m3 / sd**3, kurtosis=m4 / sd**4
    )
