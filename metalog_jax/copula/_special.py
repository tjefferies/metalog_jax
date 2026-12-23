# Copyright: Travis Jefferies 2026
"""Special functions the copulas need that JAX doesn't provide.

JAX has the regularized incomplete beta and gamma functions but not their
inverses. This module adds both inverses, each at most a fixed number of
bracketed Halley steps from a closed-form starting point, so they run under
``jax.jit`` and ``jax.vmap``. Within one call a point's result doesn't depend
on the other points or on its place among them; under a caller's ``jax.vmap``
its last bits can differ (see each function's docstring).

The forward functions the solvers refine on are this module's own, not
``jax.scipy.special.betainc`` and ``gammainc``: those take the log of their
prefactor as a difference of ``lgamma`` values, which loses about ten digits at
shape parameters near 1e5 (``lgamma(1e5)`` is about 1e6). Here the prefactors
use the Stirling series correction, so only small, well-scaled terms are
subtracted, and the inputs come in pairs (x, 1 - x) so a tail near 1 keeps its
precision.

The Student-t CDF and quantile function are built on the beta relation, each
evaluated on its small side and each with a logit-scale form, so neither tail
rounds a probability near 1. They use a form of the incomplete beta function
specialized to the t's second shape parameter 1/2 (``_t_beta_tail``), and the
quantile starts from Hill's (1970) approximation.

The multivariate Student-t CDF (``mvt_cdf``) is a randomized lattice rule
(Genz & Bretz 2002): a chi variate from ``gammaincinv`` scales the limits of a
multivariate normal probability, which Genz's (1992) separation of variables
integrates over a Richtmyer (1951) lattice. Each query's lattice grows in
stages until its error estimate has stayed within the target. The shifts come
from a fixed key, so it is deterministic, and it returns an error estimate
with the CDF.

Functions:
    betaincinv: Two-sided inverse of the regularized incomplete beta function.
    gammaincinv: Inverse of the regularized lower incomplete gamma function.
    t_cdf: Student-t CDF, through the beta relation on the small side.
    t_cdf_logit: Logit of the Student-t CDF, accurate in both tails.
    t_ppf: Student-t quantile function, through the inverse incomplete beta.
    t_ppf_logit: Student-t quantile function at a logit, accurate in both tails.
    mvt_cdf: Multivariate Student-t CDF with an error estimate, by a lattice rule.
    mvt_cdf_mapped: ``mvt_cdf`` at upper limits computed from points tile by tile.

See Also:
    metalog_jax.copula.enums: ``_InverseBeta``, ``_InverseGamma`` and ``_InverseT`` iteration settings, ``_MvtCdf`` lattice and stopping settings.
    scipy.stats.multivariate_t: The reference the multivariate t CDF's tests compare against.
    scipy.special.betaincinv: The reference the tests compare against.
    scipy.special.gammaincinv: The reference the tests compare against.
    scipy.stats.t: The reference the t functions' tests compare against.

References:
    Abramowitz, M., & Stegun, I. A. (Eds.). (1964). Handbook of Mathematical
    Functions, 26.7.1. National Bureau of Standards.
    Majumder, K. L., & Bhattacharjee, G. P. (1973). Algorithm AS 64: Inverse of
    the incomplete beta function ratio. Journal of the Royal Statistical
    Society, Series C (Applied Statistics), 22(3), 411-414.
    Cran, G. W., Martin, K. J., & Thomas, G. E. (1977). Remark AS R19 and
    Algorithm AS 109: A remark on Algorithms AS 63 and AS 64. Journal of the
    Royal Statistical Society, Series C (Applied Statistics), 26(1), 111-114.
    DiDonato, A. R., & Morris, A. H. (1986). Computation of the incomplete gamma
    function ratios and their inverse. ACM Transactions on Mathematical
    Software, 12(4), 377-393. https://doi.org/10.1145/22721.23109
    Hill, G. W. (1970). Algorithm 396: Student's t-quantiles. Communications
    of the ACM, 13(10), 619-620. https://doi.org/10.1145/355598.355600
    DiDonato, A. R., & Morris, A. H. (1992). Algorithm 708: Significant digit
    computation of the incomplete beta function ratios. ACM Transactions on
    Mathematical Software, 18(3), 360-373. https://doi.org/10.1145/131766.131776
    Genz, A. (1992). Numerical computation of multivariate normal
    probabilities. Journal of Computational and Graphical Statistics, 1(2),
    141-149. https://doi.org/10.1080/10618600.1992.10477010
    Genz, A., & Bretz, F. (2002). Comparison of methods for the computation of
    multivariate t probabilities. Journal of Computational and Graphical
    Statistics, 11(4), 950-971. https://doi.org/10.1198/106186002394
    Genz, A., & Bretz, F. (2009). Computation of Multivariate Normal and t
    Probabilities. Lecture Notes in Statistics, 195. Springer.
    https://doi.org/10.1007/978-3-642-01689-9
    Richtmyer, R. D. (1951). The evaluation of definite integrals, and a
    quasi-Monte-Carlo method based on the properties of algebraic numbers.
    Report LA-1342, Los Alamos Scientific Laboratory.
"""

import functools
import math
from collections.abc import Callable, Sequence
from typing import Final, NamedTuple

import chex
import jax
import jax.numpy as jnp
from jax import lax
from jax.custom_derivatives import SymbolicZero
from jax.scipy.special import erfc, log_ndtr, ndtr, ndtri
from jax.scipy.stats import norm

from metalog_jax.base.core import _tied_to_inputs
from metalog_jax.copula.enums import (
    _Blocks,
    _ContinuedFraction,
    _InverseBeta,
    _InverseGamma,
    _InverseT,
    _MvtCdf,
    _StirlingSeries,
    _UniformClamp,
)

# Bernoulli numbers B_2, B_4, ..., B_16. The Stirling series for log Gamma(z) is
# (z - 1/2) log z - z + log(2 pi) / 2 + sum_k B_2k / (2k (2k - 1) z^(2k - 1)).
_BERNOULLI: Final = (
    1 / 6,
    -1 / 30,
    1 / 42,
    -1 / 30,
    5 / 66,
    -691 / 2730,
    7 / 6,
    -3617 / 510,
)
_STIRLING_COEFFICIENTS: Final = tuple(
    b / ((2 * k + 2) * (2 * k + 1)) for k, b in enumerate(_BERNOULLI)
)
_HALF_LOG_TWO_PI: Final = 0.5 * math.log(2 * math.pi)
_TINY: Final = float(jnp.finfo(jnp.float64).tiny)
_EPS: Final = float(jnp.finfo(jnp.float64).eps)
# Legendre's fraction starts from an infinite c, the ratio of 1 to a numerator of 0
_GAMMA_FIRST_RATIO: Final = 1.0 / _TINY
_HUGE: Final = float(jnp.finfo(jnp.float64).max)
_LOG_TINY: Final = math.log(_TINY)
_HALF_LOG_PI: Final = 0.5 * math.log(math.pi)  # log Gamma(1/2)
_LOG_EPS: Final = math.log(_EPS)
_SQRT_HALF: Final = math.sqrt(0.5)  # 1 / sqrt(2)
_FIRST_PRIME: Final = 2


# A function of the unknown z that returns the residual f(z), the log of its
# slope log f'(z) and the ratio f''(z) / f'(z), for one Halley step. The
# residual is the log of a tail probability over its target (_log_residual).
# The slope is passed as a log because a slope built as exp(L) / z lets XLA
# rewrite f / slope as f * z / exp(L), and f * z underflows near 1e-300.
_Residual = Callable[[chex.Array], tuple[chex.Array, chex.Array, chex.Array]]

# A function of (a, b, x, 1 - x, log_unit) that returns I_x(a, b) over
# exp(log_unit) for x below (a + 1) / (a + b + 2): _beta_tail, or the
# Student-t's _t_beta_tail.
_Tail = Callable[
    [chex.Array, chex.Array, chex.Array, chex.Array, chex.Array], chex.Array
]


class _Bracket(NamedTuple):
    """The state of a bracketed solve: the iterate, its bracket, its last step.

    Attributes:
        z: The current iterate.
        lower: The largest point known to have a negative residual.
        upper: The smallest point known to have a non-negative residual.
        step: The last change in log z.
    """

    z: chex.Array
    lower: chex.Array
    upper: chex.Array
    step: chex.Array


class _Steps(NamedTuple):
    """Iteration counts and the convergence test of a bracketed solve.

    Attributes:
        halley: The most bracketed Halley steps; a point stops once converged.
        bisection: Bisection steps for points Halley's method leaves unconverged.
        converged_step: The size of a last Halley step in log z that counts
            as converged.
    """

    halley: int
    bisection: int
    converged_step: float


def _stirling_correction(z: chex.Array) -> chex.Array:
    """Returns log Gamma(z) minus the leading Stirling terms.

    delta(z) = log Gamma(z) - ((z - 1/2) log z - z + log(2 pi) / 2). From
    ``_StirlingSeries.MIN_ARGUMENT`` up it is summed as the Stirling series, so
    it never subtracts two values near log Gamma(z); below that it is taken from
    ``lgamma``, whose values are small there. Each side's argument is chosen by
    the same comparison as the result: ``jnp.maximum`` and ``jnp.minimum``
    would halve the derivative at the threshold, where their arguments tie.

    Args:
        z: Positive arguments.

    Returns:
        delta(z), elementwise.
    """
    threshold = _StirlingSeries.MIN_ARGUMENT.value
    use_series = z >= threshold
    large = jnp.where(use_series, z, threshold)
    inverse_square = 1.0 / (large * large)
    series = jnp.zeros_like(large)
    for coefficient in reversed(_STIRLING_COEFFICIENTS):
        series = series * inverse_square + coefficient
    small = jnp.where(use_series, threshold, z)
    leading = (small - 0.5) * jnp.log(small) - small + _HALF_LOG_TWO_PI
    return jnp.where(use_series, series / large, lax.lgamma(small) - leading)


def _log_pair(x: chex.Array, y: chex.Array) -> tuple[chex.Array, chex.Array]:
    """Returns (log x, log y) for x + y = 1, each from the smaller of the two.

    Args:
        x: Points in (0, 1).
        y: 1 - x; whichever of x and y is smaller is taken as exact.

    Returns:
        log x and log y, each to full relative precision.
    """
    x_is_smaller = x <= y
    log_x = jnp.where(x_is_smaller, jnp.log(x), jnp.log1p(-y))
    log_y = jnp.where(x_is_smaller, jnp.log1p(-x), jnp.log(y))
    return log_x, log_y


def _log_beta_prefactor(
    a: chex.Array, b: chex.Array, x: chex.Array, y: chex.Array
) -> chex.Array:
    """Returns log(x^a y^b / B(a, b)) for x + y = 1.

    Written about the mean x0 = a / (a + b) with Stirling corrections (DiDonato
    & Morris 1992), so no two large log Gamma values are subtracted:
    a log(x / x0) + b log(y / y0) + log(ab / (a + b)) / 2 - log(2 pi) / 2
    + delta(a + b) - delta(a) - delta(b).

    Args:
        a: First shape parameter.
        b: Second shape parameter.
        x: Points in (0, 1).
        y: 1 - x.

    Returns:
        The log prefactor, elementwise.
    """
    total = a + b
    log_x, log_y = _log_pair(x, y)
    log_x0, log_y0 = _log_pair(a / total, b / total)
    corrections = (
        _stirling_correction(total) - _stirling_correction(a) - _stirling_correction(b)
    )
    return (
        a * (log_x - log_x0)
        + b * (log_y - log_y0)
        + 0.5 * jnp.log(a * b / total)
        - _HALF_LOG_TWO_PI
        + corrections
    )


def _settled(factor: chex.Array) -> chex.Array:
    """Replaces a continued-fraction factor within one ulp of 1 by 1.

    Once a continued fraction has converged its factors are 1 up to rounding,
    and multiplying hundreds of them in would drift the value by hundreds of
    ulps. Dropping them freezes the converged value.

    Args:
        factor: The factor a Lentz step multiplies the value by.

    Returns:
        The factor, or 1 where it is within float64 epsilon of 1.
    """
    return jnp.where(jnp.abs(factor - 1.0) <= _EPS, 1.0, factor)


def _lentz_update(
    numerator: chex.Array, c: chex.Array, d: chex.Array
) -> tuple[chex.Array, chex.Array, chex.Array]:
    """One step of the modified Lentz algorithm for a continued fraction.

    Args:
        numerator: The partial numerator of this step; the partial denominator
            is 1.
        c: The ratio of successive numerators so far.
        d: The ratio of successive denominators so far.

    Returns:
        The updated (c, d) and the factor this step multiplies the value by,
        not settled (``_settled``).
    """
    d = 1.0 + numerator * d
    d = 1.0 / jnp.where(jnp.abs(d) < _TINY, _TINY, d)
    c = 1.0 + numerator / c
    c = jnp.where(jnp.abs(c) < _TINY, _TINY, c)
    return c, d, c * d


def _fraction_log_tangent(
    step: Callable[..., tuple[chex.Array, chex.Array, tuple[chex.Array, ...]]],
    first: Callable[..., chex.Array],
    inputs: tuple[chex.Array, ...],
    tangents: tuple[chex.Array, ...],
    active: chex.Array,
    terms: int,
    *,
    first_c: float = 1.0,
) -> chex.Array:
    """Returns the tangent of a continued fraction's log, until it has settled.

    A continued fraction whose value has settled may not have settled in its
    derivative. A partial numerator with the factor m - b is 0 at an integer
    b = m: the fraction ends there and its value is exact, while the
    numerator's derivative isn't 0 and neither are those of the terms after it.
    So the derivative runs its own loop, on the same steps. The value is the
    first partial fraction times every step's factors, and the log's tangent
    the sum of each factor's tangent over the factor.

    At convergence c = 1 / d, so a factor's tangent over the factor,
    c' / c + d' / d, is a difference of equal numbers that rounds to a few ulps
    of them and never to 0. A point stops at the first step whose factors are
    all 1 and whose terms are all at most ``_ContinuedFraction.TANGENT_SETTLED``
    of those numbers and of the sum.

    It is forward mode only, like the value's loop: reverse mode raises JAX's
    loop error.

    Args:
        step: One step, called as ``step(index, c, d, *inputs)``; it returns
            the updated (c, d) and the factors it multiplies the value by.
        first: The first partial fraction, called as ``first(*inputs)``; it is
            the first d.
        inputs: The fraction's inputs.
        tangents: Their tangents.
        active: Which points take steps; the others are the first partial
            fraction.
        terms: The most steps.
        first_c: The first c.

    Returns:
        The tangent of the log of the fraction, elementwise.
    """

    def keep_going(state):
        index, _, _, _, running = state
        return (index < terms) & jnp.any(running)

    def body(state):
        index, ratios, ratio_dots, total, running = state
        (c, d, factors), (c_dot, d_dot, factor_dots) = jax.jvp(
            lambda c, d, *own: step(index, c, d, *own),
            (*ratios, *inputs),
            (*ratio_dots, *tangents),
        )
        changes = [
            factor_dot / factor
            for factor, factor_dot in zip(factors, factor_dots, strict=True)
        ]
        total = jnp.where(running, total + sum(changes), total)
        scale = jnp.abs(total) + jnp.abs(c_dot / c) + jnp.abs(d_dot / d)
        negligible = _ContinuedFraction.TANGENT_SETTLED.value * scale
        moving = jnp.zeros_like(running)
        for factor, change in zip(factors, changes, strict=True):
            moving |= (_settled(factor) != 1.0) | (jnp.abs(change) > negligible)
        return index + 1, (c, d), (c_dot, d_dot), total, running & moving

    d, d_dot = jax.jvp(first, inputs, tangents)
    start = (
        jnp.zeros((), dtype=jnp.int32),
        (jnp.full_like(d, first_c), d),
        (jnp.zeros_like(d), d_dot),
        d_dot / d,
        active,
    )
    _, _, _, total, _ = lax.while_loop(keep_going, body, start)
    return total


def _beta_fraction_first(a: chex.Array, b: chex.Array, x: chex.Array) -> chex.Array:
    """Returns the first partial fraction of ``_beta_continued_fraction``.

    Args:
        a: First shape parameter.
        b: Second shape parameter.
        x: Points.

    Returns:
        1 / (1 - (a + b) x / (a + 1)), elementwise.
    """
    first = 1.0 - (a + b) * x / (a + 1.0)
    return 1.0 / jnp.where(jnp.abs(first) < _TINY, _TINY, first)


def _beta_fraction_step(
    index: chex.Array,
    c: chex.Array,
    d: chex.Array,
    a: chex.Array,
    b: chex.Array,
    x: chex.Array,
) -> tuple[chex.Array, chex.Array, tuple[chex.Array, chex.Array]]:
    """Takes the even and the odd term of ``_beta_continued_fraction``'s step.

    Args:
        index: The number of steps taken.
        c: The ratio of successive numerators so far.
        d: The ratio of successive denominators so far.
        a: First shape parameter.
        b: Second shape parameter.
        x: Points.

    Returns:
        The updated (c, d) and the even and the odd term's factors.
    """
    m = index + 1.0
    two_m = 2.0 * m
    even = m * (b - m) * x / ((a + two_m - 1.0) * (a + two_m))
    c, d, even_factor = _lentz_update(even, c, d)
    odd = -(a + m) * (a + b + m) * x / ((a + two_m) * (a + two_m + 1.0))
    c, d, odd_factor = _lentz_update(odd, c, d)
    return c, d, (even_factor, odd_factor)


@jax.custom_jvp
def _beta_continued_fraction(
    a: chex.Array, b: chex.Array, x: chex.Array, active: chex.Array
) -> chex.Array:
    """Evaluates the continued fraction of I_x(a, b) (DLMF section 8.17(v)).

    I_x(a, b) = x^a (1 - x)^b / (a B(a, b)) times this value. It converges
    quickly for x < (a + 1) / (a + b + 2). A point stops taking terms at the
    first step whose two factors are both within one ulp of 1 (``_settled``),
    and the loop ends when every point of the tile has stopped, or after
    ``_InverseBeta.CONTINUED_FRACTION_TERMS`` steps. A point's value depends
    only on its own terms, so it is the same alone as in a batch, and a tile
    whose points converge quickly doesn't pay for the slowest point anywhere
    else.

    Its derivative rule, ``_beta_continued_fraction_jvp``, takes as many terms
    as the derivative needs (``_fraction_log_tangent``).

    Args:
        a: First shape parameter.
        b: Second shape parameter.
        x: Points below (a + 1) / (a + b + 2).
        active: Which points to evaluate; the others return 1 at once.

    Returns:
        The continued fraction, elementwise.
    """

    def keep_going(state):
        index, _, _, _, running = state
        return (index < _InverseBeta.CONTINUED_FRACTION_TERMS.value) & jnp.any(running)

    def body(state):
        index, c, d, value, running = state
        c, d, factors = _beta_fraction_step(index, c, d, a, b, x)
        even_factor, odd_factor = (_settled(factor) for factor in factors)
        value = jnp.where(running, value * even_factor * odd_factor, value)
        settled = (even_factor == 1.0) & (odd_factor == 1.0)
        return index + 1, c, d, value, running & ~settled

    d = _beta_fraction_first(a, b, x)
    start = (jnp.zeros((), dtype=jnp.int32), jnp.ones_like(x), d, d, active)
    _, _, _, value, _ = lax.while_loop(keep_going, body, start)
    return value


@_beta_continued_fraction.defjvp
def _beta_continued_fraction_jvp(
    primals: tuple[chex.Array, ...], tangents: tuple[chex.Array, ...]
) -> tuple[chex.Array, chex.Array]:
    """Differentiates ``_beta_continued_fraction``, in forward mode.

    Args:
        primals: a, b, x and which points are active.
        tangents: Their tangents; the last is ignored.

    Returns:
        The continued fraction and its tangent.
    """
    *inputs, active = primals
    value = _beta_continued_fraction(*primals)
    log_tangent = _fraction_log_tangent(
        _beta_fraction_step,
        _beta_fraction_first,
        tuple(inputs),
        tuple(tangents[:-1]),
        active,
        _InverseBeta.CONTINUED_FRACTION_TERMS.value,
    )
    return value, value * log_tangent


def _log_gamma_prefactor(a: chex.Array, x: chex.Array) -> chex.Array:
    """Returns log(x^a e^(-x) / Gamma(a)).

    Written about x = a with a Stirling correction (DiDonato & Morris 1986):
    a log(x / a) - (x - a) + log(a / (2 pi)) / 2 - delta(a). Where x lies in
    [a / 2, 2a], x - a is exact (Sterbenz's lemma) and log(x / a) is taken as
    log1p((x - a) / a), which keeps its precision near x = a.

    Args:
        a: Shape parameters.
        x: Positive points.

    Returns:
        The log prefactor, elementwise.
    """
    difference = x - a
    near = (x >= 0.5 * a) & (x <= 2.0 * a)
    log_ratio = jnp.where(near, jnp.log1p(difference / a), jnp.log(x / a))
    return (
        a * log_ratio
        - difference
        + 0.5 * jnp.log(a)
        - _HALF_LOG_TWO_PI
        - _stirling_correction(a)
    )


def _gamma_series(
    a: chex.Array, x: chex.Array, terms: int, active: chex.Array
) -> chex.Array:
    """Sums the power series of P(a, x) Gamma(a + 1) e^x / x^a (DLMF section 8.7).

    The sum is 1 + x / (a + 1) + x^2 / ((a + 1)(a + 2)) + ...

    A point stops taking terms at the first one that leaves its sum unchanged,
    and the loop ends when every point of the tile has stopped, or after
    ``terms`` terms. Below x = a + 1 the terms decrease, so every later term
    would leave the sum unchanged too: the result is bit-for-bit the sum of
    all ``terms`` terms. A point's sum depends only on its own terms, so it is
    the same alone as in a batch.

    Args:
        a: Shape parameters.
        x: Points below a + 1.
        terms: The most terms after the first.
        active: Which points to evaluate; the others return 1 at once.

    Returns:
        The series, elementwise.
    """

    def keep_going(state):
        index, _, _, running = state
        return (index < terms) & jnp.any(running)

    def body(state):
        index, term, total, running = state
        term = term * x / (a + index + 1.0)
        grown = jnp.where(running, total + term, total)
        # A sum that isn't finite has nothing left to settle; it stops too.
        return index + 1, term, grown, running & (jnp.abs(grown - total) > 0.0)

    ones = jnp.ones_like(x)
    start = (jnp.zeros((), dtype=jnp.int32), ones, ones, active)
    _, _, total, _ = lax.while_loop(keep_going, body, start)
    return total


def _gamma_fraction_first(a: chex.Array, x: chex.Array) -> chex.Array:
    """Returns the first partial fraction of ``_gamma_continued_fraction``.

    Args:
        a: Shape parameters.
        x: Points.

    Returns:
        1 / (x + 1 - a), elementwise.
    """
    first = x + 1.0 - a
    return 1.0 / jnp.where(jnp.abs(first) < _TINY, _TINY, first)


def _gamma_fraction_step(
    index: chex.Array, c: chex.Array, d: chex.Array, a: chex.Array, x: chex.Array
) -> tuple[chex.Array, chex.Array, tuple[chex.Array]]:
    """Takes one step of ``_gamma_continued_fraction``.

    Args:
        index: The number of steps taken.
        c: The ratio of successive numerators so far.
        d: The ratio of successive denominators so far.
        a: Shape parameters.
        x: Points.

    Returns:
        The updated (c, d) and the step's one factor.
    """
    n = index + 1.0
    numerator = -n * (n - a)
    denominator = x + 2.0 * n + 1.0 - a
    d = numerator * d + denominator
    d = 1.0 / jnp.where(jnp.abs(d) < _TINY, _TINY, d)
    c = denominator + numerator / c
    c = jnp.where(jnp.abs(c) < _TINY, _TINY, c)
    return c, d, (c * d,)


@functools.partial(jax.custom_jvp, nondiff_argnums=(2,))
def _gamma_continued_fraction(
    a: chex.Array, x: chex.Array, terms: int, active: chex.Array
) -> chex.Array:
    """Evaluates the continued fraction of Q(a, x) e^x Gamma(a) / x^a.

    Legendre's continued fraction (DLMF section 8.9) in its even contraction,
    1 / (x + 1 - a - 1 (1 - a) / (x + 3 - a - ...)), evaluated by the
    modified Lentz algorithm.

    A point stops taking partial fractions at the first step whose factor is
    within one ulp of 1 (``_settled``), and the loop ends when every point of
    the tile has stopped, or after ``terms`` steps. A point's value depends
    only on its own steps, so it is the same alone as in a batch.

    Its derivative rule, ``_gamma_continued_fraction_jvp``, takes as many steps
    as the derivative needs (``_fraction_log_tangent``).

    Args:
        a: Shape parameters.
        x: Points at or above a + 1.
        terms: The most partial fractions after the first.
        active: Which points to evaluate; the others return their first
            partial fraction at once.

    Returns:
        The continued fraction, elementwise.
    """

    def keep_going(state):
        index, _, _, _, running = state
        return (index < terms) & jnp.any(running)

    def body(state):
        index, c, d, value, running = state
        c, d, (raw_factor,) = _gamma_fraction_step(index, c, d, a, x)
        factor = _settled(raw_factor)
        value = jnp.where(running, value * factor, value)
        # A factor that isn't finite has nothing left to settle; it stops too.
        return index + 1, c, d, value, running & (jnp.abs(factor - 1.0) > 0.0)

    d = _gamma_fraction_first(a, x)
    start = (
        jnp.zeros((), dtype=jnp.int32),
        jnp.full_like(x, _GAMMA_FIRST_RATIO),
        d,
        d,
        active,
    )
    _, _, _, value, _ = lax.while_loop(keep_going, body, start)
    return value


@_gamma_continued_fraction.defjvp
def _gamma_continued_fraction_jvp(
    terms: int, primals: tuple[chex.Array, ...], tangents: tuple[chex.Array, ...]
) -> tuple[chex.Array, chex.Array]:
    """Differentiates ``_gamma_continued_fraction``, in forward mode.

    Args:
        terms: The most partial fractions after the first.
        primals: a, x and which points are active.
        tangents: Their tangents; the last is ignored.

    Returns:
        The continued fraction and its tangent.
    """
    a, x, active = primals
    value = _gamma_continued_fraction(a, x, terms, active)
    log_tangent = _fraction_log_tangent(
        _gamma_fraction_step,
        _gamma_fraction_first,
        (a, x),
        (tangents[0], tangents[1]),
        active,
        terms,
        first_c=_GAMMA_FIRST_RATIO,
    )
    return value, value * log_tangent


def _complements(
    direct: chex.Array, scaled: chex.Array, log_unit: chex.Array
) -> tuple[chex.Array, chex.Array]:
    """Returns a value and its complement 1 - value, both in a given unit.

    Args:
        direct: Where the value is the lower one of the pair.
        scaled: The value divided by the unit, exp(log_unit).
        log_unit: The log of the unit.

    Returns:
        The pair (lower, upper) divided by the unit, with the directly computed
        value on the side ``direct`` names.
    """
    unit = jnp.exp(log_unit)
    complement = (1.0 - scaled * unit) / unit
    return (
        jnp.where(direct, scaled, complement),
        jnp.where(direct, complement, scaled),
    )


def _gammainc_pair(
    a: chex.Array, x: chex.Array, terms: int, log_unit: chex.Array
) -> tuple[chex.Array, chex.Array, chex.Array]:
    """Returns P(a, x) and Q(a, x) in a given unit, and the log prefactor.

    Below x = a + 1 the series gives P and Q = 1 - P; from there up the
    continued fraction gives Q and P = 1 - Q. Each is accurate to full relative
    precision on the side it computes, the smaller one. Both come divided by
    exp(log_unit), so a value near 1e-300 is never formed (XLA's CPU backend
    flushes subnormal floats to 0). Each point takes terms on its own side
    only, and only until they settle.

    Args:
        a: Shape parameters.
        x: Positive points.
        terms: The most terms of the series and of the continued fraction.
        log_unit: The log of the unit the results are divided by.

    Returns:
        P(a, x) and Q(a, x) over the unit, and log(x^a e^(-x) / Gamma(a)).
    """
    log_prefactor = _log_gamma_prefactor(a, x)
    use_series = x < a + 1.0
    lower = _gamma_series(a, x, terms, use_series) / a
    upper = _gamma_continued_fraction(a, x, terms, ~use_series)
    scaled = jnp.exp(log_prefactor - log_unit) * jnp.where(use_series, lower, upper)
    p, q = _complements(use_series, scaled, log_unit)
    return p, q, log_prefactor


def _bgrat_coefficients(b: chex.Array) -> list[chex.Array]:
    """Returns the coefficients p_n of DiDonato & Morris's BGRAT expansion.

    p_0 = 1, and p_n = (b - 1) / (2n + 1)! + (1/n) sum_{m=1}^{n-1}
    (m b - n) p_(n-m) / (2m + 1)! (DiDonato & Morris 1992, eq. 9.3).

    It takes a float as well as an array, so the coefficients of a fixed b
    can be computed once, at import.

    Args:
        b: The small shape parameter.

    Returns:
        p_0 through p_(N-1), N = ``_InverseBeta.ASYMPTOTIC_TERMS``.
    """
    coefficients = [b * 0.0 + 1.0]
    for n in range(1, _InverseBeta.ASYMPTOTIC_TERMS.value):
        total = b * 0.0
        for m in range(1, n):
            inverse_factorial = 1.0 / float(math.factorial(2 * m + 1))
            total = total + (m * b - n) * coefficients[n - m] * inverse_factorial
        last = (b - 1.0) / float(math.factorial(2 * n + 1))
        coefficients.append(total / n + last)
    return coefficients


def _bgrat(
    a: chex.Array,
    b: chex.Array,
    x: chex.Array,
    y: chex.Array,
    log_unit: chex.Array,
    *,
    coefficients: Sequence[chex.Numeric] | None = None,
) -> chex.Array:
    """Returns I_x(a, b) for large a and small b by DiDonato & Morris's BGRAT.

    With t = a + (b - 1) / 2 and u = -t log x, I_x(a, b) =
    Gamma(a + b) / (Gamma(a) t^b) sum_n p_n J_n, where J_0 = Q(b, u) and the
    J_n follow a two-term recurrence (DiDonato & Morris 1992, eqs. 9-9.6). It
    stays accurate where x is near 1, which the continued fraction is not,
    because u comes from log x = log1p(-y).

    Args:
        a: The large shape parameter.
        b: The small shape parameter.
        x: Points in [1/2, 1).
        y: 1 - x.
        log_unit: The log of the unit the result is divided by.
        coefficients: The p_n of b, when b is fixed and they were computed
            once; by default they are computed from b.

    Returns:
        I_x(a, b) over the unit, elementwise.
    """
    if coefficients is None:
        coefficients = _bgrat_coefficients(b)
    t = a + 0.5 * (b - 1.0)
    log_x, _ = _log_pair(x, y)
    u = -t * log_x
    log_scale = (
        (a - 0.5) * jnp.log1p(b / a)
        + b * jnp.log1p((b + 1.0) / (2.0 * t))
        - b
        + _stirling_correction(a + b)
        - _stirling_correction(a)
    )
    # Every J_n is carried in the unit exp(log_unit - log_scale), which turns
    # the final sum into I_x(a, b) over exp(log_unit).
    log_j_unit = log_unit - log_scale
    _, j, log_h = _gammainc_pair(
        b, u, _InverseBeta.ASYMPTOTIC_GAMMA_TERMS.value, log_j_unit
    )
    h = jnp.exp(log_h - log_j_unit)
    log_x_squared = 0.25 * log_x * log_x
    four_t_squared = 4.0 * t * t
    power = jnp.ones_like(x)
    total = j
    for n, coefficient in enumerate(coefficients[1:]):
        b2n = b + 2.0 * n
        j = (b2n * (b2n + 1.0) * j + (u + b2n + 1.0) * power * h) / four_t_squared
        power = power * log_x_squared
        total = total + coefficient * j
    return total


def _beta_tail(
    a: chex.Array,
    b: chex.Array,
    x: chex.Array,
    y: chex.Array,
    log_unit: chex.Array,
    *,
    coefficients: Sequence[chex.Numeric] | None = None,
) -> chex.Array:
    """Returns I_x(a, b) for x below (a + 1) / (a + b + 2), in a given unit.

    The continued fraction is used, except where a is at least
    ``_InverseBeta.ASYMPTOTIC_MIN_LARGE_SHAPE`` and b at most
    ``_InverseBeta.ASYMPTOTIC_MAX_SMALL_SHAPE`` and x at least 1/2: there x
    can lie close to 1, where the continued fraction loses precision, and BGRAT
    is used instead. (BGRAT is an expansion in powers of log x, so it is kept
    away from small x.)

    Each point stops taking continued-fraction terms once they settle, and
    BGRAT's points take none (``_beta_continued_fraction``): at an empirical
    beta sample's shapes with n = 5,000, a point at its root settles within
    50 to 90 terms of ``_InverseBeta.CONTINUED_FRACTION_TERMS``. BGRAT runs
    only in a tile with a point that needs it, which spares about two fifths
    of the cost where no point does: an empirical beta sample's shapes R and
    n + 1 - R need it only at the lattice's ends, R = 1 or n. A point's
    result is the same either way (``test_special``).

    Args:
        a: First shape parameter.
        b: Second shape parameter.
        x: Points below (a + 1) / (a + b + 2).
        y: 1 - x.
        log_unit: The log of the unit the result is divided by.
        coefficients: BGRAT's p_n, when b is fixed and they were computed
            once; by default they are computed from b.

    Returns:
        I_x(a, b) over the unit, elementwise.
    """
    use_asymptotic = (
        (a >= _InverseBeta.ASYMPTOTIC_MIN_LARGE_SHAPE.value)
        & (b <= _InverseBeta.ASYMPTOTIC_MAX_SMALL_SHAPE.value)
        & (x >= y)
    )
    prefactor = jnp.exp(_log_beta_prefactor(a, b, x, y) - log_unit)
    fraction = _beta_continued_fraction(a, b, x, ~use_asymptotic)
    continued = prefactor * fraction / a
    asymptotic = lax.cond(
        jnp.any(use_asymptotic),
        lambda: _bgrat(a, b, x, y, log_unit, coefficients=coefficients),
        lambda: jnp.zeros_like(x),
    )
    return jnp.where(use_asymptotic, asymptotic, continued)


# BGRAT's coefficients at the Student-t's b = 1/2, computed once
_HALF_BGRAT_COEFFICIENTS: Final = tuple(_bgrat_coefficients(0.5))


def _t_beta_tail(
    a: chex.Array, b: chex.Array, x: chex.Array, y: chex.Array, log_unit: chex.Array
) -> chex.Array:
    """Returns I_x(a, b) for the Student-t's shapes, with BGRAT's p_n precomputed.

    The Student-t CDF needs I_x(df / 2, 1/2) and its mirror I_y(1/2, df / 2)
    only. It is ``_beta_tail``, with BGRAT's coefficients at b = 1/2
    computed once rather than on every call: BGRAT is used only where b is at
    most ``_InverseBeta.ASYMPTOTIC_MAX_SMALL_SHAPE``, so b is 1/2 there.

    Args:
        a: First shape parameter: df / 2, or 1/2 on the mirrored side.
        b: Second shape parameter: 1/2, or df / 2 on the mirrored side.
        x: Points below (a + 1) / (a + b + 2).
        y: 1 - x.
        log_unit: The log of the unit the result is divided by.

    Returns:
        I_x(a, b) over the unit, elementwise.
    """
    return _beta_tail(a, b, x, y, log_unit, coefficients=_HALF_BGRAT_COEFFICIENTS)


def _betainc_pair(
    a: chex.Array,
    b: chex.Array,
    x: chex.Array,
    y: chex.Array,
    log_unit: chex.Array,
    *,
    tail: _Tail = _beta_tail,
) -> tuple[chex.Array, chex.Array]:
    """Returns I_x(a, b) and I_y(b, a) = 1 - I_x(a, b) in a given unit.

    Whichever of the two lies on the fast side of the continued fraction is
    computed directly, and the other is 1 minus it. Both come divided by
    exp(log_unit), so a value near 1e-300 is never formed (XLA's CPU backend
    flushes subnormal floats to 0).

    Args:
        a: First shape parameter.
        b: Second shape parameter.
        x: Points in (0, 1).
        y: 1 - x.
        log_unit: The log of the unit the results are divided by.
        tail: The function that computes the direct side; ``_beta_tail`` by
            default, ``_t_beta_tail`` for the Student-t's b = 1/2.

    Returns:
        I_x(a, b) and I_y(b, a) over the unit, elementwise.
    """
    direct = x < (a + 1.0) / (a + b + 2.0)
    scaled = tail(
        jnp.where(direct, a, b),
        jnp.where(direct, b, a),
        jnp.where(direct, x, y),
        jnp.where(direct, y, x),
        log_unit,
    )
    return _complements(direct, scaled, log_unit)


def _log_residual(
    use_lower: chex.Array,
    lower: chex.Array,
    upper: chex.Array,
    log_density: chex.Array,
    density_curvature: chex.Array,
) -> tuple[chex.Array, chex.Array, chex.Array]:
    """Forms the log residual of a quantile and its Halley terms.

    With F the lower tail probability (increasing in z), U = 1 - F the upper
    one and tau the exact target, the residual is log(F / tau), or
    log(tau / U) when the target is the upper tail. Both increase in z, and
    both stay near-linear far into a tail (F is close to a power of z there),
    where F / tau - 1 would saturate at -1 and Halley's method would crawl.

    Args:
        use_lower: Whether the target is the lower tail probability.
        lower: F / tau.
        upper: U / tau.
        log_density: log(F'(z) / tau).
        density_curvature: F''(z) / F'(z).

    Returns:
        The residual, the log of its slope, and the ratio of its second to its
        first derivative.
    """
    sign = jnp.where(use_lower, 1.0, -1.0)
    log_ratio = jnp.log(jnp.maximum(jnp.where(use_lower, lower, upper), 0.0))
    log_slope = log_density - log_ratio
    curvature = density_curvature - sign * jnp.exp(log_slope)
    return sign * log_ratio, log_slope, curvature


def _midpoint(lower: chex.Array, upper: chex.Array) -> chex.Array:
    """Returns the geometric mean of two positive bracket ends.

    Bisecting on the log scale reaches a root near 1e-300 as fast as one near 1.

    Args:
        lower: Lower bracket ends.
        upper: Upper bracket ends.

    Returns:
        sqrt(lower * upper), without underflow.
    """
    return jnp.exp(0.5 * (jnp.log(lower) + jnp.log(upper)))


def _halley_step(residual: _Residual, state: _Bracket) -> _Bracket:
    """Takes one Halley step in log z, or a bisection step outside the bracket.

    The step is taken in w = log z, where a log tail probability is close to
    linear (F is close to a power of z deep in a tail), and applied as
    z exp(-step), so z keeps its full relative precision: z itself is never
    rebuilt from its log. In w the slope is z f'(z) and the curvature ratio is
    1 + z f''(z) / f'(z).

    Args:
        residual: The residual function; increasing in z.
        state: The current iterate and bracket.

    Returns:
        The next iterate and the tightened bracket.
    """
    f, log_slope, curvature = residual(state.z)
    negative = f < 0.0
    lower = jnp.where(negative, state.z, state.lower)
    upper = jnp.where(negative, state.upper, state.z)
    newton = f * jnp.exp(-(log_slope + jnp.log(state.z)))
    halley = 1.0 - 0.5 * newton * (1.0 + state.z * curvature)
    # Far from the root Halley's correction can be infinite or flip the step's
    # sign; Newton's step is taken instead, and the bracket catches it.
    halley = jnp.where(jnp.isfinite(halley) & (halley > 0.0), halley, 1.0)
    candidate = state.z * jnp.exp(-newton / halley)
    inside = jnp.isfinite(candidate) & (candidate >= lower) & (candidate <= upper)
    z = jnp.where(inside, candidate, _midpoint(lower, upper))
    return _Bracket(z, lower, upper, jnp.log(z) - jnp.log(state.z))


def _bisect(
    residual: _Residual, state: _Bracket, active: chex.Array, steps: int
) -> chex.Array:
    """Bisects the bracket of the points where ``active`` is true.

    Args:
        residual: The residual function; increasing in z.
        state: The iterate and bracket Halley's method left.
        active: Which points to bisect; the others keep their iterate.
        steps: Bisection steps.

    Returns:
        The middle of each active point's final bracket, and the iterate of
        every other point.
    """

    def body(_, ends):
        lower, upper = ends
        z = _midpoint(lower, upper)
        negative = residual(z)[0] < 0.0
        return (
            jnp.where(active & negative, z, lower),
            jnp.where(active & ~negative, z, upper),
        )

    lower, upper = lax.fori_loop(0, steps, body, (state.lower, state.upper))
    return jnp.where(active, _midpoint(lower, upper), state.z)


def _solve(
    residual: _Residual, start: chex.Array, upper: float, steps: _Steps
) -> chex.Array:
    """Finds the root of an increasing residual in (0, upper].

    Up to ``steps.halley`` bracketed Halley steps run on each point. A point
    whose step in log z is at most ``steps.converged_step`` keeps that step's
    iterate from then on: its next step would only move its last bits, and
    the loop ends once every point of the tile has converged. Where the last
    step is still larger after ``steps.halley`` steps, bisection takes over
    for ``steps.bisection`` steps on the bracket Halley's method left. That
    loop runs only when some point needs it, and changes no other point. A
    point's iterates depend only on its own, so its result does not depend on
    the batch it is in.

    Args:
        residual: The residual function; increasing in z.
        start: Starting points in (0, upper].
        upper: The upper end of the initial bracket.
        steps: Iteration counts and the convergence test.

    Returns:
        The roots, elementwise.
    """

    def keep_going(carry):
        index, _, running = carry
        return (index < steps.halley) & jnp.any(running)

    def body(carry):
        index, state, running = carry
        stepped = _halley_step(residual, state)
        state = jax.tree.map(
            lambda new, old: jnp.where(running, new, old), stepped, state
        )
        converged = jnp.abs(stepped.step) <= steps.converged_step
        return index + 1, state, running & ~converged

    state = _Bracket(
        start,
        jnp.full_like(start, _TINY),
        jnp.full_like(start, upper),
        jnp.full_like(start, jnp.inf),
    )
    running = jnp.ones_like(start, dtype=bool)
    _, state, _ = lax.while_loop(keep_going, body, (0, state, running))
    active = ~(jnp.abs(state.step) <= steps.converged_step)
    return lax.cond(
        jnp.any(active),
        lambda bracket: _bisect(residual, bracket, active, steps.bisection),
        lambda bracket: bracket.z,
        state,
    )


def _map_tiles(
    function: Callable[..., tuple[chex.Array, ...]],
    arguments: tuple[chex.Array, ...],
    padding: tuple[float, ...],
) -> tuple[chex.Array, ...]:
    """Applies an elementwise function tile by tile.

    The arguments are broadcast, flattened and padded to whole tiles of
    ``_Blocks.SPECIAL_FUNCTION`` points, and ``lax.map`` runs the function on
    one tile at a time. Every point, alone or in a batch, then goes through the
    same compiled kernel with the same shape, so its result doesn't depend on
    the other points' values. The function must also give each lane of the
    tile the same arithmetic (see ``_beta_start``). Its last bits can still
    depend on a caller's ``jax.vmap`` (see ``betaincinv``).

    Args:
        function: An elementwise function of the arguments that returns a
            tuple of arrays.
        arguments: float64 arrays that broadcast together.
        padding: One valid value per argument, to fill the last tile.

    Returns:
        The function's outputs, each of the broadcast shape.
    """
    shape = jnp.broadcast_shapes(*(argument.shape for argument in arguments))
    size = math.prod(shape)
    tile = _Blocks.SPECIAL_FUNCTION.value
    padded_size = max(1, -(-size // tile)) * tile
    tiles = tuple(
        jnp.pad(
            jnp.broadcast_to(argument, shape).reshape(-1),
            (0, padded_size - size),
            constant_values=value,
        ).reshape(-1, tile)
        for argument, value in zip(arguments, padding, strict=True)
    )
    outputs = lax.map(lambda columns: function(*columns), tiles)
    return tuple(output.reshape(-1)[:size].reshape(shape) for output in outputs)


class _BetaSide(NamedTuple):
    """The side a beta quantile is solved on, as the solver sees it.

    The unknown z = min(x, 1 - x) solves I_z(alpha, beta) = r, equivalently
    I_(1-z)(beta, alpha) = s, with r + s = 1. Whichever of r and s is smaller
    is exact, and the residual is taken against it.

    Attributes:
        alpha: The shape parameter of z.
        beta: The shape parameter of 1 - z.
        r: The probability I_z(alpha, beta).
        s: Its complement, I_(1-z)(beta, alpha).
        lower: Whether z is x (true) or 1 - x (false).
    """

    alpha: chex.Array
    beta: chex.Array
    r: chex.Array
    s: chex.Array
    lower: chex.Array


def _beta_side(
    a: chex.Array,
    b: chex.Array,
    p: chex.Array,
    q: chex.Array,
    *,
    tail: _Tail = _beta_tail,
) -> _BetaSide:
    """Chooses the side of the beta quantile to solve on.

    x is at most 1/2 exactly when p <= I_1/2(a, b). That comparison is made on
    the exact one of p and q: p against I_1/2(a, b), or q against
    I_1/2(b, a).

    Args:
        a: First shape parameter.
        b: Second shape parameter.
        p: Probabilities.
        q: 1 - p.
        tail: The forward function's direct side, as ``_betainc_pair`` takes it.

    Returns:
        The side to solve on.
    """
    half = jnp.full_like(p, 0.5)
    half_ab, half_ba = _betainc_pair(a, b, half, half, jnp.zeros_like(p), tail=tail)
    lower = jnp.where(p <= q, p <= half_ab, q >= half_ba)
    return _BetaSide(
        jnp.where(lower, a, b),
        jnp.where(lower, b, a),
        jnp.where(lower, p, q),
        jnp.where(lower, q, p),
        lower,
    )


def _beta_residual(side: _BetaSide, *, tail: _Tail = _beta_tail) -> _Residual:
    """Builds the residual of the beta quantile on one side.

    Args:
        side: The side to solve on.
        tail: The forward function's direct side, as ``_betainc_pair`` takes it.

    Returns:
        A function of z that returns the log residual against the smaller of r
        and s, with its log slope and curvature ratio.
    """
    use_r = side.r <= side.s
    log_target = jnp.log(jnp.where(use_r, side.r, side.s))

    def residual(z):
        one_minus_z = 1.0 - z
        lower, upper = _betainc_pair(
            side.alpha, side.beta, z, one_minus_z, log_target, tail=tail
        )
        log_density = (
            _log_beta_prefactor(side.alpha, side.beta, z, one_minus_z)
            - jnp.log(z)
            - jnp.log1p(-z)
            - log_target
        )
        curvature = (side.alpha - 1.0) / z - (side.beta - 1.0) / one_minus_z
        return _log_residual(use_r, lower, upper, log_density, curvature)

    return residual


class _TailLogs(NamedTuple):
    """The logs of a beta side's two probabilities and its normal deviate.

    Attributes:
        log_r: log r.
        log_s: log s.
        deviate: The standard normal quantile at s, so positive where r < 1/2.
    """

    log_r: chex.Array
    log_s: chex.Array
    deviate: chex.Array


def _tail_logs(side: _BetaSide) -> _TailLogs:
    """Takes the logs and the normal deviate of a side from its exact probability.

    Args:
        side: The side to solve on.

    Returns:
        log r, log s and the normal deviate, each to full precision.
    """
    use_r = side.r <= side.s
    return _TailLogs(
        jnp.where(use_r, jnp.log(side.r), jnp.log1p(-side.s)),
        jnp.where(use_r, jnp.log1p(-side.r), jnp.log(side.s)),
        jnp.where(use_r, -ndtri(side.r), ndtri(side.s)),
    )


def _beta_normal_start(side: _BetaSide, deviate: chex.Array) -> chex.Array:
    """Returns the normal approximation to z of Cran, Martin & Thomas (1977).

    It is meant for shape parameters of at least 1; the exact normal quantile
    replaces their rational approximation of it.

    Args:
        side: The side to solve on.
        deviate: The standard normal quantile at s.

    Returns:
        The log of the starting point.
    """
    alpha, beta = side.alpha, side.beta
    shape = (deviate * deviate - 3.0) / 6.0
    inverse_alpha, inverse_beta = 1.0 / (2.0 * alpha - 1.0), 1.0 / (2.0 * beta - 1.0)
    harmonic = 2.0 / (inverse_alpha + inverse_beta)
    w = deviate * jnp.sqrt(shape + harmonic) / harmonic - (
        inverse_beta - inverse_alpha
    ) * (shape + 5.0 / 6.0 - 2.0 / (3.0 * harmonic))
    return jnp.log(alpha) - jnp.logaddexp(jnp.log(alpha), jnp.log(beta) + 2.0 * w)


def _beta_power_start(side: _BetaSide, logs: _TailLogs) -> chex.Array:
    """Returns the power-law approximation to z of AS 109 for small shapes.

    It inverts the leading power of whichever tail the probability lies in,
    z^alpha near 0 or (1 - z)^beta near 1.

    Args:
        side: The side to solve on.
        logs: The side's log probabilities.

    Returns:
        The log of the starting point.
    """
    alpha, beta = side.alpha, side.beta
    log_x0, log_y0 = _log_pair(alpha / (alpha + beta), beta / (alpha + beta))
    log_lower = alpha * log_x0 - jnp.log(alpha)
    log_total = jnp.logaddexp(log_lower, beta * log_y0 - jnp.log(beta))
    from_lower = (jnp.log(alpha) + log_total + logs.log_r) / alpha
    from_upper = jnp.log(-jnp.expm1((jnp.log(beta) + log_total + logs.log_s) / beta))
    return jnp.where(logs.log_r < log_lower - log_total, from_lower, from_upper)


def _beta_start(side: _BetaSide) -> chex.Array:
    """Returns the starting point of the beta quantile (AS 109).

    Two approximations are made: the normal one of Cran, Martin & Thomas
    (1977) and the power-law one of AS 109, both on the log scale, so tails
    near 1e-300 don't underflow. AS 109 picks by the shape parameters, but the
    normal one fails deep in a tail, so the one whose leading tail term,
    z^alpha (1 - z)^beta / (alpha B(alpha, beta)) against r or its mirror
    against s, comes closer to the exact probability is kept.

    At large shapes away from the tails that test misjudges: the leading
    term is a poor guide there, and it often keeps the power-law start, a
    factor of e or more from the root, where the normal one is within a few
    percent. So where both shapes are at least
    ``_InverseBeta.NORMAL_START_MIN_SHAPE`` and the normal deviate is at most
    ``_InverseBeta.NORMAL_START_MAX_DEVIATE``, the normal start is always
    used, and the Halley steps converge sooner: most of an empirical beta
    sample's points lie there.

    Each miss's two terms pass through ``lax.optimization_barrier`` before
    they're subtracted. Without it XLA fuses the whole start into one kernel,
    and on arm64 LLVM splits its 4-wide float64 loop body into two NEON
    halves and contracts a multiply and the subtraction into one FMA in one
    half only, so a point's start, and its last bits after the Halley steps,
    would depend on its place in the tile.

    Args:
        side: The side to solve on.

    Returns:
        Starting points in [tiny, 1/2].
    """
    logs = _tail_logs(side)
    use_r = side.r <= side.s
    target = jnp.where(
        use_r, logs.log_r + jnp.log(side.alpha), logs.log_s + jnp.log(side.beta)
    )

    def miss(log_z):
        z = jnp.clip(jnp.exp(log_z), _TINY, 0.5)
        lead = _log_beta_prefactor(side.alpha, side.beta, z, 1.0 - z)
        lead, kept_target = lax.optimization_barrier((lead, target))
        return z, jnp.abs(lead - kept_target)

    normal, normal_miss = miss(_beta_normal_start(side, logs.deviate))
    power, power_miss = miss(_beta_power_start(side, logs))
    central = (
        jnp.minimum(side.alpha, side.beta) >= _InverseBeta.NORMAL_START_MIN_SHAPE.value
    ) & (jnp.abs(logs.deviate) <= _InverseBeta.NORMAL_START_MAX_DEVIATE.value)
    closer = jnp.where(normal_miss <= power_miss, normal, power)
    return jnp.where(central, normal, closer)


@jax.jit
def betaincinv(
    a: chex.Array, b: chex.Array, p: chex.Array, q: chex.Array
) -> tuple[chex.Array, chex.Array]:
    """Inverts the regularized incomplete beta function, from both sides.

    Returns the x with I_x(a, b) = p, as the pair (x, 1 - x), each to full
    relative precision. The caller passes p and q = 1 - p, with whichever is
    smaller exact; the other may be 1 minus it, rounded. The solver works on
    z = min(x, 1 - x): it compares p with I_1/2(a, b) to pick the side, starts
    from AS 109 (Majumder & Bhattacharjee 1973; Cran, Martin & Thomas 1977),
    and takes up to ``_InverseBeta.HALLEY_STEPS`` bracketed Halley steps on the
    exact one of p and q, each point stopping once its step has converged, with
    ``_InverseBeta.BISECTION_FALLBACK`` bisection steps for any point those
    leave unconverged. The forward function is this module's own: a continued
    fraction, or BGRAT (DiDonato & Morris 1992) where one shape parameter is
    large and the other small, with a prefactor that keeps its precision at
    large shape parameters. The accuracy target, about 1e-12 relative against
    ``scipy.special.betaincinv``, holds for a and b in [0.25, 1e5], and for one
    of them up to 5e5 where the other is at most 50.

    Every step is elementwise with bounded iteration counts, and a point
    stops iterating on its own values only, so the function works under
    ``jax.jit`` and ``jax.vmap``. The points run in tiles of
    ``_Blocks.SPECIAL_FUNCTION``, so within one call a point's result doesn't
    depend on the other points' values, nor on its place in the tile (see
    ``_beta_start``): on the reference laptop's CPU, 4,096 points of general
    shape gave the same bits shifted by one to three places, and 512 of them
    the same bits alone. Under a caller's ``jax.vmap`` a tile becomes a (B,
    ``SPECIAL_FUNCTION``) block, which XLA compiles separately, so its last
    bits aren't promised to match its row computed alone. A batched predicate
    also turns the ``lax.cond`` around BGRAT and the bisection fallback into
    selects, so every tile pays for both branches. The copula's samplers
    avoid that cost by sampling each member alone (``_each_member_alone``).
    Quantiles below the smallest normal float64 are not resolved.

    Args:
        a: First shape parameters, positive, float64.
        b: Second shape parameters, positive, float64.
        p: Probabilities in (0, 1).
        q: 1 - p, exact where it is the smaller.

    Returns:
        x and 1 - x, each of the broadcast shape of the arguments.

    Example:
        >>> import jax.numpy as jnp
        >>> x, one_minus_x = betaincinv(
        ...     jnp.array(2.0), jnp.array(3.0), jnp.array(0.25), jnp.array(0.75)
        ... )
        >>> print(round(float(x), 12), round(float(one_minus_x), 12))
        0.243022083756 0.756977916244

    References:
        Majumder, K. L., & Bhattacharjee, G. P. (1973). Algorithm AS 64.
        Applied Statistics, 22(3), 411-414.
        Cran, G. W., Martin, K. J., & Thomas, G. E. (1977). Remark AS R19 and
        Algorithm AS 109. Applied Statistics, 26(1), 111-114.
        DiDonato, A. R., & Morris, A. H. (1992). Algorithm 708. ACM
        Transactions on Mathematical Software, 18(3), 360-373.
    """
    arguments = tuple(jnp.asarray(value, dtype=jnp.float64) for value in (a, b, p, q))
    x, one_minus_x = _map_tiles(_betaincinv_tile, arguments, (1.0, 1.0, 0.5, 0.5))
    return x, one_minus_x


def _betaincinv_tile(
    a: chex.Array, b: chex.Array, p: chex.Array, q: chex.Array
) -> tuple[chex.Array, chex.Array]:
    """Solves one tile of ``betaincinv``.

    Args:
        a: First shape parameters.
        b: Second shape parameters.
        p: Probabilities.
        q: 1 - p.

    Returns:
        x and 1 - x.
    """
    side = _beta_side(a, b, p, q)
    steps = _Steps(
        _InverseBeta.HALLEY_STEPS.value,
        _InverseBeta.BISECTION_FALLBACK.value,
        _InverseBeta.CONVERGED_STEP.value,
    )
    z = _solve(_beta_residual(side), _beta_start(side), 0.5, steps)
    return jnp.where(side.lower, z, 1.0 - z), jnp.where(side.lower, 1.0 - z, z)


def _gamma_residual(a: chex.Array, p: chex.Array) -> _Residual:
    """Builds the residual of the gamma quantile.

    Args:
        a: Shape parameters.
        p: Probabilities.

    Returns:
        A function of x that returns the log residual against p, or against
        1 - p where p > 1/2 (1 - p is exact there), with its log slope and
        curvature ratio.
    """
    use_p = p <= 0.5
    log_target = jnp.log(jnp.where(use_p, p, 1.0 - p))

    def residual(x):
        lower, upper, log_prefactor = _gammainc_pair(
            a, x, _InverseGamma.FORWARD_TERMS.value, log_target
        )
        log_density = log_prefactor - jnp.log(x) - log_target
        curvature = (a - 1.0) / x - 1.0
        return _log_residual(use_p, lower, upper, log_density, curvature)

    return residual


def _gamma_start(a: chex.Array, p: chex.Array) -> chex.Array:
    """Returns the starting point of the gamma quantile.

    The larger of the Wilson-Hilferty approximation and a tail approximation:
    x = (p Gamma(a + 1))^(1/a) in the lower tail, a lower bound on the
    quantile, and x = -log((1 - p) Gamma(a)) with one correction for the
    power of x in the upper tail, the leading terms of the tail expansions
    DiDonato & Morris (1986) start from.

    Args:
        a: Shape parameters.
        p: Probabilities.

    Returns:
        Positive starting points.
    """
    lower_tail = p <= 0.5
    q = 1.0 - p
    deviate = jnp.where(lower_tail, ndtri(p), -ndtri(q))
    cube_root = 1.0 - 1.0 / (9.0 * a) + deviate / (3.0 * jnp.sqrt(a))
    wilson_hilferty = a * jnp.maximum(cube_root, 0.0) ** 3
    from_lower = jnp.exp((jnp.log(p) + lax.lgamma(a + 1.0)) / a)
    # Floored at 1 so its log, the next correction, is defined and not negative.
    leading = jnp.maximum(-jnp.log(q) - lax.lgamma(a), 1.0)
    from_upper = leading + (a - 1.0) * jnp.log(leading)
    tail = jnp.where(lower_tail, from_lower, from_upper)
    return jnp.clip(jnp.maximum(wilson_hilferty, tail), _TINY, _HUGE)


@jax.jit
def gammaincinv(a: chex.Array, p: chex.Array) -> chex.Array:
    """Inverts the regularized lower incomplete gamma function.

    Returns the x with P(a, x) = p. The solver starts from the larger of the
    Wilson-Hilferty approximation and a tail approximation (DiDonato & Morris
    1986), and takes up to ``_InverseGamma.HALLEY_STEPS`` bracketed Halley
    steps, with ``_InverseGamma.BISECTION_FALLBACK`` bisection steps for any
    point those leave unconverged. Where p > 1/2 the residual is taken against
    1 - p, which is exact there, and the upper function Q(a, x), so p up to the
    largest float64 below 1 is resolved. The forward function is this module's
    own, with a prefactor that keeps its precision at large shape parameters.
    ``_InverseGamma.FORWARD_TERMS`` is sized for a up to 1e5, where the
    accuracy target, about 1e-12 relative against
    ``scipy.special.gammaincinv``, holds.

    The solver's steps are elementwise with bounded counts, each point
    stopping once its step has converged. The forward function's series and
    continued fraction stop once every point of a tile has settled, each
    point at its own last term, so a point costs the terms it needs and not
    ``_InverseGamma.FORWARD_TERMS``. The function works under
    ``jax.jit`` and ``jax.vmap``. Within one call a point's result doesn't
    depend on the other points: on the reference laptop's CPU, 4,096 points
    gave the same bits shifted by one to five places in their tiles, and 512
    of them the same bits alone. Under a caller's ``jax.vmap`` it can differ
    in the last bits, because XLA compiles the batched shapes differently:
    batched over p with a unbatched, about 1 point in 5 moved, by up to 25
    ulps, from its row computed without ``jax.vmap``.
    Forward-mode derivatives work; reverse-mode ones don't, because the
    forward function's loops are ``lax.while_loop``. Quantiles below the
    smallest normal float64 are not resolved.

    Args:
        a: Shape parameters, positive, float64.
        p: Probabilities in (0, 1).

    Returns:
        The quantiles, of the broadcast shape of the arguments.

    Example:
        >>> import jax.numpy as jnp
        >>> print(round(float(gammaincinv(jnp.array(1.0), jnp.array(0.5))), 12))
        0.69314718056

    References:
        DiDonato, A. R., & Morris, A. H. (1986). Computation of the incomplete
        gamma function ratios and their inverse. ACM Transactions on
        Mathematical Software, 12(4), 377-393.
    """
    arguments = (jnp.asarray(a, dtype=jnp.float64), jnp.asarray(p, dtype=jnp.float64))
    (x,) = _map_tiles(_gammaincinv_tile, arguments, (1.0, 0.5))
    return x


def _gammaincinv_tile(a: chex.Array, p: chex.Array) -> tuple[chex.Array]:
    """Solves one tile of ``gammaincinv``.

    Args:
        a: Shape parameters.
        p: Probabilities.

    Returns:
        The quantiles, as a 1-tuple.
    """
    steps = _Steps(
        _InverseGamma.HALLEY_STEPS.value,
        _InverseGamma.BISECTION_FALLBACK.value,
        _InverseGamma.CONVERGED_STEP.value,
    )
    return (_solve(_gamma_residual(a, p), _gamma_start(a, p), _HUGE, steps),)


def _t_beta_pair(df: chex.Array, t: chex.Array) -> tuple[chex.Array, chex.Array]:
    """Returns the beta relation's x = df / (df + t^2) and y = 1 - x for -|t|.

    Both are computed directly, never as 1 minus the other, and without
    forming t^2 where it would overflow: below |t| = sqrt(df) from
    s = t^2 / df, above it from r = df / t^2. y carries the tail of F at
    large df, where F is sensitive to its last bits.

    Args:
        df: Degrees of freedom.
        t: Points.

    Returns:
        x and y, elementwise. Where |t| exceeds about 1e154 sqrt(df), x
        underflows to 0.
    """
    magnitude = jnp.abs(t)
    near = magnitude * magnitude <= df
    # s is formed with 1 / df, not by dividing by df: under vmap with df
    # unbatched XLA can rewrite that division into this product, so writing it
    # so keeps a point's result the same in a batch.
    s = jnp.where(near, magnitude * magnitude * (1.0 / df), 1.0)
    # The barrier keeps XLA from rounding that product and the 1 + s below once,
    # as one fused multiply-add. It did so in a batch with df unbatched and not
    # for a point alone.
    s = lax.optimization_barrier(s)
    r = jnp.where(near, 1.0, df / magnitude / magnitude)
    x = jnp.where(near, 1.0 / (1.0 + s), r / (1.0 + r))
    y = jnp.where(near, s / (1.0 + s), 1.0 / (1.0 + r))
    return x, y


def _t_small_side(df: chex.Array, t: chex.Array) -> chex.Array:
    """Returns the small-side probability F(-|t|) = I_x(df / 2, 1/2) / 2.

    The incomplete beta function is the Student-t's own, ``_t_beta_tail``,
    which costs less than the general one and is as accurate.

    Args:
        df: Degrees of freedom.
        t: Points.

    Returns:
        F(-|t|), at most 1/2, to full relative precision.
    """
    x, y = _t_beta_pair(df, t)
    probability, _ = _betainc_pair(
        0.5 * df, jnp.full_like(df, 0.5), x, y, jnp.zeros_like(df), tail=_t_beta_tail
    )
    return 0.5 * probability


def _t_cdf_tile(df: chex.Array, t: chex.Array) -> tuple[chex.Array]:
    """Evaluates one tile of ``t_cdf``.

    Args:
        df: Degrees of freedom.
        t: Points.

    Returns:
        F(t), as a 1-tuple.
    """
    small = _t_small_side(df, t)
    return (jnp.where(t > 0.0, 1.0 - small, small),)


def _t_cdf_logit_tile(df: chex.Array, t: chex.Array) -> tuple[chex.Array]:
    """Evaluates one tile of ``t_cdf_logit``.

    Args:
        df: Degrees of freedom.
        t: Points.

    Returns:
        logit F(t), as a 1-tuple.
    """
    small = _t_small_side(df, t)
    return (jnp.sign(t) * (jnp.log1p(-small) - jnp.log(small)),)


def _hill_t_start(df: chex.Array, two_tail: chex.Array) -> chex.Array:
    """Returns Hill's (1970) approximation to log(t^2 / df) at a tail probability.

    Algorithm 396 as R's ``qt`` states it: past the tail probability P0(df) an
    inverse Cornish-Fisher expansion about the normal quantile, and below it an
    expansion in y = (d P)^(2 / df), taken on the log scale so a deep tail
    doesn't underflow; at df = 2 the quantile is exact. It is defined for
    df > 1/2 and is only a starting point. It returns log(t^2 / df), not |t|:
    the beta relation needs t^2 / df, and squaring a square root can round
    differently from one fusion of the kernel to another.

    Args:
        df: Degrees of freedom.
        two_tail: Twice the small-side probability, in (0, 1].

    Returns:
        The approximate log(t^2 / df), elementwise.

    References:
        Hill, G. W. (1970). Algorithm 396: Student's t-quantiles.
        Communications of the ACM, 13(10), 619-620.
        https://doi.org/10.1145/355598.355600
    """
    # Every division of a point's value by a function of df alone is written
    # as a product with that function's reciprocal: under vmap with df
    # unbatched XLA can rewrite such a division into that product, and the
    # start, and so the root, would round differently from the unbatched call.
    a = 1.0 / (df - 0.5)
    b = 48.0 / (a * a)
    inverse_b = a * a / 48.0
    c = ((20700.0 * a / b - 98.0) * a - 16.0) * a + 96.36
    d = ((94.5 / (b + c) - 3.0) / b + 1.0) * jnp.sqrt(a * math.pi / 2.0) * df
    log_y = 2.0 / df * (jnp.log(d) + jnp.log(two_tail))
    y = jnp.exp(log_y)

    normal = ndtri(0.5 * two_tail)
    squared = normal * normal
    c = c + jnp.where(df < 5.0, 0.3 * (df - 4.5) * (normal + 0.6), 0.0)
    c = (((0.05 * d * normal - 5.0) * normal - 7.0) * normal - 2.0) * normal + b + c
    expansion = (
        (
            (((0.4 * squared + 6.3) * squared + 36.0) * squared + 94.5) / c
            - squared
            - 3.0
        )
        * inverse_b
        + 1.0
    ) * normal
    about_normal = jnp.log(jnp.expm1(a * expansion * expansion))

    small = (
        (
            1.0 / (((df + 6.0) / (df * y) - 0.089 * d - 0.822) * (df + 2.0) * 3.0)
            + 0.5 / (df + 4.0)
        )
        * y
        - 1.0
    ) * ((df + 1.0) / (df + 2.0)) + 1.0 / y
    in_tail = jnp.where(log_y < _LOG_EPS, -log_y, jnp.log(small))
    use_normal = ((df < 2.1) & (two_tail > 0.5)) | (y > 0.05 + a)
    exact_two = jnp.log(1.0 / (two_tail * (1.0 - 0.5 * two_tail)) - 2.0) - math.log(2.0)
    return jnp.where(df == 2.0, exact_two, jnp.where(use_normal, about_normal, in_tail))


def _t_inverse_beta(
    df: chex.Array, two_tail: chex.Array
) -> tuple[chex.Array, chex.Array]:
    """Returns (x, 1 - x) with I_x(df / 2, 1/2) = two_tail, from Hill's start.

    ``_betaincinv_tile``'s solve, on the side ``_beta_side`` picks, started from
    Hill's t^2 / df mapped to x = 1 / (1 + t^2 / df) and run for up to
    ``_InverseT.HALLEY_STEPS`` steps. At or below ``_InverseT.MIN_HILL_DF`` the
    start is AS 109's.

    Args:
        df: Degrees of freedom.
        two_tail: Twice the small-side probability, in (0, 1).

    Returns:
        x and 1 - x.
    """
    side = _beta_side(
        0.5 * df, jnp.full_like(df, 0.5), two_tail, 1.0 - two_tail, tail=_t_beta_tail
    )
    hill = df > _InverseT.MIN_HILL_DF.value
    log_ratio = _hill_t_start(jnp.where(hill, df, 2.0), two_tail)
    # min(x, 1 - x) from min(t^2 / df, df / t^2), so neither side overflows
    ratio = jnp.exp(-jnp.abs(log_ratio))
    smaller = ratio / (1.0 + ratio)
    x = jnp.where(log_ratio > 0.0, smaller, 1.0 - smaller)
    from_hill = jnp.clip(jnp.where(side.lower, x, 1.0 - x), _TINY, 0.5)
    start = jnp.where(hill, from_hill, _beta_start(side))
    steps = _Steps(
        _InverseT.HALLEY_STEPS.value,
        _InverseBeta.BISECTION_FALLBACK.value,
        _InverseBeta.CONVERGED_STEP.value,
    )
    z = _solve(_beta_residual(side, tail=_t_beta_tail), start, 0.5, steps)
    return jnp.where(side.lower, z, 1.0 - z), jnp.where(side.lower, 1.0 - z, z)


def _t_quantile(df: chex.Array, tail: chex.Array, upper: chex.Array) -> chex.Array:
    """Returns the t quantile from its small-side probability.

    With (x, 1 - x) = I^-1(2 tail; df / 2, 1/2) from ``betaincinv``'s solve,
    started from Hill's approximation (``_t_inverse_beta``),
    |t| = sqrt(df) sqrt(1 - x) / sqrt(x), which can't
    overflow. Where the leading term of I_x near 0, x^a / (a B(a, 1/2)),
    puts x below the smallest normal float64, which ``betaincinv`` can't
    resolve, x is taken from that term on the log scale; the terms it drops
    are of relative size x there, below float64 precision.

    Args:
        df: Degrees of freedom.
        tail: The smaller of p and 1 - p, exact, in (0, 1/2].
        upper: Whether p is above 1/2, so the quantile is positive.

    Returns:
        The quantiles.
    """
    a = 0.5 * df
    median = tail >= 0.5
    two_tail = jnp.where(median, 0.5, 2.0 * tail)
    x, one_minus_x = _t_inverse_beta(df, two_tail)
    log_leading_x = (
        jnp.log(two_tail)
        + jnp.log(a)
        + lax.lgamma(a)
        + _HALF_LOG_PI
        - lax.lgamma(a + 0.5)
    ) * (1.0 / a)  # not "/ a", for vmap with df unbatched, as in _t_beta_pair
    root_df = jnp.sqrt(df)
    magnitude = jnp.where(
        log_leading_x < _LOG_TINY,
        root_df * jnp.exp(-0.5 * log_leading_x),
        root_df * (jnp.sqrt(one_minus_x) / jnp.sqrt(x)),
    )
    return jnp.where(median, 0.0, jnp.where(upper, magnitude, -magnitude))


def _t_ppf_tile(df: chex.Array, p: chex.Array) -> tuple[chex.Array]:
    """Solves one tile of ``t_ppf``.

    Args:
        df: Degrees of freedom.
        p: Probabilities.

    Returns:
        The quantiles, as a 1-tuple.
    """
    upper = p > 0.5
    return (_t_quantile(df, jnp.where(upper, 1.0 - p, p), upper),)


def _t_ppf_logit_tile(df: chex.Array, logit: chex.Array) -> tuple[chex.Array]:
    """Solves one tile of ``t_ppf_logit``.

    Args:
        df: Degrees of freedom.
        logit: Logits of the probabilities.

    Returns:
        The quantiles, as a 1-tuple.
    """
    odds = jnp.exp(-jnp.abs(logit))
    return (_t_quantile(df, odds / (1.0 + odds), logit > 0.0),)


def _t_arguments(df: chex.Array, value: chex.Array) -> tuple[chex.Array, chex.Array]:
    """Converts a t function's arguments to float64 arrays.

    Args:
        df: Degrees of freedom.
        value: Points, probabilities or logits.

    Returns:
        Both as float64 arrays.
    """
    return jnp.asarray(df, dtype=jnp.float64), jnp.asarray(value, dtype=jnp.float64)


@jax.jit
def t_cdf(df: chex.Array, x: chex.Array) -> chex.Array:
    """Evaluates the Student-t CDF.

    For x <= 0, F(x) = I_(df / (df + x^2))(df / 2, 1/2) / 2 (Abramowitz &
    Stegun 26.7.1), and F(x) = 1 - F(-x) for x > 0. The small side ``F(-|x|)`` is
    always the one evaluated, with this module's own incomplete beta function
    in the form specialized to b = 1/2 (``_t_beta_tail``), so the lower tail
    keeps full relative precision down to the smallest normal float64, at df up
    to 1e6. In the upper tail F(x) rounds toward 1; ``t_cdf_logit`` keeps that
    tail's precision.

    Every step is elementwise, and a point stops its continued fraction by its
    own terms alone, so a point gives bit-for-bit the same result alone as in a
    batch, under ``jax.jit`` and ``jax.vmap`` alike.

    Args:
        df: Degrees of freedom, positive, float64.
        x: Points.

    Returns:
        F(x), of the broadcast shape of the arguments.

    Example:
        >>> import jax.numpy as jnp
        >>> print(round(float(t_cdf(jnp.array(1.0), jnp.array(-1.0))), 12))
        0.25

    References:
        Abramowitz, M., & Stegun, I. A. (Eds.). (1964). Handbook of
        Mathematical Functions, 26.7.1. National Bureau of Standards.
    """
    return _t_probability(*_t_arguments(df, x))


def _t_log_density(df: chex.Array, t: chex.Array) -> chex.Array:
    """Returns the Student-t log density, smooth in t and df.

    log f(t) = log Gamma((df + 1) / 2) - log Gamma(df / 2) - log(df pi) / 2
    - (df + 1) / 2 log(1 + t^2 / df). Below |t| = sqrt(df) the last log is
    log1p(t^2 / df), with t^2 formed from t, not |t|, so its derivatives at
    t = 0 are right; above it, 2 log|t| - log df + log1p(df / t^2), so t^2
    never overflows. Each branch sees only arguments where it is finite, so
    neither mode of differentiation meets a NaN from the branch not taken.

    Args:
        df: Degrees of freedom.
        t: Points.

    Returns:
        log f(t), elementwise.
    """
    near = t * t <= df
    inner = jnp.where(near, t, 0.0)
    outer = jnp.abs(jnp.where(near, df, t))
    log_ratio = jnp.where(
        near,
        jnp.log1p(inner * inner * (1.0 / df)),
        2.0 * jnp.log(outer) - jnp.log(df) + jnp.log1p(df / outer / outer),
    )
    return (
        lax.lgamma(0.5 * (df + 1.0))
        - lax.lgamma(0.5 * df)
        - 0.5 * jnp.log(df * math.pi)
        - 0.5 * (df + 1.0) * log_ratio
    )


@jax.custom_jvp
def _t_probability(df: chex.Array, x: chex.Array) -> chex.Array:
    """Evaluates the Student-t CDF; ``t_cdf``'s kernel.

    The small side runs the incomplete beta function's loops on |x|, and
    JAX's derivative of |x| at 0 is 0, so its derivative of this function is
    NaN at x = 0 and can't run in reverse mode anywhere. This function has a
    derivative rule of its own, ``_t_probability_jvp``, and keeps its
    derivative where JAX drops the rule (``_tied_to_inputs``). ``t_cdf`` reads
    it from the module each time it is traced, and ``_t_probability.fun`` is the
    evaluation without the rule, so a test can remove the rule.

    Args:
        df: Degrees of freedom, float64.
        x: Points, float64.

    Returns:
        F(x), of the broadcast shape of the arguments.
    """

    def evaluate(df: chex.Array, x: chex.Array) -> chex.Array:
        (probability,) = _map_tiles(_t_cdf_tile, (df, x), (1.0, -1.0))
        return probability

    return _tied_to_inputs(evaluate, _t_probability_tangent, df, x)


def _small_side_in_df(df: chex.Array, x: chex.Array, df_dot: chex.Array) -> chex.Array:
    """Returns the derivative of the small side F(-|x|; df) along df_dot.

    It is JAX's forward derivative of the incomplete beta function's loops, so
    reverse mode raises JAX's loop error rather than returning a number. At
    x = 0, where F(0; df) = 1/2 for every df and the derivative is 0, the
    small side is read at 1 instead, where its derivative is finite; a
    caller's factor sign(x) makes the term 0 there.

    Args:
        df: Degrees of freedom.
        x: Points, of the result's shape.
        df_dot: The tangent of df.

    Returns:
        The derivative, of the shape of x.
    """
    off_median = jnp.where(x == 0.0, 1.0, x)
    _, small_dot = jax.jvp(
        lambda n: _t_small_side(n, off_median),
        (jnp.broadcast_to(df, x.shape),),
        (jnp.broadcast_to(df_dot, x.shape),),
    )
    return small_dot


def _t_probability_jvp(
    primals: tuple[chex.Array, chex.Array],
    tangents: tuple[chex.Array | SymbolicZero, chex.Array | SymbolicZero],
) -> tuple[chex.Array, chex.Array]:
    """Differentiates the Student-t CDF; see ``_t_probability_tangent``.

    Args:
        primals: df and the points.
        tangents: Their tangents, a ``SymbolicZero`` for one not differentiated.

    Returns:
        tuple[chex.Array, chex.Array]: F(x) and its tangent.
    """
    probability = _t_probability(*primals)
    return probability, _t_probability_tangent(primals, probability, tangents)


def _t_probability_tangent(
    primals: tuple[chex.Array, chex.Array],
    probability: chex.Array,
    tangents: tuple[chex.Array | SymbolicZero, chex.Array | SymbolicZero],
) -> chex.Array:
    """Returns the tangent of the Student-t CDF.

    In x the derivative is the density, exp(``_t_log_density``), smooth at 0.
    In df, with s(df) = F(-|x|; df) the small side, dF/ddf = -sign(x) ds/ddf
    (``_small_side_in_df``): forward mode only, as for ``t_ppf_logit``. A
    tangent that is symbolically 0 adds no term.

    Args:
        primals: df and the points.
        probability: F(x).
        tangents: The tangents of primals, a ``SymbolicZero`` for one not
            differentiated.

    Returns:
        chex.Array: The tangent of F(x).
    """
    df, x = primals
    df_dot, x_dot = tangents
    shape = probability.shape
    terms = []
    if not isinstance(x_dot, SymbolicZero):
        terms.append(jnp.exp(_t_log_density(df, x)) * x_dot)
    if not isinstance(df_dot, SymbolicZero):
        at = jnp.broadcast_to(x, shape)
        terms.append(-jnp.sign(at) * _small_side_in_df(df, at, df_dot))
    tangent = sum(terms[1:], terms[0]) if terms else jnp.zeros(shape)
    return jnp.broadcast_to(tangent, shape)


_t_probability.defjvp(_t_probability_jvp, symbolic_zeros=True)


@jax.jit
def t_cdf_logit(df: chex.Array, x: chex.Array) -> chex.Array:
    """Evaluates the logit of the Student-t CDF.

    From the small-side probability p_s = ``F(-|x|)``, evaluated as in
    ``t_cdf``, logit F(x) = sign(x) (log(1 - p_s) - log p_s). No probability
    near 1 is formed, so both tails keep full precision.

    Args:
        df: Degrees of freedom, positive, float64.
        x: Points.

    Returns:
        log(F(x) / (1 - F(x))), of the broadcast shape of the arguments.

    Example:
        >>> import jax.numpy as jnp
        >>> print(round(float(t_cdf_logit(jnp.array(1.0), jnp.array(1.0))), 12))
        1.098612288668

    References:
        Abramowitz, M., & Stegun, I. A. (Eds.). (1964). Handbook of
        Mathematical Functions, 26.7.1. National Bureau of Standards.
    """
    (logit,) = _map_tiles(_t_cdf_logit_tile, _t_arguments(df, x), (1.0, -1.0))
    return logit


@jax.jit
def t_ppf(df: chex.Array, p: chex.Array) -> chex.Array:
    """Evaluates the Student-t quantile function.

    For p <= 1/2, x = I^-1(2p; df / 2, 1/2) through ``betaincinv``'s solve,
    started from Hill's (1970) approximation, and t = -sqrt(df (1 - x) / x),
    formed so that it can't overflow; for p > 1/2 the result is mirrored, with
    1 - p, which is exact there, as the tail. The accuracy target of
    ``betaincinv`` carries over, for df from 0.5 to 1e6. A tail probability
    below about 1e-16 can't be passed as p near 1; ``t_ppf_logit`` takes it as
    a logit.

    Args:
        df: Degrees of freedom, positive, float64.
        p: Probabilities in (0, 1).

    Returns:
        The quantiles, of the broadcast shape of the arguments.

    Example:
        >>> import jax.numpy as jnp
        >>> print(round(float(t_ppf(jnp.array(1.0), jnp.array(0.75))), 12))
        1.0

    References:
        Abramowitz, M., & Stegun, I. A. (Eds.). (1964). Handbook of
        Mathematical Functions, 26.7.1. National Bureau of Standards.
    """
    (quantile,) = _map_tiles(_t_ppf_tile, _t_arguments(df, p), (1.0, 0.25))
    return quantile


@jax.jit
def t_ppf_logit(df: chex.Array, logit: chex.Array) -> chex.Array:
    """Evaluates the Student-t quantile function at a logit.

    Returns the quantile at p = sigmoid(logit). The smaller of p and 1 - p,
    ``exp(-|logit|) / (1 + exp(-|logit|))``, is read from the logit with full
    relative precision and solved for as in ``t_ppf``, so neither tail
    rounds a probability near 1.

    Args:
        df: Degrees of freedom, positive, float64.
        logit: Logits log(p / (1 - p)).

    Returns:
        The quantiles, of the broadcast shape of the arguments.

    Example:
        >>> import jax.numpy as jnp
        >>> logit = jnp.log(jnp.array(3.0))
        >>> print(round(float(t_ppf_logit(jnp.array(1.0), logit)), 12))
        1.0

    References:
        Abramowitz, M., & Stegun, I. A. (Eds.). (1964). Handbook of
        Mathematical Functions, 26.7.1. National Bureau of Standards.
    """
    return _t_quantile_at_logit(*_t_arguments(df, logit))


@jax.custom_jvp
def _t_quantile_at_logit(df: chex.Array, logit: chex.Array) -> chex.Array:
    """Solves for the Student-t quantile at a logit; ``t_ppf_logit``'s kernel.

    The solve is a bracketed iteration that ends at the median by a branch,
    so JAX's derivative of it is wrong at and next to logit 0: 0 at 0 and
    NaN next to it. This function has a derivative rule of its own,
    ``_t_quantile_at_logit_jvp``, and keeps its derivative where JAX drops the
    rule (``_tied_to_inputs``). ``t_ppf_logit`` reads this function from the
    module each time it is traced, and ``_t_quantile_at_logit.fun`` is the
    solve without the rule, so a test can remove the rule.

    Args:
        df: Degrees of freedom, float64.
        logit: Logits of the probabilities, float64.

    Returns:
        The quantiles, of the broadcast shape of the arguments.
    """

    def solve(df: chex.Array, logit: chex.Array) -> chex.Array:
        (quantile,) = _map_tiles(_t_ppf_logit_tile, (df, logit), (1.0, -1.0))
        return quantile

    return _tied_to_inputs(solve, _t_quantile_tangent, df, logit)


def _t_quantile_at_logit_jvp(
    primals: tuple[chex.Array, chex.Array],
    tangents: tuple[chex.Array | SymbolicZero, chex.Array | SymbolicZero],
) -> tuple[chex.Array, chex.Array]:
    """Differentiates the t quantile at a logit; see ``_t_quantile_tangent``.

    The quantile comes from ``_t_quantile_at_logit`` itself, so JAX
    differentiates the rule again for a second derivative.

    Args:
        primals: df and the logits.
        tangents: Their tangents, a ``SymbolicZero`` for one not differentiated.

    Returns:
        tuple[chex.Array, chex.Array]: The quantiles and their tangents.
    """
    quantile = _t_quantile_at_logit(*primals)
    return quantile, _t_quantile_tangent(primals, quantile, tangents)


def _t_quantile_tangent(
    primals: tuple[chex.Array, chex.Array],
    quantile: chex.Array,
    tangents: tuple[chex.Array | SymbolicZero, chex.Array | SymbolicZero],
) -> chex.Array:
    """Returns the t quantile's tangent by the implicit function theorem.

    The quantile q solves F(q; df) = p with p = sigmoid(logit). In the logit,
    dq/dlogit = p (1 - p) / f(q), taken as exp(log p + log(1 - p) - log f(q))
    so it keeps its precision in both tails. In df, with s(df) = F(-|q|; df)
    the small side ``_t_small_side`` evaluates, dq/ddf = sign(q) ds/ddf / f(q),
    which is 0 at the median, where F(0; df) = 1/2 for every df. ds/ddf is
    JAX's forward derivative of the incomplete beta function's loops, so
    reverse mode in df raises JAX's loop error rather than returning a number
    (FR-010a). A tangent that is symbolically 0 adds no term, so a df that
    isn't differentiated costs nothing and leaves reverse mode in the logit
    free of loops. Both slopes are smooth functions of q, df and the logit.

    Args:
        primals: df and the logits.
        quantile: The quantiles.
        tangents: The tangents of primals, a ``SymbolicZero`` for one not
            differentiated.

    Returns:
        chex.Array: The quantiles' tangents.
    """
    df, logit = primals
    df_dot, logit_dot = tangents
    log_density = _t_log_density(df, quantile)
    terms = []
    if not isinstance(logit_dot, SymbolicZero):
        in_logit = jnp.exp(
            jax.nn.log_sigmoid(logit) + jax.nn.log_sigmoid(-logit) - log_density
        )
        terms.append(in_logit * logit_dot)
    if not isinstance(df_dot, SymbolicZero):
        small_dot = _small_side_in_df(df, quantile, df_dot)
        terms.append(jnp.sign(quantile) * small_dot * jnp.exp(-log_density))
    tangent = sum(terms[1:], terms[0]) if terms else jnp.zeros_like(quantile)
    return jnp.broadcast_to(tangent, quantile.shape)


_t_quantile_at_logit.defjvp(_t_quantile_at_logit_jvp, symbolic_zeros=True)


class _Lattice(NamedTuple):
    """A randomized Richtmyer lattice.

    Point k has the coordinates frac(k x generator + shift), so a longer
    lattice keeps every point of a shorter one.

    Attributes:
        generators: The lattice's generating vector, shape (d,).
        shifts: The random shifts, shape (shifts, d).
    """

    generators: chex.Array
    shifts: chex.Array


class _Ordered(NamedTuple):
    """One query in integration order, scaled by its conditional deviations.

    Attributes:
        limits: The upper limits over the diagonal of the Cholesky factor,
            shape (d,).
        factor: The Cholesky factor of the reordered correlation matrix, each
            row over its diagonal entry, shape (d, d).
    """

    limits: chex.Array
    factor: chex.Array


class _Pivoting(NamedTuple):
    """The state of the reordering Cholesky factorization of one query.

    Rows are in the caller's variable order and columns in integration order.

    Attributes:
        factor: The columns of the Cholesky factor found so far, shape (d, d).
        variance: Each variable's variance given the variables chosen so far.
        mean: Each variable's mean given the chosen variables at their
            expected values.
        remaining: Whether each variable is still to be chosen.
    """

    factor: chex.Array
    variance: chex.Array
    mean: chex.Array
    remaining: chex.Array


class _Progress(NamedTuple):
    """One query's integration so far.

    Attributes:
        sums: The sum of the integrand over the lattice points used so far,
            partners included, under each shift, shape (shifts,).
        p: The CDF estimate at the last stage the query ran, a scalar.
        error: Its error estimate, a scalar.
        streak: How many stages in a row, up to the last one the query ran,
            had an error estimate within ``_MvtCdf.ERROR_TARGET``, an int32
            scalar. The query has stopped once this exceeds
            ``_MvtCdf.CONFIRMING_STAGES``.
    """

    sums: chex.Array
    p: chex.Array
    error: chex.Array
    streak: chex.Array


class _RadialCache(NamedTuple):
    """The radial factors of the stages past the opening ones, filled on demand.

    Attributes:
        ready: How many of the stages hold their radial factors, an int32
            scalar. Stages are filled in order.
        radial: One array per stage, shape (blocks, 2 x shifts x length);
            zeros until the stage is filled.
    """

    ready: chex.Array
    radial: tuple[chex.Array, ...]


class _Stages(NamedTuple):
    """What one call of the multivariate t CDF fixes for all of its queries.

    The opening stages are the ``_MvtCdf.CONFIRMING_STAGES`` + 1 stages every
    query runs; the later stages are the ones a query runs only until it
    stops.

    Attributes:
        df: The degrees of freedom, a scalar.
        correlation: The correlation matrix, shape (d, d).
        lattice: The lattice.
        opening_ends: The cumulative number of lattice points at the end of
            each opening stage, Python ints.
        opening_indices: Each opening stage's new point indices, shape
            (blocks, length).
        opening_radial: Each opening stage's radial factors, shape
            (blocks, 2 x shifts x length).
        later_ends: As ``opening_ends``, for the later stages.
        later_indices: As ``opening_indices``, for the later stages.
    """

    df: chex.Array
    correlation: chex.Array
    lattice: _Lattice
    opening_ends: tuple[int, ...]
    opening_indices: tuple[chex.Array, ...]
    opening_radial: tuple[chex.Array, ...]
    later_ends: tuple[int, ...]
    later_indices: tuple[chex.Array, ...]


def _first_primes(count: int) -> list[int]:
    """Lists the first primes, by trial division.

    Args:
        count: How many primes.

    Returns:
        The primes in increasing order.
    """
    primes: list[int] = []
    candidate = _FIRST_PRIME
    while len(primes) < count:
        if all(candidate % prime for prime in primes):
            primes.append(candidate)
        candidate += 1
    return primes


def _stage_ends() -> list[int]:
    """Lists the number of lattice points at the end of every stage.

    The first stage ends at ``_MvtCdf.FIRST_STAGE_POINTS``. Each end after it
    is the last power-of-two multiple of the first times a factor of
    ``_MvtCdf.STAGE_GROWTH``, so the ends are 1, 1.5, 2, 3, 4, 6, ... times
    the first, up to ``_MvtCdf.MAX_POINTS``.

    Returns:
        The ends in increasing order, at least one.
    """
    ends = [_MvtCdf.FIRST_STAGE_POINTS.value]
    while True:
        base = ends[-1]
        for factor in _MvtCdf.STAGE_GROWTH.value:
            end = round(base * factor)
            if end > _MvtCdf.MAX_POINTS.value:
                return ends
            ends.append(end)


def _stage_indices(start: int, stop: int, block: int) -> chex.Array:
    """Cuts one stage's new lattice point indices into blocks of one length.

    Args:
        start: The number of points before the stage.
        stop: The number of points at its end.
        block: The most points per block.

    Returns:
        The indices from ``start`` up to ``stop``, as float64, shape
        (blocks, length): the longest length that divides the stage and
        ``block``.
    """
    length = math.gcd(stop - start, block)
    return jnp.arange(start, stop, dtype=jnp.float64).reshape(-1, length)


def _richtmyer_lattice(dim: int) -> _Lattice:
    """Builds the randomized lattice of the multivariate t CDF.

    The generators are the square roots of the first ``dim`` primes
    (Richtmyer 1951), so there is a lattice for any dimension. The shifts are
    uniform draws from the fixed key ``_MvtCdf.SHIFT_SEED``, so the lattice is
    the same on every call.

    Args:
        dim: The number of variables d: one coordinate for the radial variate
            and one for each variable but the last.

    Returns:
        The lattice.
    """
    key = jax.random.PRNGKey(_MvtCdf.SHIFT_SEED.value)
    return _Lattice(
        jnp.sqrt(jnp.asarray(_first_primes(dim), dtype=jnp.float64)),
        jax.random.uniform(key, (_MvtCdf.SHIFTS.value, dim), dtype=jnp.float64),
    )


def _lattice_pairs(
    generators: chex.Array, shifts: chex.Array, indices: chex.Array
) -> chex.Array:
    """Evaluates a block's shifted lattice points and their antithetic partners.

    Each coordinate is the fractional part of index x generator + shift,
    folded by the tent map |2 x - 1|, which makes the integrand periodic
    (Genz & Bretz 2002). The partner of a point x is 1 - x.

    Args:
        generators: The generators of the coordinates wanted, shape (k,).
        shifts: Their shifts, shape (shifts, k).
        indices: The block's point indices, shape (length,).

    Returns:
        The coordinates, shape (k, 2 x shifts x length): shift by shift, a
        shift's points and then their partners, clamped to
        [``_UniformClamp.EPS``, 1 - ``_UniformClamp.EPS``].
    """
    raw = indices * generators[:, None, None] + shifts.T[:, :, None]
    folded = jnp.abs(2.0 * jnp.mod(raw, 1.0) - 1.0)
    pairs = jnp.concatenate([folded, 1.0 - folded], axis=-1)
    clamp = _UniformClamp.EPS.value
    points = pairs.reshape(generators.shape[0], 2 * shifts.shape[0] * indices.shape[0])
    return jnp.clip(points, clamp, 1.0 - clamp)


def _stage_radial(df: chex.Array, lattice: _Lattice, indices: chex.Array) -> chex.Array:
    """Evaluates s / sqrt(df) at one stage's lattice points, for s chi with df.

    A multivariate t variate is a normal one over s / sqrt(df). The chi
    quantile at the lattice's first coordinate w is sqrt(2 P^-1(df / 2, w)). It
    depends on the lattice and df only, not on the query, so the queries of one
    call share it.

    Args:
        df: The degrees of freedom, a scalar.
        lattice: The lattice.
        indices: The stage's point indices, shape (blocks, length).

    Returns:
        The radial factors, shape (blocks, 2 x shifts x length).
    """
    uniforms = jax.vmap(
        lambda block: _lattice_pairs(
            lattice.generators[:1], lattice.shifts[:, :1], block
        )[0]
    )(indices)
    return jnp.sqrt(2.0 * gammaincinv(0.5 * df, uniforms) / df)


def _pivot_step(
    correlation: chex.Array, upper: chex.Array, state: _Pivoting, column: chex.Array
) -> tuple[_Pivoting, chex.Array]:
    """Chooses the next variable of the integration order.

    The variable with the smallest probability of being under its limit,
    given the variables already chosen at their expected values, goes next
    (Genz & Bretz 2002), and its column of the Cholesky factor is computed.
    Conditional variances are floored at the float64 spacing, so a singular
    correlation matrix gives its limit, not a division by zero.

    Args:
        correlation: The correlation matrix, shape (d, d).
        upper: The upper limits, shape (d,).
        state: The factorization so far.
        column: The index of the column to fill.

    Returns:
        The updated state and the index of the chosen variable.
    """
    deviation = jnp.sqrt(jnp.maximum(state.variance, _EPS))
    scaled = (upper - state.mean) / deviation
    chosen = jnp.argmin(jnp.where(state.remaining, ndtr(scaled), jnp.inf))
    remaining = state.remaining & (jnp.arange(upper.shape[0]) != chosen)
    entries = (
        correlation[:, chosen] - state.factor @ state.factor[chosen]
    ) / deviation[chosen]
    entries = jnp.where(remaining, entries, 0.0).at[chosen].set(deviation[chosen])
    # The mean of a standard normal variate truncated above at the limit; a
    # limit of -inf has no mean, and any order gives its probability, zero.
    limit = scaled[chosen]
    expected = jnp.where(
        limit > -jnp.inf, -jnp.exp(norm.logpdf(limit) - log_ndtr(limit)), 0.0
    )
    return (
        _Pivoting(
            state.factor.at[:, column].set(entries),
            state.variance - entries**2,
            state.mean + entries * expected,
            remaining,
        ),
        chosen,
    )


def _reorder(correlation: chex.Array, upper: chex.Array) -> _Ordered:
    """Orders one query's variables and factors its correlation matrix.

    Args:
        correlation: The correlation matrix, shape (d, d).
        upper: The upper limits, shape (d,).

    Returns:
        The limits and the Cholesky factor in integration order, each row
        over the factor's diagonal entry.
    """
    dim = upper.shape[0]
    start = _Pivoting(
        jnp.zeros_like(correlation),
        jnp.diagonal(correlation),
        jnp.zeros_like(upper),
        jnp.ones(dim, dtype=bool),
    )
    state, order = lax.scan(
        lambda state, column: _pivot_step(correlation, upper, state, column),
        start,
        jnp.arange(dim),
    )
    factor = state.factor[order]
    diagonal = jnp.diagonal(factor)
    return _Ordered(upper[order] / diagonal, factor / diagonal[:, None])


def _normal_cdf(x: chex.Array) -> chex.Array:
    """Evaluates the standard normal CDF through one complementary error function.

    Phi(x) = erfc(-x / sqrt(2)) / 2. ``jax.scipy.special.ndtr`` evaluates both
    ``erf`` and ``erfc`` at every point and selects one; this form evaluates
    ``erfc`` alone, which is faster in the multivariate t CDF's integrand,
    where the normal CDF is evaluated once per variable per lattice point.
    The two agree to about one float64 spacing, relative to the result in
    the lower tail and absolute elsewhere.

    Args:
        x: The points, any shape; infinite values are allowed.

    Returns:
        The CDF at each point, the shape of ``x``.
    """
    return 0.5 * erfc(-_SQRT_HALF * x)


def _separated_integrand(
    ordered: _Ordered, radial: chex.Array, uniforms: chex.Array
) -> chex.Array:
    """Evaluates the separated integrand at one block of lattice points.

    Genz's (1992) separation of variables: given the radial factor r and the
    normal variates y_1, ..., y_(i-1) of the variables before it, variable i
    is under its limit with probability e_i = Phi(r b_i - sum_j l_ij y_j), in
    the scaled limits and factor of ``_Ordered``; y_i is the quantile at
    w_i e_i, and the integrand is the product of the e_i.

    Args:
        ordered: The query in integration order.
        radial: The block's radial factors, shape (points,).
        uniforms: The block's lattice coordinates for every variable but the
            last, shape (d - 1, points).

    Returns:
        The integrand at each point, shape (points,).
    """
    dim = ordered.limits.shape[0]
    clamp = _UniformClamp.EPS.value

    def step(
        carry: tuple[chex.Array, chex.Array, chex.Array],
        inputs: tuple[chex.Array, chex.Array, chex.Array, chex.Array],
    ) -> tuple[tuple[chex.Array, chex.Array, chex.Array], None]:
        mean, probability, product = carry
        uniform, column, limit, variable = inputs
        variate = ndtri(jnp.clip(uniform * probability, clamp, 1.0 - clamp))
        mean = mean + variate[:, None] * column
        probability = _normal_cdf(radial * limit - mean[:, variable])
        return (mean, probability, product * probability), None

    first = _normal_cdf(radial * ordered.limits[0])
    start = (jnp.zeros((radial.shape[0], dim)), first, first)
    inputs = (
        uniforms,
        ordered.factor.T[:-1],
        ordered.limits[1:],
        jnp.arange(1, dim),
    )
    (_, _, product), _ = lax.scan(step, start, inputs)
    return product


def _stage_sums(
    lattice: _Lattice, ordered: _Ordered, indices: chex.Array, radial: chex.Array
) -> chex.Array:
    """Sums one query's integrand over one stage's new lattice points.

    The stage runs block by block, each block under every shift at once and
    each point with its antithetic partner.

    Args:
        lattice: The lattice.
        ordered: The query in integration order.
        indices: The stage's point indices, shape (blocks, length).
        radial: The stage's radial factors, shape (blocks, 2 x shifts x length).

    Returns:
        The sum under each shift, shape (shifts,).
    """

    def block_sums(block: tuple[chex.Array, chex.Array]) -> chex.Array:
        block_indices, block_radial = block
        uniforms = _lattice_pairs(
            lattice.generators[1:], lattice.shifts[:, 1:], block_indices
        )
        integrand = _separated_integrand(ordered, block_radial, uniforms)
        return jnp.sum(integrand.reshape(lattice.shifts.shape[0], -1), axis=1)

    return jnp.sum(lax.map(block_sums, (indices, radial)), axis=0)


def _advance(progress: _Progress, sums: chex.Array, points: int) -> _Progress:
    """Adds one stage's sums to a query's integration and re-estimates it.

    The CDF is the mean over the shifts of each shift's mean integrand, and
    the error estimate is ``_MvtCdf.ERROR_MULTIPLIER`` standard errors of that
    mean. This must run one query at a time (under ``lax.map``, not
    ``jax.vmap``): batched, the mean and standard error can round differently
    with the batch size, and the stopping rule compares the error estimate
    with the target, so a query would no longer give the same result alone as
    in a batch.

    Args:
        progress: The integration before the stage.
        sums: The stage's sum under each shift, shape (shifts,).
        points: The number of lattice points at the end of the stage.

    Returns:
        The integration after the stage.
    """
    total = progress.sums + sums
    estimates = total / (2 * points)
    standard_error = jnp.std(estimates, ddof=1) / math.sqrt(estimates.shape[0])
    error = _MvtCdf.ERROR_MULTIPLIER.value * standard_error
    within = error <= _MvtCdf.ERROR_TARGET.value
    streak = jnp.where(within, progress.streak + 1, 0).astype(jnp.int32)
    return _Progress(total, jnp.mean(estimates), error, streak)


def _running(progress: _Progress) -> chex.Array:
    """Tells whether queries have yet to stop.

    Args:
        progress: The integration of one query or of a tile of queries.

    Returns:
        True where the error estimate hasn't been within the target at
        ``_MvtCdf.CONFIRMING_STAGES`` + 1 stages in a row, the shape of
        ``progress.streak``.
    """
    return progress.streak <= _MvtCdf.CONFIRMING_STAGES.value


def _opening_sums(stages: _Stages, upper: chex.Array) -> tuple[_Ordered, chex.Array]:
    """Orders one query and sums its integrand over each opening stage.

    Args:
        stages: The call's stages.
        upper: The query's upper limits, shape (d,).

    Returns:
        The query in integration order and each opening stage's sum under
        each shift, shape (stages, shifts).
    """
    ordered = _reorder(stages.correlation, upper)
    sums = [
        _stage_sums(stages.lattice, ordered, indices, radial)
        for indices, radial in zip(
            stages.opening_indices, stages.opening_radial, strict=True
        )
    ]
    return ordered, jnp.stack(sums)


def _opening_progress(
    stages: _Stages, sums: chex.Array, is_query: chex.Array
) -> _Progress:
    """Estimates one query at the end of the opening stages.

    Args:
        stages: The call's stages.
        sums: Each opening stage's sum under each shift, shape
            (stages, shifts).
        is_query: False for the padding of a call with fewer queries than a
            tile, which is marked as stopped so that it costs nothing more.

    Returns:
        The query's integration after the opening stages.
    """
    zero = jnp.zeros(())
    progress = _Progress(jnp.zeros_like(sums[0]), zero, zero, jnp.int32(0))
    for number, points in enumerate(stages.opening_ends):
        progress = _advance(progress, sums[number], points)
    stopped = jnp.int32(_MvtCdf.CONFIRMING_STAGES.value + 1)
    return progress._replace(streak=jnp.where(is_query, progress.streak, stopped))


def _later_stage(
    stages: _Stages,
    number: int,
    radial: chex.Array,
    tile: tuple[_Progress, _Ordered],
) -> _Progress:
    """Runs one later stage for the queries of a tile that have yet to stop.

    Args:
        stages: The call's stages.
        number: The stage's position among the later stages.
        radial: The stage's radial factors, shape (blocks, 2 x shifts x length).
        tile: The tile's integrations so far and its queries in integration
            order, each with a leading axis of the tile.

    Returns:
        The tile's integrations after the stage: a stopped query's is
        unchanged.
    """
    indices = stages.later_indices[number]

    def integrate(query: tuple[_Progress, _Ordered]) -> _Progress:
        progress, ordered = query
        sums = _stage_sums(stages.lattice, ordered, indices, radial)
        return _advance(progress, sums, stages.later_ends[number])

    return lax.map(
        lambda query: lax.cond(
            _running(query[0]), integrate, lambda query: query[0], query
        ),
        tile,
    )


def _later_stages(
    stages: _Stages, cache: _RadialCache, progress: _Progress, ordered: _Ordered
) -> tuple[_RadialCache, _Progress]:
    """Runs the later stages for the queries of a tile that have yet to stop.

    A stage's radial factors are computed the first time a query of the call
    reaches the stage, and kept for the tiles after it.

    Args:
        stages: The call's stages.
        cache: The later stages' radial factors, as far as earlier tiles
            filled them.
        progress: The tile's integrations after the opening stages.
        ordered: The tile's queries in integration order.

    Returns:
        The cache and the tile's integrations after the last stage any of its
        queries ran.
    """
    ready = cache.ready
    filled = []
    for number, cached in enumerate(cache.radial):
        wanted = jnp.any(_running(progress))
        radial = lax.cond(
            wanted & (ready <= number),
            lambda number=number: _stage_radial(
                stages.df, stages.lattice, stages.later_indices[number]
            ),
            lambda cached=cached: cached,
        )
        ready = jnp.where(wanted, jnp.maximum(ready, number + 1), ready)
        progress = _later_stage(stages, number, radial, (progress, ordered))
        filled.append(radial)
    return _RadialCache(ready, tuple(filled)), progress


def _integrate_tile(
    stages: _Stages, cache: _RadialCache, upper: chex.Array, is_query: chex.Array
) -> tuple[_RadialCache, _Progress]:
    """Integrates the multivariate t CDF at one tile of queries.

    The opening stages, which every query runs, are evaluated for the whole
    tile at once, so their short blocks still fill a CPU's threads. Each
    query's estimates and the later stages run one query at a time.

    Args:
        stages: The call's stages.
        cache: The later stages' radial factors, as far as earlier tiles
            filled them.
        upper: The tile's upper limits, shape (tile, d).
        is_query: False for padding, shape (tile,).

    Returns:
        The cache and the tile's finished integrations.
    """
    ordered, sums = jax.vmap(lambda limits: _opening_sums(stages, limits))(upper)
    progress = lax.map(
        lambda query: _opening_progress(stages, *query), (sums, is_query)
    )
    return _later_stages(stages, cache, progress, ordered)


def _mvt_stages(df: chex.Array, correlation: chex.Array) -> _Stages:
    """Lays out the stages of one call of the multivariate t CDF.

    Args:
        df: The degrees of freedom, a scalar.
        correlation: The correlation matrix, shape (d, d).

    Returns:
        The stages, with the opening stages' radial factors computed.
    """
    lattice = _richtmyer_lattice(correlation.shape[-1])
    ends = _stage_ends()
    starts = [0, *ends[:-1]]
    opening = _MvtCdf.CONFIRMING_STAGES.value + 1
    opening_indices = tuple(
        _stage_indices(start, stop, _Blocks.LATTICE_OPENING_POINTS.value)
        for start, stop in zip(starts[:opening], ends[:opening], strict=True)
    )
    return _Stages(
        df,
        correlation,
        lattice,
        tuple(ends[:opening]),
        opening_indices,
        tuple(_stage_radial(df, lattice, indices) for indices in opening_indices),
        tuple(ends[opening:]),
        tuple(
            _stage_indices(start, stop, _Blocks.LATTICE_POINTS.value)
            for start, stop in zip(starts[opening:], ends[opening:], strict=True)
        ),
    )


def _map_lattice_queries(
    stages: _Stages,
    points: chex.Array,
    to_limits: Callable[[chex.Array], chex.Array],
) -> tuple[chex.Array, chex.Array]:
    """Integrates the multivariate t CDF at every query, a tile at a time.

    Tiles hold ``_Blocks.LATTICE_QUERIES`` queries. When that doesn't divide
    the queries, the last tile ends at the last query, overlapping the one
    before, and fewer queries than one tile are padded to one by repeating the
    last. Each tile's points become its upper limits inside the tile, and its
    results are written into the results in place, so no working memory grows
    with the number of queries, whatever the points' scale.

    Args:
        stages: The call's stages.
        points: The queries, shape (m, d), on the scale ``to_limits`` reads.
        to_limits: Maps a (tile, d) block of points to its upper limits on
            the t scale, point by point.

    Returns:
        The pair (p, error), each of shape (m,).
    """
    count = points.shape[0]
    tile = _Blocks.LATTICE_QUERIES.value
    widths = ((0, max(0, tile - count)), (0, 0))
    padded = jnp.pad(points, widths, mode="edge" if count else "constant")
    size = padded.shape[0]
    pairs = 2 * stages.lattice.shifts.shape[0]
    empty = _RadialCache(
        jnp.int32(0),
        tuple(
            jnp.zeros((indices.shape[0], pairs * indices.shape[1]))
            for indices in stages.later_indices
        ),
    )

    def run_tile(
        index: chex.Array, carry: tuple[_RadialCache, chex.Array, chex.Array]
    ) -> tuple[_RadialCache, chex.Array, chex.Array]:
        cache, p, error = carry
        start = jnp.minimum(index * tile, size - tile)
        is_query = start + jnp.arange(tile) < count
        limits = to_limits(lax.dynamic_slice_in_dim(padded, start, tile))
        cache, progress = _integrate_tile(stages, cache, limits, is_query)
        return (
            cache,
            lax.dynamic_update_slice_in_dim(p, progress.p, start, 0),
            lax.dynamic_update_slice_in_dim(error, progress.error, start, 0),
        )

    results = (empty, jnp.zeros(size), jnp.zeros(size))
    _, p, error = lax.fori_loop(0, -(-size // tile), run_tile, results)
    return p[:count], error[:count]


def mvt_cdf_mapped(
    df: chex.Array,
    correlation: chex.Array,
    points: chex.Array,
    to_limits: Callable[[chex.Array], chex.Array],
) -> tuple[chex.Array, chex.Array]:
    """Evaluates ``mvt_cdf`` at upper limits computed from points tile by tile.

    ``mvt_cdf`` with one more step: each tile of ``_Blocks.LATTICE_QUERIES``
    points goes through ``to_limits`` inside the tile's own evaluation. A
    caller whose queries are on another scale, such as a copula's uniforms,
    then never holds the (m, d) limits, so its working memory doesn't grow
    with the number of queries either. Call it from compiled code:
    ``to_limits`` is traced once, on a (tile, d) block.

    Args:
        df: The degrees of freedom, a positive float64 scalar.
        correlation: The correlation matrix, shape (d, d).
        points: The queries, shape (m, d), in float64.
        to_limits: Maps a (tile, d) block of points to its upper limits on
            the t scale. It must work point by point, giving a point the same
            bits whatever else is in its block.

    Returns:
        The pair (p, error), each of shape (m,), as ``mvt_cdf`` returns.

    Example:
        >>> import jax.numpy as jnp
        >>> points = jnp.full((1, 2), 0.5)
        >>> p, error = mvt_cdf_mapped(
        ...     jnp.array(4.0), jnp.eye(2), points, lambda u: t_ppf(4.0, u)
        ... )
        >>> print(round(float(p[0]), 3), bool(error[0] <= 1e-4))
        0.25 True
    """
    df, correlation = _t_arguments(df, correlation)
    return _map_lattice_queries(_mvt_stages(df, correlation), points, to_limits)


@jax.jit
def mvt_cdf(
    df: chex.Array, correlation: chex.Array, upper: chex.Array
) -> tuple[chex.Array, chex.Array]:
    """Evaluates the multivariate Student-t CDF with an error estimate.

    Returns P(X_1 <= b_1, ..., X_d <= b_d) for X multivariate t with ``df``
    degrees of freedom and the given correlation matrix. X is a normal vector
    over s / sqrt(df) with s chi distributed, so the CDF is the mean over s of
    a multivariate normal probability (Genz & Bretz 2002). That probability is
    integrated by Genz's (1992) separation of variables, after each query's
    variables are reordered so the ones least likely to be under their limits
    come first.

    The integral runs over a rank-1 Richtmyer (1951) lattice, each point with
    its antithetic partner, under ``_MvtCdf.SHIFTS`` random shifts drawn from
    the fixed key ``_MvtCdf.SHIFT_SEED``. The CDF is the mean over the shifts,
    and the error estimate is ``_MvtCdf.ERROR_MULTIPLIER`` times their
    standard error: a statistical bound on the integration error, not a
    guaranteed one.

    Each query's lattice grows in stages, and a longer lattice keeps every
    point of a shorter one. The first stage ends at
    ``_MvtCdf.FIRST_STAGE_POINTS`` points per shift and the later ones at
    1.5, 2, 3, 4, 6, ... times that (``_MvtCdf.STAGE_GROWTH``). A query stops
    at the first stage where its error estimate is at most
    ``_MvtCdf.ERROR_TARGET`` and was at each of the
    ``_MvtCdf.CONFIRMING_STAGES`` stages before it too, so one small estimate
    alone doesn't stop it. A query that never meets that rule stops at
    ``_MvtCdf.MAX_POINTS`` points and returns its estimates there, so its
    error estimate can be above the target; check it where that matters. The
    run time therefore depends on the queries: one in a smooth region costs
    the opening stages, and one that needs the whole lattice costs about 85
    times as much. The lattice has generators for any d; the target and the
    largest lattice were chosen for d up to 20, and above that more queries
    stop at the largest lattice.

    Nothing is random between calls, and each query's stages, estimates and
    stopping decision are computed by the same compiled code whatever else is
    in the call, so a query gives bit-for-bit the same CDF and error estimate
    alone as in a batch, on one backend. Queries run in tiles of
    ``_Blocks.LATTICE_QUERIES``, each written into the results in place, and
    each stage in blocks of at most ``_Blocks.LATTICE_POINTS`` lattice points,
    so working memory doesn't grow with the number of queries. The chi
    quantiles, one per lattice point, are shared by the queries of a call:
    those of a later stage are computed the first time a query reaches it, and
    take up to 16 x ``_MvtCdf.SHIFTS`` x ``_MvtCdf.MAX_POINTS`` bytes. The
    settings are read when a shape is first compiled. Reverse-mode gradients
    aren't supported.

    Args:
        df: The degrees of freedom, a positive float64 scalar.
        correlation: The correlation matrix, shape (d, d).
        upper: The upper limits b on the t scale, shape (m, d).

    Returns:
        The pair (p, error), each of shape (m,): the CDF at each query and
        its error estimate.

    Example:
        >>> import jax.numpy as jnp
        >>> p, error = mvt_cdf(jnp.array(4.0), jnp.eye(2), jnp.zeros((1, 2)))
        >>> print(round(float(p[0]), 3), bool(error[0] <= 1e-4))
        0.25 True

    References:
        Genz, A. (1992). Numerical computation of multivariate normal
        probabilities. Journal of Computational and Graphical Statistics,
        1(2), 141-149. https://doi.org/10.1080/10618600.1992.10477010
        Genz, A., & Bretz, F. (2002). Comparison of methods for the
        computation of multivariate t probabilities. Journal of Computational
        and Graphical Statistics, 11(4), 950-971.
        https://doi.org/10.1198/106186002394
        Genz, A., & Bretz, F. (2009). Computation of Multivariate Normal and
        t Probabilities. Lecture Notes in Statistics, 195. Springer.
        https://doi.org/10.1007/978-3-642-01689-9
        Richtmyer, R. D. (1951). The evaluation of definite integrals, and a
        quasi-Monte-Carlo method based on the properties of algebraic
        numbers. Report LA-1342, Los Alamos Scientific Laboratory.
    """
    limits = jnp.asarray(upper, dtype=jnp.float64)
    return mvt_cdf_mapped(df, correlation, limits, lambda block: block)
