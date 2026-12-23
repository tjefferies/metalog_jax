# Copyright: Travis Jefferies 2026
"""Tests for the private special functions in metalog_jax.copula._special.

The inverse regularized incomplete beta function ``betaincinv`` and the inverse
regularized lower incomplete gamma function ``gammaincinv`` are checked against
``scipy.special``, through round trips with scipy's forward functions
``betainc`` and ``gammainc``, and for identical results eagerly, under
``jax.jit`` and under ``jax.vmap``.

``betaincinv(a, b, p, q)`` is the two-sided form: it takes a probability p and
its complement q = 1 - p as two arguments, and returns the pair (x, 1 - x), each
to full relative precision. Each beta case gives the smaller of p and q exactly,
as the tail probability, and that is the side the solver reads: a lower-tail
case has p at most I_1/2(a, b), so x is at most 1/2, and an upper-tail case has
q at most I_1/2(b, a), so 1 - x is at most 1/2. The other argument is 1 minus
the tail probability, rounded to float64, as a caller would pass it. The grids
are fixed, not random: every reference value was checked to be finite and to
round-trip through ``scipy.special.betainc`` or ``scipy.special.gammainc``. Tail
probabilities whose quantile underflows float64 (x below about 1e-300, for
example p = 1e-300 with a = 0.5, where x is about p squared) are left out,
because no float64 result can match them. So are tail probabilities where scipy
itself fails: ``scipy.special.betaincinv(2.5, 7, p)`` returns NaN for p at or
below 1e-200, so that case stops at 1e-100.

The Student-t CDF and quantile are checked against ``scipy.stats.t`` for degrees
of freedom from 0.5 to 1e6 in both tails, with their logit-scale forms, through
round trips, and for identical results eagerly, under ``jax.jit`` and under
``jax.vmap``. Each takes the degrees of freedom first, as
``scipy.special.stdtr`` does: ``t_cdf(df, x)`` returns F(x), ``t_ppf(df, p)``
returns the quantile at p, ``t_cdf_logit(df, x)`` returns logit F(x), and
``t_ppf_logit(df, logit)`` returns the quantile at sigmoid(logit). The
references are read on the small side, F(-|x|) and sigmoid(-|logit|), where
scipy keeps full relative precision; every one was checked against 60-digit
mpmath to within 2e-13. Points where scipy itself fails are left out:
``scipy.stats.t.ppf`` caps its result near 4.7e153 at df = 0.5, so that case
stops at a logit of 100, and returns infinity at df = 2.5 for a probability of
sigmoid(-600), so that case stops at 300.

The multivariate t CDF is ``mvt_cdf(df, correlation, upper)``: the degrees of
freedom first, as the t functions take them, then the (d, d) correlation matrix
and the (m, d) upper limits on the t scale. It returns the pair (p, error), each
of shape (m,): the probability that every variable is at most its limit, and an
error estimate, ``_MvtCdf.ERROR_MULTIPLIER`` standard errors across the
lattice's shifts. Each query's lattice grows in stages until its error estimate
has stayed within the target, up to ``_MvtCdf.MAX_POINTS`` points. It is checked
against Dunnett & Sobel's (1954) closed form at two dimensions, against
``scipy.stats.multivariate_t.cdf`` at 2 to 20 dimensions, in the comonotone
limit, for identical results on repeated calls and alone against inside a batch,
for what a query returns when it stops early, late or at the largest lattice,
and for working memory that doesn't grow with the queries. The normal CDF of its
integrand, ``_normal_cdf``, is checked against ``scipy.special.erfcx``, scaled in
high precision.
"""

import contextlib
import decimal
import functools
import itertools
import math
from unittest import mock

import jax
import numpy as np
from absl.testing import absltest, parameterized
from scipy import integrate, special, stats

from metalog_jax.copula import _special
from metalog_jax.copula._special import (
    betaincinv,
    gammaincinv,
    t_cdf,
    t_cdf_logit,
    t_ppf,
    t_ppf_logit,
)
from metalog_jax.copula.enums import _Blocks, _MvtCdf, _StirlingSeries
from tests.unit.copula import reference

# betaincinv and gammaincinv share an accuracy target: a relative error of about
# 1e-12 against scipy, for shape parameters up to 1e5 and p from 1e-300 to
# 1 - 1e-16. It leaves about three digits for scipy's own error and float64
# rounding: scipy's round trip p -> x -> p stays within 4e-13 relative on these
# grids, the worst in the deep tails at a = 1e5, where x moves p the most.
_SCIPY_RTOL = 1e-12

# A round trip x -> p -> x through scipy's betainc or gammainc. The quantile's
# sensitivity to p, p / (x * pdf(x)), is about 1 / a in a lower tail and at most
# about 5.3 on these grids (at a = 0.5, b = 1e5), so scipy's forward error of a
# few ulps moves x by well under 1e-13; 1e-12 is the solvers' target, the same
# as the scipy comparison.
_ROUND_TRIP_RTOL = 1e-12

# Lower-tail cases: p is the exact tail probability, and x <= 1/2.
_BETA_LOWER_CASES = (
    {
        "testcase_name": "small_a_small_b",
        "a": 0.5,
        "b": 0.5,
        "tail_probability": (1e-100, 1e-16, 1e-8, 1e-3, 0.3),
    },
    {
        "testcase_name": "small_a_moderate_b",
        "a": 0.5,
        "b": 2.0,
        "tail_probability": (1e-100, 1e-16, 1e-8, 1e-3, 0.3, 0.8),
    },
    {
        "testcase_name": "uniform_deep_tail",
        "a": 1.0,
        "b": 1.0,
        "tail_probability": (1e-300, 1e-100, 1e-16, 1e-8, 1e-3, 0.3),
    },
    {
        "testcase_name": "moderate_a_moderate_b",
        "a": 2.5,
        "b": 7.0,
        "tail_probability": (1e-100, 1e-16, 1e-8, 1e-3, 0.3, 0.9),
    },
    {
        "testcase_name": "large_a_large_b_deep_tail",
        "a": 1e5,
        "b": 1e5,
        "tail_probability": (1e-300, 1e-100, 1e-16, 1e-8, 1e-3, 0.3),
    },
    {
        "testcase_name": "large_a_larger_b_deep_tail",
        "a": 1e3,
        "b": 5e4,
        "tail_probability": (1e-300, 1e-100, 1e-16, 1e-8, 1e-3, 0.3, 0.9),
    },
    {
        "testcase_name": "asymmetric_small_a_large_b",
        "a": 0.5,
        "b": 1e5,
        "tail_probability": (1e-100, 1e-16, 1e-8, 1e-3, 0.3, 0.9),
    },
)

# Upper-tail cases: q = 1 - p is the exact tail probability, and 1 - x <= 1/2.
# A tail probability of 1e-16 makes p = 1 - 1e-16, the top of the target's
# range, and 1e-300 makes p round to 1.0, which only the two-sided form can
# solve.
_BETA_UPPER_CASES = (
    {
        "testcase_name": "small_a_small_b",
        "a": 0.5,
        "b": 0.5,
        "tail_probability": (1e-100, 1e-16, 1e-8, 1e-3, 0.3),
    },
    {
        "testcase_name": "small_a_moderate_b",
        "a": 0.5,
        "b": 2.0,
        "tail_probability": (1e-300, 1e-100, 1e-16, 1e-8, 1e-3, 0.1),
    },
    {
        "testcase_name": "uniform_deep_tail",
        "a": 1.0,
        "b": 1.0,
        "tail_probability": (1e-300, 1e-100, 1e-16, 1e-8, 1e-3, 0.3),
    },
    {
        "testcase_name": "moderate_a_moderate_b",
        "a": 2.5,
        "b": 7.0,
        "tail_probability": (1e-100, 1e-16, 1e-8, 1e-3, 0.05),
    },
    {
        "testcase_name": "large_a_large_b_deep_tail",
        "a": 1e5,
        "b": 1e5,
        "tail_probability": (1e-300, 1e-100, 1e-16, 1e-8, 1e-3, 0.3),
    },
    {
        "testcase_name": "asymmetric_large_a_small_b",
        "a": 1e5,
        "b": 0.5,
        "tail_probability": (1e-100, 1e-16, 1e-8, 1e-3, 0.3, 0.9),
    },
)

_GAMMA_CASES = (
    {
        "testcase_name": "small_a",
        "a": 0.5,
        "probability": (1e-100, 1e-16, 1e-3, 0.5, 0.9, 1 - 1e-8, 1 - 1e-16),
    },
    {
        "testcase_name": "exponential_deep_tail",
        "a": 1.0,
        "probability": (1e-300, 1e-100, 1e-16, 1e-3, 0.5, 0.9, 1 - 1e-8, 1 - 1e-16),
    },
    {
        "testcase_name": "moderate_a_deep_tail",
        "a": 2.5,
        "probability": (1e-300, 1e-100, 1e-16, 1e-3, 0.5, 0.9, 1 - 1e-8, 1 - 1e-16),
    },
    {
        "testcase_name": "chi_square_100_deep_tail",
        "a": 50.0,
        "probability": (1e-300, 1e-100, 1e-16, 1e-3, 0.5, 0.9, 1 - 1e-8, 1 - 1e-16),
    },
    {
        "testcase_name": "large_a_deep_tail",
        "a": 1e3,
        "probability": (1e-300, 1e-100, 1e-16, 1e-3, 0.5, 0.9, 1 - 1e-8, 1 - 1e-16),
    },
    {
        "testcase_name": "largest_a_deep_tail",
        "a": 1e5,
        "probability": (1e-300, 1e-100, 1e-16, 1e-3, 0.5, 0.9, 1 - 1e-8, 1 - 1e-16),
    },
)

# A wide grid for gammaincinv: shape parameters across its target's range, and
# probabilities from the deep lower tail to the top of the range. Its points
# need very different numbers of forward-function terms (a few at small a,
# thousands near the median at a = 1e5), and the grid fills several
# special-function tiles, so slow and fast points share tiles.
_GAMMA_WIDE_SHAPES = np.logspace(np.log10(0.25), 5.0, 29)
_GAMMA_WIDE_PROBABILITIES = np.concatenate(
    [
        (1e-300, 1e-200, 1e-100, 1e-30, 1e-16, 1e-8, 1e-3),
        np.linspace(0.05, 0.95, 7),
        (1 - 1e-3, 1 - 1e-8, 1 - 1e-12, 1 - 1e-16),
    ]
)

# Quantiles below this are left out of the wide grid: near the smallest normal
# float64 neither scipy nor a float64 result resolves them.
_GAMMA_WIDE_MIN_QUANTILE = 1e-290

# Every this-many-th point of the wide grid is solved alone.
_GAMMA_WIDE_ALONE_STRIDE = 7

# The beta position check: random general shapes, log-uniform over the target's
# range, at probabilities away from both ends, solved in one call and again with
# every argument rolled by a few places. A roll by a multiple of four never
# moved a point even when rolls of one to three did, so those three are the ones
# checked. The first _BETA_ALONE_POINTS are also solved one at a time.
_BETA_POSITION_POINTS = 4096
_BETA_POSITION_SEED = 29
_BETA_POSITION_SHAPES = (0.25, 1e5)
_BETA_POSITION_PROBABILITIES = (1e-6, 1.0 - 1e-6)
_BETA_POSITION_ROLLS = (1, 2, 3)
_BETA_ALONE_POINTS = 512

# The gamma round trip runs only where p <= 0.9. Above that the quantile's
# sensitivity to p, p / (x * pdf(x)), grows without bound (about 4e8 at
# p = 1 - 1e-10 with a = 1), so rounding p to float64 alone moves x by more
# than the tolerance.
_GAMMA_ROUND_TRIP_MAX_PROBABILITY = 0.9


def _beta_arguments(a, b, tail_probability, *, upper):
    """Builds float64 solver arguments for one beta case.

    Args:
        a: First shape parameter.
        b: Second shape parameter.
        tail_probability: Exact tail probabilities, one per point.
        upper: Whether the tail probability is q = 1 - p rather than p.

    Returns:
        The arrays (a, b, p, q), all of one shape. The exact side holds the
        tail probability, and the other side holds 1 minus it, rounded.
    """
    tail = np.asarray(tail_probability, dtype=np.float64)
    complement = 1.0 - tail
    p, q = (complement, tail) if upper else (tail, complement)
    return np.full_like(tail, a), np.full_like(tail, b), p, q


def _beta_reference(a, b, tail_probability, *, upper):
    """Computes scipy's (x, 1 - x) for one beta case on its exact side.

    The side the solver reads is taken from scipy at the exact tail
    probability, and the other side as 1 minus it. That side is at least 1/2,
    so the subtraction keeps full relative precision, where scipy at the
    rounded complement would not (near p = 1 - 1e-16 the rounding alone is
    11% of the tail probability).

    Args:
        a: First shape parameter.
        b: Second shape parameter.
        tail_probability: Exact tail probabilities, one per point.
        upper: Whether the tail probability is q = 1 - p rather than p.

    Returns:
        The reference arrays (x, 1 - x).
    """
    tail = np.asarray(tail_probability, dtype=np.float64)
    if upper:
        one_minus_x = special.betaincinv(b, a, tail)
        return 1.0 - one_minus_x, one_minus_x
    x = special.betaincinv(a, b, tail)
    return x, 1.0 - x


def _all_beta_arguments():
    """Concatenates every beta case into one batch of solver arguments.

    Returns:
        The arrays (a, b, p, q) over every lower-tail and upper-tail case.
    """
    batches = [
        _beta_arguments(c["a"], c["b"], c["tail_probability"], upper=False)
        for c in _BETA_LOWER_CASES
    ] + [
        _beta_arguments(c["a"], c["b"], c["tail_probability"], upper=True)
        for c in _BETA_UPPER_CASES
    ]
    return tuple(np.concatenate(column) for column in zip(*batches, strict=True))


def _beta_position_arguments():
    """Builds the beta position check's random general-shape points.

    Returns:
        The arrays (a, b, p, q), each of ``_BETA_POSITION_POINTS`` points:
        a and b log-uniform over ``_BETA_POSITION_SHAPES``, p uniform over
        ``_BETA_POSITION_PROBABILITIES`` and q = 1 - p.
    """
    rng = np.random.default_rng(_BETA_POSITION_SEED)
    log_low, log_high = np.log(_BETA_POSITION_SHAPES)
    a, b = np.exp(rng.uniform(log_low, log_high, (2, _BETA_POSITION_POINTS)))
    p = rng.uniform(*_BETA_POSITION_PROBABILITIES, _BETA_POSITION_POINTS)
    return a, b, p, 1.0 - p


def _all_gamma_arguments():
    """Concatenates every gamma case into one batch of solver arguments.

    Returns:
        The arrays (a, p) over every gamma case.
    """
    p = [np.asarray(c["probability"], dtype=np.float64) for c in _GAMMA_CASES]
    a = [np.full_like(pc, c["a"]) for pc, c in zip(p, _GAMMA_CASES, strict=True)]
    return np.concatenate(a), np.concatenate(p)


def _wide_gamma_arguments():
    """Builds the wide gamma grid, with scipy's quantiles.

    Returns:
        The arrays (a, p, x) over every pair of ``_GAMMA_WIDE_SHAPES`` and
        ``_GAMMA_WIDE_PROBABILITIES`` whose quantile x, from
        ``scipy.special.gammaincinv``, is at least
        ``_GAMMA_WIDE_MIN_QUANTILE``.
    """
    a, p = np.meshgrid(_GAMMA_WIDE_SHAPES, _GAMMA_WIDE_PROBABILITIES, indexing="ij")
    a, p = a.reshape(-1), p.reshape(-1)
    x = special.gammaincinv(a, p)
    keep = x >= _GAMMA_WIDE_MIN_QUANTILE
    return a[keep], p[keep], x[keep]


class BetaincinvTest(parameterized.TestCase):
    """Tests the two-sided inverse regularized incomplete beta function."""

    @parameterized.named_parameters(*_BETA_LOWER_CASES)
    def test_lower_tail_matches_scipy(self, a, b, tail_probability):
        """Both x and 1 - x match scipy when p is the exact, smaller side.

        Args:
            a: First shape parameter.
            b: Second shape parameter.
            tail_probability: Exact values of p, each at most I_1/2(a, b).
        """
        expected_x, expected_one_minus_x = _beta_reference(
            a, b, tail_probability, upper=False
        )

        x, one_minus_x = betaincinv(
            *_beta_arguments(a, b, tail_probability, upper=False)
        )

        # The solver's target relative error; see _SCIPY_RTOL.
        np.testing.assert_allclose(x, expected_x, rtol=_SCIPY_RTOL, atol=0)
        np.testing.assert_allclose(
            one_minus_x, expected_one_minus_x, rtol=_SCIPY_RTOL, atol=0
        )

    @parameterized.named_parameters(*_BETA_UPPER_CASES)
    def test_upper_tail_matches_scipy_on_the_complement(self, a, b, tail_probability):
        """1 - x matches scipy.special.betaincinv(b, a, 1 - p), and x matches 1 - it.

        Args:
            a: First shape parameter.
            b: Second shape parameter.
            tail_probability: Exact values of q = 1 - p, each at most
                I_1/2(b, a).
        """
        expected_x, expected_one_minus_x = _beta_reference(
            a, b, tail_probability, upper=True
        )

        x, one_minus_x = betaincinv(
            *_beta_arguments(a, b, tail_probability, upper=True)
        )

        # The solver's target relative error; see _SCIPY_RTOL.
        np.testing.assert_allclose(
            one_minus_x, expected_one_minus_x, rtol=_SCIPY_RTOL, atol=0
        )
        np.testing.assert_allclose(x, expected_x, rtol=_SCIPY_RTOL, atol=0)

    @parameterized.named_parameters(*_BETA_LOWER_CASES)
    def test_lower_tail_round_trips_through_betainc(self, a, b, tail_probability):
        """Solving p = betainc(a, b, x) for x recovers x.

        Args:
            a: First shape parameter.
            b: Second shape parameter.
            tail_probability: Tail probabilities that place the points x.
        """
        x, _ = _beta_reference(a, b, tail_probability, upper=False)
        p = special.betainc(a, b, x)

        solved_x, _ = betaincinv(np.full_like(p, a), np.full_like(p, b), p, 1.0 - p)

        # A converged solver lands within a few ulps; see _ROUND_TRIP_RTOL.
        np.testing.assert_allclose(solved_x, x, rtol=_ROUND_TRIP_RTOL, atol=0)

    @parameterized.named_parameters(*_BETA_UPPER_CASES)
    def test_upper_tail_round_trips_through_betainc(self, a, b, tail_probability):
        """Solving q = betainc(b, a, 1 - x) for 1 - x recovers 1 - x.

        Args:
            a: First shape parameter.
            b: Second shape parameter.
            tail_probability: Tail probabilities that place the points 1 - x.
        """
        _, one_minus_x = _beta_reference(a, b, tail_probability, upper=True)
        q = special.betainc(b, a, one_minus_x)

        _, solved_one_minus_x = betaincinv(
            np.full_like(q, a), np.full_like(q, b), 1.0 - q, q
        )

        # A converged solver lands within a few ulps; see _ROUND_TRIP_RTOL.
        np.testing.assert_allclose(
            solved_one_minus_x, one_minus_x, rtol=_ROUND_TRIP_RTOL, atol=0
        )

    def test_jit_result_is_identical_to_eager(self):
        """The whole grid gives bit-for-bit the same pair under jax.jit."""
        arguments = _all_beta_arguments()

        eager = betaincinv(*arguments)
        jitted = jax.jit(betaincinv)(*arguments)

        for eager_side, jitted_side in zip(eager, jitted, strict=True):
            np.testing.assert_array_equal(jitted_side, eager_side)

    def test_vmap_result_is_identical_to_eager(self):
        """Mapping over single points gives bit-for-bit the batched pair."""
        arguments = _all_beta_arguments()

        eager = betaincinv(*arguments)
        mapped = jax.vmap(betaincinv)(*arguments)

        for eager_side, mapped_side in zip(eager, mapped, strict=True):
            np.testing.assert_array_equal(mapped_side, eager_side)

    def test_single_point_is_identical_to_the_same_point_in_a_batch(self):
        """Each point solved alone is bit-for-bit its entry in the batch."""
        arguments = _all_beta_arguments()

        batched_x, batched_one_minus_x = betaincinv(*arguments)

        for index in range(arguments[0].size):
            with self.subTest(index=index):
                x, one_minus_x = betaincinv(*(arg[index] for arg in arguments))
                np.testing.assert_array_equal(x, batched_x[index])
                np.testing.assert_array_equal(one_minus_x, batched_one_minus_x[index])

    @parameterized.parameters(*_BETA_POSITION_ROLLS)
    def test_point_is_identical_wherever_it_sits_in_its_tile(self, places):
        """Rolling every argument rolls the pair, bit for bit.

        A roll by one to three places moves each point to another lane of
        the 4-wide loop bodies XLA builds for a tile.

        Args:
            places: How far the arguments are rolled.
        """
        arguments = _beta_position_arguments()

        unrolled = betaincinv(*arguments)
        rolled = betaincinv(*(np.roll(argument, places) for argument in arguments))

        for unrolled_side, rolled_side in zip(unrolled, rolled, strict=True):
            np.testing.assert_array_equal(rolled_side, np.roll(unrolled_side, places))

    def test_general_shape_point_alone_is_identical_to_its_entry_in_a_batch(self):
        """A general-shape point solved alone is bit-for-bit its batch entry.

        Alone, a point is first in its tile; in the batch it can sit in any
        lane of a 4-wide loop body.
        """
        arguments = _beta_position_arguments()
        batched = betaincinv(*arguments)

        alone = [
            betaincinv(*(argument[index] for argument in arguments))
            for index in range(_BETA_ALONE_POINTS)
        ]

        for alone_side, batched_side in zip(
            zip(*alone, strict=True), batched, strict=True
        ):
            np.testing.assert_array_equal(
                np.stack(alone_side), batched_side[:_BETA_ALONE_POINTS]
            )

    def test_point_is_identical_whether_or_not_its_tile_needs_bgrat(self):
        """A point gives the same bits in a tile that runs BGRAT and one that doesn't.

        BGRAT runs only in a tile with a point that needs it. The second
        point, a = 100 and b = 1/2, needs it at x = 1/2, where the side is
        chosen; the first point and the tile's padding never do.
        """
        alone = betaincinv(
            np.array([20.0]), np.array([30.0]), np.array([0.3]), np.array([0.7])
        )
        beside_bgrat = betaincinv(
            np.array([20.0, 100.0]),
            np.array([30.0, 0.5]),
            np.array([0.3, 0.5]),
            np.array([0.7, 0.5]),
        )

        for alone_side, mixed_side in zip(alone, beside_bgrat, strict=True):
            np.testing.assert_array_equal(alone_side, mixed_side[:1])

    def test_converged_point_is_identical_beside_a_point_that_never_converges(self):
        """A point keeps its converged bits while its tile takes every Halley step.

        A point stops at its first converged Halley step, and the tile stops
        when all of its points have. The first point converges within two
        steps; the second, a = 0.3, b = 760 and p = 1e-294, has a quantile
        below the smallest normal float64, so it never converges and its tile
        runs every Halley step and the bisection.
        """
        alone = betaincinv(
            np.array([20.0]), np.array([30.0]), np.array([0.3]), np.array([0.7])
        )
        beside_unconverged = betaincinv(
            np.array([20.0, 0.3]),
            np.array([30.0, 760.0]),
            np.array([0.3, 1e-294]),
            np.array([0.7, 1.0]),
        )

        for alone_side, mixed_side in zip(alone, beside_unconverged, strict=True):
            np.testing.assert_array_equal(alone_side, mixed_side[:1])


class GammaincinvTest(parameterized.TestCase):
    """Tests the inverse regularized lower incomplete gamma function."""

    @parameterized.named_parameters(*_GAMMA_CASES)
    def test_matches_scipy(self, a, probability):
        """The quantiles match scipy.special.gammaincinv across the grid.

        Near p = 1 scipy's gammaincinv agrees with gammainccinv at the exact
        complement 1 - p to within 2e-15 on this grid, so it serves as the
        reference on both sides.

        Args:
            a: Shape parameter.
            probability: Values of p from 1e-300 to 1 - 1e-16.
        """
        p = np.asarray(probability, dtype=np.float64)
        expected = special.gammaincinv(a, p)

        x = gammaincinv(np.full_like(p, a), p)

        # The solver's target relative error; see _SCIPY_RTOL.
        np.testing.assert_allclose(x, expected, rtol=_SCIPY_RTOL, atol=0)

    @parameterized.named_parameters(*_GAMMA_CASES)
    def test_round_trips_through_gammainc(self, a, probability):
        """Solving p = gammainc(a, x) for x recovers x where p <= 0.9.

        Args:
            a: Shape parameter.
            probability: Values of p that place the points x; those above
                0.9 are skipped.
        """
        p_grid = np.asarray(probability, dtype=np.float64)
        p_grid = p_grid[p_grid <= _GAMMA_ROUND_TRIP_MAX_PROBABILITY]
        x = special.gammaincinv(a, p_grid)
        p = special.gammainc(a, x)

        solved_x = gammaincinv(np.full_like(p, a), p)

        # A converged solver lands within a few ulps; see _ROUND_TRIP_RTOL.
        np.testing.assert_allclose(solved_x, x, rtol=_ROUND_TRIP_RTOL, atol=0)

    def test_jit_result_is_identical_to_eager(self):
        """The whole grid gives bit-for-bit the same quantiles under jax.jit."""
        a, p = _all_gamma_arguments()

        eager = gammaincinv(a, p)
        jitted = jax.jit(gammaincinv)(a, p)

        np.testing.assert_array_equal(jitted, eager)

    def test_vmap_result_is_identical_to_eager(self):
        """Mapping over single points gives bit-for-bit the batched quantiles."""
        a, p = _all_gamma_arguments()

        eager = gammaincinv(a, p)
        mapped = jax.vmap(gammaincinv)(a, p)

        np.testing.assert_array_equal(mapped, eager)

    def test_single_point_is_identical_to_the_same_point_in_a_batch(self):
        """Each point solved alone is bit-for-bit its entry in the batch."""
        a, p = _all_gamma_arguments()

        batched = gammaincinv(a, p)

        for index in range(a.size):
            with self.subTest(index=index):
                np.testing.assert_array_equal(
                    gammaincinv(a[index], p[index]), batched[index]
                )

    def test_matches_scipy_across_a_wide_grid(self):
        """The quantiles match scipy where points need few terms or thousands."""
        a, p, expected = _wide_gamma_arguments()

        x = gammaincinv(a, p)

        # The solver's target relative error; see _SCIPY_RTOL.
        np.testing.assert_allclose(x, expected, rtol=_SCIPY_RTOL, atol=0)

    def test_single_point_is_identical_to_its_entry_in_a_mixed_batch(self):
        """A point alone is bit-for-bit its entry among slower and faster points.

        The forward function stops a tile once all its points have settled, so
        a point's neighbours set how many steps its tile runs. They must not
        change its result.
        """
        a, p, _ = _wide_gamma_arguments()

        batched = gammaincinv(a, p)

        for index in range(0, a.size, _GAMMA_WIDE_ALONE_STRIDE):
            with self.subTest(index=index):
                np.testing.assert_array_equal(
                    gammaincinv(a[index], p[index]), batched[index]
                )


# The t functions are built on betaincinv and the beta relation, so against
# scipy.stats.t they take betaincinv's target. scipy's own relative error on
# these grids is at most 8e-14 (its CDF at df = 1e6 in the deep tail, against
# mpmath), and its quantiles at most 1e-15, which leaves more than an order of
# magnitude for the implementation.
_T_SCIPY_RTOL = 1e-12

# The logit is log(1 - p) - log(p) for the small-side probability p <= 1/2, so a
# relative error e in p moves it by e / (1 - p) <= 2e in absolute terms, however
# large it is. 2e-12 is betaincinv's relative 1e-12 carried through that.
# scipy's logcdf - logsf is within 1.3e-13 of mpmath on these grids.
_T_LOGIT_ATOL = 2e-12

# A round trip x -> F(x) -> x goes through both of the implementation's
# functions. The quantile's sensitivity to p, p / (|x| * pdf(x)) for the
# small-side p, is at most 3.8 on the points with |x| >= 0.5 (at df = 0.5,
# x = -0.5), so a forward error of 2e-12 (the logit tolerance, as a relative
# error in p) moves x by under 7.6e-12, and the inverse adds betaincinv's 1e-12.
_T_ROUND_TRIP_RTOL = 1e-11

# Round trips run only where |x| >= 0.5. Nearer 0 the sensitivity
# p / (|x| * pdf(x)) grows without bound (about 1,800 at x = -1e-3 with
# df = 0.5), so the forward function's tolerance alone moves x by more than the
# round trip's.
_T_ROUND_TRIP_MIN_ABS_X = 0.5

# Points x <= 0, on the small side; each test also runs their mirror images -x.
# The deepest point in each case has F(x) between 1e-260 and 1e-50: logits down
# to about -580 where df is at least 2.5, and as far as a finite x reaches
# below that (x = 1e100 at df = 0.5 is a logit of -116). Larger |x| at df <= 1
# make x * x overflow inside scipy.
_T_POINT_CASES = (
    {
        "testcase_name": "half_degree",
        "df": 0.5,
        "x": (-1e100, -1e20, -1e6, -30.0, -2.0, -0.5, -1e-3),
    },
    {
        "testcase_name": "cauchy",
        "df": 1.0,
        "x": (-1e100, -1e8, -30.0, -2.0, -0.5, -1e-3),
    },
    {
        "testcase_name": "infinite_variance",
        "df": 2.5,
        "x": (-1e100, -1e20, -1e5, -30.0, -2.0, -0.5, -1e-3),
    },
    {
        "testcase_name": "thirty_degrees",
        "df": 30.0,
        "x": (-1e9, -1e8, -100.0, -10.0, -2.0, -0.5, -1e-3),
    },
    {
        "testcase_name": "thousand_degrees",
        "df": 1e3,
        "x": (-45.0, -40.0, -10.0, -2.0, -0.5, -1e-3),
    },
    {
        "testcase_name": "near_normal",
        "df": 1e6,
        "x": (-34.5, -30.0, -10.0, -5.0, -2.0, -0.5, -1e-3),
    },
)

# Tail probabilities for the probability-scale quantile. The deepest is 1e-16,
# where 1 - p still differs from 1 in float64; deeper tails are covered by the
# logit-scale quantile.
_T_TAIL_PROBABILITY = (1e-16, 1e-8, 1e-3, 0.3, 0.45)

_T_TAIL_CASES = tuple(
    {
        "testcase_name": case["testcase_name"],
        "df": case["df"],
        "tail_probability": _T_TAIL_PROBABILITY,
    }
    for case in _T_POINT_CASES
)

# Logit magnitudes for the logit-scale quantile; each test runs both signs.
# sigmoid(-600) is about 2.7e-261. At df = 0.5 the quantile at a logit of 600
# overflows float64 (about 1e520), and scipy caps it near 4.7e153 from a logit
# of about 300, so that case stops at 100. At df = 2.5 scipy returns infinity
# at a logit of 600, so that case stops at 300.
_T_LOGIT_CASES = (
    {"testcase_name": "half_degree", "df": 0.5, "logit": (100.0, 30.0, 3.0, 0.5)},
    {
        "testcase_name": "cauchy",
        "df": 1.0,
        "logit": (600.0, 300.0, 100.0, 30.0, 3.0, 0.5),
    },
    {
        "testcase_name": "infinite_variance",
        "df": 2.5,
        "logit": (300.0, 100.0, 30.0, 3.0, 0.5),
    },
    {
        "testcase_name": "thirty_degrees",
        "df": 30.0,
        "logit": (600.0, 300.0, 100.0, 30.0, 3.0, 0.5),
    },
    {
        "testcase_name": "thousand_degrees",
        "df": 1e3,
        "logit": (600.0, 300.0, 100.0, 30.0, 3.0, 0.5),
    },
    {
        "testcase_name": "near_normal",
        "df": 1e6,
        "logit": (600.0, 300.0, 100.0, 30.0, 3.0, 0.5),
    },
)


def _mirrored(values):
    """Returns the values followed by their negations.

    Args:
        values: Points on one side of 0.

    Returns:
        A float64 array holding the values and then -values.
    """
    side = np.asarray(values, dtype=np.float64)
    return np.concatenate([side, -side])


def _t_cdf_logit_reference(df, x):
    """Computes scipy's logit F(x), read from the small side F(-|x|).

    Args:
        df: Degrees of freedom.
        x: Points on both sides of 0.

    Returns:
        sign(x) * (log(1 - F(-|x|)) - log F(-|x|)).
    """
    small_side = -np.abs(x)
    logit_small = stats.t.logcdf(small_side, df) - stats.t.logsf(small_side, df)
    return -np.sign(x) * logit_small


def _t_ppf_logit_reference(df, logit):
    """Computes scipy's quantile at sigmoid(logit), from the small side.

    Args:
        df: Degrees of freedom.
        logit: Logits on both sides of 0.

    Returns:
        ppf(sigmoid(logit)) where the logit is negative, and
        isf(sigmoid(-logit)) where it is positive.
    """
    tail = special.expit(-np.abs(logit))
    return np.where(logit < 0, stats.t.ppf(tail, df), stats.t.isf(tail, df))


def _all_t_points():
    """Concatenates every point case, both signs, into one batch.

    Returns:
        The arrays (df, x).
    """
    x = [_mirrored(c["x"]) for c in _T_POINT_CASES]
    df = [np.full_like(xc, c["df"]) for xc, c in zip(x, _T_POINT_CASES, strict=True)]
    return np.concatenate(df), np.concatenate(x)


def _all_t_probabilities():
    """Concatenates every tail case, both tails, into one batch.

    Returns:
        The arrays (df, p), with p = tail and p = 1 - tail rounded to float64.
    """
    tail = np.asarray(_T_TAIL_PROBABILITY, dtype=np.float64)
    p = np.concatenate([tail, 1.0 - tail])
    df = [np.full_like(p, c["df"]) for c in _T_TAIL_CASES]
    return np.concatenate(df), np.tile(p, len(_T_TAIL_CASES))


def _all_t_logits():
    """Concatenates every logit case, both signs, into one batch.

    Returns:
        The arrays (df, logit).
    """
    logit = [_mirrored(c["logit"]) for c in _T_LOGIT_CASES]
    df = [
        np.full_like(lc, c["df"]) for lc, c in zip(logit, _T_LOGIT_CASES, strict=True)
    ]
    return np.concatenate(df), np.concatenate(logit)


_T_FUNCTIONS = (
    {"testcase_name": "t_cdf", "function": t_cdf, "arguments": _all_t_points},
    {
        "testcase_name": "t_cdf_logit",
        "function": t_cdf_logit,
        "arguments": _all_t_points,
    },
    {"testcase_name": "t_ppf", "function": t_ppf, "arguments": _all_t_probabilities},
    {
        "testcase_name": "t_ppf_logit",
        "function": t_ppf_logit,
        "arguments": _all_t_logits,
    },
)

# The unbatched-df vmap check: a few degrees of freedom, each with a (rows,
# points) batch of random values drawn from a fixed seed. Enough points that a
# start or a forward value that rounds differently under vmap shows up.
_UNBATCHED_DF = (2.5, 3.0, 7.3, 40.0)
_UNBATCHED_SHAPE = (3, 1024)
_UNBATCHED_SEED = 71


def _unbatched_values(name, rng):
    """Draws a batch of the named t function's second argument.

    Args:
        name: The function's test case name.
        rng: The NumPy random generator.

    Returns:
        A float64 array of shape _UNBATCHED_SHAPE: probabilities in (0, 1) for
        the quantile, logits for the logit quantile, points for the CDFs.
    """
    if name == "t_ppf":
        return rng.uniform(size=_UNBATCHED_SHAPE)
    return rng.standard_t(3.0, size=_UNBATCHED_SHAPE) * 3.0


class StudentTTest(parameterized.TestCase):
    """Tests the Student-t CDF and quantile against scipy.stats.t."""

    @parameterized.named_parameters(*_T_POINT_CASES)
    def test_cdf_matches_scipy(self, df, x):
        """F(x) matches scipy.stats.t.cdf in both tails.

        Args:
            df: Degrees of freedom.
            x: Points x <= 0; their mirror images are checked too.
        """
        points = _mirrored(x)
        expected = stats.t.cdf(points, df)

        probability = t_cdf(np.full_like(points, df), points)

        # betaincinv's target relative error; see _T_SCIPY_RTOL.
        np.testing.assert_allclose(probability, expected, rtol=_T_SCIPY_RTOL, atol=0)

    @parameterized.named_parameters(*_T_POINT_CASES)
    def test_cdf_logit_matches_scipy_logcdf_minus_logsf(self, df, x):
        """The logit of F(x) matches scipy's logcdf - logsf, read on the small side.

        Args:
            df: Degrees of freedom.
            x: Points x <= 0; their mirror images are checked too.
        """
        points = _mirrored(x)
        expected = _t_cdf_logit_reference(df, points)

        logit = t_cdf_logit(np.full_like(points, df), points)

        # betaincinv's relative error in the small-side probability; see
        # _T_LOGIT_ATOL.
        np.testing.assert_allclose(logit, expected, rtol=0, atol=_T_LOGIT_ATOL)

    @parameterized.named_parameters(*_T_TAIL_CASES)
    def test_ppf_matches_scipy_in_the_lower_tail(self, df, tail_probability):
        """The quantile at p matches scipy.stats.t.ppf when p is the tail.

        Args:
            df: Degrees of freedom.
            tail_probability: Exact values of p, each below 1/2.
        """
        p = np.asarray(tail_probability, dtype=np.float64)
        expected = stats.t.ppf(p, df)

        x = t_ppf(np.full_like(p, df), p)

        # betaincinv's target relative error; see _T_SCIPY_RTOL.
        np.testing.assert_allclose(x, expected, rtol=_T_SCIPY_RTOL, atol=0)

    @parameterized.named_parameters(*_T_TAIL_CASES)
    def test_ppf_matches_scipy_isf_in_the_upper_tail(self, df, tail_probability):
        """The quantile at p = 1 - tail matches scipy.stats.t.isf(1 - p).

        p is 1 - tail rounded to float64, as a caller would pass it, and
        1 - p is exact in float64 for p >= 1/2, so isf(1 - p) is the quantile
        at the p the function is given.

        Args:
            df: Degrees of freedom.
            tail_probability: Tail probabilities 1 - p, each below 1/2.
        """
        p = 1.0 - np.asarray(tail_probability, dtype=np.float64)
        expected = stats.t.isf(1.0 - p, df)

        x = t_ppf(np.full_like(p, df), p)

        # betaincinv's target relative error; see _T_SCIPY_RTOL.
        np.testing.assert_allclose(x, expected, rtol=_T_SCIPY_RTOL, atol=0)

    @parameterized.named_parameters(*_T_LOGIT_CASES)
    def test_ppf_logit_matches_scipy_on_the_small_side(self, df, logit):
        """The quantile at sigmoid(logit) matches scipy's ppf or isf of the tail.

        Args:
            df: Degrees of freedom.
            logit: Logit magnitudes up to 600; both signs are checked.
        """
        logits = _mirrored(logit)
        expected = _t_ppf_logit_reference(df, logits)

        x = t_ppf_logit(np.full_like(logits, df), logits)

        # betaincinv's target relative error; see _T_SCIPY_RTOL.
        np.testing.assert_allclose(x, expected, rtol=_T_SCIPY_RTOL, atol=0)

    @parameterized.named_parameters(*_T_POINT_CASES)
    def test_ppf_of_cdf_recovers_x_in_the_lower_tail(self, df, x):
        """t_ppf(t_cdf(x)) recovers x where x <= -0.5.

        Only the lower tail is checked: above 0, F(x) rounds toward 1 and
        loses the precision the quantile would need.

        Args:
            df: Degrees of freedom.
            x: Points x <= 0; those with |x| < 0.5 are skipped.
        """
        points = np.asarray(x, dtype=np.float64)
        points = points[np.abs(points) >= _T_ROUND_TRIP_MIN_ABS_X]
        dfs = np.full_like(points, df)

        recovered = t_ppf(dfs, t_cdf(dfs, points))

        # Forward and inverse errors through the sensitivity; see
        # _T_ROUND_TRIP_RTOL.
        np.testing.assert_allclose(recovered, points, rtol=_T_ROUND_TRIP_RTOL, atol=0)

    @parameterized.named_parameters(*_T_POINT_CASES)
    def test_ppf_logit_of_cdf_logit_recovers_x_in_both_tails(self, df, x):
        """t_ppf_logit(t_cdf_logit(x)) recovers x on both sides of 0.

        Args:
            df: Degrees of freedom.
            x: Points x <= 0, checked with their mirror images; those with
                |x| < 0.5 are skipped.
        """
        points = _mirrored(x)
        points = points[np.abs(points) >= _T_ROUND_TRIP_MIN_ABS_X]
        dfs = np.full_like(points, df)

        recovered = t_ppf_logit(dfs, t_cdf_logit(dfs, points))

        # Forward and inverse errors through the sensitivity; see
        # _T_ROUND_TRIP_RTOL.
        np.testing.assert_allclose(recovered, points, rtol=_T_ROUND_TRIP_RTOL, atol=0)

    @parameterized.named_parameters(*_T_FUNCTIONS)
    def test_jit_result_is_identical_to_eager(self, function, arguments):
        """The whole grid gives bit-for-bit the same result under jax.jit.

        Args:
            function: The t function under test.
            arguments: Builds the function's (df, value) batch.
        """
        df, value = arguments()

        eager = function(df, value)
        jitted = jax.jit(function)(df, value)

        np.testing.assert_array_equal(jitted, eager)

    @parameterized.named_parameters(*_T_FUNCTIONS)
    def test_vmap_result_is_identical_to_eager(self, function, arguments):
        """Mapping over single points gives bit-for-bit the batched result.

        Args:
            function: The t function under test.
            arguments: Builds the function's (df, value) batch.
        """
        df, value = arguments()

        eager = function(df, value)
        mapped = jax.vmap(function)(df, value)

        np.testing.assert_array_equal(mapped, eager)

    @parameterized.named_parameters(*_T_FUNCTIONS)
    def test_vmap_with_unbatched_df_is_identical_to_each_row(self, function, arguments):
        """Mapped over rows of values with df held fixed, each row is its own call.

        Under ``jax.vmap(function, in_axes=(None, 0))`` XLA can rewrite a
        division by a function of df alone into a product with its reciprocal,
        which rounds differently; the start and the forward function avoid
        such divisions, so the result is bit-for-bit the unbatched one.

        Args:
            function: The t function under test.
            arguments: Builds the function's grid (unused here).
        """
        del arguments
        rng = np.random.default_rng(_UNBATCHED_SEED)
        name = function.__name__
        for df_value in _UNBATCHED_DF:
            values = _unbatched_values(name, rng)
            df = np.full(_UNBATCHED_SHAPE[1], df_value)

            mapped = jax.vmap(function, in_axes=(None, 0))(df, values)

            with self.subTest(df=df_value):
                np.testing.assert_array_equal(
                    mapped, np.stack([function(df, row) for row in values])
                )

    @parameterized.named_parameters(*_T_FUNCTIONS)
    def test_single_point_is_identical_to_the_same_point_in_a_batch(
        self, function, arguments
    ):
        """Each point evaluated alone is bit-for-bit its entry in the batch.

        Args:
            function: The t function under test.
            arguments: Builds the function's (df, value) batch.
        """
        df, value = arguments()

        batched = function(df, value)

        for index in range(df.size):
            with self.subTest(index=index):
                np.testing.assert_array_equal(
                    function(df[index], value[index]), batched[index]
                )


# The quantile's derivatives at a logit: degrees of freedom below 1, moderate and
# large, at the median, next to it on both sides, and into both tails. Before
# its derivative rule the derivative in the logit was 0 at the median and NaN
# next to it.
_T_DERIVATIVE_DF = (0.7, 5.0, 40.0)
_T_DERIVATIVE_LOGITS = (0.0, 1e-12, -1e-12, 1e-9, -1e-9, 1e-6, 0.5, -3.0, 30.0)
# The derivative in the logit is p (1 - p) / f(q), with f the t density from
# scipy at the quantile the function returns: the two agree to rounding, a few
# ulps of each log, so 1e-12 leaves room and fails a derivative that is wrong.
_T_SLOPE_RTOL = 1e-12
# SC-006's first- and second-order tolerances, |a - f| <= rtol max(|a|, |f|) +
# atol, against five-point central differences whose step is _T_STEP of the
# variable's size (at least 1): their truncation error is of order step**4 and
# their rounding about 1e-16 / step, both far below the tolerance.
_T_FIRST_ORDER = (1e-5, 1e-8)
_T_SECOND_ORDER = (1e-4, 1e-6)
_T_STEP = 1e-4


def _five_point(function, x, step):
    """The five-point central difference of a scalar function at x."""
    near = function(x + step) - function(x - step)
    far = function(x + 2 * step) - function(x - 2 * step)
    return (8 * near - far) / (12 * step)


def _assert_matches(automatic, expected, tolerance):
    """Assert |a - f| <= rtol max(|a|, |f|) + atol; a NaN on either side fails."""
    rtol, atol = tolerance
    gap = abs(automatic - expected)
    if not gap <= rtol * max(abs(automatic), abs(expected)) + atol:
        raise AssertionError(f"automatic {automatic} doesn't match {expected}")


# The Stirling correction's derivative is digamma(z) - log z + 1 / (2 z), which
# scipy's digamma gives to about 1e-16, so to about 1e-13 of its size, 8e-4 at
# the argument where the correction switches from lgamma to its series.
_STIRLING_SLOPE_RTOL = 1e-11
_STIRLING_SWITCH = _StirlingSeries.MIN_ARGUMENT.value


class StirlingCorrectionDerivativeTest(parameterized.TestCase):
    """Tests the derivatives of the Stirling correction about its switch point."""

    @parameterized.parameters(
        _STIRLING_SWITCH - 1e-3, _STIRLING_SWITCH, _STIRLING_SWITCH + 1e-3
    )
    def test_derivative_is_exact_in_both_modes(self, z):
        """The derivative is digamma(z) - log z + 1 / (2 z), at the switch too.

        Args:
            z: The argument.
        """
        expected = special.digamma(z) - np.log(z) + 0.5 / z
        forward = jax.jvp(_special._stirling_correction, (z,), (1.0,))[1]
        reverse = jax.grad(_special._stirling_correction)(z)

        np.testing.assert_allclose(forward, expected, rtol=_STIRLING_SLOPE_RTOL)
        np.testing.assert_allclose(reverse, expected, rtol=_STIRLING_SLOPE_RTOL)


# At an integer shape a continued fraction ends early for the value: the
# incomplete beta's at an even df, whose half is a shape, and the incomplete
# gamma's at an integer a.
_SHAPE_DF = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 19.0, 20.0)
_SHAPE_A = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 10.0)
_SHAPE_POINTS = (-40.0, -3.0, -1.0, -0.5, 0.2, 1.0, 5.0)
_SHAPE_PROBABILITIES = (0.01, 0.3, 0.5, 0.9, 0.99, 0.9999)
_SHAPE_RTOL = 1e-9
_SHAPE_QUADRATURE = {"epsabs": 0.0, "epsrel": 1e-12, "limit": 500}


def _t_cdf_in_df(df, x):
    """dF(x; df)/ddf: the integral of the density's derivative in df, in closed form.

    The small side is integrated, below -|x|, and the other is its negative.
    """

    def slope(t):
        in_df = 0.5 * (
            special.digamma(0.5 * (df + 1))
            - special.digamma(0.5 * df)
            - 1 / df
            - np.log1p(t * t / df)
            + (df + 1) * t * t / (df * (df + t * t))
        )
        return stats.t.pdf(t, df) * in_df

    below = integrate.quad(slope, -np.inf, -abs(x), **_SHAPE_QUADRATURE)[0]
    return -np.sign(x) * below


def _gammaincinv_in_a(a, p):
    """dx/da where P(a, x) = p: minus the integral dP/da over the density at x.

    dP/da is the integral up to x of the density times log t - digamma(a), and
    minus the same integral from x on, which is the one that is taken: it has no
    singularity.
    """
    x = special.gammaincinv(a, p)
    above = integrate.quad(
        lambda t: stats.gamma.pdf(t, a) * (np.log(t) - special.digamma(a)),
        x,
        np.inf,
        **_SHAPE_QUADRATURE,
    )[0]
    return above / stats.gamma.pdf(x, a)


class ShapeDerivativeTest(parameterized.TestCase):
    """Regression test: forward derivatives in df and in a at whole shapes.

    There a term of the continued fraction is 0, so its value ends at that
    term, and its derivative ended with it: d t_cdf/ddf was off by a third at
    df = 2. The derivative of that term isn't 0, nor are the ones after it
    (FR-010a).
    """

    @parameterized.parameters(*_SHAPE_DF)
    def test_student_t_derivatives_in_df_match_quadrature(self, df):
        """D t_cdf/ddf and d t_ppf_logit/ddf match the integral of the density's.

        Args:
            df: Degrees of freedom.
        """
        x = np.array(_SHAPE_POINTS)
        expected = np.array([_t_cdf_in_df(df, point) for point in x])
        logits = np.log(special.stdtr(df, x)) - np.log(special.stdtr(df, -x))
        q = np.asarray(t_ppf_logit(df, logits))
        in_q = np.array([_t_cdf_in_df(df, point) for point in q])

        _, cdf_dot = jax.jvp(lambda n: t_cdf(n, x), (df,), (1.0,))
        _, quantile_dot = jax.jvp(lambda n: t_ppf_logit(n, logits), (df,), (1.0,))

        np.testing.assert_allclose(cdf_dot, expected, rtol=_SHAPE_RTOL)
        np.testing.assert_allclose(
            quantile_dot, -in_q / stats.t.pdf(q, df), rtol=_SHAPE_RTOL
        )

    @parameterized.parameters(*_SHAPE_A)
    def test_inverse_gamma_derivative_in_a_matches_quadrature(self, a):
        """D gammaincinv/da matches the integral of the density's derivative.

        Args:
            a: The shape parameter.
        """
        p = np.array(_SHAPE_PROBABILITIES)
        expected = [_gammaincinv_in_a(a, probability) for probability in p]

        _, automatic = jax.jvp(lambda shape: gammaincinv(shape, p), (a,), (1.0,))

        np.testing.assert_allclose(automatic, expected, rtol=_SHAPE_RTOL)


class StudentTQuantileDerivativeTest(parameterized.TestCase):
    """Tests the derivatives of the Student-t quantile at a logit."""

    @parameterized.parameters(*_T_DERIVATIVE_DF)
    def test_derivative_in_the_logit_is_p_times_one_minus_p_over_the_density(self, df):
        """dq/dlogit = p (1 - p) / f(q), in both modes, the median included.

        Args:
            df: Degrees of freedom.
        """
        for logit in _T_DERIVATIVE_LOGITS:
            q = float(t_ppf_logit(df, logit))
            expected = special.expit(logit) * special.expit(-logit) / stats.t.pdf(q, df)
            forward = jax.jvp(lambda x: t_ppf_logit(df, x), (logit,), (1.0,))[1]
            reverse = jax.grad(lambda x: t_ppf_logit(df, x))(logit)

            with self.subTest(logit=logit):
                np.testing.assert_allclose(forward, expected, rtol=_T_SLOPE_RTOL)
                np.testing.assert_allclose(reverse, expected, rtol=_T_SLOPE_RTOL)

    @parameterized.parameters(*_T_DERIVATIVE_DF)
    def test_second_derivative_in_the_logit_matches_differences(self, df):
        """The second derivative in the logit matches differences of the first.

        Args:
            df: Degrees of freedom.
        """
        slope = jax.grad(lambda x: t_ppf_logit(df, x))
        for logit in _T_DERIVATIVE_LOGITS:
            step = _T_STEP * max(1.0, abs(logit))
            automatic = float(jax.jvp(slope, (logit,), (1.0,))[1])

            with self.subTest(logit=logit):
                _assert_matches(
                    automatic, _five_point(slope, logit, step), _T_SECOND_ORDER
                )

    @parameterized.parameters(*_T_DERIVATIVE_DF)
    def test_forward_derivative_in_df_matches_differences(self, df):
        """The forward derivative in df matches differences, and is 0 at the median.

        Args:
            df: Degrees of freedom.
        """
        for logit in _T_DERIVATIVE_LOGITS:

            def in_df(n, logit=logit):
                return t_ppf_logit(n, logit)

            automatic = float(jax.jvp(in_df, (df,), (1.0,))[1])

            with self.subTest(logit=logit):
                _assert_matches(
                    automatic, _five_point(in_df, df, _T_STEP * df), _T_FIRST_ORDER
                )
                if logit == 0.0:
                    self.assertEqual(automatic, 0.0)

    def test_reverse_derivative_in_df_raises_the_loop_error(self):
        """Reverse mode in df raises JAX's loop error rather than a number.

        The derivative in df runs through the incomplete beta function's loops,
        which JAX can't reverse; a wrong number is what FR-010a forbids.
        """
        with self.assertRaisesRegex(
            ValueError, "Reverse-mode differentiation does not work"
        ):
            jax.grad(lambda n: t_ppf_logit(n, 0.5))(5.0)


# The CDF's derivatives: at 0, next to it and into both tails. Before its
# derivative rule the derivative in x was NaN at 0, and reverse mode raised.
_T_CDF_DERIVATIVE_POINTS = (0.0, 1e-12, -1e-9, 0.3, -2.0, 8.0)
# The derivative in x is the density; scipy's density and the rule's agree to
# rounding
_T_DENSITY_RTOL = 1e-12


class StudentTCdfDerivativeTest(parameterized.TestCase):
    """Tests the derivatives of the Student-t CDF."""

    @parameterized.parameters(*_T_DERIVATIVE_DF)
    def test_derivative_in_x_is_the_density_in_both_modes(self, df):
        """dF/dx is the t density, at 0 too, in forward and reverse mode.

        Args:
            df: Degrees of freedom.
        """
        for x in _T_CDF_DERIVATIVE_POINTS:
            forward = jax.jvp(lambda v: t_cdf(df, v), (x,), (1.0,))[1]
            reverse = jax.grad(lambda v: t_cdf(df, v))(x)

            with self.subTest(x=x):
                expected = stats.t.pdf(x, df)
                np.testing.assert_allclose(forward, expected, rtol=_T_DENSITY_RTOL)
                np.testing.assert_allclose(reverse, expected, rtol=_T_DENSITY_RTOL)

    @parameterized.parameters(*_T_DERIVATIVE_DF)
    def test_forward_derivative_in_df_matches_differences(self, df):
        """The forward derivative in df matches differences, and is 0 at 0.

        Args:
            df: Degrees of freedom.
        """
        for x in _T_CDF_DERIVATIVE_POINTS:

            def in_df(n, x=x):
                return t_cdf(n, x)

            automatic = float(jax.jvp(in_df, (df,), (1.0,))[1])

            with self.subTest(x=x):
                _assert_matches(
                    automatic, _five_point(in_df, df, _T_STEP * df), _T_FIRST_ORDER
                )
                if x == 0.0:
                    self.assertEqual(automatic, 0.0)

    def test_reverse_derivative_in_df_raises_the_loop_error(self):
        """Reverse mode in df raises JAX's loop error rather than a number."""
        with self.assertRaisesRegex(
            ValueError, "Reverse-mode differentiation does not work"
        ):
            jax.grad(lambda n: t_cdf(n, 0.5))(5.0)


# The multivariate t CDF's target is an absolute error of at most 1e-4 for 2 to
# 20 dimensions, correlations up to 0.95 in size and 2 to 50 degrees of freedom.
# The same number bounds the error estimate the function returns. Against
# Dunnett & Sobel's closed form the whole tolerance belongs to the function.
# Against scipy it also covers the reference's own error: scipy integrates with
# a randomized lattice too. At the sizes of _MVT_REFERENCE_MAXPTS its own error
# estimate (three standard errors) is at most about 4e-5 over the cases below,
# the worst where every limit is at its 0.9 quantile and the variables alternate
# in sign, and the values used here are within 1.1e-5 of a lattice 16 times
# larger for every case with correlations of 0.95 and df of 2 or 4. That leaves
# the function about 9e-5.
_MVT_ATOL = 1e-4

_MVT_DF = (2, 4, 10, 50)

# The closed-form grid: every pair of these limits, from the lower tail to the
# upper, under each correlation.
_BIVARIATE_RHO = (-0.95, -0.5, 0.0, 0.5, 0.95)
_BIVARIATE_LIMITS = (-3.0, -1.0, 0.0, 0.5, 2.0, 6.0)

# The scipy grid's correlation matrices have one size of correlation, rho,
# between every pair. With "alternating" the variables alternate in sign, so
# neighbours correlate at -rho; at two dimensions that is the plain negative
# correlation.
_MVT_STRUCTURES = (
    {"label": "positive_0_5", "rho": 0.5, "alternating": False},
    {"label": "positive_0_95", "rho": 0.95, "alternating": False},
    {"label": "alternating_0_95", "rho": 0.95, "alternating": True},
)

# Dimensions with every degrees of freedom under every structure.
_MVT_FULL_DIMS = (2, 3, 5, 10)

# At 20 dimensions the scipy reference costs seconds per point, so the grid
# keeps one structure per degrees of freedom: every df, each structure at least
# once.
_MVT_LARGE_DIM = 20
_MVT_LARGE_DIM_STRUCTURES = (
    (2, "alternating_0_95"),
    (4, "positive_0_95"),
    (10, "positive_0_5"),
    (50, "alternating_0_95"),
)

# Each case's upper limits are t quantiles of these uniforms, the scale a
# copula CDF is asked on: every variable at its median (an orthant
# probability), a ramp from 0.6 to 0.99 across the variables, and every
# variable at 0.9.
_MVT_MEDIAN = 0.5
_MVT_RAMP = (0.6, 0.99)
_MVT_UPPER = 0.9

# scipy's maxpts by dimension, raised from its default of 1000 per dimension
# until the reference's error is well inside _MVT_ATOL (see there).
# scipy.stats.multivariate_t.cdf has no abseps argument (only the normal's CDF
# does), so the lattice size is the one accuracy setting, and the seed makes
# the reference repeatable.
_MVT_REFERENCE_MAXPTS = {
    2: 200_000,
    3: 400_000,
    5: 400_000,
    10: 1_000_000,
    20: 2_000_000,
}
_MVT_REFERENCE_SEED = 0

# The comonotone limit: as every correlation tends to 1 the variables become
# one variable, and the CDF tends to the univariate t CDF at the smallest
# limit. At 1 - _COMONOTONE_GAP the difference of two variables is
# sqrt(2 * gap) = 1.4e-4 times a t variate, and the limits are at least
# _COMONOTONE_SPACING apart, so the CDF is within 1e-7 of its limit even at
# df = 2: far inside _MVT_ATOL.
_COMONOTONE_GAP = 1e-8
_COMONOTONE_SPACING = 1.0
_COMONOTONE_SHIFTS = (-2.0, -0.5, 1.0)
_COMONOTONE_CASES = tuple(
    {"testcase_name": f"d{dim}_df{df}", "dim": dim, "df": df}
    for dim, df in itertools.product((2, 5), (2, 50))
)

# The integrand's normal CDF is checked from the far lower tail, where the
# CDF is about 1e-300, to the far upper tail, where it rounds to 1, and at
# both infinities. The tolerance is relative, so the lower tail is held to
# the same number of digits as the centre: 16 float64 spacings, above the 3
# measured over this grid.
_NORMAL_CDF_EXTENT = 37.0
_NORMAL_CDF_POINTS = 14_801
_NORMAL_CDF_RTOL = 16 * np.finfo(np.float64).eps

# The case the repeated-call check runs twice.
_REPEATED_CASE = {"dim": 5, "df": 4, "rho": 0.5, "alternating": True}

# The case of the stopping-rule checks: five variables that alternate in sign
# at correlations of 0.95 and two degrees of freedom, where the scipy grid's
# points need lattices of very different sizes. Its easy query is the grid's
# point with every variable at its median, which stops at the first stage a
# query may stop at: 1,536 points. Its hard query is the grid's point with
# every variable at its 0.9 quantile, which runs on for several stages more.
_STOPPING_CASE = {"dim": 5, "df": 2, "rho": 0.95, "alternating": True}

# The alone-against-batch check's queries: two tiles and part of a third, so
# the last tile overlaps the one before. They are the stopping case's two
# queries, then the case's grid points in turn, each moved by an offset from
# _BATCH_OFFSETS so that no two are equal. Seven of them stop at the first
# stage a query may stop at, and the rest later.
_BATCH_QUERIES = 2 * _Blocks.LATTICE_QUERIES.value + 3
_BATCH_OFFSETS = (-0.5, 0.5)

# A lattice size far below what the hard query needs, to force it to stop at
# the largest lattice: the opening stages every query runs end at 1,536
# points, so this leaves three more stages.
_SMALL_MAX_POINTS = 4096

# Working memory is measured at d = 2 on compiled code only: nothing at these
# sizes is allocated or run. The sizes are those of the model-level check, one
# query tile of ``_Blocks.CDF_QUERY`` points against sixteen.
_FEW_MVT_QUERIES = 2**6
_MANY_MVT_QUERIES = 2**10


def _mvt_cdf(df, correlation, upper):
    """Calls mvt_cdf and returns its two results as NumPy arrays.

    The function is looked up on the module at call time, so this file's
    other tests don't depend on it.

    Args:
        df: The degrees of freedom, a scalar.
        correlation: The correlation matrix, shape (d, d).
        upper: The upper limits, shape (m, d).

    Returns:
        The arrays (p, error), each of shape (m,): the CDF at each point and
        its error estimate.
    """
    p, error = _special.mvt_cdf(df, correlation, upper)
    return np.asarray(p), np.asarray(error)


def _one_size_correlation(dim, rho, *, alternating):
    """Builds a correlation matrix whose off-diagonal entries all have size rho.

    Args:
        dim: The number of variables d.
        rho: The size of every correlation, in [0, 1).
        alternating: Whether the variables alternate in sign, which makes the
            correlation of variables i and j equal to rho * (-1)^(i + j).

    Returns:
        The (d, d) correlation matrix.
    """
    signs = (-1.0) ** np.arange(dim) if alternating else np.ones(dim)
    correlation = rho * np.outer(signs, signs)
    np.fill_diagonal(correlation, 1.0)
    return correlation


def _mvt_grid_upper(dim, df):
    """Builds the scipy grid's upper limits for one dimension and df.

    Args:
        dim: The number of variables d.
        df: The degrees of freedom.

    Returns:
        The (3, d) limits: t quantiles of the median, ramp and upper uniforms.
    """
    uniforms = np.stack(
        [
            np.full(dim, _MVT_MEDIAN),
            np.linspace(*_MVT_RAMP, dim),
            np.full(dim, _MVT_UPPER),
        ]
    )
    return stats.t.ppf(uniforms, df)


def _mvt_grid_cases():
    """Lists the scipy grid as named parameters.

    Returns:
        A tuple of cases, each with dim, df, rho and alternating: every
        structure and df at the dimensions of _MVT_FULL_DIMS, then the
        20-dimensional cases of _MVT_LARGE_DIM_STRUCTURES.
    """
    structures = {structure["label"]: structure for structure in _MVT_STRUCTURES}
    full = itertools.product(_MVT_FULL_DIMS, _MVT_DF, _MVT_STRUCTURES)
    large = (
        (_MVT_LARGE_DIM, df, structures[label])
        for df, label in _MVT_LARGE_DIM_STRUCTURES
    )
    return tuple(
        {
            "testcase_name": f"d{dim}_df{df}_{structure['label']}",
            "dim": dim,
            "df": df,
            "rho": structure["rho"],
            "alternating": structure["alternating"],
        }
        for dim, df, structure in itertools.chain(full, large)
    )


_MVT_GRID_CASES = _mvt_grid_cases()


@functools.cache
def _mvt_grid_result(dim, df, rho, alternating):
    """Evaluates mvt_cdf on one scipy grid case, once per test run.

    Args:
        dim: The number of variables d.
        df: The degrees of freedom.
        rho: The size of every correlation.
        alternating: Whether the variables alternate in sign.

    Returns:
        The arrays (p, error), each of shape (3,).
    """
    correlation = _one_size_correlation(dim, rho, alternating=alternating)
    return _mvt_cdf(df, correlation, _mvt_grid_upper(dim, df))


def _scipy_mvt_cdf(dim, df, rho, alternating):
    """Evaluates scipy's multivariate t CDF on one scipy grid case.

    Args:
        dim: The number of variables d.
        df: The degrees of freedom.
        rho: The size of every correlation.
        alternating: Whether the variables alternate in sign.

    Returns:
        The reference CDF at the case's three points, shape (3,).
    """
    return stats.multivariate_t.cdf(
        _mvt_grid_upper(dim, df),
        shape=_one_size_correlation(dim, rho, alternating=alternating),
        df=df,
        maxpts=_MVT_REFERENCE_MAXPTS[dim],
        random_state=_MVT_REFERENCE_SEED,
    )


def _stopping_case():
    """Builds the stopping-rule case's correlation matrix and two queries.

    Returns:
        The degrees of freedom, the (d, d) correlation matrix and the (2, d)
        upper limits: the easy query, then the hard one.
    """
    dim, df = _STOPPING_CASE["dim"], _STOPPING_CASE["df"]
    correlation = _one_size_correlation(
        dim, _STOPPING_CASE["rho"], alternating=_STOPPING_CASE["alternating"]
    )
    uniforms = np.stack([np.full(dim, _MVT_MEDIAN), np.full(dim, _MVT_UPPER)])
    return df, correlation, stats.t.ppf(uniforms, df)


def _batch_upper():
    """Builds the alone-against-batch check's queries.

    Returns:
        The (_BATCH_QUERIES, d) upper limits: the stopping case's easy query,
        its hard query, then the case's grid points in turn, each moved by
        its own offset.
    """
    df, _, ends = _stopping_case()
    grid = _mvt_grid_upper(_STOPPING_CASE["dim"], df)
    count = _BATCH_QUERIES - len(ends)
    offsets = np.linspace(*_BATCH_OFFSETS, count)[:, None]
    return np.concatenate([ends, grid[np.arange(count) % len(grid)] + offsets])


@contextlib.contextmanager
def _max_points(points):
    """Sets ``_MvtCdf.MAX_POINTS`` for the calls made inside the block.

    ``mvt_cdf`` reads its settings when a shape is first compiled, so its
    compiled code is dropped on the way in and again on the way out.

    Args:
        points: The largest lattice, in points per shift.

    Yields:
        Nothing.
    """
    _special.mvt_cdf.clear_cache()
    try:
        with mock.patch.object(_MvtCdf.MAX_POINTS, "_value_", points):
            yield
    finally:
        _special.mvt_cdf.clear_cache()


@functools.cache
def _stopping_results():
    """Evaluates the stopping case at the full and at a small largest lattice.

    Returns:
        The pairs (p, error) at ``_MvtCdf.MAX_POINTS`` and at
        _SMALL_MAX_POINTS, each array of shape (2,): the easy query, then the
        hard one.
    """
    full = _mvt_cdf(*_stopping_case())
    with _max_points(_SMALL_MAX_POINTS):
        small = _mvt_cdf(*_stopping_case())
    return full, small


def _mvt_temp_bytes(num_queries):
    """Reads the temporary memory of ``mvt_cdf`` compiled at d = 2.

    Args:
        num_queries: The number of queries m.

    Returns:
        ``temp_size_in_bytes`` of the compiled function, or None where the
        backend doesn't report it.
    """
    float64 = np.dtype(np.float64)
    arguments = (
        jax.ShapeDtypeStruct((), float64),
        jax.ShapeDtypeStruct((2, 2), float64),
        jax.ShapeDtypeStruct((num_queries, 2), float64),
    )
    compiled = _special.mvt_cdf.lower(*arguments).compile()
    return getattr(compiled.memory_analysis(), "temp_size_in_bytes", None)


def _comonotone_upper(dim):
    """Builds upper limits whose smallest entry isn't the first variable's.

    Args:
        dim: The number of variables d.

    Returns:
        The (m, d) limits: one row per shift of _COMONOTONE_SHIFTS, each row
        spaced _COMONOTONE_SPACING apart and rotated by one variable.
    """
    row = np.roll(_COMONOTONE_SPACING * np.arange(dim), 1)
    return np.asarray(_COMONOTONE_SHIFTS)[:, None] + row


class MvtCdfTest(parameterized.TestCase):
    """Tests the multivariate t CDF against closed forms and scipy."""

    @parameterized.named_parameters(
        {"testcase_name": f"df{df}_rho{rho}", "df": df, "rho": rho}
        for df, rho in itertools.product(_MVT_DF, _BIVARIATE_RHO)
    )
    def test_matches_dunnett_sobel_at_two_dimensions(self, df, rho):
        """The bivariate CDF matches Dunnett & Sobel's closed form.

        Args:
            df: The degrees of freedom, an integer as the closed form needs.
            rho: The correlation.
        """
        upper = np.array(list(itertools.product(_BIVARIATE_LIMITS, repeat=2)))
        correlation = _one_size_correlation(2, abs(rho), alternating=rho < 0)

        p, _ = _mvt_cdf(df, correlation, upper)

        # The target absolute error against an exact reference; see _MVT_ATOL.
        np.testing.assert_allclose(
            p, reference.dunnett_sobel_cdf(upper, rho, df), rtol=0, atol=_MVT_ATOL
        )

    @parameterized.named_parameters(*_MVT_GRID_CASES)
    def test_matches_scipy(self, dim, df, rho, alternating):
        """The CDF matches scipy.stats.multivariate_t.cdf on a raised lattice.

        Args:
            dim: The number of variables d.
            df: The degrees of freedom.
            rho: The size of every correlation.
            alternating: Whether the variables alternate in sign.
        """
        expected = _scipy_mvt_cdf(dim, df, rho, alternating)

        p, _ = _mvt_grid_result(dim, df, rho, alternating)

        # The target absolute error, which here includes scipy's own
        # integration error; see _MVT_ATOL.
        np.testing.assert_allclose(p, expected, rtol=0, atol=_MVT_ATOL)

    @parameterized.named_parameters(*_MVT_GRID_CASES)
    def test_error_estimate_is_within_the_target(self, dim, df, rho, alternating):
        """Each point's error estimate is a number from 0 to the target.

        Args:
            dim: The number of variables d.
            df: The degrees of freedom.
            rho: The size of every correlation.
            alternating: Whether the variables alternate in sign.
        """
        p, error = _mvt_grid_result(dim, df, rho, alternating)

        self.assertEqual(error.shape, p.shape)
        self.assertGreaterEqual(error.min(), 0.0)
        # Each query's lattice grows until its estimate is within the target;
        # see _MVT_ATOL.
        self.assertLessEqual(error.max(), _MVT_ATOL)

    @parameterized.named_parameters(*_COMONOTONE_CASES)
    def test_tends_to_the_univariate_cdf_in_the_comonotone_limit(self, dim, df):
        """With correlations near 1 the CDF is the t CDF at the smallest limit.

        Args:
            dim: The number of variables d.
            df: The degrees of freedom.
        """
        upper = _comonotone_upper(dim)
        correlation = _one_size_correlation(
            dim, 1.0 - _COMONOTONE_GAP, alternating=False
        )

        p, _ = _mvt_cdf(df, correlation, upper)

        # The target absolute error; the distance from the limit is far
        # smaller, see _COMONOTONE_GAP.
        np.testing.assert_allclose(
            p, stats.t.cdf(upper.min(axis=-1), df), rtol=0, atol=_MVT_ATOL
        )

    def test_integrand_normal_cdf_is_right_into_both_tails(self):
        """The integrand's normal CDF is right to a few ulps.

        The reference is erfc(z) / 2 = exp(-z^2) erfcx(z) / 2 at z = |x| / sqrt(2),
        with exp(-z^2) taken in decimal: ``scipy.special.ndtr`` rounds z^2 first,
        which costs up to 6e-14 of the result in the far tail.
        """
        finite = np.linspace(
            -_NORMAL_CDF_EXTENT, _NORMAL_CDF_EXTENT, _NORMAL_CDF_POINTS
        )
        z = math.sqrt(0.5) * np.abs(finite)
        decay = np.array(
            [float((-(decimal.Decimal(v) ** 2)).exp()) for v in z.tolist()]
        )
        small = 0.5 * decay * special.erfcx(z)
        expected = np.where(finite > 0, 1 - small, small)

        cdf = np.asarray(_special._normal_cdf(np.array([-np.inf, *finite, np.inf])))

        # A few float64 spacings of the result; see _NORMAL_CDF_RTOL.
        np.testing.assert_allclose(
            cdf, [0.0, *expected, 1.0], rtol=_NORMAL_CDF_RTOL, atol=0
        )

    def test_repeated_calls_give_identical_results(self):
        """A second call returns bit-for-bit the same CDF and error estimate.

        The lattice's shifts come from a fixed key, so nothing varies between
        calls.
        """
        dim, df = _REPEATED_CASE["dim"], _REPEATED_CASE["df"]
        correlation = _one_size_correlation(
            dim, _REPEATED_CASE["rho"], alternating=_REPEATED_CASE["alternating"]
        )
        upper = _mvt_grid_upper(dim, df)

        first_p, first_error = _mvt_cdf(df, correlation, upper)
        second_p, second_error = _mvt_cdf(df, correlation, upper)

        np.testing.assert_array_equal(second_p, first_p)
        np.testing.assert_array_equal(second_error, first_error)

    def test_single_query_is_identical_to_the_same_query_in_a_batch(self):
        """Each query alone gives bit-for-bit its CDF and error in a batch.

        The batch spans tiles, the last overlapping the one before, and holds
        a query that stops at the first stage it may next to one that runs on
        for many. A lone query is padded to a tile.
        """
        df, correlation, _ = _stopping_case()
        upper = _batch_upper()

        batch_p, batch_error = _mvt_cdf(df, correlation, upper)
        alone = [
            _mvt_cdf(df, correlation, upper[index:][:1]) for index in range(len(upper))
        ]

        alone_p, alone_error = (
            np.concatenate(values) for values in zip(*alone, strict=True)
        )
        np.testing.assert_array_equal(alone_p, batch_p)
        np.testing.assert_array_equal(alone_error, batch_error)

    def test_hard_query_meets_the_target_by_running_more_stages(self):
        """A query that misses the target on a small lattice meets it in full.

        With the largest lattice set small, the hard query's error estimate is
        above the target; at the library's size it is within it, so the query
        ran further stages. The easy query is within the target either way.
        """
        (_, error), (_, small_error) = _stopping_results()

        # The target for the error estimate; see _MVT_ATOL.
        self.assertLessEqual(error.max(), _MVT_ATOL)
        self.assertLessEqual(small_error[0], _MVT_ATOL)
        self.assertGreater(small_error[1], _MVT_ATOL)

    def test_easy_query_stops_before_the_largest_lattice(self):
        """A query that stops early returns the same result at any largest lattice."""
        (p, error), (small_p, small_error) = _stopping_results()

        np.testing.assert_array_equal(small_p[0], p[0])
        np.testing.assert_array_equal(small_error[0], error[0])

    def test_query_at_the_largest_lattice_returns_its_estimate_and_error(self):
        """A query still above the target at the largest lattice reports it.

        The CDF is finite and in [0, 1], the error estimate is finite and
        above the target, and the two agree with the full-size result to
        within their error estimates.
        """
        (p, error), (small_p, small_error) = _stopping_results()

        self.assertTrue(np.isfinite(small_error[1]))
        self.assertGreater(small_error[1], _MVT_ATOL)
        self.assertBetween(small_p[1], 0.0, 1.0)
        # Each estimate is three standard errors, so the two results differ
        # by less than the sum of their estimates.
        np.testing.assert_allclose(
            small_p[1], p[1], rtol=0, atol=small_error[1] + error[1]
        )

    def test_working_memory_is_the_same_at_more_queries(self):
        """Compiled for 2**6 and for 2**10 queries, the temporary memory is equal."""
        few = _mvt_temp_bytes(_FEW_MVT_QUERIES)
        if few is None:
            self.skipTest(
                f"the {jax.default_backend()} backend doesn't report the compiled "
                "code's temporary memory"
            )

        self.assertEqual(_mvt_temp_bytes(_MANY_MVT_QUERIES), few)


if __name__ == "__main__":
    absltest.main()
