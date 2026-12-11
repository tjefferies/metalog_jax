# Copyright: Travis Jefferies 2026
"""Tests for the private special functions in metalog_jax.copula._special.

The inverse regularized incomplete beta function ``betaincinv`` (research.md
R1) and the inverse regularized lower incomplete gamma function
``gammaincinv`` (research.md R3) are checked against ``scipy.special``, through
round trips with scipy's forward functions ``betainc`` and ``gammainc``, and for
identical results eagerly, under ``jax.jit`` and under ``jax.vmap``.

``betaincinv(a, b, p, q)`` is the two-sided form of R1: it takes a probability
p and its complement q = 1 - p as two arguments, and returns the pair
(x, 1 - x), each to full relative precision. Each beta case gives the smaller
of p and q exactly, as the tail probability, and that is the side the solver
reads: a lower-tail case has p at most I_1/2(a, b), so x is at most 1/2, and an
upper-tail case has q at most I_1/2(b, a), so 1 - x is at most 1/2. The other
argument is 1 minus the tail probability, rounded to float64, as a caller
would pass it. The grids are fixed, not random: every reference value was
checked to be finite and to round-trip through ``scipy.special.betainc`` or
``scipy.special.gammainc``. Tail probabilities whose quantile underflows
float64 (x below about 1e-300, for example p = 1e-300 with a = 0.5, where x is
about p squared) are left out, because no float64 result can match them. So are
tail probabilities where scipy itself fails: ``scipy.special.betaincinv(2.5, 7,
p)`` returns NaN for p at or below 1e-200, so that case stops at 1e-100.
"""

import jax
import numpy as np
from absl.testing import absltest, parameterized
from scipy import special

from metalog_jax.copula._special import betaincinv, gammaincinv

# research.md R1 sets the solver's target at a relative error of about 1e-12
# over a, b in [0.5, 1e5] and p from 1e-300 to 1 - 1e-16. R3 names the same
# scipy reference for gammaincinv without a number of its own, so it takes R1's.
# It leaves about three digits for scipy's own error and float64 rounding:
# scipy's round trip p -> x -> p stays within 4e-13 relative on these grids,
# the worst in the deep tails at a = 1e5, where x moves p the most.
_SCIPY_RTOL = 1e-12

# A round trip x -> p -> x through scipy's betainc or gammainc. The quantile's
# sensitivity to p, p / (x * pdf(x)), is about 1 / a in a lower tail and at most
# about 5.3 on these grids (at a = 0.5, b = 1e5), so scipy's forward error of a
# few ulps moves x by well under 1e-13; 1e-12 is the R1 target, the same as the
# scipy comparison.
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
# A tail probability of 1e-16 makes p = 1 - 1e-16, the top of the R1 range,
# and 1e-300 makes p round to 1.0, which only the two-sided form can solve.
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


def _all_gamma_arguments():
    """Concatenates every gamma case into one batch of solver arguments.

    Returns:
        The arrays (a, p) over every gamma case.
    """
    p = [np.asarray(c["probability"], dtype=np.float64) for c in _GAMMA_CASES]
    a = [np.full_like(pc, c["a"]) for pc, c in zip(p, _GAMMA_CASES, strict=True)]
    return np.concatenate(a), np.concatenate(p)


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

        # R1 target relative error; see _SCIPY_RTOL.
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

        # R1 target relative error; see _SCIPY_RTOL.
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

        # R1 and R3 target relative error; see _SCIPY_RTOL.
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


if __name__ == "__main__":
    absltest.main()
