# Copyright: Travis Jefferies 2026
"""Tests for the rank-lattice recurrence in metalog_jax.copula._lattice.

The empirical beta CDF kernels need I_u(R, n + 1 - R), the CDF of Beta(R,
n + 1 - R) at u, for every average rank R of a column. Average ranks are
multiples of 1/2, so they lie on the lattice a = 1 + j/2, j = 0, ..., 2n - 2:
integer ranks at even j, the half-integer ranks that ties give at odd j. The
helpers under test:

- ``window_size(num_padded_rows)`` is the static window length,
  min(2 n_pad, ceil(``_RankLattice.WINDOW`` x sqrt(n_pad))) lattice points.
- ``lattice_log_norm(num_rows, num_padded_rows)`` is the per-model constant, a
  (2 n_pad,) float64 array whose entry j is log a + betaln(a, n + 1 - a) at
  a = 1 + j/2, for j <= 2n - 2. Later entries are padding that no rank reads.
- ``beta_cdf_window(logit, num_rows, log_norm)`` runs the chain for one query
  u = sigmoid(logit) and returns a ``LatticeWindow`` of three fields: ``start``,
  the lattice index of the window's first point; ``cdf``, I_u(a, n + 1 - a) at
  the window's ``window_size(n_pad)`` points a = 1 + (start + k)/2; and
  ``complement``, 1 - I_u at the same points. Window points past a = n are
  padding.
- ``gather_ranks(window, ranks)`` reads the pair (I_u, 1 - I_u) at the lattice
  points of an array of average ranks: the window's values inside it, (1, 0)
  for ranks below it and (0, 1) for ranks above it.

n_pad is static and the true row count n is traced, so two row counts in one
power-of-two band run through one compiled function. The reference is
``scipy.special.betainc`` and ``betaincc`` at every lattice point. Queries are
given as logits, so u from 1e-12 to 1 - 1e-12 keeps full precision on both
sides: the reference reads I_u(a, b) at u = sigmoid(t) for t <= 0, and, for
t > 0, through I_u(a, b) = 1 - I_{1-u}(b, a) at 1 - u = sigmoid(-t), because
1 - 1e-12 rounded to float64 is off by about 1e-4 relative in 1 - u. Every
reference value here was checked to be finite and in [0, 1], with
I + (1 - I) = 1 within 1e-14 and both monotone along each chain, and spot
checks against 40-digit mpmath, ends and window centres included, agree within
6e-14 relative.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from scipy import special, stats

from metalog_jax.copula._lattice import (
    _half_integer_ends,
    beta_cdf_window,
    gather_ranks,
    lattice_log_norm,
    window_size,
)
from metalog_jax.copula.empirical_beta import _log_lattice_tails
from metalog_jax.copula.enums import _RankLattice

# The lattice is held to a tolerance against scipy. A throwaway prototype
# agreed with betainc and betaincc to a relative 2e-12 at n = 1e5. Each chain
# term is exp(a log u + (b - 1) log(1 - u) - log a - betaln(a, b)), whose parts
# reach about 1e5 in magnitude at n_pad = 131,072, where the float64 spacing is
# about 1.5e-11. A few roundings there are a few times 1e-11 relative in the
# term, and a sum of positive terms keeps its terms' relative error: a
# throwaway implementation of this interface, written to check these tests,
# reached 2.7e-11 at n = 1e5. 1e-10 covers that worst case, keeps the copula
# CDF well inside its absolute 1e-10, and still catches a wrong term, constant
# or chain end, each of which moves the result by far more.
_RTOL = 1e-10

# The window drops lattice points whose I_u is within 1e-30 of 0 or 1 (12
# sub-Gaussian standard deviations either side of u), so a value near the
# window's edge may be off by that much absolutely. It also absorbs values that
# underflow float64, such as u**n at u = 1e-12, which scipy and the chain may
# round to 0 or to different subnormals.
_WINDOW_ATOL = 1e-30

# The window-edge bound applied to the reference: outside the window, scipy's
# I_u (above it) or 1 - I_u (below it) is at most this.
_OUTSIDE_BOUND = 1e-30

# A log-norm error d is a relative error d in every chain term, so the
# constants are held to a tenth of the chain's tolerance. Both ends checked
# here are closed forms of order log n, far above the float64 spacing.
_LOG_NORM_ATOL = 1e-11

_LOGIT_LOW = special.logit(1e-12)
_LOGIT_HIGH = -_LOGIT_LOW

# From u = 1e-12 to 1 - 1e-12: both deep tails, where a chain end carries the
# mass, the centre, and points between, given as logits.
_DENSE_LOGITS = (_LOGIT_LOW, -10.0, -3.0, -0.5, 0.0, 0.7, 3.0, 10.0, _LOGIT_HIGH)
# At n_pad = 131,072 both tails and one interior point keep the test fast.
_SPARSE_LOGITS = (_LOGIT_LOW, 0.3, _LOGIT_HIGH)

_SEED = 20261211

# Each case: n_pad, the true row count n, and the query logits. n = n_pad fills
# the band; a smaller n leaves padding past the real lattice. At n_pad = 64 the
# window covers the whole lattice; at 4,096 and 131,072 it doesn't.
_CASES = (
    {"testcase_name": "n_pad_64_full", "n_pad": 64, "n": 64, "logits": _DENSE_LOGITS},
    {"testcase_name": "n_pad_64_padded", "n_pad": 64, "n": 50, "logits": _DENSE_LOGITS},
    {
        "testcase_name": "n_pad_4096_full",
        "n_pad": 4096,
        "n": 4096,
        "logits": _DENSE_LOGITS,
    },
    {
        "testcase_name": "n_pad_4096_padded",
        "n_pad": 4096,
        "n": 3000,
        "logits": _DENSE_LOGITS,
    },
    {
        "testcase_name": "n_pad_131072_full",
        "n_pad": 131072,
        "n": 131072,
        "logits": _SPARSE_LOGITS,
    },
    {
        "testcase_name": "n_pad_131072_padded",
        "n_pad": 131072,
        "n": 100000,
        "logits": _SPARSE_LOGITS,
    },
)

# The integer chain (untied ranks) sits at even lattice indices, the
# half-integer chain (ties only) at odd ones.
_CHAINS = (("integer_chain", 0), ("half_integer_chain", 1))

_CHAIN_CASES = tuple(
    {**case, "testcase_name": f"{case['testcase_name']}_{name}", "parity": parity}
    for case in _CASES
    for name, parity in _CHAINS
)

# Cases where the window is shorter than the lattice, so some ranks fall
# outside it. scipy sweeps the whole lattice of 2n - 1 points in under 0.1 s
# even at n = 131,072.
_PARTIAL_WINDOW_CASES = tuple(c for c in _CASES if c["n_pad"] > 64)


def _scipy_beta_cdf(a, b, logit):
    """I_u(a, b) and 1 - I_u(a, b) at u = sigmoid(logit), from scipy.

    The argument passed to scipy is whichever of u and 1 - u is below 1/2,
    computed from the logit, so neither side loses precision to rounding u.

    Args:
        a: First beta parameters.
        b: Second beta parameters, broadcastable with ``a``.
        logit: The query's logit, a Python float.

    Returns:
        The pair (I_u(a, b), 1 - I_u(a, b)) as float64 arrays.
    """
    if logit <= 0.0:
        u = special.expit(logit)
        return special.betainc(a, b, u), special.betaincc(a, b, u)
    upper = special.expit(-logit)
    return special.betaincc(b, a, upper), special.betainc(b, a, upper)


def _log_sigmoid(logit):
    """The logarithm of sigmoid(logit), exact in both tails."""
    return -np.logaddexp(0.0, -logit)


def _window(logit, n, n_pad):
    """The chain's window for one query, as NumPy arrays: start, cdf, complement."""
    window = beta_cdf_window(logit, n, lattice_log_norm(n, n_pad))
    return int(window.start), np.asarray(window.cdf), np.asarray(window.complement)


def _window_ranks(start, size):
    """The ranks a = 1 + (start + k)/2 of a window's points."""
    return 1.0 + (start + np.arange(size)) / 2.0


def _all_lattice_ranks(n):
    """Every lattice rank 1, 1.5, ..., n."""
    return 1.0 + np.arange(2 * n - 1) / 2.0


def _assert_matches_scipy(cdf, complement, ranks, n, logit):
    """Both sides match scipy at the given ranks, to the chain's tolerances."""
    expected_cdf, expected_complement = _scipy_beta_cdf(ranks, n + 1 - ranks, logit)
    np.testing.assert_allclose(cdf, expected_cdf, rtol=_RTOL, atol=_WINDOW_ATOL)
    np.testing.assert_allclose(
        complement, expected_complement, rtol=_RTOL, atol=_WINDOW_ATOL
    )


class WindowSizeTest(parameterized.TestCase):
    """The window holds WINDOW x sqrt(n_pad) lattice points, capped at the lattice."""

    @parameterized.named_parameters(
        ("n_pad_64", 64), ("n_pad_4096", 4096), ("n_pad_131072", 131072)
    )
    def test_window_size(self, n_pad):
        """The static length is min(2 n_pad, ceil(WINDOW x sqrt(n_pad)))."""
        expected = min(
            2 * n_pad, math.ceil(_RankLattice.WINDOW.value * math.sqrt(n_pad))
        )

        self.assertEqual(window_size(n_pad), expected)

    @parameterized.named_parameters(*_CASES)
    def test_window_fits_in_the_lattice(self, n_pad, n, logits):
        """Each window has the static length and starts inside the lattice."""
        size = window_size(n_pad)

        for logit in logits:
            with self.subTest(logit=logit):
                start, cdf, complement = _window(logit, n, n_pad)

                self.assertEqual(cdf.shape, (size,))
                self.assertEqual(complement.shape, (size,))
                self.assertBetween(start, 0, 2 * n_pad - size)


class LatticeLogNormTest(parameterized.TestCase):
    """The per-model constants log a + betaln(a, n + 1 - a) over the lattice."""

    @parameterized.named_parameters(*_CASES)
    def test_shape_and_closed_form_ends(self, n_pad, n, logits):
        """There are 2 n_pad entries; at a = 1 it is -log n, and at a = n it is 0.

        betaln(1, n) = -log n and log n + betaln(n, 1) = 0 exactly, the two
        ends where a cancellation in betaln would show most.
        """
        del logits
        log_norm = np.asarray(lattice_log_norm(n, n_pad))

        self.assertEqual(log_norm.shape, (2 * n_pad,))
        np.testing.assert_allclose(log_norm[0], -np.log(n), rtol=0, atol=_LOG_NORM_ATOL)
        np.testing.assert_allclose(
            log_norm[2 * n - 2], 0.0, rtol=0, atol=_LOG_NORM_ATOL
        )


class ChainTest(parameterized.TestCase):
    """I_u and 1 - I_u at every lattice point of the window match scipy."""

    @parameterized.named_parameters(*_CHAIN_CASES)
    def test_window_matches_scipy(self, n_pad, n, logits, parity):
        """Every real lattice point of one chain in the window matches scipy."""
        for logit in logits:
            with self.subTest(logit=logit):
                start, cdf, complement = _window(logit, n, n_pad)
                ranks = _window_ranks(start, cdf.size)
                chosen = (ranks <= n) & ((start + np.arange(cdf.size)) % 2 == parity)

                self.assertTrue(np.any(chosen))
                _assert_matches_scipy(
                    cdf[chosen], complement[chosen], ranks[chosen], n, logit
                )

    @parameterized.named_parameters(*_CASES)
    def test_complement_is_one_minus_cdf(self, n_pad, n, logits):
        """The two sides add to 1 to rounding, each a separate positive sum."""
        for logit in logits:
            with self.subTest(logit=logit):
                start, cdf, complement = _window(logit, n, n_pad)
                real = _window_ranks(start, cdf.size) <= n

                # Each side is within _RTOL of its reference relative to its
                # own size, and the two sizes add to 1, so the sum is within
                # _RTOL of 1.
                np.testing.assert_allclose(
                    cdf[real] + complement[real], 1.0, rtol=0, atol=_RTOL
                )


class ChainEndsTest(parameterized.TestCase):
    """The chains' ends: exact closed forms on the integer chain, betainc on the half."""

    @parameterized.named_parameters(*_CASES)
    def test_integer_ends_match_closed_forms(self, n_pad, n, logits):
        """I_u(n, 1) = u**n and 1 - I_u(1, n) = (1 - u)**n, on both sides.

        The closed forms come from log u and log(1 - u) computed from the
        logit, so they keep full relative precision in both tails.
        """
        log_norm = lattice_log_norm(n, n_pad)

        for logit in logits:
            with self.subTest(logit=logit):
                window = beta_cdf_window(logit, n, log_norm)

                cdf, complement = gather_ranks(window, np.array([1.0, float(n)]))

                log_lower = n * _log_sigmoid(logit)
                log_upper = n * _log_sigmoid(-logit)
                expected_cdf = np.array([-np.expm1(log_upper), np.exp(log_lower)])
                expected_complement = np.array(
                    [np.exp(log_upper), -np.expm1(log_lower)]
                )
                np.testing.assert_allclose(
                    cdf, expected_cdf, rtol=_RTOL, atol=_WINDOW_ATOL
                )
                np.testing.assert_allclose(
                    complement, expected_complement, rtol=_RTOL, atol=_WINDOW_ATOL
                )

    @parameterized.named_parameters(*_CASES)
    def test_half_integer_ends_match_scipy(self, n_pad, n, logits):
        """The half-integer chain's end points 3/2 and n - 1/2 match scipy."""
        log_norm = lattice_log_norm(n, n_pad)
        ranks = np.array([1.5, n - 0.5])

        for logit in logits:
            with self.subTest(logit=logit):
                window = beta_cdf_window(logit, n, log_norm)

                cdf, complement = gather_ranks(window, ranks)

                _assert_matches_scipy(
                    np.asarray(cdf), np.asarray(complement), ranks, n, logit
                )


# The derivatives of the half-integer chain's ends, for a batch of row counts,
# logits and tangents. Each end's slope is scipy's beta density times u (1 - u),
# which agrees with the closed form to rounding: a few ulps of its log.
_END_NUM_ROWS = np.array([10.0, 12.0, 15.0])
_END_LOGITS = np.array([-0.4, 0.2, 1.1])
_END_TANGENTS = np.array([1.0, 2.0, -1.0])
_END_SLOPE_RTOL = 1e-12


def _end_slopes(num_rows, logit):
    """The top and bottom ends' exact derivatives in the logit."""
    u, v = special.expit(logit), special.expit(-logit)
    top = stats.beta.pdf(u, num_rows + 0.5, 0.5)
    bottom = -stats.beta.pdf(u, 1.5, num_rows - 0.5)
    return top * u * v, bottom * u * v


def _end_curvatures(num_rows, logit):
    """The ends' exact second derivatives in the logit.

    The derivative of u^a (1 - u)^b in the logit is itself times a - (a + b) u,
    and a + b is n + 1 at both ends.
    """
    top, bottom = _end_slopes(num_rows, logit)
    shift = (num_rows + 1) * special.expit(logit)
    return top * (num_rows + 0.5 - shift), bottom * (1.5 - shift)


class ChainEndsDerivativeTest(parameterized.TestCase):
    """The half-integer chain's ends differentiate whatever part is batched.

    The ends' batching rule said its results were batched when only the logit
    or only its tangent was, and a batched row count's tangent never is, so a
    derivative's results had the batch axis twice.
    """

    @parameterized.named_parameters(
        ("everything", (0, 0, 0)),
        ("row_counts", (0, None, None)),
        ("logits", (None, 0, None)),
        ("tangents", (None, None, 0)),
    )
    def test_batched_derivatives_are_exact(self, in_axes):
        """Under jax.vmap each member's derivative is the exact slope.

        Args:
            in_axes: Which of the row count, logit and tangent are batched.
        """
        arrays = (_END_NUM_ROWS, _END_LOGITS, _END_TANGENTS)
        arguments = [
            values if axis == 0 else values[0]
            for values, axis in zip(arrays, in_axes, strict=True)
        ]

        def derivative(num_rows, logit, tangent):
            return jax.jvp(
                lambda t: _half_integer_ends(num_rows, t), (logit,), (tangent,)
            )[1]

        derivatives = jax.vmap(derivative, in_axes)(*arguments)

        num_rows, logits, tangents = np.broadcast_arrays(*arguments)
        for end, slopes in zip(derivatives, _end_slopes(num_rows, logits), strict=True):
            np.testing.assert_allclose(end, slopes * tangents, rtol=_END_SLOPE_RTOL)

    @parameterized.named_parameters(("logits", (0, None)), ("tangents", (None, 0)))
    def test_batched_derivatives_of_the_evaluation_are_exact(self, in_axes):
        """JAX's own derivative, without the closed-form rule, is right too.

        Args:
            in_axes: Which of the logit and tangent are batched.
        """
        num_rows = _END_NUM_ROWS[0]
        logits, tangents = (
            values if axis == 0 else values[0]
            for values, axis in zip((_END_LOGITS, _END_TANGENTS), in_axes, strict=True)
        )

        def derivative(logit, tangent):
            return jax.jvp(
                lambda t: _half_integer_ends.fun(num_rows, t), (logit,), (tangent,)
            )[1]

        derivatives = jax.vmap(derivative, in_axes)(logits, tangents)

        for end, slopes in zip(derivatives, _end_slopes(num_rows, logits), strict=True):
            np.testing.assert_allclose(end, slopes * tangents, rtol=_END_SLOPE_RTOL)

    def test_second_derivative_along_batched_directions_is_exact(self):
        """Forward over forward, the logit held and both its tangents batched."""
        num_rows, logit = _END_NUM_ROWS[0], _END_LOGITS[0]

        def curvature(direction):
            def slopes(t):
                return jax.jvp(
                    lambda s: _half_integer_ends(num_rows, s), (t,), (direction,)
                )[1]

            return jax.jvp(slopes, (logit,), (direction,))[1]

        batched = jax.vmap(curvature)(_END_TANGENTS)

        for end, expected in zip(
            batched, _end_curvatures(num_rows, logit), strict=True
        ):
            np.testing.assert_allclose(
                end, expected * _END_TANGENTS**2, rtol=_END_SLOPE_RTOL
            )

    def test_second_derivative_in_a_loop_of_a_batch_is_exact(self):
        """Forward over reverse through lax.map is right in a batch too."""

        def curvature(num_rows, logit):
            def total(t):
                tops, bottoms = jax.lax.map(
                    lambda point: _half_integer_ends(num_rows, point), t[None]
                )
                return jnp.sum(tops - bottoms)

            return jax.jvp(jax.grad(total), (logit,), (1.0,))[1]

        batched = jax.vmap(curvature)(_END_NUM_ROWS, _END_LOGITS)

        top, bottom = _end_curvatures(_END_NUM_ROWS, _END_LOGITS)
        np.testing.assert_allclose(batched, top - bottom, rtol=_END_SLOPE_RTOL)


# The whole lattice's log tails at one logit, for the derivative in the chain's
# constants: 10 rows padded to 16
_TAIL_NUM_ROWS = 10
_TAIL_NUM_PADDED_ROWS = 16
_TAIL_LOGIT = 0.2
# Both sides of these comparisons subtract a chain's end from a tail that may
# equal it, so a slope of 0 is compared absolutely
_TAIL_SLOPE_ATOL = 1e-12


def _tail_slopes_in_constants():
    """The log tails' exact derivatives when every constant grows together.

    Adding c to each constant scales each term of the chain by exp(-c) and
    leaves the chain's end alone. A tail is its terms plus its end, so the
    derivative of its log is minus the share of the tail that isn't the end.
    """
    a = _all_lattice_ranks(_TAIL_NUM_ROWS)
    b = _TAIL_NUM_ROWS + 1 - a
    u, v = special.expit(_TAIL_LOGIT), special.expit(-_TAIL_LOGIT)
    whole = a == np.round(a)
    top = np.where(whole, 0.0, special.betainc(_TAIL_NUM_ROWS + 0.5, 0.5, u))
    bottom = np.where(
        whole, v**_TAIL_NUM_ROWS, special.betaincc(1.5, _TAIL_NUM_ROWS - 0.5, u)
    )
    return (
        top / special.betainc(a, b, u) - 1.0,
        bottom / special.betaincc(a, b, u) - 1.0,
    )


def _tail_slopes_in_logit():
    """The log tails' exact derivatives in the logit, from scipy's density."""
    a = _all_lattice_ranks(_TAIL_NUM_ROWS)
    b = _TAIL_NUM_ROWS + 1 - a
    u, v = special.expit(_TAIL_LOGIT), special.expit(-_TAIL_LOGIT)
    slope = stats.beta.pdf(u, a, b) * u * v
    return slope / special.betainc(a, b, u), -slope / special.betaincc(a, b, u)


class LogTailsDerivativeTest(absltest.TestCase):
    """The whole lattice's log tails differentiate in the chain's constants too."""

    def setUp(self):
        """The constants, and a direction in which they all grow together."""
        super().setUp()
        self.log_norm = lattice_log_norm(_TAIL_NUM_ROWS, _TAIL_NUM_PADDED_ROWS)
        self.together = jnp.ones_like(self.log_norm)
        self.num_points = _all_lattice_ranks(_TAIL_NUM_ROWS).size

    def _assert_slopes(self, derivatives, expected):
        """Assert the lower and upper tails' derivatives at every rank."""
        for tail, slopes in zip(derivatives, expected, strict=True):
            np.testing.assert_allclose(
                tail[: self.num_points], slopes, rtol=_RTOL, atol=_TAIL_SLOPE_ATOL
            )

    def test_derivative_in_the_constants_is_exact(self):
        """The logit held, only the constants move."""
        _, derivatives = jax.jvp(
            lambda constants: _log_lattice_tails(
                jnp.asarray(_TAIL_LOGIT), _TAIL_NUM_ROWS, constants
            ),
            (self.log_norm,),
            (self.together,),
        )
        self._assert_slopes(derivatives, _tail_slopes_in_constants())

    def test_derivative_in_the_logit_and_the_constants_is_their_sum(self):
        """Both move at once, the logit twice as fast."""
        _, derivatives = jax.jvp(
            lambda t, constants: _log_lattice_tails(t, _TAIL_NUM_ROWS, constants),
            (_TAIL_LOGIT, self.log_norm),
            (2.0, self.together),
        )
        expected = tuple(
            2.0 * logit + constants
            for logit, constants in zip(
                _tail_slopes_in_logit(), _tail_slopes_in_constants(), strict=True
            )
        )
        self._assert_slopes(derivatives, expected)


class OutsideWindowTest(parameterized.TestCase):
    """Ranks below the window read I_u = 1, and ranks above it read 0."""

    @parameterized.named_parameters(*_PARTIAL_WINDOW_CASES)
    def test_outside_values_are_exact_and_justified(self, n_pad, n, logits):
        """Outside the window the pair is exactly (1, 0) or (0, 1), and scipy agrees.

        scipy's value there is within 1e-30 of the same bound, so the window
        is placed around u and drops nothing above that size.
        """
        ranks = _all_lattice_ranks(n)
        index = np.arange(ranks.size)
        size = window_size(n_pad)
        log_norm = lattice_log_norm(n, n_pad)

        for logit in logits:
            with self.subTest(logit=logit):
                window = beta_cdf_window(logit, n, log_norm)
                start = int(window.start)
                below = index < start
                above = index >= start + size

                cdf, complement = (np.asarray(x) for x in gather_ranks(window, ranks))

                expected_cdf, expected_complement = _scipy_beta_cdf(
                    ranks, n + 1 - ranks, logit
                )
                np.testing.assert_array_equal(cdf[below], 1.0)
                np.testing.assert_array_equal(complement[below], 0.0)
                np.testing.assert_array_equal(cdf[above], 0.0)
                np.testing.assert_array_equal(complement[above], 1.0)
                self.assertTrue(np.all(expected_complement[below] <= _OUTSIDE_BOUND))
                self.assertTrue(np.all(expected_cdf[above] <= _OUTSIDE_BOUND))

    def test_centre_query_leaves_ranks_on_both_sides(self):
        """At u = 1/2 and n = 4,096 the window is strictly inside the lattice."""
        n = n_pad = 4096

        start, cdf, _ = _window(0.0, n, n_pad)

        self.assertGreater(start, 0)
        self.assertLess(start + cdf.size, 2 * n - 1)

    @parameterized.named_parameters(*_PARTIAL_WINDOW_CASES)
    def test_gather_inside_reads_the_window(self, n_pad, n, logits):
        """Inside the window, gathering by rank returns the window's own values."""
        log_norm = lattice_log_norm(n, n_pad)

        for logit in logits:
            with self.subTest(logit=logit):
                window = beta_cdf_window(logit, n, log_norm)
                start = int(window.start)
                ranks = _window_ranks(start, window.cdf.size)
                real = ranks <= n

                cdf, complement = gather_ranks(window, ranks[real])

                np.testing.assert_array_equal(cdf, np.asarray(window.cdf)[real])
                np.testing.assert_array_equal(
                    complement, np.asarray(window.complement)[real]
                )


def _untied_ranks(rng, n):
    """Average ranks of continuous data: the integers 1 to n, shuffled."""
    return stats.rankdata(rng.standard_normal(n))


def _tied_ranks(rng, n):
    """Average ranks of data rounded onto a few dozen levels, so most are halves."""
    return stats.rankdata(np.round(4.0 * rng.standard_normal(n)))


class DataRanksTest(parameterized.TestCase):
    """Gathering a column's average ranks, with and without ties, matches scipy."""

    @parameterized.named_parameters(("untied", _untied_ranks), ("tied", _tied_ranks))
    def test_row_values_match_scipy(self, kind):
        """Each row's I_u(R, n + 1 - R) and its complement match scipy row by row."""
        n, n_pad = 3000, 4096
        ranks = kind(np.random.default_rng(_SEED), n)
        log_norm = lattice_log_norm(n, n_pad)

        for logit in _DENSE_LOGITS:
            with self.subTest(logit=logit):
                window = beta_cdf_window(logit, n, log_norm)

                cdf, complement = gather_ranks(window, ranks)

                _assert_matches_scipy(
                    np.asarray(cdf), np.asarray(complement), ranks, n, logit
                )

    def test_tied_ranks_are_half_integers(self):
        """The tied case does reach the half-integer chain."""
        ranks = _tied_ranks(np.random.default_rng(_SEED), 3000)

        self.assertTrue(np.any(ranks != np.floor(ranks)))


class TracedRowCountTest(absltest.TestCase):
    """Two row counts in one power-of-two band share one compiled function."""

    def test_one_band_compiles_once(self):
        """With n traced, a second row count in the band compiles nothing new.

        Both windows still match scipy for their own row count, so the traced
        n is the one each call used.
        """
        n_pad = 4096
        logit = -0.5
        chain = jax.jit(
            lambda logit, num_rows: beta_cdf_window(
                logit, num_rows, lattice_log_norm(num_rows, n_pad)
            )
        )

        for n in (3000, 4000):
            with self.subTest(n=n):
                window = chain(logit, n)

                start = int(window.start)
                ranks = _window_ranks(start, window.cdf.size)
                real = ranks <= n
                _assert_matches_scipy(
                    np.asarray(window.cdf)[real],
                    np.asarray(window.complement)[real],
                    ranks[real],
                    n,
                    logit,
                )
        self.assertEqual(chain._cache_size(), 1)


class TransformTest(absltest.TestCase):
    """The chain is identical eagerly, under jax.jit and under jax.vmap."""

    _N = 3000
    _N_PAD = 4096

    def _eager(self):
        """Each dense logit's window, computed one call at a time."""
        log_norm = lattice_log_norm(self._N, self._N_PAD)
        return [beta_cdf_window(t, self._N, log_norm) for t in _DENSE_LOGITS]

    def test_jit_result_is_identical_to_eager(self):
        """Every window is bit-for-bit the same under jax.jit."""
        log_norm = lattice_log_norm(self._N, self._N_PAD)
        jitted = jax.jit(beta_cdf_window)

        for logit, eager in zip(_DENSE_LOGITS, self._eager(), strict=True):
            with self.subTest(logit=logit):
                window = jitted(logit, self._N, log_norm)

                for eager_field, jitted_field in zip(eager, window, strict=True):
                    np.testing.assert_array_equal(jitted_field, eager_field)

    def test_vmap_result_is_identical_to_eager(self):
        """A batch of logits under jax.vmap gives each window bit-for-bit."""
        log_norm = lattice_log_norm(self._N, self._N_PAD)

        mapped = jax.vmap(beta_cdf_window, in_axes=(0, None, None))(
            np.array(_DENSE_LOGITS), self._N, log_norm
        )

        for k, eager in enumerate(self._eager()):
            with self.subTest(logit=_DENSE_LOGITS[k]):
                for eager_field, mapped_field in zip(eager, mapped, strict=True):
                    np.testing.assert_array_equal(mapped_field[k], eager_field)

    def test_jit_lattice_log_norm_is_identical_to_eager(self):
        """The per-model constants are bit-for-bit the same under jax.jit."""
        eager = lattice_log_norm(self._N, self._N_PAD)

        jitted = jax.jit(lattice_log_norm, static_argnums=1)(self._N, self._N_PAD)

        np.testing.assert_array_equal(jitted, eager)


if __name__ == "__main__":
    absltest.main()
