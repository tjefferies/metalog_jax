"""Regression tests of the feasibility certificate at an edge zero.

An edge zero is a coefficient vector whose scale polynomial s is zero at
probability 0 or 1 (spec.md, Terms). There the certificate's search for the roots
of M'' can converge on the edge instead of on a real root, and so certify a
metalog whose quantile function decreases inside (0, 1) (research.md, R1). The
six-term example of the spec's first user story is the documented counterexample
and is held here as a fixed case (spec.md, FR-001). The metalogs with no logit
terms have s zero everywhere, so at both edges, and the certificate must agree
with the location polynomial's own monotonicity (spec.md, Edge Cases).

Each verdict is cross-checked against the independent monotonicity check in
tests/property/monotonicity.py, which shares no code with the certificate.
"""
# Copyright: Travis Jefferies 2026

import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from numpy.polynomial import polynomial

from metalog_jax.feasibility import (
    TermOrder,
    check_feasibility,
    convert_term_order,
    get_engine,
)
from tests.property.monotonicity import (
    Verdict,
    check_logits,
    monotonicity_verdict,
    quantiles,
)

# spec.md, User Story 1, Acceptance Scenario 1, in the Metalog 2.0 term order. Its
# scale polynomial is zero at probability 0, and its quantile function decreases
# near the median (research.md, R1).
SIX_TERM_EXAMPLE = jnp.array(
    [-0.671875, -0.2890625, 0.828125, 0.65625, -0.65625, 2.8125]
)
# The value of x = y - 1/2 at probability 0
EDGE_ZERO_X = -0.5
# No logit terms, nine terms in the Metalog 2.0 order: a[3] multiplies x and a[7]
# multiplies x^3, so M = x + x^3 and M' = 1 + 3x^2 > 0 on (0, 1)
RISING_CUBIC = jnp.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
# M = -x + 20x^3, so M' = 60x^2 - 1 is negative for |x| < 0.129, around the median,
# and positive at both edges
TURNING_CUBIC = jnp.array([0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 20.0, 0.0])


def in_order(a, order):
    """Rewrite coefficients given in the Metalog 2.0 order in another order.

    Args:
        a: Coefficients in the Metalog 2.0 order.
        order: The term order to write them in.

    Returns:
        The same metalog's coefficients in ``order``.
    """
    return convert_term_order(a, TermOrder.METALOG_2, order)


def decreasing_probabilities(a, order):
    """The probabilities bounding the independent check's decreasing steps.

    Args:
        a: Coefficients.
        order: The term order the coefficients are in.

    Returns:
        The smallest and the largest probability at either end of a step that is
        a decrease of M on the check's grid.
    """
    decreasing = np.flatnonzero(np.diff(quantiles(a, order=order)) < 0)
    logits = check_logits()[[decreasing.min(), decreasing.max() + 1]]
    return tuple(1 / (1 + np.exp(-logits)))


class TestSixTermEdgeZeroExample(parameterized.TestCase):
    """The documented counterexample, which the certificate passed before the fix."""

    def test_scale_polynomial_is_zero_at_probability_zero(self):
        """The example is an edge zero: s(0) is exactly 0."""
        _, s = get_engine(6, TermOrder.METALOG_2).split(SIX_TERM_EXAMPLE)
        self.assertEqual(polynomial.polyval(EDGE_ZERO_X, np.asarray(s)), 0.0)

    @parameterized.parameters(*TermOrder)
    def test_reported_infeasible(self, order):
        """Its quantile function decreases, so the certificate rejects it."""
        a = in_order(SIX_TERM_EXAMPLE, order)
        self.assertEqual(monotonicity_verdict(a, order=order), Verdict.INFEASIBLE)
        report = check_feasibility(get_engine(6, order), a)
        self.assertFalse(bool(report.feasible))

    @parameterized.parameters(*TermOrder)
    def test_decrease_is_reported_inside_the_interval(self, order):
        """Both tails pass, and a root of M'' with M' < 0 lies where M decreases."""
        a = in_order(SIX_TERM_EXAMPLE, order)
        report = check_feasibility(get_engine(6, order), a)
        self.assertFalse(bool(report.interior_feasible))
        self.assertTrue(bool(report.tail_feasible_zero))
        self.assertTrue(bool(report.tail_feasible_one))
        falling_roots = np.asarray(report.roots)[np.asarray(report.slopes) < 0]
        self.assertNotEmpty(falling_roots)
        lowest, highest = decreasing_probabilities(a, order)
        for root in falling_roots:
            self.assertBetween(root, lowest, highest)


class TestNoLogitTerms(parameterized.TestCase):
    """With s zero at both edges, the certificate follows the location polynomial."""

    @parameterized.parameters(*TermOrder)
    def test_rising_polynomial_reported_feasible(self, order):
        """M = x + x^3 increases on (0, 1), so the certificate passes it."""
        a = in_order(RISING_CUBIC, order)
        self.assertEqual(monotonicity_verdict(a, order=order), Verdict.FEASIBLE)
        self.assertTrue(bool(check_feasibility(get_engine(9, order), a).feasible))

    @parameterized.parameters(*TermOrder)
    def test_polynomial_falling_near_the_median_reported_infeasible(self, order):
        """M = -x + 20x^3 decreases around the median only, inside both tails."""
        a = in_order(TURNING_CUBIC, order)
        self.assertEqual(monotonicity_verdict(a, order=order), Verdict.INFEASIBLE)
        report = check_feasibility(get_engine(9, order), a)
        self.assertFalse(bool(report.feasible))
        self.assertFalse(bool(report.interior_feasible))


if __name__ == "__main__":
    absltest.main()
