"""Unit tests of the independent monotonicity check in monotonicity.py.

The check is the reference the certificate, the fits and the loaders are tested
against, so its own verdicts are pinned here on cases whose answer is known
without it: the six-term example of the spec's first user story, metalogs known
to be monotone, and metalogs with no logit terms, whose quantile function is the
location polynomial alone (spec.md, Edge Cases).
"""
# Copyright: Travis Jefferies 2026

import numpy as np
from absl.testing import absltest, parameterized
from numpy.polynomial import polynomial

from metalog_jax.feasibility import TermOrder
from tests.property.monotonicity import (
    LOGIT_COUNT,
    Verdict,
    check_logits,
    monotonicity_verdict,
    monotonicity_verdicts,
    quantiles,
)
from tests.property.strategies import term_power

# spec.md, User Story 1, Acceptance Scenario 1: in the Metalog 2.0 term order its
# quantile function decreases at the median
SIX_TERM_EXAMPLE = (-0.671875, -0.2890625, 0.828125, 0.65625, -0.65625, 2.8125)
# The two orders hold the same functions up to 6 terms (Baucells et al. 2025,
# footnote 2), so the example decreases in either
TERM_ORDERS = tuple(TermOrder)


def location_only(location, num_terms, order):
    """Coefficients that are zero on every logit term.

    Args:
        location: The location polynomial's coefficients by power of y - 1/2.
        num_terms: The number of terms.
        order: The term order.

    Returns:
        The coefficient vector, holding location[p] on the term of power p with
        no logit, and 0 elsewhere.
    """
    a = np.zeros(num_terms)
    for j in range(1, num_terms + 1):
        power, with_logit = term_power(j, order)
        if not with_logit and power < len(location):
            a[j - 1] = location[power]
    return a


class TestSixTermExample(parameterized.TestCase):
    """The spec's six-term example, which the certificate wrongly passes today."""

    @parameterized.parameters(*TERM_ORDERS)
    def test_decides_infeasible(self, order):
        """Its quantile function decreases near the median, so it is infeasible."""
        self.assertEqual(
            monotonicity_verdict(SIX_TERM_EXAMPLE, order=order), Verdict.INFEASIBLE
        )

    def test_decreases_near_the_median(self):
        """The largest decrease lies between probabilities 0.3 and 0.5."""
        steps = np.diff(quantiles(SIX_TERM_EXAMPLE))
        logit = check_logits()[np.argmin(steps)]
        self.assertBetween(1 / (1 + np.exp(-logit)), 0.3, 0.5)


class TestKnownMonotoneMetalogs(parameterized.TestCase):
    """Metalogs whose quantile function increases everywhere decide feasible."""

    @parameterized.named_parameters(
        # M(y) = logit(y): the standard logistic distribution
        ("logistic", (0.0, 1.0)),
        # Feasible when |a3| / a2 < 1.66711 (Keelin 2016, Section 4.1)
        ("three_terms", (3.0, 2.0, 0.5)),
        # The six-term metalog of Baucells et al. (2025), Figure 1: bimodal and
        # feasible
        ("paper_figure_1", (23.5, 35.02, -17.01, -81.6, 117.5, -77.2)),
    )
    def test_decides_feasible(self, a):
        """Every step is a rise, in both term orders."""
        for order in TERM_ORDERS:
            with self.subTest(order=order):
                self.assertEqual(monotonicity_verdict(a, order=order), Verdict.FEASIBLE)


class TestNoLogitTerms(parameterized.TestCase):
    """With the scale polynomial zero, the check follows the location polynomial."""

    @parameterized.named_parameters(
        # x = y - 1/2 throughout; each comment gives M' in x on (-1/2, 1/2)
        ("rising_line", (0.0, 1.0), 4, Verdict.FEASIBLE),  # 1
        ("falling_line", (0.0, -1.0), 4, Verdict.INFEASIBLE),  # -1
        ("rising_quadratic", (0.0, 1.0, 0.5), 5, Verdict.FEASIBLE),  # 1 + x >= 1/2
        ("turning_quadratic", (0.0, 1.0, -2.0), 5, Verdict.INFEASIBLE),  # 1 - 4x
        ("rising_quartic", (0.0, 1.0, 0.0, 0.0, 1.0), 9, Verdict.FEASIBLE),  # 1 + 4x^3
        ("turning_cubic", (0.0, 1.0, 0.0, -20.0), 9, Verdict.INFEASIBLE),  # 1 - 60x^2
        ("constant", (1.0,), 4, Verdict.UNDECIDED),  # 0: every step is 0
        # 1e-20: every step is far inside 1e-13 of the size, 1
        ("slope_below_tolerance", (1.0, 1e-20), 4, Verdict.UNDECIDED),
    )
    def test_verdict_follows_the_location_polynomial(
        self, location, num_terms, expected
    ):
        """The verdict is the location polynomial's own monotonicity."""
        for order in TERM_ORDERS:
            with self.subTest(order=order):
                a = location_only(location, num_terms, order)
                self.assertEqual(monotonicity_verdict(a, order=order), expected)

    @parameterized.parameters(*TERM_ORDERS)
    def test_quantiles_are_the_location_polynomial(self, order):
        """M at the check's probabilities is the location polynomial there."""
        location = (0.5, 1.0, -2.0, 3.0, -4.0)
        a = location_only(location, 9, order)
        centred = 1 / (1 + np.exp(-check_logits())) - 0.5
        np.testing.assert_allclose(
            quantiles(a, order=order),
            polynomial.polyval(centred, location),
            # Two float64 evaluations of a degree-4 polynomial of size 4 on
            # |x| <= 1/2, one through a rounded probability: rounding only
            rtol=0,
            atol=1e-14,
        )


class TestBatches(absltest.TestCase):
    """A batch is decided vector by vector, in one pass."""

    def test_batch_matches_single_vectors(self):
        """Each verdict of a batch is the verdict of that vector alone."""
        batch = np.array(
            [
                SIX_TERM_EXAMPLE,
                (0.0, 1.0, 0.0, 0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            ]
        )
        self.assertEqual(
            monotonicity_verdicts(batch),
            (Verdict.INFEASIBLE, Verdict.FEASIBLE, Verdict.UNDECIDED),
        )
        self.assertEqual(
            monotonicity_verdicts(batch),
            tuple(monotonicity_verdict(a) for a in batch),
        )

    def test_quantiles_keep_the_batch_shape(self):
        """A batch of shape (batch, num_terms) gives (batch, LOGIT_COUNT) values."""
        self.assertEqual(quantiles(np.ones((3, 5))).shape, (3, LOGIT_COUNT))

    def test_not_a_number_is_undecided(self):
        """A vector with a not-a-number coefficient has no deciding step."""
        self.assertEqual(monotonicity_verdict([0.0, np.nan]), Verdict.UNDECIDED)

    def test_wrong_shapes_raise(self):
        """A batch must be two-dimensional and a single vector one-dimensional."""
        with self.assertRaises(ValueError):
            monotonicity_verdicts([0.0, 1.0])
        with self.assertRaises(ValueError):
            monotonicity_verdict([[0.0, 1.0]])


if __name__ == "__main__":
    absltest.main()
