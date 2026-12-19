"""Property-based tests of the feasibility certificate.

The certificate (``check_feasibility``) decides whether a metalog's quantile
function M never decreases on (0, 1), tails included (Baucells et al. 2025,
Proposition 5 and Algorithm 1). Each property here holds it to a reference
written apart from it:

- P-F1: on coefficient vectors whose scale polynomial is zero at an edge, the
  independent monotonicity check (monotonicity.py) wherever that check decides,
  compared as certificate_agreement.py does for every P-F1 test.
- P-F2 and P-F3: for 3 and for 4 terms, the closed-form feasible sets of
  Baucells et al. (2025), Proposition 6, on both sides of their boundary.

The property names follow contracts/property-catalogue.md, section F, of the
property-contracts spec. A failure shrinks to a minimal counterexample; pin it
with ``@example`` and, if it's a real bug, add a regression test in
tests/feasibility or tests/unit.
"""
# Copyright: Travis Jefferies 2026

import numpy as np
from absl.testing import absltest, parameterized
from hypothesis import assume, event, example, given
from hypothesis import strategies as st

from metalog_jax.feasibility import TermOrder
from metalog_jax.metalog import THETA_3
from tests.property import strategies
from tests.property.certificate_agreement import agreement_failure
from tests.property.copula_helpers import FEW
from tests.property.strategies import (
    A1_RANGE,
    FOUR_TERM_RATIO_RANGE,
    SIGNED_A2,
    SIGNED_BOUNDARY_DISTANCES,
    EdgeZeroBatch,
)

# P-F1 runs 6 to 9 terms at the profile's full count, where 50 examples of 40
# vectors give SC-001's 2,000, and 4, 5 and 16 terms at the reduced count (spec
# SC-001). 20 and 30 terms run only in the local validation run.
FULL_COUNT_TERMS = (6, 7, 8, 9)
REDUCED_COUNT_TERMS = (4, 5, 16)

# P-F1's shrunk counterexample: a six-term vector whose scale polynomial is zero
# at probability 0 to within rounding (a2 is one rounding step above the value
# that makes s(0) exactly 0). On the check's grid M decreases from logit -20 to
# about 0.4, yet the certificate certifies it: its only "root" of M'' is the
# edge itself, probability 0.
# Repeated to fill the 40-row batch, so it reuses the property's compiled shape.
_SHRUNK_EDGE_ZERO_ROW = [
    -0.34375,
    0.05468750000000011,
    0.234375,
    -0.546875,
    0.4375,
    0.25,
]
SHRUNK_EDGE_ZERO_BATCH = EdgeZeroBatch(
    coefficients=np.tile(_SHRUNK_EDGE_ZERO_ROW, (strategies.EDGE_ZERO_BATCH_SIZE, 1)),
    num_terms=len(_SHRUNK_EDGE_ZERO_ROW),
    term_order=TermOrder.KEELIN_2016,
    edge=0,
    exact=False,
)

# The closed forms are compared exactly off a band of this relative width at
# their boundary, where the certificate's rounding may decide either way
# (research.md, R12: exact agreement off this band, with 0 mismatches in the
# review's draws)
CLOSED_FORM_BOUNDARY_BAND = 1e-6


class EdgeZeroCertificatePropertiesTest(parameterized.TestCase):
    """P-F1: at an edge zero the certificate agrees with the monotonicity check."""

    def assert_certificate_agrees(self, batch):
        """Fail with every vector of batch on which the two disagree."""
        failure = agreement_failure(batch)
        if failure is not None:
            self.fail(failure)

    @given(batch=strategies.edge_zero_coefficients(FULL_COUNT_TERMS))
    @example(batch=SHRUNK_EDGE_ZERO_BATCH)
    def test_certificate_agrees_with_the_check_at_6_to_9_terms(self, batch):
        """6 to 9 terms: no false certificate, no false rejection (Prop. 5, Alg. 1)."""
        self.assert_certificate_agrees(batch)

    @FEW
    @given(batch=strategies.edge_zero_coefficients(REDUCED_COUNT_TERMS))
    def test_certificate_agrees_with_the_check_at_4_5_and_16_terms(self, batch):
        """4, 5 and 16 terms: no false certificate, no false rejection (Alg. 1)."""
        self.assert_certificate_agrees(batch)


def _four_term_floor(a2, a3):
    """The 4-term boundary: a4 must exceed this, for a2 > 0 and |a3| < 2 a2.

    M''(y) = 0 at y* = (2 a2 - a3) / (4 a2), and M'(y*) = a4 + 4 a2 - a3 ln((2 a2
    + a3) / (2 a2 - a3)) is the least slope (Baucells et al. 2025, Proposition 6).

    Args:
        a2: The coefficient of logit(y), positive.
        a3: The coefficient of (y - 0.5) logit(y), with |a3| < 2 a2.

    Returns:
        float: The value of a4 at which the least slope is 0.
    """
    return a3 * np.log((2 * a2 + a3) / (2 * a2 - a3)) - 4 * a2


class ClosedFormCertificatePropertiesTest(parameterized.TestCase):
    """P-F2 and P-F3: the certificate against the 3- and 4-term closed forms."""

    def assert_certified_exactly_when(self, a, *, closed_form):
        """The certificate certifies a exactly when the closed form holds."""
        closed_form = bool(closed_form)
        event(f"closed form holds: {closed_form}")
        self.assertEqual(
            strategies.is_certified(a),
            closed_form,
            f"coefficients={a.tolist()}, closed form holds: {closed_form}",
        )

    @given(
        a1=st.floats(*A1_RANGE),
        a2=SIGNED_A2,
        a3_sign=st.sampled_from((-1.0, 1.0)),
        offset=SIGNED_BOUNDARY_DISTANCES,
    )
    def test_three_terms_are_certified_exactly_inside_the_closed_form(
        self, a1, a2, a3_sign, offset
    ):
        """3 terms: certified exactly when |a3| < THETA_3 a2 (Proposition 6)."""
        a3 = a3_sign * (THETA_3 + offset) * abs(a2)
        band = CLOSED_FORM_BOUNDARY_BAND * THETA_3 * abs(a2)
        assume(abs(abs(a3) - THETA_3 * a2) > band)
        self.assert_certified_exactly_when(
            np.array([a1, a2, a3]), closed_form=abs(a3) < THETA_3 * a2
        )

    @given(
        a1=st.floats(*A1_RANGE),
        a2=SIGNED_A2,
        ratio=st.floats(*FOUR_TERM_RATIO_RANGE),
        offset=SIGNED_BOUNDARY_DISTANCES,
    )
    def test_four_terms_are_certified_exactly_inside_the_closed_form(
        self, a1, a2, ratio, offset
    ):
        """4 terms: certified exactly when |a3| < 2 a2 and a4 > the floor (Prop. 6)."""
        a3 = ratio * abs(a2)
        tails_hold = a2 > 0 and abs(a3) < 2 * a2
        assume(abs(abs(a3) - 2 * a2) > CLOSED_FORM_BOUNDARY_BAND * 2 * abs(a2))
        # a4 sits offset * |a2| above or below the floor where the floor is defined
        floor = _four_term_floor(a2, a3) if tails_hold else 0.0
        a4 = floor + offset * abs(a2)
        size = max(abs(a2), abs(a3), abs(a4))  # the coefficients the closed form reads
        assume(not tails_hold or abs(a4 - floor) > CLOSED_FORM_BOUNDARY_BAND * size)
        self.assert_certified_exactly_when(
            np.array([a1, a2, a3, a4]), closed_form=tails_hold and a4 > floor
        )


if __name__ == "__main__":
    absltest.main()
