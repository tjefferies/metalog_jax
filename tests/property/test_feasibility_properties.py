"""Property-based tests of the feasibility certificate.

The certificate (``check_feasibility``) decides whether a metalog's quantile
function M never decreases on (0, 1), tails included (Baucells et al. 2025,
Proposition 5 and Algorithm 1). Each property here holds it to a reference
written apart from it:

- P-F1: on coefficient vectors whose scale polynomial is zero at an edge, the
  independent monotonicity check (monotonicity.py) wherever that check decides.

The property names follow contracts/property-catalogue.md, section F, of the
property-contracts spec. A failure shrinks to a minimal counterexample; pin it
with ``@example`` and, if it's a real bug, add a regression test in
tests/feasibility or tests/unit.
"""
# Copyright: Travis Jefferies 2026

import functools

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from hypothesis import example, given
from scipy.special import logit

from metalog_jax.feasibility import TermOrder, check_feasibility, get_engine
from metalog_jax.feasibility.analysis import FeasibilityReport
from tests.property import strategies
from tests.property.copula_helpers import FEW
from tests.property.monotonicity import (
    LOGIT_LOWER,
    LOGIT_UPPER,
    Verdict,
    monotonicity_verdicts,
)
from tests.property.strategies import EdgeZeroBatch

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


@functools.partial(jax.jit, static_argnames=("engine",))
def _batch_reports(engine, batch):
    """check_feasibility's report for each row of batch, compiled once per shape."""
    return jax.vmap(lambda a: check_feasibility(engine, a))(batch)


def _decrease_beyond_the_check(report):
    """Whether the report places a decrease outside the check's logit range.

    FR-001a (b) of the spec allows a rejection where the check decides feasible
    when the report puts the decrease where the check doesn't look: a failing
    tail verdict, or a root of M'' with a negative slope at a probability whose
    logit is beyond the check's range of -20 to 20.

    Args:
        report: One vector's FeasibilityReport, with NumPy leaves.

    Returns:
        bool: True if the report places the decrease beyond the check's range.
    """
    if not (report.tail_feasible_zero and report.tail_feasible_one):
        return True
    root_logits = logit(report.roots)  # NaN padding stays NaN and compares False
    beyond = (root_logits < LOGIT_LOWER) | (root_logits > LOGIT_UPPER)
    return bool(np.any(beyond & (report.slopes < 0)))


def _disagreement(verdict, report):
    """How the certificate's report contradicts the check's verdict, or None.

    Args:
        verdict: The monotonicity check's Verdict for one vector.
        report: The certificate's FeasibilityReport for it, with NumPy leaves.

    Returns:
        str | None: A description of the contradiction, or None if there is
            none. An undecided verdict never contradicts the certificate.
    """
    if verdict is Verdict.INFEASIBLE and report.feasible:
        return "false certificate: the certificate reports feasible"
    if (
        verdict is Verdict.FEASIBLE
        and not report.feasible
        and not _decrease_beyond_the_check(report)
    ):
        return "false rejection: the certificate reports infeasible"
    return None


def _describe(batch, row, verdict, report):
    """The failure text for one vector: enough to pin it with ``@example``."""
    fields = "\n".join(
        f"  {name}={np.asarray(getattr(report, name)).tolist()}"
        for name in FeasibilityReport.__dataclass_fields__
    )
    return (
        f"row {row}: num_terms={batch.num_terms}, term_order={batch.term_order!r}, "
        f"edge={batch.edge}, exact={batch.exact}\n"
        f"  coefficients={batch.coefficients[row].tolist()}\n"
        f"  check: {verdict}\n{fields}"
    )


def certificate_disagreements(batch):
    """Every vector of an edge-zero batch on which the certificate and check disagree.

    The certificate disagrees with the independent monotonicity check when it
    certifies a vector the check decides infeasible (FR-001), or rejects a
    vector the check decides feasible without placing the decrease beyond the
    check's range (FR-001a (b)). Vectors the check cannot decide are skipped.

    Args:
        batch: An EdgeZeroBatch from ``strategies.edge_zero_coefficients``.

    Returns:
        list[str]: One description per disagreeing vector, with its
            coefficients, settings, the check's verdict and the full report.
    """
    engine = get_engine(batch.num_terms, batch.term_order)
    reports = jax.tree.map(
        np.asarray, _batch_reports(engine, jnp.asarray(batch.coefficients))
    )
    verdicts = monotonicity_verdicts(batch.coefficients, order=batch.term_order)
    found = []
    for row, verdict in enumerate(verdicts):
        report = jax.tree.map(lambda leaf, row=row: leaf[row], reports)
        disagreement = _disagreement(verdict, report)
        if disagreement is not None:
            found.append(f"{disagreement}\n{_describe(batch, row, verdict, report)}")
    return found


class EdgeZeroCertificatePropertiesTest(parameterized.TestCase):
    """P-F1: at an edge zero the certificate agrees with the monotonicity check."""

    def assert_certificate_agrees(self, batch):
        """Fail with every vector of batch on which the two disagree."""
        found = certificate_disagreements(batch)
        if found:
            self.fail(
                f"{len(found)} of {len(batch.coefficients)} vectors disagree:\n\n"
                + "\n\n".join(found)
            )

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


if __name__ == "__main__":
    absltest.main()
