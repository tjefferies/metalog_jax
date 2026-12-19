"""The certificate against the independent monotonicity check at 20 and 30 terms.

This is the local validation run of SC-001 at 20 and 30 terms (spec.md; research.md,
R1): on coefficient vectors whose scale polynomial is zero at an edge, the
certificate never passes a metalog the check decides infeasible, and passes every
metalog the check decides feasible unless its report places the decrease outside
the check's range (FR-001, FR-001a (b)). It is property P-F1 at the two highest
term counts, which compile too slowly for continuous integration. Run it with::

    uv run pytest tests/validation --release-validation -q
"""
# Copyright: Travis Jefferies 2026

import itertools
import operator
import sys
from functools import partial
from typing import Final

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from absl.testing import absltest
from hypothesis import HealthCheck, example, given, settings
from scipy.special import logit

from metalog_jax.feasibility import (
    FeasibilityReport,
    TermOrder,
    check_feasibility,
    get_engine,
)
from tests.property.monotonicity import LOGIT_UPPER, Verdict, monotonicity_verdicts
from tests.property.strategies import (
    EDGE_ZERO_BATCH_SIZE,
    EDGE_ZERO_NUMERATOR_MAX,
    TERM_ORDERS,
    EdgeZeroBatch,
    edge_zero_coefficients,
    force_edge_zero,
    logit_powers,
)

pytestmark = pytest.mark.release_validation

# Batches per term count: the default profile's 50, which with 40 vectors a batch
# gives SC-001's 2,000 vectors. Hypothesis loads no profile in this folder, so the
# settings are explicit: reproducible, and with no deadline because the first batch
# of each term order compiles the certificate (about 5 seconds at 30 terms).
CHECKED = settings(
    max_examples=50,
    derandomize=True,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
# Seed of the generator behind the pinned batches, one for each edge, term order
# and exactness, which the drawn batches may not all reach
PINNED_SEED: Final = 20261219
EDGES: Final = (0, 1)


def pinned_batch(
    num_terms: int, order: TermOrder, edge: int, *, exact: bool
) -> EdgeZeroBatch:
    """Build one batch the way edge_zero_coefficients() draws one, from a fixed seed.

    Args:
        num_terms: Number of terms k.
        order: The term order.
        edge: The probability, 0 or 1, at which the scale polynomial is zero.
        exact: Whether it is exactly zero there, else zero to within one rounding
            step of each vector's size.

    Returns:
        The batch.
    """
    rng = np.random.default_rng(PINNED_SEED)
    shape = (EDGE_ZERO_BATCH_SIZE, num_terms)
    numerators = rng.integers(
        -EDGE_ZERO_NUMERATOR_MAX, EDGE_ZERO_NUMERATOR_MAX, size=shape, endpoint=True
    )
    # A nonzero coefficient of (y - 0.5) logit(y) keeps s from vanishing everywhere
    positions = logit_powers(num_terms, order)
    magnitude = rng.integers(1, EDGE_ZERO_NUMERATOR_MAX, size=shape[0], endpoint=True)
    numerators[:, positions[1]] = magnitude * rng.choice((-1, 1), size=shape[0])
    a = force_edge_zero(numerators, order, edge)
    if not exact:
        a[:, positions[0]] += np.spacing(np.max(np.abs(a), axis=1))
    return EdgeZeroBatch(
        coefficients=a, num_terms=num_terms, term_order=order, edge=edge, exact=exact
    )


def with_every_combination(num_terms: int):
    """Pin one batch for each edge, term order and exactness with ``@example``.

    Args:
        num_terms: Number of terms k of the pinned batches.

    Returns:
        A decorator that adds the eight examples to a test of ``batch``.
    """

    def decorate(test):
        for order, edge, exact in itertools.product(TERM_ORDERS, EDGES, (True, False)):
            batch = pinned_batch(num_terms, order, edge, exact=exact)
            test = example(batch=batch)(test)
        return test

    return decorate


def decrease_outside_the_check(report: FeasibilityReport) -> bool:
    """Whether the report places a decrease beyond the check's logits of +-20.

    FR-001a (b): a failing tail verdict, or a root of M'' at a probability whose
    logit is beyond +-20, which the check's grid does not reach.

    Args:
        report: The certificate's report for one vector.

    Returns:
        True when the certificate may reject a vector the check decides feasible.
    """
    tails = bool(report.tail_feasible_zero) and bool(report.tail_feasible_one)
    # NaN pads the roots; abs(logit(NaN)) > 20 is False
    root_logits = logit(np.asarray(report.roots))
    return not tails or bool(np.any(np.abs(root_logits) > LOGIT_UPPER))


def mismatch(
    batch: EdgeZeroBatch, row: int, verdict: Verdict, report: FeasibilityReport
) -> str | None:
    """Describe where the certificate disagrees with the check, if it does.

    Args:
        batch: The batch the vector comes from.
        row: The vector's row in the batch.
        verdict: The check's verdict for the vector.
        report: The certificate's report for the vector.

    Returns:
        A description with the coefficients, k, order, edge, exactness, verdict
        and report, or None when the two agree as P-F1 requires.
    """
    feasible = bool(report.feasible)
    if verdict is Verdict.INFEASIBLE and feasible:
        kind = "false certificate"
    elif verdict is Verdict.FEASIBLE and not feasible:
        if decrease_outside_the_check(report):
            return None
        kind = "false rejection"
    else:
        return None
    coefficients = np.array2string(
        batch.coefficients[row],
        precision=17,
        separator=", ",
        max_line_width=sys.maxsize,
    )
    return (
        f"{kind}: a={coefficients} k={batch.num_terms} order={batch.term_order.name} "
        f"edge={batch.edge} exact={batch.exact} verdict={verdict.name} "
        f"report={report}"
    )


class CertificateAtHighTermCountsTest(absltest.TestCase):
    """P-F1 at 20 and 30 terms: the certificate agrees with the check where it decides."""

    def assert_agrees_with_the_check(self, batch: EdgeZeroBatch) -> None:
        """Fail with every vector of the batch where the certificate disagrees.

        Args:
            batch: Vectors with an edge zero.
        """
        engine = get_engine(batch.num_terms, batch.term_order)
        reports = jax.vmap(partial(check_feasibility, engine))(
            jnp.asarray(batch.coefficients)
        )
        verdicts = monotonicity_verdicts(batch.coefficients, order=batch.term_order)
        found = [
            mismatch(
                batch, row, verdict, jax.tree.map(operator.itemgetter(row), reports)
            )
            for row, verdict in enumerate(verdicts)
        ]
        failures = [description for description in found if description is not None]
        if failures:
            self.fail("\n".join(failures))

    @CHECKED
    @with_every_combination(20)
    @given(batch=edge_zero_coefficients((20,)))
    def test_twenty_terms(self, batch):
        """At 20 terms, no false certificate and no false rejection."""
        self.assert_agrees_with_the_check(batch)

    @CHECKED
    @with_every_combination(30)
    @given(batch=edge_zero_coefficients((30,)))
    def test_thirty_terms(self, batch):
        """At 30 terms, no false certificate and no false rejection."""
        self.assert_agrees_with_the_check(batch)


if __name__ == "__main__":
    absltest.main()
