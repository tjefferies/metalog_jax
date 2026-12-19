"""The certificate against the independent monotonicity check at 20 and 30 terms.

This is the local validation run of SC-001 at 20 and 30 terms (spec.md; research.md,
R1): on coefficient vectors whose scale polynomial is zero at an edge, the
certificate never passes a metalog the check decides infeasible, and passes every
metalog the check decides feasible unless its report places the decrease outside
the check's range (FR-001, FR-001a (b)). It is property P-F1 at the two highest
term counts, which compile too slowly for continuous integration, and it compares
the two as tests/property/certificate_agreement.py does for every P-F1 test. Run
it with::

    uv run pytest tests/validation --release-validation -q
"""
# Copyright: Travis Jefferies 2026

import itertools
from typing import Final

import numpy as np
import pytest
from absl.testing import absltest
from hypothesis import HealthCheck, example, given, settings

from metalog_jax.feasibility import TermOrder
from tests.property.certificate_agreement import agreement_failure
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


class CertificateAtHighTermCountsTest(absltest.TestCase):
    """P-F1 at 20 and 30 terms: the certificate agrees with the check where it decides."""

    def assert_agrees_with_the_check(self, batch: EdgeZeroBatch) -> None:
        """Fail with every vector of the batch where the certificate disagrees.

        Args:
            batch: Vectors with an edge zero.
        """
        failure = agreement_failure(batch)
        if failure is not None:
            self.fail(failure)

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
