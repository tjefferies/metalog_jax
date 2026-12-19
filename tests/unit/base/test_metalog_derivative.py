# Copyright: Travis Jefferies 2026
"""Regression tests: derivatives through a metalog's cumulative probability (D3).

``cdf`` inverts the quantile function by bisection, a loop of ``jnp.where`` on
comparisons, so JAX differentiates it to zero: ``jax.grad`` of ``cdf`` returned 0
in the value and in the coefficients. The density at a value, ``d(x) =
pdf(cdf(x))``, differentiated only the outer ``pdf`` and missed how ``cdf(x)``
moves with the coefficients, so its gradient in the coefficients was partly wrong.
Neither raised. Each test runs a fitted metalog of every boundedness type in both
term orders, and a three-quantile metalog of every boundedness type.

The oracles are the density (FR-007) and central differences of the functions
themselves, with the step and tolerances of SC-006 (spec research R12).
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogInputData,
    MetalogParameters,
    SPTMetalogParameters,
)
from metalog_jax.feasibility import TermOrder
from metalog_jax.metalog import fit, fit_spt_metalog
from metalog_jax.utils import DEFAULT_Y

# Seven terms, the fewest for which the two term orders span different functions
_NUM_TERMS = 7
_SAMPLE_SEED = 3
_SAMPLE_SIZE = 200
# The sample is lognormal, inside (0, 20) for this seed, so these bounds hold it
_LOWER_BOUND = 0.0
_UPPER_BOUND = 20.0
# A three-quantile metalog's 10th, 50th and 90th percentiles
_ALPHA = 0.1
_TRIPLET = (1.0, 1.6, 2.8)
# Probabilities of the points, inside [0.001, 0.999] as SC-006 requires
_PROBABILITIES = (0.05, 0.25, 0.5, 0.75, 0.95)

# SC-006: d cdf/dx equals the density to a relative 1e-9
_DENSITY_RTOL = 1e-9
# SC-006 and research R12: central differences with step 1e-6 match a first
# derivative a when |a - f| <= 1e-5 max(|a|, |f|) + 1e-8
_STEP = 1e-6
_RELATIVE = 1e-5
_ABSOLUTE = 1e-8


@functools.cache
def _fitted(boundedness, term_order):
    """A Feasible fit of the fixed sample with the given boundedness and order."""
    rng = np.random.default_rng(_SAMPLE_SEED)
    sample = jnp.asarray(rng.lognormal(sigma=0.5, size=_SAMPLE_SIZE))
    data = MetalogInputData.from_values(sample, DEFAULT_Y, precomputed_quantiles=False)
    params = MetalogParameters(
        boundedness=boundedness,
        method=MetalogFitMethod.Feasible,
        lower_bound=_LOWER_BOUND,
        upper_bound=_UPPER_BOUND,
        num_terms=_NUM_TERMS,
        term_order=term_order,
    )
    return fit(data, params)


@functools.cache
def _three_quantile(boundedness):
    """A three-quantile metalog of the fixed triplet; it has no term order."""
    params = SPTMetalogParameters(
        boundedness=boundedness,
        alpha=_ALPHA,
        lower_bound=_LOWER_BOUND,
        upper_bound=_UPPER_BOUND,
    )
    return fit_spt_metalog(jnp.asarray(_TRIPLET), params, precomputed_quantiles=True)


# (test name, a function that builds the metalog)
_CASES = [
    (
        f"{boundedness.name.lower()}_{order.name.lower()}",
        functools.partial(_fitted, boundedness, order),
    )
    for boundedness in MetalogBoundedness
    for order in TermOrder
] + [
    (
        f"{boundedness.name.lower()}_three_quantile",
        functools.partial(_three_quantile, boundedness),
    )
    for boundedness in MetalogBoundedness
]


def _coefficient_differences(function, a):
    """Central differences of function(a) in each coefficient, as the last axis."""
    columns = []
    for i in range(a.shape[0]):
        step = jnp.zeros_like(a).at[i].set(_STEP)
        columns.append((function(a + step) - function(a - step)) / (2 * _STEP))
    return np.stack(columns, axis=-1)


def _assert_matches_differences(automatic, differences):
    """Assert |a - f| <= 1e-5 max(|a|, |f|) + 1e-8 everywhere (SC-006)."""
    automatic, differences = np.asarray(automatic), np.asarray(differences)
    gap = np.abs(automatic - differences)
    bound = _RELATIVE * np.maximum(np.abs(automatic), np.abs(differences)) + _ABSOLUTE
    # Written so that a NaN on either side fails
    if not np.all(gap <= bound):
        raise AssertionError(
            f"automatic derivatives\n{automatic}\ndon't match central "
            f"differences\n{differences}"
        )


class MetalogCdfDerivativeTest(parameterized.TestCase):
    """Regression test: derivatives through cdf are the density and differences."""

    @parameterized.named_parameters(*_CASES)
    def test_derivative_of_cdf_in_the_value_is_the_density(self, build):
        """jax.grad of cdf in the value is the density there (FR-007).

        It was 0, because cdf's bisection has no derivative.
        """
        m = build()
        values = m.ppf(jnp.asarray(_PROBABILITIES))
        slopes = np.array([jax.grad(m.cdf)(value) for value in values])
        np.testing.assert_allclose(slopes, m.d(values), rtol=_DENSITY_RTOL)

    @parameterized.named_parameters(*_CASES)
    def test_derivative_of_cdf_in_the_coefficients_matches_differences(self, build):
        """jax.grad of cdf in the coefficients matches central differences.

        It was 0 for every coefficient (FR-007).
        """
        m = build()
        values = m.ppf(jnp.asarray(_PROBABILITIES))

        def cdf(a):
            return m.replace(a=a).cdf(values)

        _assert_matches_differences(
            jax.jacrev(cdf)(m.a), _coefficient_differences(cdf, m.a)
        )

    @parameterized.named_parameters(*_CASES)
    def test_derivative_of_density_in_the_coefficients_matches_differences(self, build):
        """jax.grad of the density at a value in the coefficients matches differences.

        It was partly wrong: it left out how cdf(x) moves with the coefficients
        (FR-008).
        """
        m = build()
        values = m.ppf(jnp.asarray(_PROBABILITIES))

        def density(a):
            return m.replace(a=a).d(values)

        _assert_matches_differences(
            jax.jacrev(density)(m.a), _coefficient_differences(density, m.a)
        )


if __name__ == "__main__":
    absltest.main()
