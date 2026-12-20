# Copyright: Travis Jefferies 2026
"""Regression tests: a metalog's density at a value, ``d``, is NaN at a NaN value.

``d(q)`` is ``pdf(cdf(q))`` inside the support and 0 where ``cdf(q)`` is 0 or 1.
At a NaN value ``cdf``, ``sf``, ``logsf`` and ``p`` returned NaN, but ``d``
returned 0.0, for every boundedness type: a NaN cumulative probability isn't
inside (0, 1), so ``d`` took the branch for a value outside the support. FR-040
asks for a density that is NaN exactly when a coordinate it reads is NaN, and
FR-008b for NaN derivatives there.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from jax.experimental import checkify

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogInputData,
    MetalogParameters,
    SPTMetalogParameters,
)
from metalog_jax.metalog import fit, fit_spt_metalog
from metalog_jax.utils import DEFAULT_Y

_NUM_TERMS = 5
_SAMPLE_SEED = 7
_SAMPLE_SIZE = 200
# The sample is lognormal, inside (0, 20) for this seed, so these bounds hold it
_LOWER_BOUND = 0.0
_UPPER_BOUND = 20.0
# A three-quantile metalog's 10th, 50th and 90th percentiles
_ALPHA = 0.1
_TRIPLET = (1.0, 1.6, 2.8)
# Probabilities of the finite values inside the support
_PROBABILITIES = (0.01, 0.5, 0.99)
# How far outside the support, or past a bound, the other finite values lie
_OUTSIDE = 1.0


@functools.cache
def _fitted(boundedness):
    """A Feasible fit of the fixed sample with the given boundedness."""
    rng = np.random.default_rng(_SAMPLE_SEED)
    sample = jnp.asarray(rng.lognormal(sigma=0.5, size=_SAMPLE_SIZE))
    data = MetalogInputData.from_values(sample, DEFAULT_Y, precomputed_quantiles=False)
    params = MetalogParameters(
        boundedness=boundedness,
        method=MetalogFitMethod.Feasible,
        lower_bound=_LOWER_BOUND,
        upper_bound=_UPPER_BOUND,
        num_terms=_NUM_TERMS,
    )
    return fit(data, params)


@functools.cache
def _three_quantile(boundedness):
    """A three-quantile metalog of the fixed triplet."""
    params = SPTMetalogParameters(
        boundedness=boundedness,
        alpha=_ALPHA,
        lower_bound=_LOWER_BOUND,
        upper_bound=_UPPER_BOUND,
    )
    return fit_spt_metalog(jnp.asarray(_TRIPLET), params, precomputed_quantiles=True)


# (test name, a function that builds the metalog)
_CASES = [
    (f"{boundedness.name.lower()}_{kind}", functools.partial(build, boundedness))
    for boundedness in MetalogBoundedness
    for kind, build in (("fitted", _fitted), ("three_quantile", _three_quantile))
]


def _values(m):
    """A batch with NaN among finite values in and out of the support, and +-inf.

    Returns:
        tuple[jax.Array, jax.Array, np.ndarray]: The values; the same with
        each NaN replaced by the median; and which values are NaN.
    """
    inside = np.asarray(m.ppf(jnp.asarray(_PROBABILITIES)))
    lower, upper = float(m.lower_bound), float(m.upper_bound)
    others = [lower, upper, lower - _OUTSIDE, upper + _OUTSIDE, -np.inf, np.inf]
    values = np.concatenate([[np.nan], inside, others, [np.nan]])
    nan = np.isnan(values)
    filled = np.where(nan, float(m.ppf(jnp.asarray(0.5))), values)
    return jnp.asarray(values), jnp.asarray(filled), nan


def _compiled(density):
    """Compile density with jax.jit, raising what the library's checks find."""
    checked = checkify.checkify(jax.jit(density))

    def run(values):
        error, result = checked(values)
        error.throw()
        return result

    return run


class MetalogDensityAtNaNTest(parameterized.TestCase):
    """Regression test: d is NaN at a NaN value, and unchanged elsewhere."""

    @parameterized.named_parameters(*_CASES)
    def test_density_at_nan_alone_is_nan(self, build):
        """The density at a NaN value alone is NaN (FR-040); it was 0.0."""
        self.assertTrue(np.isnan(build().d(jnp.nan)))

    @parameterized.named_parameters(*_CASES)
    def test_density_in_a_batch_is_nan_exactly_at_nan(self, build):
        """In a batch, d is NaN at each NaN value and nowhere else (FR-040).

        Each other entry has the bits it has when the NaN values are replaced
        by finite ones, so a NaN reaches no other value. Evaluated as it is,
        under jax.jit and under jax.vmap.
        """
        m = build()
        values, filled, nan = _values(m)
        for how, density in (
            ("as it is", m.d),
            ("under jax.jit", _compiled(m.d)),
            ("under jax.vmap", jax.vmap(m.d)),
        ):
            batch = np.asarray(density(values))
            np.testing.assert_array_equal(np.isnan(batch), nan, err_msg=how)
            without = np.asarray(density(filled))
            np.testing.assert_array_equal(batch[~nan], without[~nan], err_msg=how)

    @parameterized.named_parameters(*_CASES)
    def test_derivatives_of_density_at_nan_are_nan(self, build):
        """The derivatives of d at NaN are NaN, in both modes (FR-008b)."""
        m = build()

        def in_coefficients(a):
            return m.replace(a=a).d(jnp.nan)

        derivatives = {
            "reverse, in the value": jax.grad(m.d)(jnp.nan),
            "forward, in the value": jax.jvp(m.d, (jnp.nan,), (1.0,))[1],
            "reverse, in the coefficients": jax.jacrev(in_coefficients)(m.a),
            "forward, in the coefficients": jax.jacfwd(in_coefficients)(m.a),
        }
        for what, derivative in derivatives.items():
            self.assertTrue(np.all(np.isnan(derivative)), msg=what)


if __name__ == "__main__":
    absltest.main()
