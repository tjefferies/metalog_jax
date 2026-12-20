# Copyright: Travis Jefferies 2026
"""Regression tests: a metalog's density at a value, ``d``, far in a tail.

``d(q)`` is ``pdf(cdf(q))`` where ``cdf(q)`` is inside (0, 1). Far in an
unbounded tail the cumulative probability can still be inside (0, 1) where the
density at it underflows to 0: in the lower tail of an unbounded metalog whose
scale exceeds about 1.8e4, the quantile function's slope a / y overflows; in the
lower tail of a strictly upper-bounded metalog, or the upper tail of a strictly
lower-bounded one, the slope of the back-transform underflows. ``pdf`` rejects
a density that isn't positive as the sign of an infeasible fit, so ``d`` raised
checkify's JaxRuntimeError there, for a feasible metalog. FR-040 asks that no
density query raise for any float value (P-X1).
"""

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from jax.experimental import checkify

from metalog_jax.base import MetalogBoundedness, SPTMetalogParameters
from metalog_jax.metalog import SPTMetalog, fit_spt_metalog

# A three-quantile metalog's 10th, 50th and 90th percentiles
_ALPHA = 0.1
_LARGEST = float(np.finfo(np.float64).max)
# Values far in each tail: past every bound the metalogs below have, so each is
# outside a bounded side of the support and far in an unbounded one
_FAR = (-_LARGEST, -1e300, -1e100, 1e100, 1e300, _LARGEST)

# For each boundedness type, a three-quantile metalog whose density underflows
# far in each unbounded tail it has, with its triplet and bounds. The unbounded
# metalog's scale, 4.1e5, makes its density underflow in its lower tail only,
# since a / y overflows near y = 0 and a / (1 - y) can't near y = 1. The
# strictly bounded ones have a scale of 21 on the log scale of the distance to
# their bound. The bounded metalog has no unbounded tail and is a control.
_TAILS = {
    MetalogBoundedness.UNBOUNDED: ((1e6, 1.6e6, 2.8e6), 0.0, 0.0),
    MetalogBoundedness.STRICTLY_LOWER_BOUND: ((1e-20, 1.0, 1e20), 0.0, 0.0),
    MetalogBoundedness.STRICTLY_UPPER_BOUND: ((-1e20, -1.0, -1e-20), 0.0, 0.0),
    MetalogBoundedness.BOUNDED: ((1e-20, 0.5, 1 - 1e-16), 0.0, 1.0),
}

# A three-quantile metalog drawn by the nightly profile of the derivative
# properties: d(-1e300) raised where cdf(-1e300) is 2e-151
_DRAWN = SPTMetalog(
    metalog_params=SPTMetalogParameters(
        boundedness=MetalogBoundedness.STRICTLY_UPPER_BOUND,
        alpha=0.43,
        lower_bound=0.0,
        upper_bound=1.0,
    ),
    a=jnp.asarray([1.36871484, 5.32195802, 6.65422953]),
)


def _three_quantile(boundedness):
    """The three-quantile metalog of _TAILS for the boundedness type."""
    triplet, lower_bound, upper_bound = _TAILS[boundedness]
    params = SPTMetalogParameters(
        boundedness=boundedness,
        alpha=_ALPHA,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
    )
    return fit_spt_metalog(jnp.asarray(triplet), params, precomputed_quantiles=True)


# (test name, a function that builds the metalog)
_CASES = [
    *(
        (boundedness.name.lower(), lambda b=boundedness: _three_quantile(b))
        for boundedness in MetalogBoundedness
    ),
    ("drawn_strictly_upper_bound", lambda: _DRAWN),
]


def _compiled(density):
    """Compile density with jax.jit, raising what the library's checks find."""
    checked = checkify.checkify(jax.jit(density))

    def run(values):
        error, result = checked(values)
        error.throw()
        return result

    return run


def _assert_densities(densities, what):
    """Assert each density is finite and not negative."""
    densities = np.asarray(densities)
    if not np.all(np.isfinite(densities) & (densities >= 0)):
        raise AssertionError(f"{what}: {densities}")


class MetalogDensityFarInATailTest(parameterized.TestCase):
    """Regression test: d doesn't raise far in a tail, and is unchanged elsewhere."""

    @parameterized.named_parameters(*_CASES)
    def test_density_far_in_a_tail_alone_does_not_raise(self, build):
        """The density d at each far value alone is finite, not an error (FR-040)."""
        m = build()
        for value in _FAR:
            _assert_densities(m.d(jnp.asarray(value)), f"d({value})")

    @parameterized.named_parameters(*_CASES)
    def test_density_in_a_batch_is_the_density_alone(self, build):
        """In a batch with the median, each far value's d is the one it has alone.

        Evaluated as it is, under jax.jit and under jax.vmap, with the same
        bits as each value alone (FR-045).
        """
        m = build()
        values = jnp.asarray([*_FAR, float(m.ppf(jnp.asarray(0.5)))])
        alone = np.array([m.d(value) for value in values])
        _assert_densities(alone, "alone")
        for how, density in (
            ("as it is", m.d),
            ("under jax.jit", _compiled(m.d)),
            ("under jax.vmap", jax.vmap(m.d)),
        ):
            np.testing.assert_array_equal(density(values), alone, err_msg=how)


if __name__ == "__main__":
    absltest.main()
