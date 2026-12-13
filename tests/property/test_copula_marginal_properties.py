# Copyright: Travis Jefferies 2026
"""Property-based tests of the metalog copulas: samples follow their marginals.

Their checks depend on each column's support, so these draw every column's
boundedness and fit method:

- each column of joint samples follows its metalog marginal (Kolmogorov-Smirnov);
- conditional samples satisfy their conditions and their marginals' supports
  (SC-004, FR-021).

copula_helpers.py describes the datasets, conditions, fits and shared settings.
"""

import jax.numpy as jnp
import numpy as np
from absl.testing import absltest
from hypothesis import given
from hypothesis import strategies as st
from scipy import stats

from metalog_jax.copula.enums import ConditionMode
from tests.property import strategies
from tests.property.copula_helpers import (
    _KS_ALPHA,
    _NUM_DRAWS,
    _SAMPLE_SEED,
    FEW,
    _BoundedCompileCacheTestCase,
    _condition,
    _condition_arrays,
    _fit_dataset,
    _rv_params,
)

# One fit method per column, drawn for the largest dimension and cut to d
_METHODS = st.lists(
    st.sampled_from(strategies.FIT_METHODS),
    min_size=max(strategies.COPULA_DIMS),
    max_size=max(strategies.COPULA_DIMS),
)


def _inside_support(column, marginal):
    """Whether every value is finite and inside the marginal's closed support.

    The support is checked closed: near a nonzero bound such as 1 a value can
    round onto the bound (research.md R20), as in the unit sampling tests.

    Args:
        column: The samples of one variable.
        marginal: The variable's fitted marginal.

    Returns:
        bool: True if every value is finite and inside the support.
    """
    inside = np.isfinite(column)
    if strategies.uses_lower(marginal.boundedness):
        inside &= column >= float(marginal.lower_bound)
    if strategies.uses_upper(marginal.boundedness):
        inside &= column <= float(marginal.upper_bound)
    return bool(np.all(inside))


class MarginalLawsTest(_BoundedCompileCacheTestCase):
    """Samples follow each drawn mix of marginals and their supports (SC-004).

    Their checks depend on each column's boundedness, so these draw every
    column's settings and clear JAX's caches every few examples.
    """

    @FEW
    @given(
        dataset=strategies.copula_datasets(),
        methods=_METHODS,
        family=strategies.copula_families(),
    )
    def test_joint_samples_follow_their_marginals(self, dataset, methods, family):
        """Each rvs column passes a KS test against its fitted marginal's cdf."""
        model = _fit_dataset(dataset, methods, family)
        samples = np.asarray(model.rvs(_rv_params(_SAMPLE_SEED)))
        self.assertEqual(samples.shape, (_NUM_DRAWS, len(dataset.boundedness)))
        for j, (column, marginal) in enumerate(
            zip(samples.T, model.marginals, strict=True)
        ):
            pvalue = stats.kstest(
                column, lambda x, m=marginal: np.asarray(m.cdf(jnp.asarray(x)))
            ).pvalue
            self.assertGreater(pvalue, _KS_ALPHA, msg=f"column {j}")

    @FEW
    @given(
        dataset=strategies.copula_datasets(),
        methods=_METHODS,
        family=strategies.copula_families(),
        data=st.data(),
    )
    def test_conditional_samples_satisfy_their_conditions(
        self, dataset, methods, family, data
    ):
        """EQUAL columns repeat, INTERVAL columns lie in (lower, upper] (SC-004)."""
        model = _fit_dataset(dataset, methods, family)
        dim = len(dataset.boundedness)
        condition = data.draw(
            strategies.copula_conditions(
                dim, strategies.FAMILY_CONDITION_MODES[family]
            ),
            label="condition",
        )
        modes, lower, upper = _condition_arrays(model, condition)
        scenario = _condition(model, modes, lower, upper)
        samples = np.asarray(scenario.rvs(_rv_params(_SAMPLE_SEED)))
        self.assertEqual(samples.shape, (_NUM_DRAWS, dim))
        for j, marginal in enumerate(model.marginals):
            column = samples[:, j]
            message = f"column {j}, {condition.modes[j].name}"
            self.assertTrue(_inside_support(column, marginal), msg=message)
            if condition.modes[j] == ConditionMode.EQUAL:
                np.testing.assert_array_equal(
                    column, np.full(_NUM_DRAWS, lower[j]), err_msg=message
                )
            elif condition.modes[j] == ConditionMode.INTERVAL:
                self.assertTrue(np.all(column > lower[j]), msg=message)
                self.assertTrue(np.all(column <= upper[j]), msg=message)


if __name__ == "__main__":
    absltest.main()
