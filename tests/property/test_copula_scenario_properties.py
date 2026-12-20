# Copyright: Travis Jefferies 2026
"""Property-based tests of conditioned scenarios: P-S10.

- P-S10: a scenario's quantile follows FR-016's one rule in both families. A
  free column is NaN at a probability below 0, above 1 or NaN, and the end of
  its range at exactly 0 or 1; an exact-value column is its value at any
  probability.

copula_helpers.py describes the datasets, conditions, fits and shared settings.
"""

import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from hypothesis import given
from hypothesis import strategies as st

from metalog_jax.copula.enums import ConditionMode
from tests.property import strategies
from tests.property.copula_helpers import (
    _FIXED_METHODS,
    _FIXED_NUM_ROWS,
    FEW,
    _condition,
    _condition_arrays,
    _fit_dataset,
)
from tests.unit.copula.test_quantile_range import range_ends

# P-S10's fixed marginal mixes: the four boundedness types at dimension 4, and
# two pairs that cover them again at dimension 2, so the functions compile
# once per mix, family and term order.
_RANGE_MIXES = (
    strategies.BOUNDEDNESS,
    strategies.BOUNDEDNESS[:2],
    strategies.BOUNDEDNESS[2:],
)
_RANGE_DATASETS = st.sampled_from(_RANGE_MIXES).flatmap(
    lambda mix: strategies.copula_datasets(num_rows=_FIXED_NUM_ROWS, boundedness=mix)
)

# Rows of probabilities per example; one count bounds compilation
_NUM_RANGE_ROWS = 16

# The probabilities FR-016 rules on: outside [0, 1], infinities and NaN
# included, and exactly 0 and 1
_RANGE_PROBABILITIES = st.one_of(
    st.floats(max_value=0.0, exclude_max=True),
    st.floats(min_value=1.0, exclude_min=True),
    st.just(float("nan")),
    st.sampled_from((0.0, 1.0)),
)


def _expected_quantiles(scenario, p):
    """FR-016's quantiles at the (m, d) probabilities p.

    XLA reads a subnormal number as 0 (it flushes subnormals to zero), so to
    the library a subnormal probability, negative or not, is exactly 0.

    Args:
        scenario: The conditioned scenario.
        p: (m, d) probabilities, each outside (0, 1).

    Returns:
        np.ndarray: (m, d): an EQUAL column's value; otherwise the range's
        lower end at 0, its upper end at 1, and NaN elsewhere.
    """
    p = np.where(np.abs(p) < np.finfo(np.float64).tiny, 0.0, p)
    lower, upper = range_ends(scenario)
    expected = np.where(p == 0.0, lower, np.where(p == 1.0, upper, np.nan))
    equal = np.asarray(scenario.modes) == ConditionMode.EQUAL.value
    return np.where(equal, np.asarray(scenario.lower), expected)


class ScenarioQuantileRangeTest(parameterized.TestCase):
    """P-S10: a scenario's quantile outside (0, 1) follows one rule."""

    @FEW
    @given(dataset=_RANGE_DATASETS, family=strategies.copula_families(), data=st.data())
    def test_quantile_outside_the_open_interval_follows_one_rule(
        self, dataset, family, data
    ):
        """NaN outside [0, 1], the range's ends at 0 and 1, EQUAL its value."""
        model = _fit_dataset(dataset, _FIXED_METHODS, family)
        dim = len(dataset.boundedness)
        condition = data.draw(
            strategies.copula_conditions(
                dim, strategies.FAMILY_CONDITION_MODES[family]
            ),
            label="condition",
        )
        scenario = _condition(model, *_condition_arrays(model, condition))
        p = np.array(
            data.draw(
                st.lists(
                    _RANGE_PROBABILITIES,
                    min_size=_NUM_RANGE_ROWS * dim,
                    max_size=_NUM_RANGE_ROWS * dim,
                ),
                label="p",
            )
        ).reshape(_NUM_RANGE_ROWS, dim)
        np.testing.assert_array_equal(
            np.asarray(scenario.ppf(jnp.asarray(p))),
            _expected_quantiles(scenario, p),
        )


if __name__ == "__main__":
    absltest.main()
