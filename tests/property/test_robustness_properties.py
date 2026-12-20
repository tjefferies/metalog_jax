# Copyright: Travis Jefferies 2026
"""Property-based tests of robustness: P-X2.

- P-X2: a joint model's or a scenario's log density, density or cumulative
  probability is NaN exactly when a coordinate it reads is NaN, and every
  other cumulative probability lies in [0, 1] (FR-040). A joint result reads
  every coordinate; a scenario's log density and density read every column but
  the exact-value ones; and its per-variable cumulative probability reads its
  own column only.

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

# P-X2's fixed marginal mixes: the four boundedness types at dimension 4, and
# two pairs that cover them again at dimension 2, so the functions compile
# once per mix, family and term order.
_NAN_MIXES = (
    strategies.BOUNDEDNESS,
    strategies.BOUNDEDNESS[:2],
    strategies.BOUNDEDNESS[2:],
)
_NAN_DATASETS = st.sampled_from(_NAN_MIXES).flatmap(
    lambda mix: strategies.copula_datasets(num_rows=_FIXED_NUM_ROWS, boundedness=mix)
)

# Query rows per example; one count bounds compilation
_NUM_QUERY_ROWS = 16

# The floating-point values FR-040 names, drawn often so that each meets the
# others in one row: NaN, the infinities, the largest finite and the smallest
# subnormal numbers, and 0
_LARGEST = float(np.finfo(np.float64).max)
_SUBNORMAL = float(np.finfo(np.float64).smallest_subnormal)
_SPECIAL_VALUES = (
    float("nan"),
    float("inf"),
    -float("inf"),
    _LARGEST,
    -_LARGEST,
    _SUBNORMAL,
    -_SUBNORMAL,
    0.0,
)
# Copula-scale levels of the points inside every support, mapped onto each
# variable's scale by its marginal
_INTERIOR_LEVELS = (0.1, 0.3, 0.5, 0.7, 0.9)

# A query entry is (is_level, value): a copula-scale level to map, or a float
# used as it is, on the variables' scale or the copula scale alike
_QUERY_ENTRIES = st.one_of(
    st.floats().map(lambda value: (False, value)),
    st.sampled_from(_SPECIAL_VALUES).map(lambda value: (False, value)),
    st.sampled_from(_INTERIOR_LEVELS).map(lambda level: (True, level)),
)


def _queries(entries, model, dim):
    """The (m, d) queries on the variables' scale and on the copula scale.

    Args:
        entries: m * d (is_level, value) pairs, row by row.
        model: The fitted model whose marginals map the levels.
        dim: The number of variables d.

    Returns:
        tuple[np.ndarray, np.ndarray]: The values, with each level mapped by
        its column's marginal, and the uniforms, with each level as it is.
    """
    is_level = np.array([level for level, _ in entries]).reshape(-1, dim)
    raw = np.array([value for _, value in entries]).reshape(-1, dim)
    mapped = np.column_stack(
        [
            np.asarray(
                marginal.ppf(jnp.asarray(np.where(is_level[:, j], raw[:, j], 0.5)))
            )
            for j, marginal in enumerate(model.marginals)
        ]
    )
    return np.where(is_level, mapped, raw), raw


def _assert_nan_exactly_where_read(results, read_nan):
    """Each result is NaN exactly where read_nan is, and no cdf leaves [0, 1].

    Args:
        results: (name, values) pairs; a name ending in "cdf" is a cumulative
            probability.
        read_nan: Whether a coordinate each result reads is NaN, keyed by name.
    """
    for name, values in results:
        values = np.asarray(values)
        np.testing.assert_array_equal(np.isnan(values), read_nan[name], err_msg=name)
        if name.endswith("cdf"):
            probabilities = values[~np.isnan(values)]
            outside = probabilities[(probabilities < 0.0) | (probabilities > 1.0)]
            np.testing.assert_array_equal(outside, [], err_msg=f"{name} outside [0, 1]")


class NanCoordinateTest(parameterized.TestCase):
    """P-X2: a NaN reaches exactly the results that read it."""

    @FEW
    @given(dataset=_NAN_DATASETS, family=strategies.copula_families(), data=st.data())
    def test_result_is_nan_exactly_where_a_read_coordinate_is_nan(
        self, dataset, family, data
    ):
        """Joint and scenario results are NaN exactly where they read a NaN."""
        model = _fit_dataset(dataset, _FIXED_METHODS, family)
        dim = len(dataset.boundedness)
        size = _NUM_QUERY_ROWS * dim
        entries = data.draw(
            st.lists(_QUERY_ENTRIES, min_size=size, max_size=size), label="query"
        )
        x, u = _queries(entries, model, dim)
        condition = data.draw(
            strategies.copula_conditions(
                dim, strategies.FAMILY_CONDITION_MODES[family]
            ),
            label="condition",
        )
        scenario = _condition(model, *_condition_arrays(model, condition))
        any_nan = np.isnan(x).any(axis=-1)
        any_uniform_nan = np.isnan(u).any(axis=-1)
        read = np.asarray(scenario.modes) != ConditionMode.EQUAL.value
        scenario_nan = (np.isnan(x) & read).any(axis=-1)
        x, u = jnp.asarray(x), jnp.asarray(u)
        _assert_nan_exactly_where_read(
            (
                ("logpdf", model.logpdf(x)),
                ("pdf", model.pdf(x)),
                ("cdf", model.cdf(x)),
                ("copula_logpdf", model.copula_logpdf(u)),
                ("copula_pdf", model.copula_pdf(u)),
                ("copula_cdf", model.copula_cdf(u)),
                ("scenario_logpdf", scenario.logpdf(x)),
                ("scenario_pdf", scenario.pdf(x)),
                ("scenario_cdf", scenario.cdf(x)),
            ),
            {
                "logpdf": any_nan,
                "pdf": any_nan,
                "cdf": any_nan,
                "copula_logpdf": any_uniform_nan,
                "copula_pdf": any_uniform_nan,
                "copula_cdf": any_uniform_nan,
                "scenario_logpdf": scenario_nan,
                "scenario_pdf": scenario_nan,
                "scenario_cdf": np.isnan(np.asarray(x)),
            },
        )


if __name__ == "__main__":
    absltest.main()
