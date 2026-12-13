# Copyright: Travis Jefferies 2026
"""Property-based tests of the metalog copulas: conditioned scenarios (US3).

- a scenario with every mode FREE, or with whole-line intervals, matches the
  unconditional model and its marginals (FR-021);
- a batch of conditions matches the conditions taken one at a time (FR-022).

That conditional samples satisfy their conditions is checked in
test_copula_marginal_properties.py, because it draws each column's support.
copula_helpers.py describes the datasets, conditions, fits and shared settings.
"""

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from hypothesis import given
from hypothesis import strategies as st
from scipy import stats

from tests.property import strategies
from tests.property.copula_helpers import (
    _FIXED_BOUNDEDNESS,
    _FIXED_METHODS,
    _FIXED_MIX_DATASETS,
    _FIXED_NUM_ROWS,
    _KS_ALPHA,
    _NUM_DRAWS,
    _SAMPLE_SEED,
    FEW,
    _condition,
    _condition_arrays,
    _fit_dataset,
    _interior_uniforms,
    _rv_params,
    _to_variable_scale,
)

# A scenario with every mode FREE or whole-line intervals, and a batched
# scenario's slices, are held to the tolerances table's row for them
# (contracts/python-api.md § Tolerances): absolute 1e-8 on logpdf, absolute
# 1e-10 on each per-variable cdf and relative 1e-8 on each per-variable ppf.
# A quantile that crosses 0 (an unbounded column) has no relative accuracy to
# keep, so the ppf tolerance is relative to the column's largest magnitude.
_CONDITIONAL_LOGPDF_ATOL = 1e-8
_CONDITIONAL_CDF_ATOL = 1e-10
_CONDITIONAL_PPF_RTOL = 1e-8

# The number K of conditions in a batch; one size bounds compilation
_NUM_CONDITIONS = 3

# The batch-of-conditions property's names for the fixed mix. Hypothesis seeds a
# derandomized test method from its source, decorators included, so renaming
# them there would change that property's examples.
_BATCH_BOUNDEDNESS = _FIXED_BOUNDEDNESS
_BATCH_METHODS = _FIXED_METHODS
_BATCH_NUM_ROWS = _FIXED_NUM_ROWS


def _whole_line_condition(model, unconstrained_modes):
    """A scenario of FREE variables and intervals from -inf to +inf.

    Args:
        model: The fitted copula.
        unconstrained_modes: Each variable's mode, FREE or INTERVAL, length d.

    Returns:
        ConditionalMetalogCopula: The scenario, whose every variable is free.
    """
    dim = len(unconstrained_modes)
    modes = np.array([mode.value for mode in unconstrained_modes])
    return _condition(model, modes, np.full(dim, -np.inf), np.full(dim, np.inf))


def _assert_quantiles_match(actual, expected, err_msg=""):
    """Quantiles within a relative 1e-8 of each column's largest magnitude.

    Args:
        actual: (..., d) quantiles.
        expected: (..., d) reference quantiles.
        err_msg: Context for a failure.
    """
    expected = np.asarray(expected)
    scale = np.max(np.abs(expected.reshape(-1, expected.shape[-1])), axis=0)
    error = np.abs(np.asarray(actual) - expected)
    bound = _CONDITIONAL_PPF_RTOL * scale + np.finfo(np.float64).tiny
    np.testing.assert_array_less(
        error, np.broadcast_to(bound, error.shape), err_msg=err_msg
    )


class ConditionalInvariantsTest(parameterized.TestCase):
    """Conditioned scenarios reduce to the model and to single conditions (US3).

    Neither check depends on the marginals' static fields, so these fit the
    fixed marginal mix (_FIXED_BOUNDEDNESS) and keep JAX's caches.
    """

    @FEW
    @given(
        dataset=_FIXED_MIX_DATASETS, family=strategies.copula_families(), data=st.data()
    )
    def test_unconstrained_scenario_matches_the_model(self, dataset, family, data):
        """Every mode FREE or a whole-line INTERVAL gives the model's outputs.

        What's compared follows what FR-021 and the contract promise: "equals the
        unconditional model within the documented tolerances", so logpdf against
        the model's, and each variable's cdf and ppf against its marginal's, each
        within the tolerances table's row. The samples are not compared bit for
        bit: the conditional rvs picks a row by a categorical draw over
        cumulative weights (R7) where the model takes floor(u_row n) (R14), so a
        row choice may differ, and only the samples' law is promised. Each
        sample column is therefore tested against its marginal by KS, as the
        model's own samples are. A Student-t variable is unconstrained only when
        FREE, because the family rejects whole-line intervals (FR-021).
        """
        model = _fit_dataset(dataset, _FIXED_METHODS, family)
        dim = len(dataset.boundedness)
        unconstrained_modes = data.draw(
            st.lists(
                st.sampled_from(strategies.FAMILY_UNCONSTRAINED_MODES[family]),
                min_size=dim,
                max_size=dim,
            ),
            label="unconstrained_modes",
        )
        scenario = _whole_line_condition(model, unconstrained_modes)
        uniforms = _interior_uniforms(dim)
        points = _to_variable_scale(model, uniforms)
        np.testing.assert_allclose(
            np.asarray(scenario.logpdf(jnp.asarray(points))),
            np.asarray(model.logpdf(jnp.asarray(points))),
            rtol=0,
            atol=_CONDITIONAL_LOGPDF_ATOL,
        )
        expected_cdf = np.column_stack(
            [
                np.asarray(marginal.cdf(jnp.asarray(points[:, j])))
                for j, marginal in enumerate(model.marginals)
            ]
        )
        np.testing.assert_allclose(
            np.asarray(scenario.cdf(jnp.asarray(points))),
            expected_cdf,
            rtol=0,
            atol=_CONDITIONAL_CDF_ATOL,
        )
        _assert_quantiles_match(scenario.ppf(jnp.asarray(uniforms)), points)
        samples = np.asarray(scenario.rvs(_rv_params(_SAMPLE_SEED)))
        self.assertEqual(samples.shape, (_NUM_DRAWS, dim))
        for j, (column, marginal) in enumerate(
            zip(samples.T, model.marginals, strict=True)
        ):
            pvalue = stats.kstest(
                column, lambda x, m=marginal: np.asarray(m.cdf(jnp.asarray(x)))
            ).pvalue
            self.assertGreater(pvalue, _KS_ALPHA, msg=f"column {j}")

    @FEW
    @given(
        dataset=strategies.copula_datasets(
            num_rows=_BATCH_NUM_ROWS, boundedness=_BATCH_BOUNDEDNESS
        ),
        family=strategies.copula_families(),
        data=st.data(),
    )
    def test_batch_of_conditions_matches_conditions_one_at_a_time(
        self, dataset, family, data
    ):
        """Slice k of a (K, d) scenario matches conditioning on condition k alone.

        FR-022 and R22 promise "matches", not identical, so each output is held
        to the tolerances table's row for conditional results. A batched
        scenario's leaves all carry the leading K axis (data-model.md), so it's
        evaluated through jax.vmap, as the contract says a batch is used.
        """
        model = _fit_dataset(dataset, _BATCH_METHODS, family)
        dim = len(dataset.boundedness)
        conditions = data.draw(
            st.lists(
                strategies.copula_conditions(
                    dim, strategies.FAMILY_CONDITION_MODES[family]
                ),
                min_size=_NUM_CONDITIONS,
                max_size=_NUM_CONDITIONS,
            ),
            label="conditions",
        )
        arrays = [_condition_arrays(model, condition) for condition in conditions]
        modes, lower, upper = (np.stack(parts) for parts in zip(*arrays, strict=True))
        batched = _condition(model, modes, lower, upper)
        uniforms = jnp.asarray(_interior_uniforms(dim))
        points = jnp.asarray(_to_variable_scale(model, np.asarray(uniforms)))
        rv_params = _rv_params(_SAMPLE_SEED)
        outputs = {
            "logpdf": lambda s: s.logpdf(points),
            "cdf": lambda s: s.cdf(points),
            "ppf": lambda s: s.ppf(uniforms),
            "rvs": lambda s: s.rvs(rv_params),
        }
        batched_outputs = {
            name: np.asarray(jax.vmap(output)(batched))
            for name, output in outputs.items()
        }
        for k, (single_modes, single_lower, single_upper) in enumerate(arrays):
            single = _condition(model, single_modes, single_lower, single_upper)
            message = f"condition {k}"
            np.testing.assert_allclose(
                batched_outputs["logpdf"][k],
                np.asarray(outputs["logpdf"](single)),
                rtol=0,
                atol=_CONDITIONAL_LOGPDF_ATOL,
                err_msg=message,
            )
            np.testing.assert_allclose(
                batched_outputs["cdf"][k],
                np.asarray(outputs["cdf"](single)),
                rtol=0,
                atol=_CONDITIONAL_CDF_ATOL,
                err_msg=message,
            )
            for name in ("ppf", "rvs"):
                _assert_quantiles_match(
                    batched_outputs[name][k],
                    outputs[name](single),
                    err_msg=f"{message}, {name}",
                )


if __name__ == "__main__":
    absltest.main()
