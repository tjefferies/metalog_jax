# Copyright: Travis Jefferies 2026
"""Property-based tests of the empirical beta metalog copula: Sklar's invariants.

Constitution Principle VI asks every copula family for the Sklar invariants
(Sklar 1959; Segers, Sibuya & Tsukahara 2017), and research.md R19 lists them:

- copula samples have uniform margins on data without ties (SC-003, R6);
- each column of joint samples follows its metalog marginal (Kolmogorov-Smirnov);
- the copula is invariant under strictly increasing transforms of the columns,
  because it depends on the data only through their ranks;
- fitting a model's own samples recovers its dependence within sampling error;
- outputs with a different row padding match (R22: "matches", not identical).

Datasets come from ``strategies.copula_datasets()``: Gaussian copula data, tie-free,
with each column mapped onto the support of its own boundedness type, so shapes
(d, n), boundedness, term order and dependence come from short fixed lists. Each
column's fit method is drawn from ``strategies.FIT_METHODS``; an OLS or Lasso fit
that isn't certified feasible is replaced by Feasible, as ``fit_certified`` does
for single metalogs. Every fit, draw and evaluation within an example is reused.

A failure shrinks to a minimal counterexample; pin it with ``@example`` and, if it's
a real bug, add a regression test in tests/unit/copula or tests/integration.
"""

from unittest import mock

import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from hypothesis import assume, event, given, settings
from hypothesis import strategies as st
from scipy import stats

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogInputData,
    MetalogParameters,
    MetalogRandomVariableParameters,
)
from metalog_jax.copula.enums import _RankPadding
from metalog_jax.copula.fit import fit_copula
from metalog_jax.metalog import Metalog
from metalog_jax.utils import DEFAULT_Y, JaxUniformDistributionParameters
from tests.property import strategies

# A fifth of the profile's examples, as tests/property/test_properties.py gives
# properties that fit several models per example: each example here fits d
# marginals and a copula, and compiles once per new (n_pad, d) shape
FEW = settings(max_examples=max(5, settings().max_examples // 5))

# Seven terms, so the two term orders span different functions (they agree for
# up to 6 terms; see MetalogParameters.term_order). One count bounds compilation.
_NUM_TERMS = 7

# One fixed draw size, so the samplers compile once per (n_pad, d)
_NUM_DRAWS = 4096
_SAMPLE_SEED = 7
_REFIT_SAMPLE_SEED = 8
_POINTS_SEED = 11
_NUM_POINTS = 64

# Evaluation points sit on the copula scale in [0.05, 0.95], away from the
# marginals' tails, where every column's ppf is well conditioned
_INTERIOR_LOW = 0.05
_INTERIOR_HIGH = 0.95

# Each KS test's significance level. The samples follow their targets exactly, so
# a correct implementation fails one test with probability 1e-6. At the nightly
# profile's 100 examples of each KS property, 4 columns each and 2 properties,
# the family-wise false-failure rate stays below 1e-3. At 4,096 draws a KS test
# at this level still rejects a margin off by a sup-distance of about 0.04.
_KS_ALPHA = 1e-6

# Kendall's tau of the refit's samples against the model's own samples, in
# standard errors. Under independence tau-hat from m rows has variance
# 2 (2m + 5) / (9 m (m - 1)), about 4 / (9 m), and dependence only lowers it; the
# refit sees n rows and each tau-hat is taken from _NUM_DRAWS draws. A two-sided
# 4.5 standard errors is a false-failure rate of 7e-6 per pair, below 5e-3 over
# 6 pairs at the nightly profile's 100 examples. The empirical beta copula's own
# smoothing moves tau by O(1 / n), far inside one standard error.
_TAU_STANDARD_ERRORS = 4.5

# A minimum row count above every size in COPULA_SAMPLE_SIZES rounded up to a
# power of two (256 and 512), so patching it changes every dataset's n_pad
_LARGER_MIN_ROWS = 1024

# Padded against unpadded evaluation is held to the tolerances table (R22):
# absolute 1e-10 on the empirical beta CDFs and 1e-8 on the log density
# (contracts/python-api.md § Tolerances). A new padding changes the shapes that
# sums reduce over and the size of the rank-lattice window, so only rounding
# and the window's truncation (below 1e-30 per term, R21) may differ.
_CDF_ATOL = 1e-10
_LOGPDF_ATOL = 1e-8

# Strictly increasing maps of the real line. Applied to a column they change its
# values but not its ranks, so they leave the empirical beta copula unchanged.
_INCREASING_TRANSFORMS = {
    "exp": np.exp,
    "cubic_plus_linear": lambda x: x**3 + x,
}

# One fit method per column, drawn for the largest dimension and cut to d
_METHODS = st.lists(
    st.sampled_from(strategies.FIT_METHODS),
    min_size=max(strategies.COPULA_DIMS),
    max_size=max(strategies.COPULA_DIMS),
)


def _real_line_marginal():
    """A pre-fitted unbounded metalog, whose support holds any finite data.

    Returns:
        Metalog: The 3-term logistic metalog, a = (0, 1, 0), which is feasible.
    """
    params = MetalogParameters(
        boundedness=MetalogBoundedness.UNBOUNDED,
        method=MetalogFitMethod.Feasible,
        lower_bound=0.0,
        upper_bound=0.0,
        num_terms=3,
    )
    return Metalog(params, jnp.asarray([0.0, 1.0, 0.0], dtype=jnp.float64))


def _certified_entries(data, dataset, methods):
    """One marginal entry per column, with a method whose fit is certified.

    Each column's entry carries the dataset's boundedness, bounds and term order
    and the drawn method. An OLS or Lasso fit of the column that isn't certified
    feasible falls back to Feasible, so ``fit_copula`` never raises.

    Args:
        data: The (n, d) data the entries are for.
        dataset: The CopulaDataset giving each column's settings.
        methods: At least d fit methods, one per column.

    Returns:
        list[MetalogParameters]: The d entries.
    """
    entries = []
    for j, boundedness in enumerate(dataset.boundedness):
        params = MetalogParameters(
            boundedness=boundedness,
            method=methods[j],
            lower_bound=dataset.lower_bounds[j],
            upper_bound=dataset.upper_bounds[j],
            num_terms=_NUM_TERMS,
            term_order=dataset.term_order,
        )
        column = MetalogInputData.from_values(
            jnp.asarray(data[:, j]), DEFAULT_Y, precomputed_quantiles=False
        )
        fitted = strategies.fit_certified(column, params)
        if fitted.method != params.method:
            event(f"{params.method.name} fell back to Feasible")
        entries.append(params.replace(method=fitted.method))
    return entries


def _fit(data, dataset, entries):
    """Fit an empirical beta copula with the dataset's variable IDs.

    Args:
        data: The (n, d) data.
        dataset: The CopulaDataset giving the variable IDs.
        entries: The marginal entries, one per column, or a single entry.

    Returns:
        EmpiricalBetaMetalogCopula: The fitted model.
    """
    return fit_copula(jnp.asarray(data), entries, list(dataset.variable_ids))


def _fit_dataset(dataset, methods):
    """Fit the dataset's own data with certified entries.

    Args:
        dataset: The CopulaDataset.
        methods: At least d fit methods, one per column.

    Returns:
        EmpiricalBetaMetalogCopula: The fitted model.
    """
    entries = _certified_entries(dataset.data, dataset, methods)
    return _fit(dataset.data, dataset, entries)


def _rv_params(seed):
    """jax.random sampling parameters for _NUM_DRAWS draws.

    Args:
        seed: The sampling seed.

    Returns:
        MetalogRandomVariableParameters: The sampling parameters.
    """
    return MetalogRandomVariableParameters(
        prng_params=JaxUniformDistributionParameters(seed=seed), size=_NUM_DRAWS
    )


def _interior_uniforms(dim):
    """Fixed evaluation points on the copula scale.

    Args:
        dim: The number of variables d.

    Returns:
        np.ndarray: (_NUM_POINTS, dim) uniforms in [0.05, 0.95].
    """
    rng = np.random.default_rng(_POINTS_SEED)
    return rng.uniform(_INTERIOR_LOW, _INTERIOR_HIGH, size=(_NUM_POINTS, dim))


def _to_variable_scale(model, uniforms):
    """Map copula-scale points to each variable's scale by its marginal's ppf.

    Args:
        model: A fitted copula.
        uniforms: (m, d) points in (0, 1).

    Returns:
        np.ndarray: The (m, d) points on the variables' scales.
    """
    return np.column_stack(
        [
            np.asarray(marginal.ppf(jnp.asarray(uniforms[:, j])))
            for j, marginal in enumerate(model.marginals)
        ]
    )


def _kendall_taus(samples):
    """Kendall's tau of every pair of columns.

    Args:
        samples: An (m, d) sample.

    Returns:
        np.ndarray: The d (d - 1) / 2 pairwise taus, pairs in row-major order.
    """
    dim = samples.shape[1]
    return np.array(
        [
            stats.kendalltau(samples[:, i], samples[:, j]).statistic
            for i in range(dim)
            for j in range(i + 1, dim)
        ]
    )


def _tau_tolerance(num_rows):
    """The allowed gap between the refit's and the model's sample taus.

    Args:
        num_rows: The number of rows the refit sees.

    Returns:
        float: _TAU_STANDARD_ERRORS standard errors of the difference, from the
            independence variance of tau-hat, which bounds it under dependence.
    """

    def variance(m):
        return 2 * (2 * m + 5) / (9 * m * (m - 1))

    standard_error = np.sqrt(variance(num_rows) + 2 * variance(_NUM_DRAWS))
    return _TAU_STANDARD_ERRORS * standard_error


class SklarInvariantsTest(parameterized.TestCase):
    """Sklar's invariants of the empirical beta copula (Principle VI)."""

    @FEW
    @given(dataset=strategies.copula_datasets(), methods=_METHODS)
    def test_copula_samples_have_uniform_margins(self, dataset, methods):
        """Each copula_rvs column passes a KS test against U(0, 1) on tie-free data."""
        # copula_datasets() rejects ties, so each column's ranks are 1..n and every
        # margin is exactly uniform (SC-003, R6)
        model = _fit_dataset(dataset, methods)
        samples = np.asarray(model.copula_rvs(_rv_params(_SAMPLE_SEED)))
        self.assertEqual(samples.shape, (_NUM_DRAWS, len(dataset.boundedness)))
        for j, column in enumerate(samples.T):
            pvalue = stats.kstest(column, "uniform").pvalue
            self.assertGreater(pvalue, _KS_ALPHA, msg=f"column {j}")

    @FEW
    @given(dataset=strategies.copula_datasets(), methods=_METHODS)
    def test_joint_samples_follow_their_marginals(self, dataset, methods):
        """Each rvs column passes a KS test against its fitted marginal's cdf."""
        model = _fit_dataset(dataset, methods)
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
    @given(dataset=strategies.copula_datasets(), methods=_METHODS)
    def test_copula_is_invariant_under_increasing_transforms(self, dataset, methods):
        """Increasing maps of the columns give identical ranks and copula_cdf."""
        model = _fit_dataset(dataset, methods)
        uniforms = jnp.asarray(_interior_uniforms(len(dataset.boundedness)))
        expected_cdf = np.asarray(model.copula_cdf(uniforms))
        # The transformed data can leave the drawn supports, so its marginal is
        # one pre-fitted unbounded metalog for every column; the copula depends on
        # the ranks alone, so a different marginal mustn't change it either
        marginal = _real_line_marginal()
        for name, transform in _INCREASING_TRANSFORMS.items():
            moved = transform(dataset.data)
            # Rounding could merge two values a strictly increasing map keeps apart
            assume(np.all(np.isfinite(moved)) and strategies.is_tie_free(moved))
            transformed = _fit(moved, dataset, marginal)
            np.testing.assert_array_equal(
                np.asarray(transformed.ranks), np.asarray(model.ranks), err_msg=name
            )
            np.testing.assert_array_equal(
                np.asarray(transformed.copula_cdf(uniforms)), expected_cdf, err_msg=name
            )

    @FEW
    @given(dataset=strategies.copula_datasets(), methods=_METHODS)
    def test_refitting_own_samples_recovers_kendall_tau(self, dataset, methods):
        """A refit on n of the model's samples keeps its pairwise Kendall's tau."""
        model = _fit_dataset(dataset, methods)
        draws = np.asarray(model.rvs(_rv_params(_SAMPLE_SEED)))
        num_rows = dataset.data.shape[0]
        # n rows keep the refit in the model's padding band, so nothing compiles anew
        refit_data = draws[:num_rows]
        entries = _certified_entries(refit_data, dataset, methods)
        refit = _fit(refit_data, dataset, entries)
        refit_draws = np.asarray(refit.copula_rvs(_rv_params(_REFIT_SAMPLE_SEED)))
        np.testing.assert_allclose(
            _kendall_taus(refit_draws),
            _kendall_taus(draws),
            rtol=0,
            atol=_tau_tolerance(num_rows),
        )


class PaddingInvariantsTest(parameterized.TestCase):
    """Outputs don't depend on how far the ranks are padded (R22)."""

    @FEW
    @given(dataset=strategies.copula_datasets(), methods=_METHODS)
    def test_padded_outputs_match_unpadded_ones(self, dataset, methods):
        """A larger n_pad gives the same ranks and matching copula_cdf and logpdf."""
        entries = _certified_entries(dataset.data, dataset, methods)
        model = _fit(dataset.data, dataset, entries)
        uniforms = _interior_uniforms(len(dataset.boundedness))
        points = jnp.asarray(_to_variable_scale(model, uniforms))
        uniforms = jnp.asarray(uniforms)
        expected_cdf = np.asarray(model.copula_cdf(uniforms))
        expected_logpdf = np.asarray(model.logpdf(points))
        # n_pad is the next power of two at or above max(n, MIN_ROWS), fixed at fit
        # time as a static field, so raising MIN_ROWS pads the same ranks further
        with mock.patch.object(_RankPadding.MIN_ROWS, "_value_", _LARGER_MIN_ROWS):
            padded = _fit(dataset.data, dataset, entries)
            padded_cdf = np.asarray(padded.copula_cdf(uniforms))
            padded_logpdf = np.asarray(padded.logpdf(points))
        self.assertEqual(padded.num_padded_rows, _LARGER_MIN_ROWS)
        self.assertLess(model.num_padded_rows, padded.num_padded_rows)
        self.assertEqual(int(padded.num_rows), int(model.num_rows))
        num_rows = int(model.num_rows)
        np.testing.assert_array_equal(
            np.asarray(padded.ranks)[:num_rows], np.asarray(model.ranks)[:num_rows]
        )
        np.testing.assert_allclose(padded_cdf, expected_cdf, rtol=0, atol=_CDF_ATOL)
        np.testing.assert_allclose(
            padded_logpdf, expected_logpdf, rtol=0, atol=_LOGPDF_ATOL
        )


if __name__ == "__main__":
    absltest.main()
