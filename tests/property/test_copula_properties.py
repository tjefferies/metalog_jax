# Copyright: Travis Jefferies 2026
"""Property-based tests of the metalog copulas: Sklar's invariants.

Constitution Principle VI asks every copula family for the Sklar invariants
(Sklar 1959; Segers, Sibuya & Tsukahara 2017; Demarta & McNeil 2005), and
research.md R19 lists them. Each property draws its family from
``strategies.copula_families()``, so it runs over the empirical beta and the
Student-t copula alike:

- copula samples have uniform margins on data without ties (SC-003, R6);
- each column of joint samples follows its metalog marginal (Kolmogorov-Smirnov);
- the copula is invariant under strictly increasing transforms of the columns,
  because both families depend on the data only through their ranks;
- fitting a model's own samples recovers its dependence within sampling error;
- outputs with a different row padding match (R22: "matches", not identical).

The Student-t family adds self-fit recovery: on multivariate t data with a known
correlation and degrees of freedom, ``fit_copula`` recovers rho as
sin(pi tau_b / 2) (R8) and nu by profile likelihood over its grid (R9).

Conditioned scenarios (US3) add three more:

- conditional samples satisfy their conditions and their marginals' supports
  (SC-004, FR-021);
- a scenario with every mode FREE, or with whole-line intervals, matches the
  unconditional model and its marginals (FR-021);
- a batch of conditions matches the conditions taken one at a time (FR-022).

Conditions come from ``strategies.copula_conditions()``, whose levels sit on the
copula scale and are mapped onto each variable's scale by its fitted marginal.
Each family's conditions use only the modes it accepts
(``strategies.FAMILY_CONDITION_MODES``): the Student-t family conditions on exact
values alone and rejects every interval, a whole-line one included (FR-023).

Datasets come from ``strategies.copula_datasets()``: Gaussian copula data, tie-free,
with each column mapped onto the support of its own boundedness type, so shapes
(d, n), boundedness, term order and dependence come from short fixed lists. Each
column's fit method is drawn from ``strategies.FIT_METHODS``; an OLS or Lasso fit
that isn't certified feasible is replaced by Feasible, as ``fit_certified`` does
for single metalogs. Every fit, draw and evaluation within an example is reused.

A failure shrinks to a minimal counterexample; pin it with ``@example`` and, if it's
a real bug, add a regression test in tests/unit/copula or tests/integration.
"""

import itertools
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from hypothesis import Phase, assume, event, given, settings
from hypothesis import strategies as st
from scipy import stats

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogInputData,
    MetalogParameters,
    MetalogRandomVariableParameters,
)
from metalog_jax.copula.enums import (
    ConditionMode,
    CopulaFamily,
    DegreesOfFreedomMethod,
    _RankPadding,
)
from metalog_jax.copula.fit import fit_copula
from metalog_jax.metalog import Metalog
from metalog_jax.utils import DEFAULT_Y, JaxUniformDistributionParameters
from tests.property import strategies

# A fifth of the profile's examples, as tests/property/test_properties.py gives
# properties that fit several models per example: each example here fits d
# marginals and a copula, and compiles once per new (n_pad, d) shape. No explain
# phase: it reruns a failing example once per argument it varies, each run d
# marginal fits, which took 5 of a failing test's 6 minutes, and it doesn't
# change the shrunk counterexample.
FEW = settings(
    max_examples=max(5, settings().max_examples // 5),
    phases=tuple(phase for phase in Phase if phase != Phase.explain),
)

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

# A scenario with every mode FREE or whole-line intervals, and a batched
# scenario's slices, are held to the tolerances table's row for them
# (contracts/python-api.md § Tolerances): absolute 1e-8 on logpdf, absolute
# 1e-10 on each per-variable cdf and relative 1e-8 on each per-variable ppf.
# A quantile that crosses 0 (an unbounded column) has no relative accuracy to
# keep, so the ppf tolerance is relative to the column's largest magnitude.
_CONDITIONAL_LOGPDF_ATOL = 1e-8
_CONDITIONAL_CDF_ATOL = 1e-10
_CONDITIONAL_PPF_RTOL = 1e-8

# Student-t self-fit recovery (research.md R8, R9). The fitted rho is
# sin(pi tau_b / 2) of the data: tau-b is a ratio of integer pair counts, so
# the model and scipy.stats.kendalltau agree to rounding, and 1e-12 leaves room
# for the sine. The other two are sampling error at the STUDENT_T_SAMPLE_SIZE
# rows of strategies.student_t_copula_datasets(), measured by a NumPy replica
# of the R8 and R9 fit over 200 seeds of every STUDENT_T_DF, DEPENDENCE and
# COPULA_DIMS case. On the tau scale each entry's error had a standard
# deviation of at most 0.0106 (nu = 3, independence), so 0.055 is over 5
# standard deviations. log(nu-hat / nu) had one of at most 0.18 (nu = 10,
# d = 2), its widest seen 0.51, so nu-hat within a factor 2.5 of nu is over 5.
_ESTIMATOR_ATOL = 1e-12
_RECOVERED_TAU_ATOL = 0.055
_RECOVERED_LOG_DF_ATOL = np.log(2.5)

# JAX keeps every compiled function for the life of the process, and nearly
# every example compiles new ones: a model's methods compile once per mix of its
# marginals' static fields (boundedness, fit method, term order), up to
# (4 * 3)**d * 2 mixes. Measured on the empirical beta properties, that grew the
# process by about 40 MB an example, past 4 GB over the file. Clearing the
# caches after every example holds the Sklar properties near 700 MB but runs
# them 2.5 times as slowly, since the shared functions recompile each time;
# clearing every 5 examples let the batched-conditions property pass 3 GB.
# Every 2 examples kept the whole file under 2.5 GB.
_EXAMPLES_PER_CACHE_CLEAR = 2
_EXAMPLES_RUN = itertools.count(1)

# The number K of conditions in a batch; one size bounds compilation
_NUM_CONDITIONS = 3

# Strictly increasing maps of the real line. Applied to a column they change its
# values but not its ranks, so they leave the empirical beta copula unchanged.
_INCREASING_TRANSFORMS = {
    "exp": np.exp,
    "cubic_plus_linear": lambda x: x**3 + x,
}

# Families whose joint CDF isn't built yet: their copula_cdf raises
# NotImplementedError, so the properties that compare copula_cdf check that
# instead (_copula_cdf_if_built). When the Student-t joint CDF lands that check
# fails; empty this set then, which restores the comparison for the family.
_FAMILIES_WITHOUT_JOINT_CDF = frozenset({CopulaFamily.STUDENT_T})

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


def _fit(data, dataset, entries, family):
    """Fit a copula of the family with the dataset's variable IDs.

    A Student-t fit chooses its degrees of freedom by profile likelihood.

    Args:
        data: The (n, d) data.
        dataset: The CopulaDataset giving the variable IDs.
        entries: The marginal entries, one per column, or a single entry.
        family: The CopulaFamily to fit.

    Returns:
        MetalogCopula: The fitted model.
    """
    return fit_copula(
        jnp.asarray(data), entries, list(dataset.variable_ids), family=family
    )


def _fit_dataset(dataset, methods, family):
    """Fit the dataset's own data with certified entries.

    Args:
        dataset: The CopulaDataset.
        methods: At least d fit methods, one per column.
        family: The CopulaFamily to fit.

    Returns:
        MetalogCopula: The fitted model.
    """
    entries = _certified_entries(dataset.data, dataset, methods)
    return _fit(dataset.data, dataset, entries, family)


def _dependence_parameters(model):
    """The fitted copula's own parameters, the ones its family fits from ranks.

    Args:
        model: A fitted copula.

    Returns:
        dict[str, np.ndarray]: The empirical beta copula's ranks of its real
            rows, or the Student-t copula's correlation, degrees of freedom and
            whether Higham's projection repaired the correlation.
    """
    if model.family == CopulaFamily.EMPIRICAL_BETA:
        return {"ranks": np.asarray(model.ranks)[: int(model.num_rows)]}
    return {
        name: np.asarray(getattr(model, name))
        for name in ("correlation", "df", "projected")
    }


def _assert_same_dependence(actual, expected, err_msg=""):
    """Both models have identical (bit-for-bit) dependence parameters.

    Args:
        actual: A fitted copula.
        expected: A fitted copula of the same family.
        err_msg: Context for a failure.
    """
    expected_parameters = _dependence_parameters(expected)
    for name, value in _dependence_parameters(actual).items():
        np.testing.assert_array_equal(
            value, expected_parameters[name], err_msg=f"{err_msg} {name}"
        )


def _copula_cdf_if_built(test_case, model, uniforms):
    """The model's copula_cdf, or None for a family whose joint CDF isn't built.

    For a family in _FAMILIES_WITHOUT_JOINT_CDF this asserts that copula_cdf
    raises NotImplementedError, so the property fails as soon as the family
    gains a joint CDF and its comparison has to be restored.

    Args:
        test_case: The running test case, for its assertions.
        model: A fitted copula.
        uniforms: Shape (m, d) points on the copula scale.

    Returns:
        np.ndarray | None: The (m,) copula CDF values, or None when the
            family's joint CDF isn't built yet.
    """
    if model.family in _FAMILIES_WITHOUT_JOINT_CDF:
        with test_case.assertRaises(NotImplementedError):
            model.copula_cdf(uniforms)
        return None
    return np.asarray(model.copula_cdf(uniforms))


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


def _level_value(marginal, level):
    """A copula-scale condition level on the marginal's scale.

    Args:
        marginal: The variable's fitted marginal.
        level: A level from strategies.CONDITION_VALUE_LEVELS or
            strategies.CONDITION_INTERVAL_LEVELS.

    Returns:
        float: -inf at level 0, +inf at level 1, the marginal's ppf otherwise.
    """
    if level <= 0.0:
        return -np.inf
    if level >= 1.0:
        return np.inf
    return float(marginal.ppf(jnp.asarray(level)))


def _condition_arrays(model, condition):
    """The (d,) modes, lower and upper arrays ``condition`` takes.

    Args:
        model: The fitted copula whose marginals map the levels.
        condition: A strategies.CopulaCondition.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: Mode values, lower and upper,
            each of shape (d,), lower and upper on each variable's scale.
    """
    modes = np.array([mode.value for mode in condition.modes])
    lower, upper = (
        np.array(
            [
                _level_value(marginal, level)
                for marginal, level in zip(model.marginals, levels, strict=True)
            ]
        )
        for levels in (condition.lower_levels, condition.upper_levels)
    )
    return modes, lower, upper


def _condition(model, modes, lower, upper):
    """Condition the model on NumPy arrays.

    Args:
        model: The fitted copula.
        modes: ConditionMode values, shape (d,) or (K, d).
        lower: EQUAL values and INTERVAL lower ends, the same shape.
        upper: INTERVAL upper ends, the same shape.

    Returns:
        ConditionalMetalogCopula: The scenario, batched for (K, d) input.
    """
    return model.condition(jnp.asarray(modes), jnp.asarray(lower), jnp.asarray(upper))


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


class _BoundedCompileCacheTestCase(parameterized.TestCase):
    """A test case that clears JAX's compile caches every few examples."""

    def teardown_example(self, example):
        """Clear JAX's caches after every _EXAMPLES_PER_CACHE_CLEAR-th example.

        Hypothesis calls this after each example it runs, shrinking included.

        Args:
            example: The example that ran; unused.
        """
        del example
        if next(_EXAMPLES_RUN) % _EXAMPLES_PER_CACHE_CLEAR == 0:
            jax.clear_caches()


class SklarInvariantsTest(_BoundedCompileCacheTestCase):
    """Sklar's invariants of each copula family (Principle VI)."""

    @FEW
    @given(
        dataset=strategies.copula_datasets(),
        methods=_METHODS,
        family=strategies.copula_families(),
    )
    def test_copula_samples_have_uniform_margins(self, dataset, methods, family):
        """Each copula_rvs column passes a KS test against U(0, 1) on tie-free data."""
        # copula_datasets() rejects ties, so each column's ranks are 1..n and every
        # empirical beta margin is exactly uniform (SC-003, R6); a Student-t
        # copula's margins are uniform by construction (R10)
        model = _fit_dataset(dataset, methods, family)
        samples = np.asarray(model.copula_rvs(_rv_params(_SAMPLE_SEED)))
        self.assertEqual(samples.shape, (_NUM_DRAWS, len(dataset.boundedness)))
        for j, column in enumerate(samples.T):
            pvalue = stats.kstest(column, "uniform").pvalue
            self.assertGreater(pvalue, _KS_ALPHA, msg=f"column {j}")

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
    )
    def test_copula_is_invariant_under_increasing_transforms(
        self, dataset, methods, family
    ):
        """Increasing maps of the columns give identical parameters and copula_cdf.

        The empirical beta copula keeps the data's ranks; the Student-t copula's
        correlation comes from Kendall's tau-b and its degrees of freedom from
        the pseudo-observations R / (n + 1), both functions of the ranks alone.
        Until the Student-t joint CDF lands, that family's copula_cdf is only
        checked to raise NotImplementedError; its parameters are still compared.
        """
        model = _fit_dataset(dataset, methods, family)
        uniforms = jnp.asarray(_interior_uniforms(len(dataset.boundedness)))
        expected_cdf = _copula_cdf_if_built(self, model, uniforms)
        # The transformed data can leave the drawn supports, so its marginal is
        # one pre-fitted unbounded metalog for every column; the copula depends on
        # the ranks alone, so a different marginal mustn't change it either
        marginal = _real_line_marginal()
        for name, transform in _INCREASING_TRANSFORMS.items():
            moved = transform(dataset.data)
            # Rounding could merge two values a strictly increasing map keeps apart
            assume(np.all(np.isfinite(moved)) and strategies.is_tie_free(moved))
            transformed = _fit(moved, dataset, marginal, family)
            _assert_same_dependence(transformed, model, err_msg=name)
            transformed_cdf = _copula_cdf_if_built(self, transformed, uniforms)
            if expected_cdf is not None:
                np.testing.assert_array_equal(
                    transformed_cdf, expected_cdf, err_msg=name
                )

    @FEW
    @given(
        dataset=strategies.copula_datasets(),
        methods=_METHODS,
        family=strategies.copula_families(),
    )
    def test_refitting_own_samples_recovers_kendall_tau(self, dataset, methods, family):
        """A refit on n of the model's samples keeps its pairwise Kendall's tau.

        A Student-t refit's population tau, (2 / pi) arcsin rho, is the tau-b of
        the rows it saw (R8), unless Higham's projection moved rho, so it's held
        to the same sampling error.
        """
        model = _fit_dataset(dataset, methods, family)
        draws = np.asarray(model.rvs(_rv_params(_SAMPLE_SEED)))
        num_rows = dataset.data.shape[0]
        # n rows keep the refit in the model's padding band, so nothing compiles anew
        refit_data = draws[:num_rows]
        entries = _certified_entries(refit_data, dataset, methods)
        refit = _fit(refit_data, dataset, entries, family)
        refit_draws = np.asarray(refit.copula_rvs(_rv_params(_REFIT_SAMPLE_SEED)))
        np.testing.assert_allclose(
            _kendall_taus(refit_draws),
            _kendall_taus(draws),
            rtol=0,
            atol=_tau_tolerance(num_rows),
        )


class PaddingInvariantsTest(_BoundedCompileCacheTestCase):
    """Outputs don't depend on how far the ranks are padded (R22)."""

    @FEW
    @given(
        dataset=strategies.copula_datasets(),
        methods=_METHODS,
        family=strategies.copula_families(),
    )
    def test_padded_outputs_match_unpadded_ones(self, dataset, methods, family):
        """A larger n_pad gives the same parameters and matching copula_cdf and logpdf.

        The Student-t fit ranks over padded rows too, with the padding mask
        excluding them from its pseudo-observations (R9). Its tau-b comes from
        sorts and integer counts and its nu from an argmax, so its parameters
        are held identical, as the ranks are. Until the Student-t joint CDF
        lands, that family's copula_cdf is only checked to raise
        NotImplementedError; its parameters and logpdf are still compared.
        """
        entries = _certified_entries(dataset.data, dataset, methods)
        model = _fit(dataset.data, dataset, entries, family)
        uniforms = _interior_uniforms(len(dataset.boundedness))
        points = jnp.asarray(_to_variable_scale(model, uniforms))
        uniforms = jnp.asarray(uniforms)
        expected_cdf = _copula_cdf_if_built(self, model, uniforms)
        expected_logpdf = np.asarray(model.logpdf(points))
        # n_pad is the next power of two at or above max(n, MIN_ROWS), fixed at fit
        # time as a static field, so raising MIN_ROWS pads the same ranks further
        with mock.patch.object(_RankPadding.MIN_ROWS, "_value_", _LARGER_MIN_ROWS):
            padded = _fit(dataset.data, dataset, entries, family)
            padded_cdf = _copula_cdf_if_built(self, padded, uniforms)
            padded_logpdf = np.asarray(padded.logpdf(points))
        if family == CopulaFamily.EMPIRICAL_BETA:
            # Only the empirical beta model keeps its padded ranks
            self.assertEqual(padded.num_padded_rows, _LARGER_MIN_ROWS)
            self.assertLess(model.num_padded_rows, padded.num_padded_rows)
            self.assertEqual(int(padded.num_rows), int(model.num_rows))
        _assert_same_dependence(padded, model, err_msg="padded")
        if expected_cdf is not None:
            np.testing.assert_allclose(padded_cdf, expected_cdf, rtol=0, atol=_CDF_ATOL)
        np.testing.assert_allclose(
            padded_logpdf, expected_logpdf, rtol=0, atol=_LOGPDF_ATOL
        )


class ConditionalInvariantsTest(_BoundedCompileCacheTestCase):
    """Conditioned scenarios keep their conditions and reduce correctly (US3)."""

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

    @FEW
    @given(
        dataset=strategies.copula_datasets(),
        methods=_METHODS,
        family=strategies.copula_families(),
        data=st.data(),
    )
    def test_unconstrained_scenario_matches_the_model(
        self, dataset, methods, family, data
    ):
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
        model = _fit_dataset(dataset, methods, family)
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
        dataset=strategies.copula_datasets(),
        methods=_METHODS,
        family=strategies.copula_families(),
        data=st.data(),
    )
    def test_batch_of_conditions_matches_conditions_one_at_a_time(
        self, dataset, methods, family, data
    ):
        """Slice k of a (K, d) scenario matches conditioning on condition k alone.

        FR-022 and R22 promise "matches", not identical, so each output is held
        to the tolerances table's row for conditional results. A batched
        scenario's leaves all carry the leading K axis (data-model.md), so it's
        evaluated through jax.vmap, as the contract says a batch is used.
        """
        model = _fit_dataset(dataset, methods, family)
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


class StudentTRecoveryTest(_BoundedCompileCacheTestCase):
    """A Student-t fit of multivariate t data recovers its rho and nu (R8, R9)."""

    @FEW
    @given(dataset=strategies.student_t_copula_datasets())
    def test_self_fit_recovers_correlation_and_df(self, dataset):
        """The fitted rho is sin(pi tau_b / 2) of the data, near the truth, as is nu.

        The copula depends on the data only through their ranks, so one
        pre-fitted real-line marginal serves every column and no marginal is
        fitted. Kendall's tau-b of the data, mapped by sin(pi tau / 2), is the
        estimator itself (R8), held to rounding unless Higham's projection
        repaired it; against the true rho it's held to sampling error on the
        tau scale. nu, chosen by profile likelihood over the grid, is held to
        sampling error on the log scale.
        """
        dim = dataset.correlation.shape[0]
        model = fit_copula(
            jnp.asarray(dataset.data),
            _real_line_marginal(),
            list(range(dim)),
            family=CopulaFamily.STUDENT_T,
        )
        self.assertEqual(model.df_method, DegreesOfFreedomMethod.PROFILE_LIKELIHOOD)
        rows, columns = np.triu_indices(dim, k=1)
        correlation = np.asarray(model.correlation)[rows, columns]
        if bool(model.projected):
            event("Higham's projection repaired the correlation")
        else:
            np.testing.assert_allclose(
                correlation,
                np.sin(np.pi / 2 * _kendall_taus(dataset.data)),
                rtol=0,
                atol=_ESTIMATOR_ATOL,
            )
        # tau = (2 / pi) arcsin rho holds for every elliptical copula, the t
        # included (Lindskog, McNeil & Schmock 2003)
        np.testing.assert_allclose(
            strategies.gaussian_kendall_tau(correlation),
            strategies.gaussian_kendall_tau(dataset.correlation[rows, columns]),
            rtol=0,
            atol=_RECOVERED_TAU_ATOL,
        )
        self.assertLessEqual(
            abs(np.log(float(model.df) / dataset.df)), _RECOVERED_LOG_DF_ATOL
        )


if __name__ == "__main__":
    absltest.main()
