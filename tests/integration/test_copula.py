# Copyright: Travis Jefferies 2026
"""Integration tests for the empirical beta metalog copula, end to end.

These tests turn quickstart.md's manual scenarios 1 to 4 and 6, and the empirical
beta parts of 2 and 5, into automated checks of ``fit_copula``
(contracts/python-api.md § Fitting), the fitted ``MetalogCopula`` and its
conditioned scenarios, ``ConditionalMetalogCopula``
(contracts/python-api.md § ConditionalMetalogCopula):

1. **Fit and sample.** 5,000 rows of a 3-variable ``scipy.stats.multivariate_t``
   (shape correlation 0.6, 5 degrees of freedom), mapped through exp, logistic
   and identity, fit with one ``MetalogParameters`` per column. The model holds 3
   certified marginals; 10,000 ``rvs`` rows keep the data's Kendall's tau; each
   sampled column passes a KS test against its marginal.
2. **Densities and CDFs.** ``logpdf``, ``cdf`` and ``copula_cdf`` at 100 interior
   points: finite log densities, CDFs in [0, 1] and non-decreasing in every
   coordinate.
3. **Pre-fitted marginal.** Column 0's metalog fitted on 50,000 extra history
   rows and passed as its entry is kept identical, and a data value below its
   lower bound fails naming column 0.
4. **Save and reload.** Scenario 1's model reloaded by ``MetalogCopula.loads``
   from ``dumps``, and by ``MetalogCopula.load`` from a file ``save`` wrote,
   gives identical ``logpdf``, ``cdf`` and ``rvs`` (same seed). The JSON holds
   the ranks but no data value, and each marginal in the existing metalog JSON
   format (contracts/json-format.md § Joint model). Scenario 5's conditioned
   scenario, reloaded the same two ways, gives identical ``logpdf``, ``cdf``,
   ``ppf`` and ``rvs``; its JSON holds the model, the modes, and the bounds as
   given with ``null`` for ±∞ (contracts/json-format.md § Conditioned scenario).
5. **Conditioning.** Scenario 1's model with column 0 ``EQUAL`` at 14, column 1
   an ``INTERVAL`` above its 0.9 quantile and column 2 ``FREE``: every sample
   satisfies the condition, ``cdf(ppf(p))`` is p for column 2 within 1e-10, and
   a second mode pattern compiles nothing new.
6. **Conditioning edges.** ``EQUAL`` on column 0's lower bound 0 fails as below
   it does, while an ``INTERVAL`` from 0 is accepted; an interval reaching below
   the support is clipped but stored as given; every mode ``FREE``, or every
   variable in (-inf, inf), gives the model's outputs; every mode ``EQUAL`` repeats
   its values with ``logpdf`` 0; an interval above column 1's 1 - 1e-12
   quantile keeps accurate quantiles, and one of probability below 1e-300
   fails; and a (4, 3) batch of conditions matches the 4 taken alone.

A cross-product covers the four boundedness types, the three fit methods and
both term orders (Principle VI) at d = 2: each sampled column lies inside its
marginal's support and passes a KS test against it. Each boundedness type maps
the multivariate t data into its support, as tests/integration/test_metalog_ks.py
fits each boundedness type to a distribution on its support. Scenario 5's mixed
condition runs on each boundedness type in turn, with every column of that type,
so the type is both conditioned and queried; the scenario's ``ppf``, ``cdf`` and
``logpdf`` are held to the NumPy reference of tests/unit/copula/reference.py
(SC-002) within contracts/python-api.md § Tolerances, and its samples satisfy
the condition (SC-004).

The empirical beta copula's margins are exactly uniform for tie-free data
(SC-003), and every column here is continuous, so each sampled column follows
its marginal exactly and the KS null hypothesis holds. Every seed is fixed.
"""

import functools
import itertools
import json
import pathlib
import tempfile
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from jax.experimental import checkify
from scipy import special, stats

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogInputData,
    MetalogParameters,
    MetalogRandomVariableParameters,
)
from metalog_jax.copula import base as copula_base
from metalog_jax.copula.base import MetalogCopula
from metalog_jax.copula.enums import ConditionMode
from metalog_jax.copula.fit import fit_copula
from metalog_jax.feasibility import TermOrder, get_engine, is_feasible
from metalog_jax.metalog import fit
from metalog_jax.utils import DEFAULT_Y, JaxUniformDistributionParameters
from tests.unit.copula import reference

_DATA_SEED = 20261211
_CROSS_PRODUCT_DATA_SEED = 20261212
_SAMPLE_SEED = 7
_POINTS_SEED = 11

# The multivariate t of quickstart.md scenario 1
_SHAPE_CORRELATION = 0.6
_DEGREES_OF_FREEDOM = 5

_IDS = (101, 205, 330)
_NUM_ROWS = 5_000
_NUM_HISTORY_ROWS = 50_000
_NUM_DRAWS = 10_000
_NUM_POINTS = 100

# Seven terms, so the two term orders span different functions (they agree for
# up to 6 terms; see MetalogParameters.term_order).
_NUM_TERMS = 7

# The cross-product fits 2 columns of 1,000 rows and draws 2,000 rows per case:
# enough for a KS test to catch a wrong marginal or a wrong copula margin, and
# small enough that the 24 cases stay cheap.
_CROSS_PRODUCT_IDS = (3, 8)
_CROSS_PRODUCT_NUM_ROWS = 1_000
_CROSS_PRODUCT_NUM_DRAWS = 2_000

# Interior points sit on the copula scale in [0.05, 0.95], away from the
# marginals' tails. A coordinate stepped up by 0.02 stays inside (0, 1).
_INTERIOR_LOW = 0.05
_INTERIOR_HIGH = 0.95
_PROBABILITY_STEP = 0.02

# Sampling error at fixed seeds: tau within 0.03 at 5,000 rows and 10,000 draws
# (contracts/python-api.md § Tolerances, "Statistical checks").
_TAU_TOLERANCE = 0.03

# The family-wise false-failure rate of this module's KS tests, split evenly
# across the tests by Bonferroni. Each column follows its marginal exactly, so a
# correct implementation fails one of them with probability at most 0.001, the
# significance level tests/integration/test_metalog_ks.py uses.
_KS_FAMILY_ALPHA = 1e-3

# The empirical beta cdf and copula_cdf are within an absolute 1e-10 of their
# reference (contracts/python-api.md § Tolerances), so a decrease smaller than
# that as a coordinate grows is rounding, not a decreasing CDF.
_CDF_MONOTONE_ATOL = 1e-10

_FREE = ConditionMode.FREE.value
_EQUAL = ConditionMode.EQUAL.value
_INTERVAL = ConditionMode.INTERVAL.value

# Quickstart.md scenario 5: column 0 EQUAL at 14, column 1 an INTERVAL above its
# marginal's 0.9 quantile (q90), column 2 FREE.
_SCENARIO_EQUAL_VALUE = 14.0
_INTERVAL_LEVEL = 0.9
_FREE_COLUMN = 2

# The boundedness cases condition column 0 at its marginal's 0.75 quantile, as
# scenario 5's 14 is a fixed value inside column 0's upper tail. They fit 1,000
# rows of 3 columns per type: enough rows for the reference to differ from the
# marginals, and few enough for its one scipy call per row.
_EQUAL_LEVEL = 0.75
_CONDITIONING_DATA_SEED = 20261213
_CONDITIONING_NUM_ROWS = 1_000

# FR-023's range of p, with 0.9 for scenario 5's cdf(ppf(p)) check; interior
# probabilities whose reference quantiles lie inside the conditioned support;
# and marginal levels that fall below, inside and above column 1's interval.
_PROBABILITIES = np.array([0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999])
_INTERIOR_PROBABILITIES = np.array([0.05, 0.3, 0.6, 0.95])
_GRID_LEVELS = np.array([0.02, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 0.98])

# Conditions given as marginal levels: one (mode, lower level, upper level) per
# column, level 0 meaning -inf and level 1 +inf. The second pattern puts every
# mode on a different column from scenario 5's; the batch adds it, a third
# pattern and every mode FREE to scenario 5's condition.
_SECOND_PATTERN = ((_FREE, 0.0, 1.0), (_EQUAL, 0.5, 1.0), (_INTERVAL, 0.0, 0.5))
_BATCH_CONDITIONS = (
    _SECOND_PATTERN,
    ((_INTERVAL, 0.1, 0.6), (_FREE, 0.0, 1.0), (_EQUAL, 0.3, 1.0)),
    ((_FREE, 0.0, 1.0),) * 3,
)

# Quickstart.md scenario 6: an interval starting below column 0's bound 0, and
# its upper end
_BELOW_SUPPORT = -0.2
_INTERVAL_TOP = 5.0
# The far-tail interval lies above column 1's 1 - 1e-12 quantile; at
# p = 1 - 1e-6 its ppf is only promised valid (FR-023).
_FAR_TAIL_PROBABILITY = 1e-12
_EXTREME_PROBABILITY = 1.0 - 1e-6
# A copula-scale logit whose upper tail has probability e^-400, about 1e-174
_TAIL_LOGIT = 400.0

# contracts/python-api.md § Tolerances, empirical beta conditionals (FR-023):
# ppf a relative 1e-8 for p from 0.001 to 0.999, cdf an absolute 1e-10, and
# logpdf an absolute 1e-8 on the log density. A scenario with every mode FREE,
# or whole-line intervals, is held to the same values against the model.
_CONDITIONAL_PPF_RTOL = 1e-8
_CONDITIONAL_CDF_ATOL = 1e-10
_CONDITIONAL_LOGPDF_ATOL = 1e-8


def _support_params(boundedness, method, term_order):
    """Return the marginal settings whose support holds _TO_SUPPORT's data.

    Args:
        boundedness: The marginal's boundedness type.
        method: The marginal's fit method.
        term_order: The marginal's term order.

    Returns:
        MetalogParameters: Lower bound 0 and, for BOUNDED, upper bound 1;
            STRICTLY_UPPER_BOUND's upper bound is 0.
    """
    upper_bound = 1.0 if boundedness == MetalogBoundedness.BOUNDED else 0.0
    return MetalogParameters(
        boundedness=boundedness,
        method=method,
        lower_bound=0.0,
        upper_bound=upper_bound,
        num_terms=_NUM_TERMS,
        term_order=term_order,
    )


# Increasing maps from the real line into each boundedness type's support, as
# _support_params sets it: identity, exp onto (0, inf), z -> -exp(-z) onto
# (-inf, 0), and the logistic function onto (0, 1).
_TO_SUPPORT = {
    MetalogBoundedness.UNBOUNDED: lambda z: z,
    MetalogBoundedness.STRICTLY_LOWER_BOUND: np.exp,
    MetalogBoundedness.STRICTLY_UPPER_BOUND: lambda z: -np.exp(-z),
    MetalogBoundedness.BOUNDED: special.expit,
}

# Quickstart.md scenario 1's columns: exp, logistic and identity
_SCENARIO_BOUNDEDNESS = (
    MetalogBoundedness.STRICTLY_LOWER_BOUND,
    MetalogBoundedness.BOUNDED,
    MetalogBoundedness.UNBOUNDED,
)
_SCENARIO_ENTRIES = [
    _support_params(boundedness, MetalogFitMethod.Feasible, TermOrder.METALOG_2)
    for boundedness in _SCENARIO_BOUNDEDNESS
]

_CROSS_PRODUCT = tuple(
    itertools.product(MetalogBoundedness, MetalogFitMethod, TermOrder)
)
_CROSS_PRODUCT_CASES = tuple(
    (
        f"{boundedness.name.lower()}_{method.name.lower()}_{order.name.lower()}",
        boundedness,
        method,
        order,
    )
    for boundedness, method, order in _CROSS_PRODUCT
)

# One KS test per sampled column: scenario 1's columns and the cross-product's
_BOUNDEDNESS_CASES = tuple(
    (boundedness.name.lower(), boundedness) for boundedness in MetalogBoundedness
)

_NUM_KS_TESTS = len(_IDS) + len(_CROSS_PRODUCT) * len(_CROSS_PRODUCT_IDS)
_KS_ALPHA = _KS_FAMILY_ALPHA / _NUM_KS_TESTS


def _multivariate_t_rows(seed, num_rows, dim):
    """Draw rows of the scenario's multivariate t, on the real line.

    Args:
        seed: The NumPy generator seed.
        num_rows: The number of rows.
        dim: The number of columns.

    Returns:
        np.ndarray: A (num_rows, dim) sample with equal pairwise shape
            correlation _SHAPE_CORRELATION and _DEGREES_OF_FREEDOM.
    """
    shape = np.full((dim, dim), _SHAPE_CORRELATION)
    np.fill_diagonal(shape, 1.0)
    distribution = stats.multivariate_t(
        loc=np.zeros(dim),
        shape=shape,
        df=_DEGREES_OF_FREEDOM,
        seed=np.random.default_rng(seed),
    )
    return distribution.rvs(size=num_rows)


def _map_columns(rows, boundedness_types):
    """Map each column into its boundedness type's support.

    Args:
        rows: A (n, d) sample on the real line.
        boundedness_types: One boundedness type per column.

    Returns:
        np.ndarray: The (n, d) mapped sample.
    """
    return np.column_stack(
        [
            _TO_SUPPORT[boundedness](rows[:, j])
            for j, boundedness in enumerate(boundedness_types)
        ]
    )


@functools.cache
def _scenario_fit():
    """Fit quickstart.md scenario 1's data once, for every test that uses it.

    Returns:
        tuple: The (5,000, 3) mapped data and the fitted model.
    """
    rows = _multivariate_t_rows(_DATA_SEED, _NUM_ROWS, len(_IDS))
    data = _map_columns(rows, _SCENARIO_BOUNDEDNESS)
    return data, fit_copula(data, _SCENARIO_ENTRIES, list(_IDS))


def _assert_settings_match(test_case, marginal, entry):
    """Assert a fitted marginal carries the static settings of its entry.

    Args:
        test_case: The running test case.
        marginal: The fitted metalog.
        entry: The MetalogParameters it was fitted with.
    """
    params = marginal.metalog_params
    for name in ("boundedness", "method", "num_terms", "term_order"):
        test_case.assertEqual(getattr(params, name), getattr(entry, name), name)


def _rv_params(size):
    """Return jax.random sampling parameters with the module's sample seed.

    Args:
        size: The number of draws.

    Returns:
        MetalogRandomVariableParameters: The sampling parameters.
    """
    return MetalogRandomVariableParameters(
        prng_params=JaxUniformDistributionParameters(_SAMPLE_SEED), size=size
    )


def _ks_pvalue(samples, marginal):
    """Return the KS p-value of samples against a marginal's CDF.

    Args:
        samples: One sampled column, shape (size,).
        marginal: The fitted metalog the column should follow.

    Returns:
        float: The two-sided one-sample KS p-value.
    """
    return stats.kstest(
        samples, lambda x: np.asarray(marginal.cdf(jnp.asarray(x)))
    ).pvalue


def _assert_trees_identical(actual, expected):
    """Assert two pytrees share structure and static fields, and every leaf.

    Args:
        actual: The pytree under test.
        expected: The reference pytree.
    """
    np.testing.assert_equal(
        jax.tree_util.tree_structure(actual), jax.tree_util.tree_structure(expected)
    )
    expected_leaves = jax.tree_util.tree_leaves(expected)
    actual_leaves = jax.tree_util.tree_leaves_with_path(actual)
    for (path, actual_leaf), expected_leaf in zip(
        actual_leaves, expected_leaves, strict=True
    ):
        np.testing.assert_array_equal(
            actual_leaf, expected_leaf, err_msg=jax.tree_util.keystr(path)
        )


class FitAndSampleScenarioTest(parameterized.TestCase):
    """Quickstart.md scenario 1: fit 3 mapped t columns, then sample."""

    @classmethod
    def setUpClass(cls):
        """Fit the scenario's data once and draw 10,000 joint rows."""
        super().setUpClass()
        cls.data, cls.model = _scenario_fit()
        cls.samples = np.asarray(cls.model.rvs(_rv_params(_NUM_DRAWS)))

    def test_model_holds_three_certified_marginals(self):
        """Each column has a marginal with its settings that passes the certificate."""
        self.assertLen(self.model.marginals, len(_IDS))
        for marginal, entry in zip(
            self.model.marginals, _SCENARIO_ENTRIES, strict=True
        ):
            _assert_settings_match(self, marginal, entry)
            engine = get_engine(marginal.num_terms, marginal.term_order)
            self.assertTrue(bool(is_feasible(engine, marginal.a)))

    def test_rvs_returns_one_row_per_draw(self):
        """Sampling returns a (size, d) array of finite values."""
        self.assertEqual(self.samples.shape, (_NUM_DRAWS, len(_IDS)))
        self.assertTrue(np.all(np.isfinite(self.samples)))

    @parameterized.named_parameters(
        ("exp_and_logistic", 0, 1),
        ("exp_and_identity", 0, 2),
        ("logistic_and_identity", 1, 2),
    )
    def test_samples_keep_the_data_kendall_tau(self, first, second):
        """Each pair's sample tau is within sampling error of the data's tau."""
        data_tau = stats.kendalltau(self.data[:, first], self.data[:, second])
        sample_tau = stats.kendalltau(self.samples[:, first], self.samples[:, second])
        np.testing.assert_allclose(
            sample_tau.statistic, data_tau.statistic, rtol=0, atol=_TAU_TOLERANCE
        )

    @parameterized.named_parameters(
        ("exp", 0),
        ("logistic", 1),
        ("identity", 2),
    )
    def test_each_sampled_column_follows_its_marginal(self, column):
        """A KS test doesn't reject the sampled column against its marginal."""
        pvalue = _ks_pvalue(self.samples[:, column], self.model.marginals[column])
        self.assertGreater(pvalue, _KS_ALPHA)


class DensityAndCdfScenarioTest(parameterized.TestCase):
    """Quickstart.md scenario 2, empirical beta: densities and CDFs inside."""

    @classmethod
    def setUpClass(cls):
        """Fit scenario 1's model and place 100 interior points.

        The points are uniform on [0.05, 0.95]^3 on the copula scale, mapped to
        each variable's scale by its marginal's ppf.
        """
        super().setUpClass()
        _, cls.model = _scenario_fit()
        rng = np.random.default_rng(_POINTS_SEED)
        cls.uniforms = rng.uniform(
            _INTERIOR_LOW, _INTERIOR_HIGH, size=(_NUM_POINTS, len(_IDS))
        )
        cls.points = _to_variable_scale(cls.model, cls.uniforms)

    def _stepped_uniforms(self, column):
        """Return the interior points with one coordinate stepped up.

        Args:
            column: The coordinate to step up by _PROBABILITY_STEP.

        Returns:
            np.ndarray: A copy of the copula-scale points.
        """
        stepped = self.uniforms.copy()
        stepped[:, column] += _PROBABILITY_STEP
        return stepped

    def test_log_density_is_finite_and_density_positive(self):
        """The log density is finite and the density positive at interior points."""
        logpdf = np.asarray(self.model.logpdf(self.points))
        pdf = np.asarray(self.model.pdf(self.points))
        self.assertEqual(logpdf.shape, (_NUM_POINTS,))
        self.assertTrue(np.all(np.isfinite(logpdf)))
        self.assertTrue(np.all(pdf > 0.0))

    @parameterized.named_parameters(("cdf", "cdf"), ("copula_cdf", "copula_cdf"))
    def test_cdf_lies_in_the_unit_interval(self, method):
        """The joint and copula CDFs are in [0, 1] at every interior point."""
        points = self.uniforms if method == "copula_cdf" else self.points
        values = np.asarray(getattr(self.model, method)(points))
        self.assertEqual(values.shape, (_NUM_POINTS,))
        self.assertTrue(np.all((values >= 0.0) & (values <= 1.0)))

    @parameterized.named_parameters(
        ("exp", 0),
        ("logistic", 1),
        ("identity", 2),
    )
    def test_cdf_does_not_decrease_as_a_coordinate_grows(self, column):
        """Stepping one coordinate up never lowers the joint cdf."""
        stepped = _to_variable_scale(self.model, self._stepped_uniforms(column))
        before = np.asarray(self.model.cdf(self.points))
        after = np.asarray(self.model.cdf(stepped))
        self.assertTrue(np.all(after >= before - _CDF_MONOTONE_ATOL))

    @parameterized.named_parameters(
        ("exp", 0),
        ("logistic", 1),
        ("identity", 2),
    )
    def test_copula_cdf_does_not_decrease_as_a_coordinate_grows(self, column):
        """Stepping one uniform up never lowers copula_cdf."""
        before = np.asarray(self.model.copula_cdf(self.uniforms))
        after = np.asarray(self.model.copula_cdf(self._stepped_uniforms(column)))
        self.assertTrue(np.all(after >= before - _CDF_MONOTONE_ATOL))


class PrefittedMarginalScenarioTest(parameterized.TestCase):
    """Quickstart.md scenario 3: column 0's metalog fitted on a long history."""

    @classmethod
    def setUpClass(cls):
        """Draw the data and a 50,000-row history, and fit column 0's history.

        The history comes from the same multivariate t as the data, after the
        data's rows, and is mapped the same way.
        """
        super().setUpClass()
        rows = _multivariate_t_rows(
            _DATA_SEED, _NUM_ROWS + _NUM_HISTORY_ROWS, len(_IDS)
        )
        mapped = _map_columns(rows, _SCENARIO_BOUNDEDNESS)
        cls.data = mapped[:_NUM_ROWS]
        history = MetalogInputData.from_values(
            jnp.asarray(mapped[_NUM_ROWS:, 0]), DEFAULT_Y, False
        )
        cls.supplied = fit(history, _SCENARIO_ENTRIES[0])
        cls.entries = [cls.supplied, *_SCENARIO_ENTRIES[1:]]

    def test_supplied_marginal_is_kept_identical(self):
        """model.marginals[0] is the supplied metalog, bit for bit."""
        model = fit_copula(self.data, self.entries, list(_IDS))
        _assert_trees_identical(model.marginals[0], self.supplied)

    def test_value_below_the_supplied_lower_bound_fails_naming_column_0(self):
        """A column-0 value below the supplied marginal's bound 0 is rejected."""
        data = self.data.copy()
        data[5, 0] = -0.5
        with self.assertRaisesRegex(ValueError, r"column 0\b"):
            fit_copula(data, self.entries, list(_IDS))


def _json_numbers(node):
    """Yield every number in a parsed JSON value, at any depth.

    Args:
        node: A value json.loads returned.

    Yields:
        float: Each number, as a float.
    """
    if isinstance(node, dict):
        for value in node.values():
            yield from _json_numbers(value)
    elif isinstance(node, list):
        for value in node:
            yield from _json_numbers(value)
    elif isinstance(node, (int, float)) and not isinstance(node, bool):
        yield float(node)


class SaveAndReloadScenarioTest(parameterized.TestCase):
    """Quickstart.md scenario 4, model part: dumps then loads, save then load."""

    @classmethod
    def setUpClass(cls):
        """Fit scenario 1's model once and serialize it."""
        super().setUpClass()
        cls.data, cls.model = _scenario_fit()
        cls.saved = cls.model.dumps()
        cls.points = cls.data[:_NUM_POINTS]

    def _reloaded(self, route):
        """Reload the model by one of the two routes.

        Args:
            route: "string" for dumps and loads, "file" for save and load.

        Returns:
            MetalogCopula: The reloaded model.
        """
        if route == "string":
            return MetalogCopula.loads(self.saved)
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "model.json"
            self.model.save(path)
            return MetalogCopula.load(path)

    @parameterized.named_parameters(("dumps_loads", "string"), ("save_load", "file"))
    def test_reloaded_model_gives_identical_outputs(self, route):
        """logpdf, cdf and rvs (same seed) are bit-for-bit those of the original."""
        reloaded = self._reloaded(route)
        for method in ("logpdf", "cdf"):
            with self.subTest(method=method):
                np.testing.assert_array_equal(
                    getattr(reloaded, method)(self.points),
                    getattr(self.model, method)(self.points),
                )
        np.testing.assert_array_equal(
            reloaded.rvs(_rv_params(_NUM_DRAWS)),
            self.model.rvs(_rv_params(_NUM_DRAWS)),
        )

    def test_json_holds_the_ranks_but_no_data_value(self):
        """The parameters carry the ranks, and no number in the JSON is a datum."""
        saved = json.loads(self.saved)
        self.assertIn("ranks", saved["parameters"])
        data_values = set(self.data.ravel().tolist())
        self.assertEmpty(data_values.intersection(_json_numbers(saved)))

    def test_each_marginal_is_in_the_metalog_json_format(self):
        """Each marginal is its class name and json.loads(marginal.dumps())."""
        saved = json.loads(self.saved)
        self.assertLen(saved["marginals"], len(_IDS))
        for column, (stored, marginal) in enumerate(
            zip(saved["marginals"], self.model.marginals, strict=True)
        ):
            with self.subTest(column=column):
                self.assertEqual(
                    stored,
                    {
                        "type": type(marginal).__name__,
                        "model": json.loads(marginal.dumps()),
                    },
                )


def _scenario_condition(model, equal_value):
    """Return quickstart.md scenario 5's mixed condition on a 3-variable model.

    Column 0 is EQUAL at equal_value, column 1 an INTERVAL above its marginal's
    0.9 quantile, and column 2 FREE.

    Args:
        model: The fitted 3-variable copula.
        equal_value: Column 0's value, on its scale.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: The modes, lower and upper
            arrays ``condition`` takes, each of shape (3,).
    """
    interval_lower = float(model.marginals[1].ppf(jnp.asarray(_INTERVAL_LEVEL)))
    modes = np.array([_EQUAL, _INTERVAL, _FREE])
    lower = np.array([equal_value, interval_lower, -np.inf])
    upper = np.full(len(modes), np.inf)
    return modes, lower, upper


def _level_condition(model, condition):
    """Return a condition given as marginal levels, on each variable's scale.

    Args:
        model: The fitted copula whose marginals map the levels.
        condition: One (mode, lower level, upper level) per variable. Level 0 is
            -inf, level 1 is +inf, and any other level is the marginal's
            quantile there. EQUAL reads its lower level.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: The modes, lower and upper
            arrays ``condition`` takes, each of shape (d,).
    """

    def value(marginal, level):
        if level <= 0.0:
            return -np.inf
        if level >= 1.0:
            return np.inf
        return float(marginal.ppf(jnp.asarray(level)))

    modes = np.array([mode for mode, _, _ in condition])
    lower, upper = (
        np.array(
            [
                value(marginal, entry[side])
                for marginal, entry in zip(model.marginals, condition, strict=True)
            ]
        )
        for side in (1, 2)
    )
    return modes, lower, upper


def _to_variable_scale(model, uniforms):
    """Map copula-scale points to each variable's scale by its marginal ppf.

    Args:
        model: The fitted copula.
        uniforms: A (m, d) array in (0, 1).

    Returns:
        np.ndarray: The (m, d) points on the variables' scales.
    """
    return np.column_stack(
        [
            np.asarray(marginal.ppf(jnp.asarray(uniforms[:, j])))
            for j, marginal in enumerate(model.marginals)
        ]
    )


def _probability_rows(probabilities, dim):
    """Repeat each probability across d columns.

    Args:
        probabilities: The probabilities, shape (m,).
        dim: The number of variables.

    Returns:
        np.ndarray: A (m, d) array whose row i is probabilities[i].
    """
    return np.repeat(np.asarray(probabilities)[:, None], dim, axis=1)


def _reference(model, modes, lower, upper):
    """Return the NumPy reference of a conditioned empirical beta model.

    Args:
        model: The fitted empirical beta copula.
        modes: The ConditionMode values, shape (d,).
        lower: The EQUAL values and INTERVAL lower ends, shape (d,).
        upper: The INTERVAL upper ends, shape (d,).

    Returns:
        reference.EmpiricalBetaConditionalReference: The reference, on the
            model's unpadded ranks.
    """
    ranks = np.asarray(model.ranks)[: int(model.num_rows)]
    return reference.EmpiricalBetaConditionalReference(
        ranks, model.marginals, modes, lower, upper
    )


def _assert_quantiles_match(actual, expected, err_msg=""):
    """Assert quantiles within a relative 1e-8 of each column's largest magnitude.

    A column's quantiles can pass through 0, where a relative tolerance on each
    value means nothing, so the 1e-8 is taken of the column's scale.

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


def _assert_samples_satisfy(test_case, samples, modes, lower, upper):
    """Assert EQUAL columns repeat their value and INTERVAL ones lie inside.

    Args:
        test_case: The running test case.
        samples: The (size, d) conditional samples.
        modes: The ConditionMode values, shape (d,).
        lower: The EQUAL values and INTERVAL lower ends, shape (d,).
        upper: The INTERVAL upper ends, shape (d,).
    """
    test_case.assertTrue(np.all(np.isfinite(samples)))
    for j, column in enumerate(samples.T):
        if modes[j] == _EQUAL:
            np.testing.assert_array_equal(column, np.full(len(column), lower[j]))
        elif modes[j] == _INTERVAL:
            test_case.assertTrue(np.all(column > lower[j]), msg=f"column {j}")
            test_case.assertTrue(np.all(column <= upper[j]), msg=f"column {j}")


class ConditionedSaveAndReloadScenarioTest(parameterized.TestCase):
    """Quickstart.md scenario 4, scenario part: a conditioned scenario reloaded."""

    @classmethod
    def setUpClass(cls):
        """Condition scenario 1's model on scenario 5's condition, and save it."""
        super().setUpClass()
        cls.data, cls.model = _scenario_fit()
        cls.condition = _scenario_condition(cls.model, _SCENARIO_EQUAL_VALUE)
        cls.scenario = cls.model.condition(*cls.condition)
        cls.saved = cls.scenario.dumps()
        cls.points = cls.data[:_NUM_POINTS]
        cls.probabilities = _probability_rows(_PROBABILITIES, len(_IDS))

    def _reloaded(self, route):
        """Reload the scenario by one of the two routes.

        Args:
            route: "string" for dumps and loads, "file" for save and load.

        Returns:
            ConditionalMetalogCopula: The reloaded scenario.
        """
        scenario_class = copula_base.ConditionalMetalogCopula
        if route == "string":
            return scenario_class.loads(self.saved)
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "scenario.json"
            self.scenario.save(path)
            return scenario_class.load(path)

    @parameterized.named_parameters(("dumps_loads", "string"), ("save_load", "file"))
    def test_reloaded_scenario_gives_identical_outputs(self, route):
        """logpdf, cdf, ppf and rvs (same seed) are bit-for-bit the original's."""
        reloaded = self._reloaded(route)
        queries = {
            "logpdf": self.points,
            "cdf": self.points,
            "ppf": self.probabilities,
        }
        for method, query in queries.items():
            with self.subTest(method=method):
                np.testing.assert_array_equal(
                    getattr(reloaded, method)(query),
                    getattr(self.scenario, method)(query),
                )
        np.testing.assert_array_equal(
            reloaded.rvs(_rv_params(_NUM_DRAWS)),
            self.scenario.rvs(_rv_params(_NUM_DRAWS)),
        )

    def test_json_holds_the_parent_and_the_conditions_as_given(self):
        """The file holds the parent, the modes, and the bounds with null for ±inf."""
        saved = json.loads(self.saved)
        modes, lower, _ = self.condition
        self.assertEqual(saved["format"], "metalog_jax.copula.conditional")
        self.assertEqual(saved["format_version"], 1)
        self.assertEqual(saved["parent"], json.loads(self.model.dumps()))
        self.assertEqual(saved["modes"], modes.tolist())
        self.assertEqual(saved["lower"], [lower[0], lower[1], None])
        self.assertEqual(saved["upper"], [None, None, None])


class ConditioningScenarioTest(parameterized.TestCase):
    """Quickstart.md scenario 5, empirical beta: EQUAL, INTERVAL and FREE at once."""

    @classmethod
    def setUpClass(cls):
        """Condition scenario 1's model on column 0 = 14 and column 1 above q90."""
        super().setUpClass()
        cls.data, cls.model = _scenario_fit()
        cls.condition = _scenario_condition(cls.model, _SCENARIO_EQUAL_VALUE)
        cls.scenario = cls.model.condition(*cls.condition)

    def test_samples_satisfy_the_condition(self):
        """Every row has column 0 equal to 14 and column 1 above q90 (SC-004)."""
        samples = np.asarray(self.scenario.rvs(_rv_params(_NUM_DRAWS)))
        self.assertEqual(samples.shape, (_NUM_DRAWS, len(_IDS)))
        _assert_samples_satisfy(self, samples, *self.condition)

    def test_cdf_inverts_ppf_of_the_free_variable(self):
        """cdf(ppf(p)) is p for the free column 2, at p = 0.9 among others."""
        probabilities = _probability_rows(_PROBABILITIES, len(_IDS))
        quantiles = self.scenario.ppf(probabilities)
        recovered = np.asarray(self.scenario.cdf(quantiles))
        # Empirical beta conditional cdf: an absolute 1e-10 (contracts/python-api.md
        # § Tolerances, "Empirical beta conditional cdf")
        np.testing.assert_allclose(
            recovered[:, _FREE_COLUMN],
            probabilities[:, _FREE_COLUMN],
            rtol=0,
            atol=_CONDITIONAL_CDF_ATOL,
        )

    def test_a_second_pattern_compiles_nothing_new(self):
        """A jitted condition-and-evaluate compiles once for two mode patterns."""

        def evaluate(model, modes, lower, upper, points, probabilities):
            scenario = model.condition(modes, lower, upper)
            return (
                scenario.logpdf(points),
                scenario.cdf(points),
                scenario.ppf(probabilities),
            )

        jitted = jax.jit(checkify.checkify(evaluate))
        points = jnp.asarray(self.data[:_NUM_POINTS])
        probabilities = jnp.asarray(_probability_rows(_PROBABILITIES, len(_IDS)))
        second = _level_condition(self.model, _SECOND_PATTERN)
        for modes, lower, upper in (self.condition, second):
            error, _ = jitted(
                self.model,
                jnp.asarray(modes),
                jnp.asarray(lower),
                jnp.asarray(upper),
                points,
                probabilities,
            )
            error.throw()
        self.assertEqual(jitted._cache_size(), 1)


class ConditioningEdgesScenarioTest(parameterized.TestCase):
    """Quickstart.md scenario 6: the edges of conditioning, empirical beta."""

    @classmethod
    def setUpClass(cls):
        """Fit scenario 1's model, whose column 0 is bounded below by 0."""
        super().setUpClass()
        cls.data, cls.model = _scenario_fit()
        cls.uniforms = np.random.default_rng(_POINTS_SEED).uniform(
            _INTERIOR_LOW, _INTERIOR_HIGH, size=(_NUM_POINTS, len(_IDS))
        )
        cls.points = _to_variable_scale(cls.model, cls.uniforms)

    def _condition_column_0(self, mode, lower, upper):
        """Condition column 0 alone and leave the others FREE.

        Args:
            mode: Column 0's ConditionMode value.
            lower: Column 0's EQUAL value or INTERVAL lower end.
            upper: Column 0's INTERVAL upper end.

        Returns:
            ConditionalMetalogCopula: The scenario.
        """
        free = len(_IDS) - 1
        return self.model.condition(
            np.array([mode, *[_FREE] * free]),
            np.array([lower, *[-np.inf] * free]),
            np.array([upper, *[np.inf] * free]),
        )

    def test_equal_on_the_lower_bound_fails_as_below_it(self):
        """EQUAL at the bound 0 fails with the same error as EQUAL at -1."""
        errors = []
        for value in (0.0, -1.0):
            with self.assertRaises(ValueError) as raised:
                self._condition_column_0(_EQUAL, value, np.inf)
            errors.append(raised.exception)
        self.assertIs(type(errors[0]), type(errors[1]))

    def test_interval_from_the_lower_bound_is_accepted(self):
        """INTERVAL (0, inf) is a valid condition, and its samples lie above 0."""
        scenario = self._condition_column_0(_INTERVAL, 0.0, np.inf)
        samples = np.asarray(scenario.rvs(_rv_params(_NUM_DRAWS)))
        self.assertTrue(np.all(samples[:, 0] > 0.0))

    def test_interval_below_the_support_is_clipped_but_stored_as_given(self):
        """INTERVAL (-0.2, 5) gives the results of (0, 5), and keeps -0.2.

        Both lower ends are at or below the support, so both become the same
        copula-scale logit, -inf, and every output is identical.
        """
        clipped = self._condition_column_0(_INTERVAL, _BELOW_SUPPORT, _INTERVAL_TOP)
        at_bound = self._condition_column_0(_INTERVAL, 0.0, _INTERVAL_TOP)
        self.assertEqual(float(np.asarray(clipped.lower)[0]), _BELOW_SUPPORT)
        outputs = {
            "logpdf": lambda s: s.logpdf(self.points),
            "cdf": lambda s: s.cdf(self.points),
            "ppf": lambda s: s.ppf(self.uniforms),
            "rvs": lambda s: s.rvs(_rv_params(_NUM_DRAWS)),
        }
        for name, output in outputs.items():
            with self.subTest(method=name):
                np.testing.assert_array_equal(output(clipped), output(at_bound))

    @parameterized.named_parameters(
        ("every_mode_free", _FREE),
        ("whole_line_intervals", _INTERVAL),
    )
    def test_unconstrained_scenario_matches_the_model(self, mode):
        """Every variable FREE, or in (-inf, inf), gives the model's own outputs."""
        dim = len(_IDS)
        scenario = self.model.condition(
            np.full(dim, mode), np.full(dim, -np.inf), np.full(dim, np.inf)
        )
        # A scenario with every mode FREE, or whole-line intervals: logpdf an
        # absolute 1e-8, cdf an absolute 1e-10, ppf a relative 1e-8
        # (contracts/python-api.md § Tolerances)
        np.testing.assert_allclose(
            np.asarray(scenario.logpdf(self.points)),
            np.asarray(self.model.logpdf(self.points)),
            rtol=0,
            atol=_CONDITIONAL_LOGPDF_ATOL,
        )
        np.testing.assert_allclose(
            np.asarray(scenario.cdf(self.points)),
            self.uniforms,
            rtol=0,
            atol=_CONDITIONAL_CDF_ATOL,
        )
        _assert_quantiles_match(scenario.ppf(self.uniforms), self.points)

    def test_every_mode_equal_repeats_the_values(self):
        """Every variable EQUAL: rvs rows repeat the values, and logpdf is 0."""
        dim = len(_IDS)
        values = self.points[0]
        scenario = self.model.condition(
            np.full(dim, _EQUAL), values, np.full(dim, np.inf)
        )
        samples = np.asarray(scenario.rvs(_rv_params(_NUM_DRAWS)))
        np.testing.assert_array_equal(samples, np.tile(values, (_NUM_DRAWS, 1)))
        np.testing.assert_array_equal(
            np.asarray(scenario.logpdf(self.points)), np.zeros(_NUM_POINTS)
        )

    def test_far_tail_interval_keeps_accurate_quantiles(self):
        """Column 1 above its 1 - 1e-12 quantile: ppf matches the reference.

        The interval's probability is 1e-12, the edge of FR-023's accuracy
        promise, so p from 0.001 to 0.999 is held to a relative 1e-8 (contracts/
        python-api.md § Tolerances, "Empirical beta conditional ppf"). At
        p = 1 - 1e-6 the quantile is only promised valid: finite and inside the
        interval.
        """
        dim = len(_IDS)
        far_tail = float(
            self.model.marginals[1].ppf(jnp.asarray(1.0 - _FAR_TAIL_PROBABILITY))
        )
        modes = np.array([_FREE, _INTERVAL, _FREE])
        lower = np.array([-np.inf, far_tail, -np.inf])
        upper = np.full(dim, np.inf)
        scenario = self.model.condition(modes, lower, upper)
        probabilities = _probability_rows(_PROBABILITIES, dim)
        expected = _reference(self.model, modes, lower, upper).ppf(probabilities)
        _assert_quantiles_match(scenario.ppf(probabilities), expected)
        extreme = np.asarray(
            scenario.ppf(_probability_rows([_EXTREME_PROBABILITY], dim))
        )[0]
        self.assertTrue(np.all(np.isfinite(extreme)))
        self.assertGreater(extreme[1], far_tail)
        self.assertLessEqual(extreme[1], float(self.model.marginals[1].upper_bound))

    def test_interval_of_negligible_probability_fails(self):
        """Columns 0 and 2 both in their e^-400 upper tails: below 1e-300, rejected.

        Each tail alone has probability e^-400, about 1e-174, and the two
        together at most n e^-800, about 1e-344.
        """
        tails = [
            float(marginal._ppf_logit(jnp.asarray(_TAIL_LOGIT)))
            for marginal in self.model.marginals
        ]
        modes = np.array([_INTERVAL, _FREE, _INTERVAL])
        lower = np.array([tails[0], -np.inf, tails[2]])
        with self.assertRaises(ValueError):
            self.model.condition(modes, lower, np.full(len(_IDS), np.inf))

    def test_batch_of_conditions_matches_conditions_one_at_a_time(self):
        """(4, 3) arrays give a scenario whose slice k matches condition k alone.

        FR-022 promises "matches", so each output is held to its row of
        contracts/python-api.md § Tolerances: logpdf an absolute 1e-8, cdf an
        absolute 1e-10, ppf and rvs a relative 1e-8. A batched scenario's leaves
        carry the leading axis, so it's evaluated through jax.vmap.
        """
        conditions = [
            _scenario_condition(self.model, _SCENARIO_EQUAL_VALUE),
            *(_level_condition(self.model, levels) for levels in _BATCH_CONDITIONS),
        ]
        modes, lower, upper = (
            np.stack(parts) for parts in zip(*conditions, strict=True)
        )
        batched = self.model.condition(modes, lower, upper)
        outputs = {
            "logpdf": lambda s: s.logpdf(self.points),
            "cdf": lambda s: s.cdf(self.points),
            "ppf": lambda s: s.ppf(self.uniforms),
            "rvs": lambda s: s.rvs(_rv_params(_NUM_DRAWS)),
        }
        batched_outputs = {
            name: np.asarray(jax.vmap(output)(batched))
            for name, output in outputs.items()
        }
        for k, condition in enumerate(conditions):
            single = self.model.condition(*condition)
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


class _ConditionedCase(NamedTuple):
    """A boundedness type's model, condition, scenario and NumPy reference.

    Attributes:
        model: The fitted 3-variable copula.
        condition: The modes, lower and upper arrays.
        scenario: The conditioned scenario.
        expected: The NumPy reference of the same condition.
    """

    model: MetalogCopula
    condition: tuple
    scenario: object
    expected: reference.EmpiricalBetaConditionalReference


class BoundednessMethodTermOrderTest(parameterized.TestCase):
    """Every boundedness type, fit method and term order, at d = 2."""

    @classmethod
    def setUpClass(cls):
        """Fit and sample each of the 24 cases once.

        Both columns of a case share its settings, broadcast as one entry, and
        are mapped into its support from the same multivariate t rows.
        """
        super().setUpClass()
        rows = _multivariate_t_rows(
            _CROSS_PRODUCT_DATA_SEED,
            _CROSS_PRODUCT_NUM_ROWS,
            len(_CROSS_PRODUCT_IDS),
        )
        cls.fits = {}
        for boundedness, method, order in _CROSS_PRODUCT:
            data = _map_columns(rows, (boundedness,) * len(_CROSS_PRODUCT_IDS))
            entry = _support_params(boundedness, method, order)
            model = fit_copula(data, entry, list(_CROSS_PRODUCT_IDS))
            samples = np.asarray(model.rvs(_rv_params(_CROSS_PRODUCT_NUM_DRAWS)))
            cls.fits[boundedness, method, order] = (model, samples)

    @parameterized.named_parameters(*_CROSS_PRODUCT_CASES)
    def test_samples_lie_inside_the_support(self, boundedness, method, order):
        """Every sampled value is finite and strictly inside its support."""
        _, samples = self.fits[boundedness, method, order]
        entry = _support_params(boundedness, method, order)
        self.assertEqual(
            samples.shape, (_CROSS_PRODUCT_NUM_DRAWS, len(_CROSS_PRODUCT_IDS))
        )
        self.assertTrue(np.all(np.isfinite(samples)))
        if boundedness in {
            MetalogBoundedness.STRICTLY_LOWER_BOUND,
            MetalogBoundedness.BOUNDED,
        }:
            self.assertTrue(np.all(samples > entry.lower_bound))
        if boundedness in {
            MetalogBoundedness.STRICTLY_UPPER_BOUND,
            MetalogBoundedness.BOUNDED,
        }:
            self.assertTrue(np.all(samples < entry.upper_bound))

    @parameterized.named_parameters(*_CROSS_PRODUCT_CASES)
    def test_each_sampled_column_follows_its_marginal(self, boundedness, method, order):
        """A KS test doesn't reject either sampled column against its marginal."""
        model, samples = self.fits[boundedness, method, order]
        for column, marginal in enumerate(model.marginals):
            with self.subTest(column=column):
                _assert_settings_match(
                    self, marginal, _support_params(boundedness, method, order)
                )
                pvalue = _ks_pvalue(samples[:, column], marginal)
                self.assertGreater(pvalue, _KS_ALPHA)


class ConditioningBoundednessTest(parameterized.TestCase):
    """Scenario 5's mixed condition on each boundedness type, against the reference.

    Every column of a case shares its boundedness type, so the type is
    conditioned (column 0 EQUAL, column 1 INTERVAL) and queried (column 1
    INTERVAL, column 2 FREE) at once (SC-002).
    """

    @classmethod
    def setUpClass(cls):
        """Fit, condition and build the reference for each boundedness type once.

        Each case's columns are mapped into its support from the same
        multivariate t rows. Column 0 is EQUAL at its marginal's 0.75 quantile,
        column 1 an INTERVAL above its 0.9 quantile to +inf, which a bounded or
        upper-bounded marginal clips to its support, and column 2 FREE.
        """
        super().setUpClass()
        rows = _multivariate_t_rows(
            _CONDITIONING_DATA_SEED, _CONDITIONING_NUM_ROWS, len(_IDS)
        )
        cls.cases = {}
        for boundedness in MetalogBoundedness:
            data = _map_columns(rows, (boundedness,) * len(_IDS))
            entry = _support_params(
                boundedness, MetalogFitMethod.Feasible, TermOrder.METALOG_2
            )
            model = fit_copula(data, entry, list(_IDS))
            equal_value = float(model.marginals[0].ppf(jnp.asarray(_EQUAL_LEVEL)))
            condition = _scenario_condition(model, equal_value)
            cls.cases[boundedness] = _ConditionedCase(
                model=model,
                condition=condition,
                scenario=model.condition(*condition),
                expected=_reference(model, *condition),
            )

    def _grid_points(self, case):
        """Points below, inside and above column 1's interval, and inside it.

        Args:
            case: The boundedness type's conditioned case.

        Returns:
            np.ndarray: The grid's quantiles on each variable's scale, then the
                reference's conditional quantiles at interior probabilities.
        """
        dim = len(_IDS)
        grid = _to_variable_scale(case.model, _probability_rows(_GRID_LEVELS, dim))
        inside = case.expected.ppf(_probability_rows(_INTERIOR_PROBABILITIES, dim))
        return np.concatenate([grid, inside])

    @parameterized.named_parameters(*_BOUNDEDNESS_CASES)
    def test_samples_satisfy_the_condition(self, boundedness):
        """EQUAL repeats its value and INTERVAL lies in (lower, upper] (SC-004)."""
        case = self.cases[boundedness]
        samples = np.asarray(case.scenario.rvs(_rv_params(_CROSS_PRODUCT_NUM_DRAWS)))
        self.assertEqual(samples.shape, (_CROSS_PRODUCT_NUM_DRAWS, len(_IDS)))
        _assert_samples_satisfy(self, samples, *case.condition)

    @parameterized.named_parameters(*_BOUNDEDNESS_CASES)
    def test_ppf_matches_the_reference(self, boundedness):
        """Each variable's conditional quantile, at p from 0.001 to 0.999."""
        case = self.cases[boundedness]
        probabilities = _probability_rows(_PROBABILITIES, len(_IDS))
        # Empirical beta conditional ppf: a relative 1e-8 for p in [0.001, 0.999]
        # (contracts/python-api.md § Tolerances)
        _assert_quantiles_match(
            case.scenario.ppf(probabilities), case.expected.ppf(probabilities)
        )

    @parameterized.named_parameters(*_BOUNDEDNESS_CASES)
    def test_cdf_matches_the_reference(self, boundedness):
        """Each variable's conditional CDF, 0 below the interval and 1 above it."""
        case = self.cases[boundedness]
        points = self._grid_points(case)
        # Empirical beta conditional cdf: an absolute 1e-10 (contracts/python-api.md
        # § Tolerances)
        np.testing.assert_allclose(
            np.asarray(case.scenario.cdf(points)),
            case.expected.cdf(points),
            rtol=0,
            atol=_CONDITIONAL_CDF_ATOL,
        )

    @parameterized.named_parameters(*_BOUNDEDNESS_CASES)
    def test_logpdf_matches_the_reference(self, boundedness):
        """The conditional log density, -inf outside the conditioned support."""
        case = self.cases[boundedness]
        points = self._grid_points(case)
        # Empirical beta conditional logpdf: an absolute 1e-8 on the log density
        # (contracts/python-api.md § Tolerances); both are -inf at the same points
        np.testing.assert_allclose(
            np.asarray(case.scenario.logpdf(points)),
            case.expected.logpdf(points),
            rtol=0,
            atol=_CONDITIONAL_LOGPDF_ATOL,
        )


if __name__ == "__main__":
    absltest.main()
