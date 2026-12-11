# Copyright: Travis Jefferies 2026
"""Integration tests for the empirical beta metalog copula, end to end.

These tests turn quickstart.md's manual scenarios 1, 2 (the empirical beta part),
3 and 4 (the model part) into automated checks of ``fit_copula``
(contracts/python-api.md § Fitting) and the fitted ``MetalogCopula``:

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
   format (contracts/json-format.md § Joint model).

A cross-product covers the four boundedness types, the three fit methods and
both term orders (Principle VI) at d = 2: each sampled column lies inside its
marginal's support and passes a KS test against it. Each boundedness type maps
the multivariate t data into its support, as tests/integration/test_metalog_ks.py
fits each boundedness type to a distribution on its support.

The empirical beta copula's margins are exactly uniform for tie-free data
(SC-003), and every column here is continuous, so each sampled column follows
its marginal exactly and the KS null hypothesis holds. Every seed is fixed.
"""

import functools
import itertools
import json
import pathlib
import tempfile

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from scipy import special, stats

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogInputData,
    MetalogParameters,
    MetalogRandomVariableParameters,
)
from metalog_jax.copula.base import MetalogCopula
from metalog_jax.copula.fit import fit_copula
from metalog_jax.feasibility import TermOrder, get_engine, is_feasible
from metalog_jax.metalog import fit
from metalog_jax.utils import DEFAULT_Y, JaxUniformDistributionParameters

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
        cls.points = cls._to_variable_scale(cls.uniforms)

    @classmethod
    def _to_variable_scale(cls, uniforms):
        """Map copula-scale points to each variable's scale by its marginal ppf.

        Args:
            uniforms: A (m, d) array in (0, 1).

        Returns:
            np.ndarray: The (m, d) points on the variables' scales.
        """
        return np.column_stack(
            [
                np.asarray(marginal.ppf(jnp.asarray(uniforms[:, j])))
                for j, marginal in enumerate(cls.model.marginals)
            ]
        )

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
        stepped = self._to_variable_scale(self._stepped_uniforms(column))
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


if __name__ == "__main__":
    absltest.main()
