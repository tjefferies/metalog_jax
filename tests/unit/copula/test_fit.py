# Copyright: Travis Jefferies 2026
"""Tests for ``fit_copula`` on 2-D data and the empirical beta family.

``fit_copula(data, marginals, variable_ids, *, family, df, row_stream_id)``
(contracts/python-api.md § Fitting) fits one metalog marginal per column and
the empirical beta copula from the data's average ranks. Each column's entry
(data-model.md § Marginal entry) is a ``MetalogParameters``, fitted with the
existing ``fit`` from ``MetalogInputData.from_values(column, DEFAULT_Y,
False)``; an ``SPTMetalogParameters``, fitted with ``fit_spt_metalog``; or a
fitted ``Metalog`` or ``SPTMetalog``, used unchanged. A single entry broadcasts
to every column (research.md R13).

The tests cover each entry kind, the variable IDs and the default row stream
ID (research.md R14), the shared and empirical beta rows of the Raises table,
the constant-column rule (FR-010), determinism on tied data (FR-007), and the
transforms of research.md R16: ``checkify.checkify(jax.jit(...))`` and
``jax.vmap`` over the data. Error messages that the contract says name the
column are matched against ``column <j>``, with j the zero-based column index.

"Identical" means bit-for-bit, asserted with ``numpy.testing.assert_array_equal``
(research.md R22). Batched and jitted fits are held to the Feasible solver's
tolerance on marginal coefficients, as contracts/python-api.md § Tolerances
states for batched fits, and the copula parameters are identical.
"""

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from jax.experimental import checkify
from scipy import stats

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogInputData,
    MetalogParameters,
    SPTMetalogParameters,
)
from metalog_jax.copula._ranks import padded_row_count
from metalog_jax.copula.empirical_beta import EmpiricalBetaMetalogCopula
from metalog_jax.copula.enums import CopulaFamily, DependenceEstimator
from metalog_jax.copula.fit import fit_copula
from metalog_jax.feasibility import DEFAULT_TERM_ORDER
from metalog_jax.metalog import Metalog, SPTMetalog, fit, fit_spt_metalog
from metalog_jax.utils import DEFAULT_Y

_SEED = 20261211
_NUM_ROWS = 300
_IDS = (101, 205, 330)
_NUM_TERMS = 5
_SPT_ALPHA = 0.1

# Marginal coefficients of a jitted or batched fit agree with the eager single
# fit to within 1e-7 of the largest coefficient: the existing Feasible solver's
# tolerance across batch sizes and compilations (contracts/python-api.md
# § Tolerances, "Batched fit against single fits").
_COEFFICIENT_RELATIVE_TOLERANCE = 1e-7

# The empirical beta's precomputed normalizers (log_beta_norm,
# lattice_log_norm) are sums of betaln terms over the same ranks. Compiled and
# eager evaluation can fuse them differently, so they agree to float64
# rounding: a few ulps of values of order 1e3, far inside 1e-12 relative.
_NORMALIZER_RTOL = 1e-12

_UNBOUNDED = MetalogParameters(
    boundedness=MetalogBoundedness.UNBOUNDED,
    method=MetalogFitMethod.Feasible,
    lower_bound=0.0,
    upper_bound=0.0,
    num_terms=_NUM_TERMS,
)
_SPT = SPTMetalogParameters(
    boundedness=MetalogBoundedness.UNBOUNDED,
    alpha=_SPT_ALPHA,
    lower_bound=0.0,
    upper_bound=0.0,
)
_LOWER_BOUNDED_AT_ZERO = MetalogParameters(
    boundedness=MetalogBoundedness.STRICTLY_LOWER_BOUND,
    method=MetalogFitMethod.Feasible,
    lower_bound=0.0,
    upper_bound=0.0,
    num_terms=_NUM_TERMS,
)

_JIT_FIT = checkify.checkify(jax.jit(fit_copula, static_argnames=("family",)))


def _correlated_data(rng, num_rows):
    """Three dependent columns: normal, lognormal (positive) and normal."""
    correlation = np.array([[1.0, 0.6, -0.3], [0.6, 1.0, 0.2], [-0.3, 0.2, 1.0]])
    z = rng.standard_normal((num_rows, 3)) @ np.linalg.cholesky(correlation).T
    return np.column_stack([z[:, 0], np.exp(z[:, 1]), z[:, 2]])


def _fit_column(column, params):
    """Fit one column on its own, as fit_copula must for a MetalogParameters."""
    data = MetalogInputData.from_values(jnp.asarray(column), DEFAULT_Y, False)
    return fit(data, params)


def _fit_spt_column(column, params):
    """Fit one column on its own, as fit_copula must for SPTMetalogParameters."""
    return fit_spt_metalog(jnp.asarray(column), params)


def _assert_trees_identical(actual, expected):
    """Assert two pytrees share structure and static fields, and every leaf.

    The tree structure holds the static fields of flax struct dataclasses (the
    model's dim, family, estimator and num_padded_rows, and each marginal's
    parameters), so comparing it compares them. Each leaf is compared bit for
    bit.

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


def _assert_coefficients_match(actual_marginals, expected_marginals):
    """Assert each marginal's coefficients within the Feasible solver tolerance.

    Args:
        actual_marginals: The marginals under test.
        expected_marginals: The reference marginals, in the same order.
    """
    for actual, expected in zip(actual_marginals, expected_marginals, strict=True):
        np.testing.assert_equal(
            jax.tree_util.tree_structure(actual),
            jax.tree_util.tree_structure(expected),
        )
        scale = float(jnp.max(jnp.abs(expected.a)))
        np.testing.assert_allclose(
            actual.a, expected.a, rtol=0, atol=_COEFFICIENT_RELATIVE_TOLERANCE * scale
        )


def _assert_copula_parameters_identical(actual, expected):
    """Assert the empirical beta parameters that come from ranks are identical.

    Args:
        actual: The model under test.
        expected: The reference model.
    """
    for name in ("ranks", "mask", "num_rows", "variable_ids", "row_stream_id"):
        np.testing.assert_array_equal(
            getattr(actual, name), getattr(expected, name), err_msg=name
        )
    for name in ("dim", "family", "estimator", "num_padded_rows"):
        np.testing.assert_equal(getattr(actual, name), getattr(expected, name))


class FitCopulaModelTest(parameterized.TestCase):
    """The fitted model's fields, marginals and identifiers."""

    @classmethod
    def setUpClass(cls):
        """Fit the shared data once, and each column on its own."""
        super().setUpClass()
        cls.data = _correlated_data(np.random.default_rng(_SEED), _NUM_ROWS)
        cls.model = fit_copula(cls.data, _UNBOUNDED, list(_IDS))
        cls.column_fits = tuple(
            _fit_column(cls.data[:, j], _UNBOUNDED) for j in range(len(_IDS))
        )

    def test_is_an_empirical_beta_model_by_default(self):
        """The default family is empirical beta, with its own estimator."""
        self.assertIsInstance(self.model, EmpiricalBetaMetalogCopula)
        self.assertEqual(self.model.family, CopulaFamily.EMPIRICAL_BETA)
        self.assertEqual(self.model.estimator, DependenceEstimator.EMPIRICAL_RANKS)
        self.assertEqual(self.model.dim, len(_IDS))

    def test_ranks_are_the_average_ranks_with_padding(self):
        """Real rows hold scipy's average ranks; padded rows are 0 and masked."""
        num_padded_rows = padded_row_count(_NUM_ROWS)
        self.assertEqual(self.model.num_padded_rows, num_padded_rows)
        self.assertEqual(self.model.ranks.shape, (num_padded_rows, len(_IDS)))
        self.assertEqual(int(self.model.num_rows), _NUM_ROWS)
        expected = stats.rankdata(self.data, method="average", axis=0)
        np.testing.assert_array_equal(self.model.ranks[:_NUM_ROWS], expected)
        np.testing.assert_array_equal(self.model.ranks[_NUM_ROWS:], 0.0)
        np.testing.assert_array_equal(
            self.model.mask, np.arange(num_padded_rows) < _NUM_ROWS
        )

    def test_each_fitted_column_is_identical_to_its_own_fit(self):
        """A broadcast MetalogParameters fits each column by its own call."""
        self.assertLen(self.model.marginals, len(_IDS))
        for marginal, expected in zip(
            self.model.marginals, self.column_fits, strict=True
        ):
            self.assertIsInstance(marginal, Metalog)
            _assert_trees_identical(marginal, expected)

    def test_marginals_default_to_feasible_and_the_default_term_order(self):
        """Parameters left at their defaults fit Feasible in DEFAULT_TERM_ORDER."""
        for marginal in self.model.marginals:
            self.assertEqual(marginal.metalog_params.method, MetalogFitMethod.Feasible)
            self.assertEqual(marginal.metalog_params.term_order, DEFAULT_TERM_ORDER)

    @parameterized.named_parameters(
        ("list", list(_IDS)),
        ("tuple", tuple(_IDS)),
        ("numpy_int_array", np.asarray(_IDS, dtype=np.int32)),
        ("jax_int_array", jnp.asarray(_IDS)),
    )
    def test_variable_ids_accept_any_integer_sequence(self, variable_ids):
        """IDs given as a list, a tuple or an integer array store as int64."""
        model = fit_copula(self.data, _UNBOUNDED, variable_ids)
        self.assertEqual(model.variable_ids.dtype, jnp.int64)
        np.testing.assert_array_equal(model.variable_ids, _IDS)

    @parameterized.named_parameters(
        ("ascending", (101, 205, 330), 331),
        ("largest_first", (330, 101, 205), 331),
        ("starting_at_zero", (2, 0, 1), 3),
    )
    def test_row_stream_id_defaults_to_one_past_the_largest_id(
        self, variable_ids, expected
    ):
        """Without row_stream_id, the row stream is max(variable_ids) + 1."""
        model = fit_copula(self.data, _UNBOUNDED, variable_ids)
        self.assertEqual(int(model.row_stream_id), expected)
        self.assertEqual(model.row_stream_id.dtype, jnp.int64)

    def test_given_row_stream_id_is_stored(self):
        """A row_stream_id distinct from the IDs is stored as given."""
        model = fit_copula(self.data, _UNBOUNDED, _IDS, row_stream_id=7)
        self.assertEqual(int(model.row_stream_id), 7)


class MarginalEntryTest(parameterized.TestCase):
    """Each kind of marginal entry, broadcast or given per column."""

    @classmethod
    def setUpClass(cls):
        """Draw the data, and fit the marginals that tests supply pre-fitted."""
        super().setUpClass()
        rng = np.random.default_rng(_SEED + 1)
        cls.data = _correlated_data(rng, _NUM_ROWS)
        history = _correlated_data(rng, 2 * _NUM_ROWS)
        cls.prefitted_metalog = _fit_column(history[:, 0], _UNBOUNDED)
        cls.prefitted_spt = _fit_spt_column(history[:, 2], _SPT)
        cls.prefitted_lower_bounded = _fit_column(history[:, 1], _LOWER_BOUNDED_AT_ZERO)

    def test_broadcast_spt_parameters_fit_each_column_with_fit_spt_metalog(self):
        """A single SPTMetalogParameters fits every column by its own call."""
        model = fit_copula(self.data, _SPT, _IDS)
        for j, marginal in enumerate(model.marginals):
            self.assertIsInstance(marginal, SPTMetalog)
            _assert_trees_identical(marginal, _fit_spt_column(self.data[:, j], _SPT))

    @parameterized.named_parameters(
        ("metalog", "prefitted_metalog", Metalog),
        ("spt_metalog", "prefitted_spt", SPTMetalog),
    )
    def test_broadcast_fitted_marginal_is_used_unchanged(self, attribute, kind):
        """A single fitted marginal becomes every column's marginal, unchanged."""
        supplied = getattr(self, attribute)
        model = fit_copula(self.data, supplied, _IDS)
        for marginal in model.marginals:
            self.assertIsInstance(marginal, kind)
            _assert_trees_identical(marginal, supplied)

    def test_per_column_entries_of_every_kind(self):
        """Each column follows its own entry: fitted, SPT, Metalog or SPTMetalog."""
        data = np.column_stack([self.data, self.data[:, 0] + self.data[:, 2]])
        entries = [_UNBOUNDED, _SPT, self.prefitted_metalog, self.prefitted_spt]
        model = fit_copula(data, entries, (101, 205, 330, 412))
        expected = (
            _fit_column(data[:, 0], _UNBOUNDED),
            _fit_spt_column(data[:, 1], _SPT),
            self.prefitted_metalog,
            self.prefitted_spt,
        )
        for marginal, reference in zip(model.marginals, expected, strict=True):
            self.assertIsInstance(marginal, type(reference))
            _assert_trees_identical(marginal, reference)

    def test_supplied_bounded_marginal_inside_its_support_is_used_unchanged(self):
        """Positive data inside a lower-bounded supplied marginal's support fits."""
        entries = [_UNBOUNDED, self.prefitted_lower_bounded, _UNBOUNDED]
        model = fit_copula(self.data, entries, _IDS)
        _assert_trees_identical(model.marginals[1], self.prefitted_lower_bounded)

    def test_marginal_entries_as_a_tuple(self):
        """A tuple of entries works as a list does."""
        entries = (_UNBOUNDED, _SPT, _UNBOUNDED)
        from_tuple = fit_copula(self.data, entries, _IDS)
        from_list = fit_copula(self.data, list(entries), _IDS)
        _assert_trees_identical(from_tuple, from_list)


class TiedAndConstantColumnTest(parameterized.TestCase):
    """Ties are fitted with average ranks; a constant column is rejected."""

    @classmethod
    def setUpClass(cls):
        """Draw data whose middle column takes five values, mostly one of them."""
        super().setUpClass()
        rng = np.random.default_rng(_SEED + 2)
        data = _correlated_data(rng, _NUM_ROWS)
        # Rounding a scaled normal leaves about half the rows at 0, and the rest
        # on four other values: heavily tied but not constant
        data[:, 1] = np.round(0.7 * np.log(data[:, 1]))
        cls.tied = data
        cls.supplied = _fit_column(rng.standard_normal(_NUM_ROWS), _UNBOUNDED)

    def test_heavily_tied_column_is_accepted_with_average_ranks(self):
        """A tied, non-constant column fits, ranked by average ranks."""
        model = fit_copula(self.tied, _UNBOUNDED, _IDS)
        expected = stats.rankdata(self.tied, method="average", axis=0)
        np.testing.assert_array_equal(model.ranks[:_NUM_ROWS], expected)
        _assert_trees_identical(
            model.marginals[1], _fit_column(self.tied[:, 1], _UNBOUNDED)
        )

    def test_two_fits_of_tied_data_are_identical(self):
        """Fitting the same tied data twice gives identical models (FR-007)."""
        first = fit_copula(self.tied, _UNBOUNDED, _IDS)
        second = fit_copula(self.tied, _UNBOUNDED, _IDS)
        _assert_trees_identical(first, second)

    @parameterized.named_parameters(
        ("fitted_marginal", False),
        ("supplied_marginal", True),
    )
    def test_constant_column_is_rejected_naming_the_column(self, supplied):
        """Every row equal in one column raises ValueError naming that column."""
        data = self.tied.copy()
        data[:, 1] = 0.25
        entry = self.supplied if supplied else _UNBOUNDED
        with self.assertRaisesRegex(ValueError, r"column 1\b"):
            fit_copula(data, [_UNBOUNDED, entry, _UNBOUNDED], _IDS)


class FitCopulaRaisesTest(parameterized.TestCase):
    """The shared and empirical beta rows of the Raises table, called eagerly."""

    @classmethod
    def setUpClass(cls):
        """Draw the data, and fit the marginals that tests supply pre-fitted."""
        super().setUpClass()
        rng = np.random.default_rng(_SEED + 3)
        cls.data = _correlated_data(rng, _NUM_ROWS)
        cls.supplied = _fit_column(rng.standard_normal(_NUM_ROWS), _UNBOUNDED)
        cls.lower_bounded = _fit_column(
            np.exp(rng.standard_normal(_NUM_ROWS)), _LOWER_BOUNDED_AT_ZERO
        )

    @parameterized.named_parameters(
        ("one_dimensional", lambda data: data[:, 0]),
        ("four_dimensional", lambda data: data[None, None]),
        ("one_column", lambda data: data[:, :1]),
    )
    def test_bad_data_shape_raises_value_error(self, reshape):
        """data.ndim other than 2 or 3, or d < 2, raises ValueError."""
        data = reshape(self.data)
        num_columns = data.shape[-1] if data.ndim > 1 else 1
        with self.assertRaises(ValueError):
            fit_copula(data, _UNBOUNDED, _IDS[:num_columns])

    @parameterized.named_parameters(
        ("too_few_marginals", [_UNBOUNDED, _UNBOUNDED], _IDS),
        ("too_many_marginals", [_UNBOUNDED] * 4, _IDS),
        ("too_few_ids", _UNBOUNDED, _IDS[:2]),
        ("too_many_ids", _UNBOUNDED, (*_IDS, 412)),
    )
    def test_length_mismatch_raises_value_error(self, marginals, variable_ids):
        """len(marginals) or len(variable_ids) other than d raises ValueError."""
        with self.assertRaises(ValueError):
            fit_copula(self.data, marginals, variable_ids)

    @parameterized.named_parameters(
        ("repeated_id", {"variable_ids": (101, 205, 101)}),
        ("negative_id", {"variable_ids": (101, -1, 330)}),
        ("negative_row_stream_id", {"row_stream_id": -1}),
        ("row_stream_id_equal_to_an_id", {"row_stream_id": 205}),
        ("df_for_empirical_beta", {"df": 5.0}),
    )
    def test_bad_identifier_or_option_raises_value_error(self, overrides):
        """Bad IDs, a bad row stream ID, or df for empirical beta: ValueError."""
        kwargs = {"variable_ids": _IDS, **overrides}
        variable_ids = kwargs.pop("variable_ids")
        with self.assertRaises(ValueError):
            fit_copula(self.data, _UNBOUNDED, variable_ids, **kwargs)

    @parameterized.named_parameters(
        ("nan", np.nan),
        ("positive_infinity", np.inf),
        ("negative_infinity", -np.inf),
    )
    def test_non_finite_data_raises_value_error(self, value):
        """A non-finite value anywhere in the data raises ValueError."""
        data = self.data.copy()
        data[17, 2] = value
        with self.assertRaises(ValueError):
            fit_copula(data, [self.supplied, self.supplied, self.supplied], _IDS)

    def test_data_outside_a_supplied_support_raises_naming_the_column(self):
        """A value below a supplied marginal's lower bound names its column."""
        data = self.data.copy()
        data[5, 1] = -0.5
        entries = [_UNBOUNDED, self.lower_bounded, _UNBOUNDED]
        with self.assertRaisesRegex(ValueError, r"column 1\b"):
            fit_copula(data, entries, _IDS)

    def test_fewer_rows_than_num_terms_raises_naming_the_column(self):
        """Four rows can't fit a 5-term marginal: ValueError names the column."""
        data = self.data[:4, :2]
        with self.assertRaisesRegex(ValueError, r"column 1\b"):
            fit_copula(data, [self.supplied, _UNBOUNDED], _IDS[:2])

    def test_a_single_row_raises_value_error(self):
        """A single row (n < 2) raises ValueError, even with supplied marginals."""
        with self.assertRaises(ValueError):
            fit_copula(self.data[:1, :2], self.supplied, _IDS[:2])

    def test_supplied_marginal_failing_certification_raises_naming_the_column(self):
        """A supplied marginal with a negative density fails its certificate."""
        infeasible = Metalog(
            metalog_params=MetalogParameters(
                boundedness=MetalogBoundedness.UNBOUNDED,
                method=MetalogFitMethod.OLS,
                lower_bound=0.0,
                upper_bound=0.0,
                num_terms=3,
            ),
            # A negative logit coefficient makes the quantile function decrease
            a=[0.0, -1.0, 0.0],
        )
        entries = [_UNBOUNDED, _UNBOUNDED, infeasible]
        with self.assertRaisesRegex(checkify.JaxRuntimeError, r"column 2\b"):
            fit_copula(self.data, entries, _IDS)

    @parameterized.named_parameters(("eager", False), ("jit", True))
    def test_student_t_is_not_implemented_yet(self, jit):
        """Until the Student-t fit lands, its family raises when traced."""
        call = _JIT_FIT if jit else fit_copula
        with self.assertRaises(NotImplementedError):
            call(self.data, _UNBOUNDED, _IDS, family=CopulaFamily.STUDENT_T)

    @parameterized.named_parameters(("eager", False), ("jit", True))
    def test_batched_data_is_not_implemented_yet(self, jit):
        """Until the batched fit lands, 3-D data raises when traced."""
        call = _JIT_FIT if jit else fit_copula
        batch = np.stack([self.data, self.data[::-1]])
        with self.assertRaises(NotImplementedError):
            call(batch, _UNBOUNDED, _IDS)


class FitCopulaTransformsTest(parameterized.TestCase):
    """fit_copula under checkify.checkify(jax.jit(...)) and jax.vmap (R16)."""

    @classmethod
    def setUpClass(cls):
        """Fit the shared data eagerly and under a checkified jit."""
        super().setUpClass()
        rng = np.random.default_rng(_SEED + 4)
        cls.data = _correlated_data(rng, _NUM_ROWS)
        cls.supplied = _fit_column(rng.standard_normal(_NUM_ROWS), _UNBOUNDED)
        cls.lower_bounded = _fit_column(
            np.exp(rng.standard_normal(_NUM_ROWS)), _LOWER_BOUNDED_AT_ZERO
        )
        cls.ids = jnp.asarray(_IDS)
        cls.eager = fit_copula(cls.data, _UNBOUNDED, cls.ids)
        cls.error, cls.jitted = _JIT_FIT(jnp.asarray(cls.data), _UNBOUNDED, cls.ids)

    def test_checkified_jit_matches_the_eager_fit(self):
        """A jitted fit reports no error and gives the eager model."""
        self.error.throw()
        _assert_copula_parameters_identical(self.jitted, self.eager)
        _assert_coefficients_match(self.jitted.marginals, self.eager.marginals)
        for name in ("log_beta_norm", "lattice_log_norm"):
            np.testing.assert_allclose(
                getattr(self.jitted, name),
                getattr(self.eager, name),
                rtol=_NORMALIZER_RTOL,
                err_msg=name,
            )

    def test_checkified_jit_with_a_row_stream_id_matches_eager(self):
        """A given row_stream_id is traced, and stored as the eager fit stores it."""
        error, jitted = _JIT_FIT(
            jnp.asarray(self.data), _UNBOUNDED, self.ids, row_stream_id=7
        )
        error.throw()
        eager = fit_copula(self.data, _UNBOUNDED, self.ids, row_stream_id=7)
        _assert_copula_parameters_identical(jitted, eager)

    @parameterized.named_parameters(
        ("repeated_id", {"variable_ids": jnp.asarray([101, 205, 101])}),
        ("negative_id", {"variable_ids": jnp.asarray([101, -1, 330])}),
        ("negative_row_stream_id", {"row_stream_id": -1}),
        ("row_stream_id_equal_to_an_id", {"row_stream_id": 205}),
        ("non_finite_data", {"bad_value": np.nan}),
    )
    def test_value_checks_surface_as_checkify_errors(self, overrides):
        """Under a checkified jit, value checks return an error, not a model."""
        kwargs = {"variable_ids": self.ids, **overrides}
        variable_ids = kwargs.pop("variable_ids")
        data = self.data.copy()
        if "bad_value" in kwargs:
            data[17, 2] = kwargs.pop("bad_value")
        entries = [self.supplied, self.supplied, self.supplied]
        error, _ = _JIT_FIT(jnp.asarray(data), entries, variable_ids, **kwargs)
        self.assertIsNotNone(error.get())
        with self.assertRaises(checkify.JaxRuntimeError):
            error.throw()

    def test_constant_column_surfaces_as_a_checkify_error_naming_it(self):
        """A constant column under a checkified jit names the column."""
        data = self.data.copy()
        data[:, 1] = 0.25
        entries = [self.supplied, self.supplied, self.supplied]
        error, _ = _JIT_FIT(jnp.asarray(data), entries, self.ids)
        self.assertRegex(error.get(), r"column 1\b")

    def test_data_outside_support_surfaces_as_a_checkify_error_naming_it(self):
        """Data outside a supplied support under a checkified jit names the column."""
        data = self.data.copy()
        data[5, 1] = -0.5
        entries = [self.supplied, self.lower_bounded, self.supplied]
        error, _ = _JIT_FIT(jnp.asarray(data), entries, self.ids)
        self.assertRegex(error.get(), r"column 1\b")

    @parameterized.named_parameters(
        ("one_column", lambda data: data[:, :1], _IDS[:1], _UNBOUNDED),
        ("too_few_marginals", lambda data: data, _IDS, [_UNBOUNDED, _UNBOUNDED]),
        ("too_few_ids", lambda data: data, _IDS[:2], _UNBOUNDED),
    )
    def test_shape_checks_raise_value_error_at_trace_time(
        self, reshape, variable_ids, marginals
    ):
        """Under jit, shape errors raise ValueError when the call is traced."""
        data = jnp.asarray(reshape(self.data))
        with self.assertRaises(ValueError):
            _JIT_FIT(data, marginals, jnp.asarray(variable_ids))

    def test_vmap_over_data_matches_the_per_dataset_fits(self):
        """jax.vmap over datasets gives each dataset's own fit."""
        rng = np.random.default_rng(_SEED + 5)
        datasets = np.stack([_correlated_data(rng, _NUM_ROWS) for _ in range(3)])
        batched = jax.vmap(lambda data: fit_copula(data, _UNBOUNDED, self.ids))(
            jnp.asarray(datasets)
        )
        for b, data in enumerate(datasets):
            single = fit_copula(data, _UNBOUNDED, self.ids)
            sliced = jax.tree_util.tree_map(lambda leaf, b=b: leaf[b], batched)
            _assert_copula_parameters_identical(sliced, single)
            _assert_coefficients_match(sliced.marginals, single.marginals)


if __name__ == "__main__":
    absltest.main()
