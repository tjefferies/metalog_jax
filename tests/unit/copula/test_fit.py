# Copyright: Travis Jefferies 2026
"""Tests for ``fit_copula``: 2-D data, and (B, n, d) batches of both families.

``fit_copula(data, marginals, variable_ids, *, family, df, row_stream_id)``
fits one metalog marginal per column and the empirical beta copula from the
data's average ranks. Each column's entry is a ``MetalogParameters``, fitted
with the existing ``fit`` from ``MetalogInputData.from_values(column,
DEFAULT_Y, False)``; an ``SPTMetalogParameters``, fitted with
``fit_spt_metalog``; or a fitted ``Metalog`` or ``SPTMetalog``, used unchanged.
A single entry broadcasts to every column.

The tests cover each entry kind, the variable IDs and the default row stream
ID, the shared and empirical beta rows of the Raises table, the constant-column
rule, determinism on tied data, and the transforms:
``checkify.checkify(jax.jit(...))`` and ``jax.vmap`` over the data. Error
messages that the docstrings say name the column are matched against ``column
<j>``, with j the zero-based column index.

"Identical" means bit-for-bit, asserted with
``numpy.testing.assert_array_equal``. Batched and jitted fits are held to the
Feasible solver's tolerance on marginal coefficients, as for every batched fit,
and the copula parameters are identical.

The batch tests fit 8 datasets of 1,000 rows and 3 columns in one call, for the
empirical beta and the Student-t family: each slice against the same dataset
fitted alone and against ``jax.vmap`` of the 2-D fit, ``jax.vmap`` of
``logpdf`` and ``rvs`` over the batched model, the all-or-nothing errors, and
``dumps``. The compilation tests read ``jax.log_compiles`` across a second fit
in the same power-of-two band of n.
"""

import contextlib
import functools
import logging
import re
from typing import NamedTuple
from unittest import mock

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
    MetalogRandomVariableParameters,
    SPTMetalogParameters,
)
from metalog_jax.copula import fit as fit_module
from metalog_jax.copula._ranks import padded_row_count
from metalog_jax.copula.empirical_beta import EmpiricalBetaMetalogCopula
from metalog_jax.copula.enums import (
    ConditionMode,
    CopulaFamily,
    DegreesOfFreedomMethod,
    DependenceEstimator,
)
from metalog_jax.copula.fit import fit_copula
from metalog_jax.feasibility import DEFAULT_TERM_ORDER
from metalog_jax.metalog import Metalog, SPTMetalog, fit, fit_spt_metalog
from metalog_jax.utils import DEFAULT_Y, JaxUniformDistributionParameters

_SEED = 20261211
_NUM_ROWS = 300
_IDS = (101, 205, 330)
# The largest stream ID a stream's draws are documented for, and one above it
_LARGEST_STREAM_ID = 2**31 - 1
_ABOVE_STREAM_RANGE = 2**31
_NUM_TERMS = 5
_SPT_ALPHA = 0.1

# Marginal coefficients of a jitted or batched fit agree with the eager single
# fit to within 1e-7 of the largest coefficient: the existing Feasible solver's
# tolerance across batch sizes and compilations.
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
_UPPER_BOUNDED_AT_ZERO = MetalogParameters(
    boundedness=MetalogBoundedness.STRICTLY_UPPER_BOUND,
    method=MetalogFitMethod.Feasible,
    lower_bound=0.0,
    upper_bound=0.0,
    num_terms=_NUM_TERMS,
)

_OLS = MetalogParameters(
    boundedness=MetalogBoundedness.UNBOUNDED,
    method=MetalogFitMethod.OLS,
    lower_bound=0.0,
    upper_bound=0.0,
    num_terms=_NUM_TERMS,
)

_JIT_FIT = checkify.checkify(jax.jit(fit_copula, static_argnames=("family",)))

_FAMILIES = (
    ("empirical_beta", CopulaFamily.EMPIRICAL_BETA),
    ("student_t", CopulaFamily.STUDENT_T),
)

# The leaves each family's copula is made of, which a batched or jitted fit
# gives bit for bit: ranks and tau-b come from sorts and integer counts, and nu
# from an argmax. The static fields come with them.
_COPULA_LEAVES = {
    CopulaFamily.EMPIRICAL_BETA: (
        "ranks",
        "mask",
        "num_rows",
        "variable_ids",
        "row_stream_id",
    ),
    CopulaFamily.STUDENT_T: (
        "correlation",
        "cholesky",
        "df",
        "projected",
        "variable_ids",
    ),
}
_STATIC_FIELDS = {
    CopulaFamily.EMPIRICAL_BETA: ("dim", "family", "estimator", "num_padded_rows"),
    CopulaFamily.STUDENT_T: ("dim", "family", "estimator", "df_method"),
}

# The batch: 8 datasets of 1,000 rows. A second row count in the same
# power-of-two band (513 to 1,024 rows pad to 1,024) is for the compilation
# tests, and one dataset of a batch is the one made to fail.
_BATCH_SIZE = 8
_BATCH_ROWS = 1_000
_SAME_BAND_ROWS = 1_010
_FAILING_DATASET = 5

_NUM_POINTS = 32
_SAMPLE_SIZE = 64
_SAMPLE_SEED = 7

# The joint log density of a batched fit against the same dataset fitted
# alone: the absolute 1e-8 every log density is held to. The coefficient
# difference doesn't call for more: a naive jax.vmap of the 2-D fit differed by
# 5e-13.
_LOGPDF_ATOL = 1e-8

# A sample is its marginal's quantile function at the copula-scale uniform,
# which is linear in the coefficients, so samples follow the coefficients:
# within 1e-7 of the largest sample in size, times 10 for the sum of the five
# basis terms. A naive jax.vmap of the 2-D fit differed by 1e-15.
_SAMPLE_RELATIVE_TOLERANCE = 1e-6

_COMPILE_MESSAGE = "Compiling "
_QUANTILE_STEP = re.compile(r"\bquantile\b")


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


def _infeasible_metalog():
    """A fitted-looking Metalog whose density is negative: it fails certification."""
    return Metalog(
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
    """Assert the copula's own leaves and static fields are identical.

    Args:
        actual: The model under test.
        expected: The reference model, whose family names the fields.
    """
    for name in _COPULA_LEAVES[expected.family]:
        np.testing.assert_array_equal(
            getattr(actual, name), getattr(expected, name), err_msg=name
        )
    for name in _STATIC_FIELDS[expected.family]:
        np.testing.assert_equal(getattr(actual, name), getattr(expected, name))


def _datasets(rng, batch_shape, num_rows):
    """Correlated data of shape (*batch_shape, num_rows, 3).

    Args:
        rng: The NumPy generator.
        batch_shape: () for one dataset, or (B,) for a batch of B.
        num_rows: The number of rows n of each dataset.

    Returns:
        np.ndarray: One dataset, or B datasets stacked.
    """
    if not batch_shape:
        return _correlated_data(rng, num_rows)
    (batch_size,) = batch_shape
    return np.stack([_correlated_data(rng, num_rows) for _ in range(batch_size)])


def _member(batched, index):
    """One fit of a batched model: every leaf at ``index`` of its batch axis."""
    return jax.tree_util.tree_map(lambda leaf: leaf[index], batched)


def _sampling(seed):
    """jax.random sampling parameters for ``_SAMPLE_SIZE`` draws from ``seed``."""
    return MetalogRandomVariableParameters(
        prng_params=JaxUniformDistributionParameters(seed=seed), size=_SAMPLE_SIZE
    )


def _over_fits(model, method, argument, *, batched):
    """Call a model method, through ``jax.vmap`` over the fits of a batched model.

    Args:
        model: One model, or a batched model of B fits.
        method: The method's name.
        argument: The method's argument, shared by every fit.
        batched: Whether ``model`` is batched.

    Returns:
        jax.Array: The method's result, with a leading B axis if batched.
    """
    if not batched:
        return getattr(model, method)(argument)
    return jax.vmap(lambda fit_: getattr(fit_, method)(argument))(model)


@functools.cache
def _batch_data():
    """The shared (8, 1000, 3) batch of datasets."""
    rng = np.random.default_rng(_SEED + 6)
    return _datasets(rng, (_BATCH_SIZE,), _BATCH_ROWS)


@functools.cache
def _batch_entries():
    """One entry of each kind: fitted, supplied pre-fitted, and SPT.

    Returns:
        tuple: The entries of columns 0, 1 and 2. Column 1's is a ``Metalog``
        fitted to other data, to be broadcast across the batch unchanged.
    """
    history = _correlated_data(np.random.default_rng(_SEED + 7), _BATCH_ROWS)
    return (_UNBOUNDED, _fit_column(history[:, 1], _UNBOUNDED), _SPT)


@functools.cache
def _batched_fit(family):
    """The shared batch fitted in one call, once for each family."""
    return fit_copula(_batch_data(), _batch_entries(), _IDS, family=family)


@functools.cache
def _single_fits(family):
    """Each dataset of the shared batch fitted alone, once for each family."""
    return tuple(
        fit_copula(data, _batch_entries(), _IDS, family=family)
        for data in _batch_data()
    )


@contextlib.contextmanager
def _compilations():
    """Record what JAX compiles inside the block, from ``jax.log_compiles``.

    Yields:
        list[str]: The log message of each compilation, which names the
        compiled function and its argument shapes; filled as the block runs.
    """
    messages = []
    handler = logging.Handler()
    handler.emit = lambda record: messages.append(record.getMessage())
    logger = logging.getLogger("jax")
    logger.addHandler(handler)
    try:
        with jax.log_compiles():
            yield messages
    finally:
        logger.removeHandler(handler)
        messages[:] = [m for m in messages if m.startswith(_COMPILE_MESSAGE)]


def _takes_row_count(message, num_rows):
    """Whether a compilation's argument shapes hold the unpadded row count."""
    return re.search(rf"[\[,]{num_rows}[,\]]", message) is not None


class _SameBandCompilations(NamedTuple):
    """What compiled at each step after a first fit and its first use.

    Attributes:
        new_values_and_ids: A fit of new data values and IDs, n unchanged.
        new_row_count: A fit at a new n in the same power-of-two band.
        new_fit_in_use: ``logpdf``, and ``rvs`` at a new seed, on that new fit.
    """

    new_values_and_ids: tuple[str, ...]
    new_row_count: tuple[str, ...]
    new_fit_in_use: tuple[str, ...]


@functools.cache
def _same_band_compilations(family, batch_shape):
    """Fit and use one model, then record what three further steps compile.

    JAX's caches are cleared first, so the record doesn't depend on which
    tests ran before.

    Args:
        family: The copula family.
        batch_shape: () to fit single datasets, or (B,) to fit batches.

    Returns:
        _SameBandCompilations: The compilation messages of each step.
    """
    rng = np.random.default_rng(_SEED + 8)
    batched = bool(batch_shape)
    points = _correlated_data(rng, _NUM_POINTS)

    def fit_rows(num_rows, variable_ids):
        data = _datasets(rng, batch_shape, num_rows)
        return fit_copula(data, _UNBOUNDED, variable_ids, family=family)

    def use(model, seed):
        _over_fits(model, "logpdf", points, batched=batched)
        _over_fits(model, "rvs", _sampling(seed), batched=batched)

    jax.clear_caches()
    use(fit_rows(_BATCH_ROWS, _IDS), _SAMPLE_SEED)
    with _compilations() as new_values_and_ids:
        fit_rows(_BATCH_ROWS, tuple(reversed(_IDS)))
    with _compilations() as new_row_count:
        same_band = fit_rows(_SAME_BAND_ROWS, _IDS)
    with _compilations() as new_fit_in_use:
        use(same_band, _SAMPLE_SEED + 1)
    return _SameBandCompilations(
        tuple(new_values_and_ids), tuple(new_row_count), tuple(new_fit_in_use)
    )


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


# A tiny fit for the repr tests: 12 rows of 2 columns, two-term OLS marginals
_REPR_ROWS = 12
_REPR_IDS = (101, 205)
_REPR_MARGINALS = MetalogParameters(
    boundedness=MetalogBoundedness.UNBOUNDED,
    method=MetalogFitMethod.OLS,
    lower_bound=0.0,
    upper_bound=0.0,
    num_terms=2,
)
_REPR_MODES = (ConditionMode.EQUAL, ConditionMode.FREE)
_REPR_ENUM_FIELDS = {
    CopulaFamily.EMPIRICAL_BETA: (
        "family=<CopulaFamily.EMPIRICAL_BETA: 0>",
        "estimator=<DependenceEstimator.EMPIRICAL_RANKS: 0>",
    ),
    CopulaFamily.STUDENT_T: (
        "family=<CopulaFamily.STUDENT_T: 1>",
        "estimator=<DependenceEstimator.KENDALL_TAU_B: 1>",
        f"df_method={DegreesOfFreedomMethod.PROFILE_LIKELIHOOD!r}",
    ),
}


class ReprTest(parameterized.TestCase):
    """A model's and a scenario's repr name their enum fields."""

    @classmethod
    def setUpClass(cls):
        """Fit a tiny model of each family and condition it on one value."""
        super().setUpClass()
        data = np.random.default_rng(_SEED).normal(size=(_REPR_ROWS, len(_REPR_IDS)))
        cls.models = {
            family: fit_copula(data, _REPR_MARGINALS, _REPR_IDS, family=family)
            for _, family in _FAMILIES
        }

    def _scenario(self, family, modes):
        """Condition the family's tiny model; each EQUAL variable is 0."""
        zeros = np.zeros(np.shape(modes))
        return self.models[family].condition(np.asarray(modes), zeros, zeros)

    @parameterized.named_parameters(*_FAMILIES)
    def test_model_repr_names_its_enum_fields(self, family):
        """family, estimator and df_method show as enum members, not integers."""
        shown = repr(self.models[family])
        for field in _REPR_ENUM_FIELDS[family]:
            self.assertIn(field, shown)

    @parameterized.named_parameters(*_FAMILIES)
    def test_scenario_repr_names_each_mode(self, family):
        """A scenario's modes show as ConditionMode members."""
        shown = repr(self._scenario(family, _REPR_MODES))
        self.assertIn(f"modes={list(_REPR_MODES)!r}", shown)
        self.assertIn(_REPR_ENUM_FIELDS[family][0], shown)

    @parameterized.named_parameters(*_FAMILIES)
    def test_batch_of_conditions_repr_names_each_mode(self, family):
        """A (K, d) batch of conditions shows a list of modes per condition."""
        modes = (_REPR_MODES, _REPR_MODES[::-1])
        shown = repr(self._scenario(family, modes))
        self.assertIn(f"modes={[list(row) for row in modes]!r}", shown)

    @parameterized.named_parameters(*_FAMILIES)
    def test_traced_scenario_repr_shows_the_traced_modes(self, family):
        """Under jax.jit the modes are a tracer, and repr shows the tracer."""
        shown = []

        def show(scenario):
            shown.append(repr(scenario))
            return scenario.lower

        jax.jit(show)(self._scenario(family, _REPR_MODES))
        self.assertRegex(shown[0], r"modes=\w*Tracer")

    @parameterized.named_parameters(*_FAMILIES)
    def test_repr_leaves_the_stored_modes_integers(self, family):
        """Calling repr changes no stored value: modes stay an int64 array."""
        scenario = self._scenario(family, _REPR_MODES)
        repr(scenario)
        self.assertEqual(scenario.modes.dtype, jnp.int64)
        np.testing.assert_array_equal(
            scenario.modes, [mode.value for mode in _REPR_MODES]
        )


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
        """Fitting the same tied data twice gives identical models."""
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
        cls.upper_bounded = _fit_column(
            -np.exp(rng.standard_normal(_NUM_ROWS)), _UPPER_BOUNDED_AT_ZERO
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
        (
            "id_above_the_stream_range",
            {"variable_ids": (101, _ABOVE_STREAM_RANGE, 330)},
        ),
        (
            "row_stream_id_above_the_stream_range",
            {"row_stream_id": _ABOVE_STREAM_RANGE},
        ),
        (
            "default_row_stream_id_above_the_stream_range",
            {"variable_ids": (101, 205, _LARGEST_STREAM_ID)},
        ),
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

    @parameterized.named_parameters(
        ("below_a_lower_bound", "lower_bounded", 1.0, -0.5),
        ("above_an_upper_bound", "upper_bounded", -1.0, 0.5),
    )
    def test_data_outside_a_supplied_support_raises_naming_the_column(
        self, supplied, sign, outside
    ):
        """A value past a supplied marginal's finite bound names its column."""
        data = self.data.copy()
        # Column 1 is lognormal: positive, and negated, negative. One value
        # then crosses the supplied marginal's bound at 0
        data[:, 1] *= sign
        data[5, 1] = outside
        entries = [_UNBOUNDED, getattr(self, supplied), _UNBOUNDED]
        with self.assertRaisesRegex(ValueError, r"column 1\b"):
            fit_copula(data, entries, _IDS)

    @parameterized.named_parameters(
        ("none", None),
        ("number", 0.5),
        ("string", "unbounded"),
        ("dict", {"num_terms": _NUM_TERMS}),
    )
    def test_unknown_marginal_entry_raises_type_error_naming_the_column(self, entry):
        """An entry of no accepted kind raises TypeError naming column and kinds."""
        accepted = r"MetalogParameters, SPTMetalogParameters or a fitted metalog"
        with self.assertRaisesRegex(TypeError, rf"column 1\b.*{accepted}"):
            fit_copula(self.data, [_UNBOUNDED, entry, _UNBOUNDED], _IDS)

    @parameterized.named_parameters(
        ("none", None),
        ("number", 0.5),
        ("string", "unbounded"),
    )
    def test_marginals_of_the_wrong_type_raises_type_error(self, marginals):
        """Neither an entry nor a sequence of entries: TypeError naming the kinds."""
        accepted = r"MetalogParameters, SPTMetalogParameters or a fitted metalog"
        with self.assertRaisesRegex(TypeError, rf"^marginals\b.*{accepted}"):
            fit_copula(self.data, marginals, _IDS)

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
        entries = [_UNBOUNDED, _UNBOUNDED, _infeasible_metalog()]
        with self.assertRaisesRegex(checkify.JaxRuntimeError, r"column 2\b"):
            fit_copula(self.data, entries, _IDS)


class FitCopulaTransformsTest(parameterized.TestCase):
    """fit_copula under checkify.checkify(jax.jit(...)) and jax.vmap."""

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
        (
            "id_above_the_stream_range",
            {"variable_ids": jnp.asarray([101, _ABOVE_STREAM_RANGE, 330])},
        ),
        (
            "row_stream_id_above_the_stream_range",
            {"row_stream_id": _ABOVE_STREAM_RANGE},
        ),
        (
            "default_row_stream_id_above_the_stream_range",
            {"variable_ids": jnp.asarray([101, 205, _LARGEST_STREAM_ID])},
        ),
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

    def test_closed_over_supplied_marginal_failing_certification_names_it(self):
        """A supplied marginal the jit closes over is certified when traced."""
        entries = [self.supplied, self.supplied, _infeasible_metalog()]
        jitted = checkify.checkify(
            jax.jit(lambda data, ids: fit_copula(data, entries, ids))
        )
        with self.assertRaisesRegex(checkify.JaxRuntimeError, r"column 2\b"):
            jitted(jnp.asarray(self.data), self.ids)

    def test_supplied_marginal_argument_failing_certification_is_a_checkify_error(
        self,
    ):
        """A supplied marginal passed to the jit fails with the library's message."""
        entries = [self.supplied, self.supplied, _infeasible_metalog()]
        error, _ = _JIT_FIT(jnp.asarray(self.data), entries, self.ids)
        self.assertRegex(error.get(), "feasibility certificate")

    def test_none_entry_argument_raises_type_error_at_trace_time(self):
        """None passed to the jit as an entry raises TypeError when traced."""
        entries = [self.supplied, None, self.supplied]
        with self.assertRaisesRegex(TypeError, r"column 1\b"):
            _JIT_FIT(jnp.asarray(self.data), entries, self.ids)

    def test_closed_over_unknown_entry_raises_type_error_at_trace_time(self):
        """An unknown entry the jit closes over raises TypeError when traced."""
        entries = [self.supplied, "unbounded", self.supplied]
        jitted = checkify.checkify(
            jax.jit(lambda data, ids: fit_copula(data, entries, ids))
        )
        with self.assertRaisesRegex(TypeError, r"column 1\b"):
            jitted(jnp.asarray(self.data), self.ids)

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
            sliced = _member(batched, b)
            _assert_copula_parameters_identical(sliced, single)
            _assert_coefficients_match(sliced.marginals, single.marginals)


class BatchedFitTest(parameterized.TestCase):
    """A (B, n, d) batch fitted in one call, against each dataset fitted alone."""

    @parameterized.named_parameters(*_FAMILIES)
    def test_every_leaf_gains_a_leading_batch_axis(self, family):
        """The batched model is the single model with B first on every leaf."""
        batched = _batched_fit(family)
        single = _single_fits(family)[0]
        np.testing.assert_equal(
            jax.tree_util.tree_structure(batched), jax.tree_util.tree_structure(single)
        )
        single_leaves = jax.tree_util.tree_leaves(single)
        for (path, leaf), single_leaf in zip(
            jax.tree_util.tree_leaves_with_path(batched), single_leaves, strict=True
        ):
            self.assertEqual(
                jnp.shape(leaf),
                (_BATCH_SIZE, *jnp.shape(single_leaf)),
                msg=jax.tree_util.keystr(path),
            )

    @parameterized.named_parameters(*_FAMILIES)
    def test_copula_parameters_are_identical_to_the_individual_fits(self, family):
        """Each slice has its own fit's ranks, or correlation and nu, bit for bit."""
        batched = _batched_fit(family)
        for b, single in enumerate(_single_fits(family)):
            _assert_copula_parameters_identical(_member(batched, b), single)

    @parameterized.named_parameters(*_FAMILIES)
    def test_marginal_coefficients_match_the_individual_fits(self, family):
        """Each slice's coefficients are within 1e-7 of the largest coefficient."""
        batched = _batched_fit(family)
        # The existing Feasible solver's tolerance across batch sizes: the
        # solver's iterations round differently when it runs B fits at once
        for b, single in enumerate(_single_fits(family)):
            _assert_coefficients_match(_member(batched, b).marginals, single.marginals)

    @parameterized.named_parameters(*_FAMILIES)
    def test_supplied_marginal_broadcasts_across_the_batch(self, family):
        """A pre-fitted marginal is every fit's marginal, unchanged."""
        batched = _batched_fit(family)
        supplied = _batch_entries()[1]
        for b in range(_BATCH_SIZE):
            marginal = _member(batched, b).marginals[1]
            self.assertIsInstance(marginal, Metalog)
            _assert_trees_identical(marginal, supplied)

    @parameterized.named_parameters(*_FAMILIES)
    def test_matches_vmap_of_the_single_fit_over_the_data(self, family):
        """The (B, n, d) path gives what jax.vmap of the 2-D fit gives."""
        batched = _batched_fit(family)
        mapped = jax.vmap(
            lambda data: fit_copula(data, _batch_entries(), _IDS, family=family)
        )(jnp.asarray(_batch_data()))
        np.testing.assert_equal(
            jax.tree_util.tree_structure(batched), jax.tree_util.tree_structure(mapped)
        )
        for b in range(_BATCH_SIZE):
            sliced, expected = _member(batched, b), _member(mapped, b)
            _assert_copula_parameters_identical(sliced, expected)
            _assert_coefficients_match(sliced.marginals, expected.marginals)

    @parameterized.named_parameters(*_FAMILIES)
    def test_checkified_jit_matches_the_eager_batch(self, family):
        """A jitted batched fit reports no error and gives the eager batch."""
        eager = _batched_fit(family)
        error, jitted = _JIT_FIT(
            jnp.asarray(_batch_data()),
            _batch_entries(),
            jnp.asarray(_IDS),
            family=family,
        )
        error.throw()
        for b in range(_BATCH_SIZE):
            sliced, expected = _member(jitted, b), _member(eager, b)
            _assert_copula_parameters_identical(sliced, expected)
            _assert_coefficients_match(sliced.marginals, expected.marginals)

    def test_batch_under_vmap_over_df_matches_each_df(self):
        """With only df traced, the batch is still each dataset's fit at that df."""
        data = _batch_data()[:2, :_NUM_ROWS]
        degrees = (3.0, 8.5)

        def fit_at(df):
            return fit_copula(
                data, _batch_entries(), _IDS, family=CopulaFamily.STUDENT_T, df=df
            )

        mapped = jax.vmap(fit_at)(jnp.asarray(degrees))
        for i, df in enumerate(degrees):
            expected = fit_at(df)
            for b in range(data.shape[0]):
                sliced = _member(_member(mapped, i), b)
                _assert_copula_parameters_identical(sliced, _member(expected, b))

    @parameterized.named_parameters(*_FAMILIES)
    def test_vmapped_logpdf_matches_each_fit(self, family):
        """jax.vmap of logpdf over the batched model gives each fit's density."""
        batched = _batched_fit(family)
        points = _batch_data()[0, :_NUM_POINTS]
        mapped = _over_fits(batched, "logpdf", points, batched=True)
        self.assertEqual(mapped.shape, (_BATCH_SIZE, _NUM_POINTS))
        for b, single in enumerate(_single_fits(family)):
            np.testing.assert_allclose(
                mapped[b], single.logpdf(points), rtol=0, atol=_LOGPDF_ATOL
            )

    @parameterized.named_parameters(*_FAMILIES)
    def test_vmapped_rvs_matches_each_fit(self, family):
        """jax.vmap of the samplers over the batched model gives each fit's draws."""
        batched = _batched_fit(family)
        rv_params = _sampling(_SAMPLE_SEED)
        uniforms = _over_fits(batched, "copula_rvs", rv_params, batched=True)
        samples = _over_fits(batched, "rvs", rv_params, batched=True)
        self.assertEqual(samples.shape, (_BATCH_SIZE, _SAMPLE_SIZE, len(_IDS)))
        for b, single in enumerate(_single_fits(family)):
            # The copula-scale draws read only the copula's parameters, which
            # are identical, and jax.vmap samples each member alone
            np.testing.assert_array_equal(uniforms[b], single.copula_rvs(rv_params))
            expected = single.rvs(rv_params)
            scale = float(jnp.max(jnp.abs(expected)))
            np.testing.assert_allclose(
                samples[b], expected, rtol=0, atol=_SAMPLE_RELATIVE_TOLERANCE * scale
            )

    @parameterized.named_parameters(*_FAMILIES)
    def test_dumps_of_a_batched_model_raises_value_error(self, family):
        """A batched model can't be serialized."""
        batched = _batched_fit(family)
        with self.assertRaises(ValueError):
            batched.dumps()


def _with_a_non_finite_value(data):
    """Put a NaN in one dataset; every marginal is supplied."""
    data[_FAILING_DATASET, 17, 2] = np.nan
    supplied = _batch_entries()[1]
    return [supplied, supplied, supplied]


def _with_a_constant_column(data):
    """Make column 1 of one dataset constant; every column is fitted."""
    data[_FAILING_DATASET, :, 1] = 0.25
    return _UNBOUNDED


def _outside_a_supplied_support(data):
    """Put one dataset's column 1 below its supplied marginal's lower bound."""
    history = _correlated_data(np.random.default_rng(_SEED + 9), _BATCH_ROWS)
    lower_bounded = _fit_column(history[:, 1], _LOWER_BOUNDED_AT_ZERO)
    data[_FAILING_DATASET, 5, 1] = -0.5
    return [_UNBOUNDED, lower_bounded, _UNBOUNDED]


def _with_an_uncertified_marginal(data):
    """Make one dataset's column 0 bimodal, which its OLS fit can't certify."""
    # Two modes 12 apart: five terms fitted by least squares give a quantile
    # function that decreases between them, so the certificate fails
    data[_FAILING_DATASET, 0::2, 0] -= 6.0
    data[_FAILING_DATASET, 1::2, 0] += 6.0
    return [_OLS, _UNBOUNDED, _UNBOUNDED]


_FAILING_BATCHES = (
    ("non_finite_value", _with_a_non_finite_value, ValueError, "finite"),
    ("constant_column", _with_a_constant_column, ValueError, r"column 1\b"),
    ("outside_support", _outside_a_supplied_support, ValueError, r"column 1\b"),
    (
        "uncertified_marginal",
        _with_an_uncertified_marginal,
        checkify.JaxRuntimeError,
        r"column 0\b",
    ),
)


class BatchedFitRaisesTest(parameterized.TestCase):
    """A batched fit is all or nothing."""

    @parameterized.named_parameters(
        (f"{family_name}_{case_name}", family, *case)
        for family_name, family in _FAMILIES
        for case_name, *case in _FAILING_BATCHES
    )
    def test_one_failing_dataset_raises_its_own_error(
        self, family, spoil, error, message
    ):
        """One bad dataset fails the batch with the error it gives alone."""
        data = _batch_data().copy()
        entries = spoil(data)
        with self.assertRaisesRegex(error, message) as alone:
            fit_copula(data[_FAILING_DATASET], entries, _IDS, family=family)
        with self.assertRaisesRegex(error, message) as in_batch:
            fit_copula(data, entries, _IDS, family=family)
        # checkify.JaxRuntimeError is a ValueError, so compare the exact types:
        # a value check that raises ValueError alone raises it for the batch
        self.assertIs(type(in_batch.exception), type(alone.exception))

    def test_a_batch_error_no_dataset_gives_alone_still_fails_the_batch(self):
        """If every dataset passes alone, the batch's own error is raised."""
        fit_marginals = fit_module._dataset_marginals

        def failing_only_in_a_batch(data, entries):
            # Stands for a certificate on its edge, which the solver's rounding
            # in a batch can fail while the dataset alone passes
            if isinstance(data, jax.core.Tracer):
                raise checkify.JaxRuntimeError("fails only in a batch")
            return fit_marginals(data, entries)

        with (
            mock.patch.object(
                fit_module, "_dataset_marginals", failing_only_in_a_batch
            ),
            self.assertRaisesRegex(checkify.JaxRuntimeError, "fails only in a batch"),
        ):
            fit_copula(_batch_data(), _UNBOUNDED, _IDS)

    @parameterized.named_parameters(*_FAMILIES)
    def test_one_failing_dataset_is_a_checkify_error_under_jit(self, family):
        """Under a checkified jit, one bad dataset returns an error."""
        data = _batch_data().copy()
        entries = _with_a_non_finite_value(data)
        error, _ = _JIT_FIT(
            jnp.asarray(data), entries, jnp.asarray(_IDS), family=family
        )
        with self.assertRaises(checkify.JaxRuntimeError):
            error.throw()


_COMPILATION_CASES = tuple(
    (f"{family_name}_{path_name}", family, batch_shape)
    for family_name, family in _FAMILIES
    for path_name, batch_shape in (("single", ()), ("batch", (_BATCH_SIZE,)))
)


class SameBandCompilationTest(parameterized.TestCase):
    """What a fit in an already-seen band of n compiles.

    Each case fits at n = 1,000 and uses the model, then fits new data values
    and IDs at n = 1,000, then fits at n = 1,010, which pads to the same 1,024
    rows, and uses that model with a new seed.
    """

    @parameterized.named_parameters(*_COMPILATION_CASES)
    def test_new_data_values_and_ids_compile_nothing(self, family, batch_shape):
        """A second fit of the same shape reuses every compiled function."""
        compiled = _same_band_compilations(family, batch_shape).new_values_and_ids
        self.assertEqual(compiled, ())

    @parameterized.named_parameters(*_COMPILATION_CASES)
    def test_new_row_count_in_the_band_compiles_no_copula_kernel(
        self, family, batch_shape
    ):
        """At a new n in the band, nothing that reads the padded rows compiles."""
        compiled = _same_band_compilations(family, batch_shape).new_row_count
        # Past the padding n is a traced value, and the copula's kernels
        # (ranks, tau-b, the profile likelihood) read the padded rows, so they
        # were compiled at n = 1,000. What may compile takes an array of the
        # unpadded n rows: the marginal quantile step, and the single steps on
        # the data before it is padded (the finite and constant-column checks,
        # the column slices, the padding itself), which an eager call compiles
        # for any new array shape.
        reads_padded_rows = [
            message
            for message in compiled
            if not _takes_row_count(message, _SAME_BAND_ROWS)
        ]
        self.assertEqual(reads_padded_rows, [])

    @parameterized.named_parameters(*_COMPILATION_CASES)
    def test_new_row_count_compiles_the_marginal_quantile_step(
        self, family, batch_shape
    ):
        """Each fitted column's quantile step does compile for the new n."""
        compiled = _same_band_compilations(family, batch_shape).new_row_count
        # The one exception to compiled shapes the data can't extend: each
        # column goes through the existing marginal fit, which takes its
        # quantiles of the unpadded column, so that step compiles once per n
        quantile_steps = [
            message
            for message in compiled
            if _QUANTILE_STEP.search(message)
            and _takes_row_count(message, _SAME_BAND_ROWS)
        ]
        self.assertNotEmpty(quantile_steps)

    @parameterized.named_parameters(*_COMPILATION_CASES)
    def test_density_and_new_seed_on_the_new_fit_compile_nothing(
        self, family, batch_shape
    ):
        """logpdf, and rvs at a new seed, reuse the band's compiled kernels."""
        compiled = _same_band_compilations(family, batch_shape).new_fit_in_use
        self.assertEqual(compiled, ())


if __name__ == "__main__":
    absltest.main()
