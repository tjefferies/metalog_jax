# Copyright: Travis Jefferies 2026
"""Tests for the copula's random streams, keyed by stable variable IDs.

Each variable's uniforms come from its own stream, keyed by its ID and never by
its column position (research.md R14, spec FR-018):

- With jax.random, variable j draws
  ``_jax_uniforms(jax.random.fold_in(PRNGKey(seed), variable_ids[j]), size)``.
- The empirical beta row choice draws from the stream of ``row_stream_id`` in
  the same way, and picks row min(floor(u_row * n), n - 1) (research.md R6).
- Every uniform is clamped to [``_UniformClamp.EPS``, 1 - EPS] (FR-019).

The streams are observed through the private uniform provider of
``metalog_jax.copula.base``, ``_stream_uniforms(prng_params, stream_ids, size)``,
which returns a (size, k) array whose column k is the clamped stream of
``stream_ids[k]``. The empirical beta model's sampling is checked against it:
variable j's copula sample is the inverse regularized incomplete beta of the
chosen row's rank at u_j. Because each variable's sample depends only on its own
rank, uniform and marginal, refitting with the columns reordered gives samples
identical with the columns permuted.

The Student-t sampler draws exactly d uniforms per draw, one from each
variable's ID stream, the same streams an empirical beta model of the same IDs
draws, and no stream for a mixing variable (research.md R10). Its copula sample
is the sequential construction of R10 applied to those uniforms. The streams it
draws are also recorded, by wrapping the provider, so a refit with the columns
reordered can be shown to draw identical streams, for the joint model and for
an EQUAL-conditioned scenario. Its samples may change under a reordering
(FR-018), so they aren't compared.

"Identical" is bit-for-bit, on one backend (research.md R22). HDR sampling
isn't built yet, so the provider and both samplers reject HDR parameters.
"""

import contextlib
import importlib
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from scipy import stats

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogParameters,
    MetalogRandomVariableParameters,
)
from metalog_jax.base.core import _jax_uniforms
from metalog_jax.copula._special import betaincinv
from metalog_jax.copula.base import _stream_uniforms
from metalog_jax.copula.enums import ConditionMode, CopulaFamily, _UniformClamp
from metalog_jax.copula.fit import fit_copula
from metalog_jax.utils import HDRPRNGParameters, JaxUniformDistributionParameters

_SEED = 20261211
_SAMPLE_SEED = 7
_NUM_ROWS = 200
_SIZE = 500
_IDS = (101, 205, 330)
_ADDED_ID = 400
_FIXED_ROW_STREAM_ID = 999
_CORRELATION = 0.6

# The model returns its copula samples from logits, logit(v) = log(v) - log(1 - v)
# taken from the two-sided inverse beta, mapped back to v at the edge, so v can
# differ from betaincinv's x by a few ulps. A wrong row moves a rank by at least
# 1 and v by about 1 / n; a wrong stream moves every value. 1e-12 relative is
# the inverse beta's own accuracy target (research.md R1) and catches both.
_COPULA_SAMPLE_RTOL = 1e-12

# Student-t: nu is fixed, so the fit doesn't profile it.
_STUDENT_T_DF = 5.0
# The Student-t copula samples against R10's construction rebuilt with scipy's t
# quantile and CDF. The two t implementations differ by a few ulps per step,
# compounded through the sequential construction and the Cholesky product; a
# wrong stream moves every value by order 1.
_STUDENT_T_SAMPLE_RTOL = 1e-8
# The EQUAL-conditioned scenario: the middle variable is held at the value of
# its marginal's quantile here; the others are FREE.
_EQUAL_COLUMN = 1
_EQUAL_PROBABILITY = 0.4


def _data(num_columns):
    """Fixed correlated normal data, (n, num_columns).

    Args:
        num_columns: The number of columns d.

    Returns:
        np.ndarray: Equicorrelated normal rows from a seeded generator.
    """
    rng = np.random.default_rng(_SEED)
    shared = rng.standard_normal((_NUM_ROWS, 1))
    own = rng.standard_normal((_NUM_ROWS, num_columns))
    return np.sqrt(_CORRELATION) * shared + np.sqrt(1.0 - _CORRELATION) * own


def _marginal():
    """The marginal entry every column is fitted with: an unbounded metalog.

    Returns:
        MetalogParameters: Unbounded, five terms, the default Feasible method.
    """
    return MetalogParameters(
        boundedness=MetalogBoundedness.UNBOUNDED,
        method=MetalogFitMethod.Feasible,
        lower_bound=0.0,
        upper_bound=0.0,
        num_terms=5,
    )


def _fit(data, variable_ids, row_stream_id=None):
    """Fits an empirical beta copula with the default marginal entry.

    Args:
        data: (n, d) data.
        variable_ids: d distinct non-negative IDs.
        row_stream_id: The row stream ID, or None for the default.

    Returns:
        EmpiricalBetaMetalogCopula: The fitted model.
    """
    return fit_copula(
        jnp.asarray(data),
        _marginal(),
        list(variable_ids),
        row_stream_id=row_stream_id,
    )


def _fit_student_t(data, variable_ids):
    """Fits a Student-t copula with the default marginal entry and a fixed nu.

    Args:
        data: (n, d) data.
        variable_ids: d distinct non-negative IDs.

    Returns:
        StudentTMetalogCopula: The fitted model.
    """
    return fit_copula(
        jnp.asarray(data),
        _marginal(),
        list(variable_ids),
        family=CopulaFamily.STUDENT_T,
        df=_STUDENT_T_DF,
    )


def _jax_params(size=_SIZE):
    """jax.random sampling parameters.

    Args:
        size: The number of draws.

    Returns:
        MetalogRandomVariableParameters: A fixed seed and the given size.
    """
    return MetalogRandomVariableParameters(
        prng_params=JaxUniformDistributionParameters(seed=_SAMPLE_SEED), size=size
    )


def _expected_stream(stream_id, size=_SIZE):
    """The clamped jax.random stream of one ID, computed from its definition.

    Args:
        stream_id: The stream's ID.
        size: The number of draws.

    Returns:
        np.ndarray: The (size,) clamped uniforms.
    """
    key = jax.random.fold_in(jax.random.PRNGKey(_SAMPLE_SEED), stream_id)
    eps = _UniformClamp.EPS.value
    return np.clip(np.asarray(_jax_uniforms(key, size)), eps, 1.0 - eps)


def _provider(stream_ids, size=_SIZE):
    """The provider's jax.random uniforms for the given stream IDs.

    Args:
        stream_ids: The stream IDs, one per column.
        size: The number of draws.

    Returns:
        np.ndarray: The (size, len(stream_ids)) uniforms.
    """
    params = JaxUniformDistributionParameters(seed=_SAMPLE_SEED)
    ids = jnp.asarray(stream_ids, dtype=jnp.int64)
    return np.asarray(_stream_uniforms(params, ids, size))


def _assert_trees_identical(first, second):
    """Asserts that two pytrees have one structure and identical leaves.

    Args:
        first: A pytree.
        second: Another pytree.
    """
    first_leaves, first_tree = jax.tree.flatten(first)
    second_leaves, second_tree = jax.tree.flatten(second)
    assert first_tree == second_tree, (first_tree, second_tree)
    for first_leaf, second_leaf in zip(first_leaves, second_leaves, strict=True):
        np.testing.assert_array_equal(first_leaf, second_leaf)


@contextlib.contextmanager
def _recorded_streams():
    """Records every stream a sampler draws, keyed by its ID.

    Wraps ``_stream_uniforms`` wherever a family module holds it, so each call
    records its IDs and the uniforms it returns. The recording goes through
    ``jax.debug.callback``, so it works traced or eager. The samplers run
    under module-level ``jax.jit``, whose cached traces would skip the wrapper,
    so the caches are cleared on entry, and on exit so no trace that records
    outlives the context. The Student-t module is imported here, not at the
    top, so the other tests run without it.

    Yields:
        dict[int, np.ndarray]: Filled with each drawn stream's (size,) uniforms
        by ID. A stream drawn twice must give identical uniforms both times.
    """
    modules = [
        importlib.import_module(f"metalog_jax.copula.{name}")
        for name in ("base", "empirical_beta", "student_t")
    ]
    original = modules[0]._stream_uniforms
    streams = {}

    def store(stream_ids, uniforms):
        for stream_id, column in zip(
            np.asarray(stream_ids).tolist(), np.asarray(uniforms).T, strict=True
        ):
            if stream_id in streams:
                np.testing.assert_array_equal(column, streams[stream_id])
            streams[stream_id] = column

    def record(prng_params, stream_ids, size, **options):
        uniforms = original(prng_params, stream_ids, size, **options)
        jax.debug.callback(store, stream_ids, uniforms)
        return uniforms

    with contextlib.ExitStack() as stack:
        stack.callback(jax.clear_caches)
        for module in modules:
            if hasattr(module, "_stream_uniforms"):
                stack.enter_context(
                    mock.patch.object(module, "_stream_uniforms", record)
                )
        jax.clear_caches()
        yield streams


def _streams_drawn(sample):
    """The streams one sampling call draws, by ID.

    Args:
        sample: A function of no arguments that samples.

    Returns:
        dict[int, np.ndarray]: Each drawn stream's (size,) uniforms by ID.
    """
    with _recorded_streams() as streams:
        jax.block_until_ready(sample())
        jax.effects_barrier()
    return dict(streams)


def _assert_streams_identical(actual, expected):
    """Asserts that two recordings drew the same IDs with identical uniforms.

    Args:
        actual: Uniforms by ID.
        expected: Uniforms by ID.
    """
    assert sorted(actual) == sorted(expected), (sorted(actual), sorted(expected))
    for stream_id, column in expected.items():
        np.testing.assert_array_equal(actual[stream_id], column)


def _expected_student_t_copula_samples(model, size=_SIZE):
    """The Student-t copula samples the ID streams determine, from R10.

    With the Cholesky factor L of P and variable k's uniform u_k from its ID's
    stream: z_1 = t_nu^-1(u_1), z_k = sqrt((nu + sum_{i<k} z_i^2) / (nu + k - 1))
    * t_{nu+k-1}^-1(u_k), X = L z, and v_j = t_nu(X_j) kept in [EPS, 1 - EPS].

    Args:
        model: A fitted Student-t model.
        size: The number of draws.

    Returns:
        np.ndarray: The (size, d) copula samples.
    """
    ids = [int(stream_id) for stream_id in model.variable_ids]
    uniforms = _provider(ids, size)
    nu = float(model.df)
    z = np.empty_like(uniforms)
    squares = np.zeros(size)
    for k in range(len(ids)):
        scale = np.sqrt((nu + squares) / (nu + k))
        z[:, k] = scale * stats.t.ppf(uniforms[:, k], nu + k)
        squares += z[:, k] ** 2
    samples = stats.t.cdf(z @ np.asarray(model.cholesky).T, nu)
    eps = _UniformClamp.EPS.value
    return np.clip(samples, eps, 1.0 - eps)


def _equal_condition(model, variable_ids, equal_id, value):
    """Conditions a model with one variable EQUAL and the others FREE.

    Args:
        model: A fitted Student-t model.
        variable_ids: The model's IDs, in column order.
        equal_id: The ID of the EQUAL variable.
        value: The EQUAL variable's value, read from ``lower``.

    Returns:
        StudentTConditionalMetalogCopula: The scenario.
    """
    equal = np.asarray(variable_ids) == equal_id
    modes = np.where(equal, ConditionMode.EQUAL.value, ConditionMode.FREE.value)
    lower = np.where(equal, value, 0.0)
    return model.condition(
        jnp.asarray(modes, dtype=jnp.int64),
        jnp.asarray(lower, dtype=jnp.float64),
        jnp.zeros(len(variable_ids), dtype=jnp.float64),
    )


class UniformProviderTest(parameterized.TestCase):
    """The provider's streams are keyed by ID, clamped, and independent."""

    @parameterized.named_parameters(
        ("two_ids", (101, 205)),
        ("three_ids", _IDS),
        ("zero_and_large", (0, 2**31 - 1)),
    )
    def test_each_column_is_its_ids_stream(self, stream_ids):
        """Column k is the clamped fold_in stream of stream_ids[k]."""
        uniforms = _provider(stream_ids)
        self.assertEqual(uniforms.shape, (_SIZE, len(stream_ids)))
        for column, stream_id in enumerate(stream_ids):
            np.testing.assert_array_equal(
                uniforms[:, column], _expected_stream(stream_id)
            )

    def test_uniforms_lie_in_the_clamp_range(self):
        """Every uniform lies in [EPS, 1 - EPS]."""
        eps = _UniformClamp.EPS.value
        uniforms = _provider(_IDS, size=20_000)
        self.assertGreaterEqual(uniforms.min(), eps)
        self.assertLessEqual(uniforms.max(), 1.0 - eps)

    def test_adding_an_id_leaves_the_other_streams_identical(self):
        """A stream doesn't depend on which other IDs are drawn with it."""
        np.testing.assert_array_equal(
            _provider((*_IDS, _ADDED_ID))[:, : len(_IDS)], _provider(_IDS)
        )

    def test_reordering_ids_permutes_the_columns(self):
        """A stream doesn't depend on its ID's position."""
        permutation = [2, 0, 1]
        reordered = tuple(_IDS[index] for index in permutation)
        np.testing.assert_array_equal(
            _provider(reordered), _provider(_IDS)[:, permutation]
        )

    def test_hdr_parameters_raise_not_implemented(self):
        """HDR sampling isn't built yet, so the provider rejects it."""
        with self.assertRaises(NotImplementedError):
            _stream_uniforms(HDRPRNGParameters(), jnp.asarray(_IDS), _SIZE)


class EmpiricalBetaStreamTest(parameterized.TestCase):
    """The empirical beta sampler draws from the ID and row streams."""

    @classmethod
    def setUpClass(cls):
        """Fits the models the tests share."""
        super().setUpClass()
        cls.data = _data(len(_IDS))
        cls.model = _fit(cls.data, _IDS)
        cls.model_two = _fit(cls.data[:, :2], _IDS[:2])
        cls.model_fixed_row = _fit(cls.data, _IDS, _FIXED_ROW_STREAM_ID)

    def _expected_copula_samples(self, model, size=_SIZE):
        """The copula samples the streams determine, computed from R6.

        Args:
            model: A fitted empirical beta model.
            size: The number of draws.

        Returns:
            np.ndarray: The (size, d) copula samples.
        """
        ids = [int(stream_id) for stream_id in model.variable_ids]
        uniforms = _provider([*ids, int(model.row_stream_id)], size)
        num_rows = int(model.num_rows)
        rows = np.minimum(np.floor(uniforms[:, -1] * num_rows), num_rows - 1)
        ranks = np.asarray(model.ranks)[rows.astype(int)]
        variable_uniforms = uniforms[:, :-1]
        samples, _ = betaincinv(
            jnp.asarray(ranks),
            jnp.asarray(num_rows + 1.0 - ranks),
            jnp.asarray(variable_uniforms),
            jnp.asarray(1.0 - variable_uniforms),
        )
        return np.asarray(samples)

    @parameterized.named_parameters(
        ("two_variables_default_row_stream", "model_two"),
        ("three_variables_default_row_stream", "model"),
        ("three_variables_given_row_stream", "model_fixed_row"),
    )
    def test_copula_rvs_draws_from_the_id_and_row_streams(self, model_name):
        """Each value inverts its chosen row's beta at its ID's uniform."""
        model = getattr(self, model_name)
        np.testing.assert_allclose(
            np.asarray(model.copula_rvs(_jax_params())),
            self._expected_copula_samples(model),
            rtol=_COPULA_SAMPLE_RTOL,
        )

    def test_samples_lie_in_the_clamp_range(self):
        """Copula samples stay in [EPS, 1 - EPS], and joint samples are finite."""
        eps = _UniformClamp.EPS.value
        params = _jax_params(size=20_000)
        copula_samples = np.asarray(self.model.copula_rvs(params))
        self.assertGreaterEqual(copula_samples.min(), eps)
        self.assertLessEqual(copula_samples.max(), 1.0 - eps)
        self.assertTrue(np.all(np.isfinite(np.asarray(self.model.rvs(params)))))

    def test_a_higher_added_id_moves_the_default_row_stream(self):
        """Adding ID 330 above 101 and 205 moves the row stream from 206 to 331."""
        self.assertEqual(int(self.model_two.row_stream_id), max(_IDS[:2]) + 1)
        self.assertEqual(int(self.model.row_stream_id), max(_IDS) + 1)
        before = _provider([int(self.model_two.row_stream_id)])
        after = _provider([int(self.model.row_stream_id)])
        self.assertFalse(np.array_equal(before, after))

    @parameterized.named_parameters(
        ("copula_rvs", "copula_rvs"),
        ("rvs", "rvs"),
    )
    def test_adding_a_variable_with_a_given_row_stream_keeps_the_others(self, method):
        """With the row stream fixed, the other variables' samples are identical.

        Each column's ranks and marginal come from that column alone, and each
        variable's sample from its own rank, uniform and marginal (R6, R14).
        """
        model_two = _fit(self.data[:, :2], _IDS[:2], _FIXED_ROW_STREAM_ID)
        two = np.asarray(getattr(model_two, method)(_jax_params()))
        three = np.asarray(getattr(self.model_fixed_row, method)(_jax_params()))
        np.testing.assert_array_equal(three[:, :2], two)

    def test_hdr_parameters_raise_not_implemented(self):
        """Both samplers reject HDR parameters until HDR sampling is built."""
        params = MetalogRandomVariableParameters(
            prng_params=HDRPRNGParameters(), size=_SIZE
        )
        for method in (self.model.rvs, self.model.copula_rvs):
            with self.subTest(method=method.__name__):
                with self.assertRaises(NotImplementedError):
                    method(params)


class ReorderingTest(parameterized.TestCase):
    """Reordering the columns permutes the empirical beta samples exactly."""

    @parameterized.named_parameters(
        ("two_variables_swapped", 2, (1, 0), None),
        ("three_variables_rotated", 3, (2, 0, 1), None),
        ("three_variables_given_row_stream", 3, (1, 2, 0), _FIXED_ROW_STREAM_ID),
    )
    def test_reordered_fit_permutes_samples_and_marginals(
        self, num_columns, permutation, row_stream_id
    ):
        """Same data, IDs and row stream, columns reordered: identical results."""
        data = _data(num_columns)
        ids = _IDS[:num_columns]
        model = _fit(data, ids, row_stream_id)
        reordered = _fit(
            data[:, list(permutation)],
            [ids[index] for index in permutation],
            row_stream_id,
        )
        np.testing.assert_array_equal(reordered.row_stream_id, model.row_stream_id)
        for method in ("rvs", "copula_rvs"):
            with self.subTest(method=method):
                original = np.asarray(getattr(model, method)(_jax_params()))
                moved = np.asarray(getattr(reordered, method)(_jax_params()))
                np.testing.assert_array_equal(moved, original[:, list(permutation)])
        for position, index in enumerate(permutation):
            with self.subTest(marginal=position):
                _assert_trees_identical(
                    reordered.marginals[position], model.marginals[index]
                )


class StudentTStreamTest(absltest.TestCase):
    """The Student-t sampler draws one uniform per variable from its ID stream."""

    @classmethod
    def setUpClass(cls):
        """Fits the Student-t and empirical beta models the tests share."""
        super().setUpClass()
        cls.data = _data(len(_IDS))
        cls.model = _fit_student_t(cls.data, _IDS)
        cls.empirical_beta = _fit(cls.data, _IDS)

    def test_copula_rvs_follow_the_construction_on_the_id_streams(self):
        """Variable k's uniform is its ID's stream, fed through R10 in order."""
        np.testing.assert_allclose(
            np.asarray(self.model.copula_rvs(_jax_params())),
            _expected_student_t_copula_samples(self.model),
            rtol=_STUDENT_T_SAMPLE_RTOL,
        )

    def test_draws_the_empirical_beta_streams_of_the_same_ids(self):
        """Exactly the d ID streams, identical to the empirical beta model's."""
        empirical_beta = _streams_drawn(
            lambda: self.empirical_beta.copula_rvs(_jax_params())
        )
        for method in ("rvs", "copula_rvs"):
            with self.subTest(method=method):
                drawn = _streams_drawn(
                    lambda method=method: getattr(self.model, method)(_jax_params())
                )
                self.assertCountEqual(drawn, _IDS)
                for stream_id in _IDS:
                    np.testing.assert_array_equal(
                        drawn[stream_id], empirical_beta[stream_id]
                    )
                    np.testing.assert_array_equal(
                        drawn[stream_id], _expected_stream(stream_id)
                    )


class StudentTReorderingTest(parameterized.TestCase):
    """Reordering keeps every Student-t stream; samples aren't compared (R14).

    The sequential construction depends on variable order, so the samples may
    change (FR-018). Only the uniform streams are guaranteed: each refit must
    draw the same streams, by ID.
    """

    def _models(self, permutation):
        """The model and its refit with the columns reordered.

        Args:
            permutation: The new column order, as old column indices.

        Returns:
            tuple: (model, reordered model, reordered IDs).
        """
        data = _data(len(permutation))
        ids = _IDS[: len(permutation)]
        moved_ids = tuple(ids[index] for index in permutation)
        model = _fit_student_t(data, ids)
        reordered = _fit_student_t(data[:, list(permutation)], moved_ids)
        return model, reordered, moved_ids

    @parameterized.named_parameters(
        ("two_variables_swapped", (1, 0)),
        ("three_variables_rotated", (2, 0, 1)),
    )
    def test_reordered_refit_keeps_the_joint_streams(self, permutation):
        """Same data and IDs, columns reordered: identical streams by ID."""
        model, reordered, _ = self._models(permutation)
        for method in ("rvs", "copula_rvs"):
            with self.subTest(method=method):
                _assert_streams_identical(
                    _streams_drawn(
                        lambda m=method: getattr(reordered, m)(_jax_params())
                    ),
                    _streams_drawn(lambda m=method: getattr(model, m)(_jax_params())),
                )
        for label, each in (("original", model), ("reordered", reordered)):
            with self.subTest(follows_streams=label):
                np.testing.assert_allclose(
                    np.asarray(each.copula_rvs(_jax_params())),
                    _expected_student_t_copula_samples(each),
                    rtol=_STUDENT_T_SAMPLE_RTOL,
                )

    @parameterized.named_parameters(
        ("two_variables_swapped", (1, 0)),
        ("three_variables_rotated", (2, 0, 1)),
    )
    def test_reordered_refit_keeps_the_equal_scenario_streams(self, permutation):
        """Same data, IDs and EQUAL condition, columns reordered: same streams.

        Every FREE variable draws its own ID's stream in both orders.
        """
        model, reordered, moved_ids = self._models(permutation)
        ids = _IDS[: len(permutation)]
        equal_id = ids[_EQUAL_COLUMN]
        value = float(
            model.marginals[_EQUAL_COLUMN].ppf(jnp.asarray(_EQUAL_PROBABILITY))
        )
        scenario = _equal_condition(model, ids, equal_id, value)
        moved = _equal_condition(reordered, moved_ids, equal_id, value)
        drawn = _streams_drawn(lambda: scenario.rvs(_jax_params()))
        _assert_streams_identical(
            _streams_drawn(lambda: moved.rvs(_jax_params())), drawn
        )
        for stream_id in ids:
            if stream_id != equal_id:
                with self.subTest(stream_id=stream_id):
                    np.testing.assert_array_equal(
                        drawn[stream_id], _expected_stream(stream_id)
                    )


if __name__ == "__main__":
    absltest.main()
