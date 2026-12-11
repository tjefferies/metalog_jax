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

"Identical" is bit-for-bit, on one backend (research.md R22). HDR sampling
isn't built yet, so the provider and both samplers reject HDR parameters.
"""

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogParameters,
    MetalogRandomVariableParameters,
)
from metalog_jax.base.core import _jax_uniforms
from metalog_jax.copula._special import betaincinv
from metalog_jax.copula.base import _stream_uniforms
from metalog_jax.copula.enums import _UniformClamp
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


if __name__ == "__main__":
    absltest.main()
