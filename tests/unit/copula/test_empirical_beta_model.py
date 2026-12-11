# Copyright: Travis Jefferies 2026
"""Tests for building ``EmpiricalBetaMetalogCopula`` from unpadded ranks.

``EmpiricalBetaMetalogCopula.from_ranks`` (data-model.md
§ EmpiricalBetaMetalogCopula) pads the ranks, builds the row mask and the
per-model constants, and checks the ranks and stream IDs through
``assert_condition`` (FR-026). ``test_empirical_beta.py`` covers the kernels;
these tests cover the constructor alone: the field values, the padding, and
each check, on a direct call and under ``checkify.checkify(jax.jit(...))``.
One more test covers the density kernel's row tiles where the tile size
doesn't divide the padded row count, which the kernel tests don't reach. The
last class checks the layout of a conditioned scenario's cached
``log_weights`` and ``lattice_weights`` (data-model.md
§ EmpiricalBetaConditionalMetalogCopula), which the conditional tests compare
only after normalization or not at all.
"""

import contextlib
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from jax.experimental import checkify
from scipy import special

from metalog_jax.base import MetalogBoundedness, MetalogFitMethod, MetalogParameters
from metalog_jax.copula._lattice import lattice_log_norm
from metalog_jax.copula._ranks import padded_row_count
from metalog_jax.copula.empirical_beta import EmpiricalBetaMetalogCopula
from metalog_jax.copula.enums import (
    ConditionMode,
    CopulaFamily,
    DependenceEstimator,
    _Blocks,
)
from metalog_jax.metalog import Metalog
from tests.unit.copula import reference

_IDS = (101, 205)
_ROW_STREAM_ID = 206
# Tied average ranks of n = 5 rows: column 0 has a tie at 2.5, column 1 none
_RANKS = np.array(
    [[1.0, 5.0], [2.5, 3.0], [2.5, 1.0], [4.0, 2.0], [5.0, 4.0]], dtype=np.float64
)


def _logistic():
    """A two-term unbounded metalog: a logistic distribution."""
    params = MetalogParameters(
        boundedness=MetalogBoundedness.UNBOUNDED,
        method=MetalogFitMethod.OLS,
        num_terms=2,
        lower_bound=0.0,
        upper_bound=0.0,
    )
    return Metalog(metalog_params=params, a=jnp.asarray([0.0, 1.0]))


def _build(ranks=_RANKS, ids=_IDS, row_stream_id=_ROW_STREAM_ID):
    """Build a model of the given ranks and two logistic marginals."""
    return EmpiricalBetaMetalogCopula.from_ranks(
        ranks=ranks,
        marginals=(_logistic(), _logistic()),
        variable_ids=ids,
        row_stream_id=row_stream_id,
    )


class FieldsTest(absltest.TestCase):
    """The constructor pads the ranks and precomputes the constants."""

    @classmethod
    def setUpClass(cls):
        """Build one model of the tied ranks."""
        super().setUpClass()
        cls.model = _build()
        cls.n = _RANKS.shape[0]
        cls.n_pad = padded_row_count(cls.n)

    def test_static_fields(self):
        """The padded row count, dimension, family and estimator are set."""
        self.assertEqual(self.model.num_padded_rows, self.n_pad)
        self.assertEqual(self.model.dim, 2)
        self.assertIs(self.model.family, CopulaFamily.EMPIRICAL_BETA)
        self.assertIs(self.model.estimator, DependenceEstimator.EMPIRICAL_RANKS)

    def test_ranks_and_mask_put_real_rows_first(self):
        """Real rows come first, unchanged; padded rows are 0 and masked out."""
        np.testing.assert_array_equal(self.model.ranks[: self.n], _RANKS)
        np.testing.assert_array_equal(self.model.ranks[self.n :], 0.0)
        np.testing.assert_array_equal(self.model.mask, np.arange(self.n_pad) < self.n)
        self.assertEqual(int(self.model.mask.sum()), int(self.model.num_rows))

    def test_scalar_leaves_are_int64(self):
        """num_rows, row_stream_id and variable_ids are int64."""
        self.assertEqual(self.model.num_rows.dtype, jnp.int64)
        self.assertEqual(int(self.model.num_rows), self.n)
        self.assertEqual(self.model.row_stream_id.dtype, jnp.int64)
        self.assertEqual(int(self.model.row_stream_id), _ROW_STREAM_ID)
        np.testing.assert_array_equal(self.model.variable_ids, _IDS)

    def test_log_beta_norm_matches_scipy(self):
        """Each real row holds sum_j betaln(R, n + 1 - R); padded rows hold 0."""
        expected = special.betaln(_RANKS, self.n + 1 - _RANKS).sum(axis=1)
        np.testing.assert_allclose(
            self.model.log_beta_norm[: self.n], expected, rtol=1e-13
        )
        np.testing.assert_array_equal(self.model.log_beta_norm[self.n :], 0.0)

    def test_lattice_log_norm_is_the_lattice_constants(self):
        """lattice_log_norm is the lattice module's constants for n and n_pad."""
        np.testing.assert_array_equal(
            self.model.lattice_log_norm, lattice_log_norm(self.n, self.n_pad)
        )


class ValidationTest(parameterized.TestCase):
    """Ranks that aren't average ranks, and bad stream IDs, are rejected."""

    @parameterized.named_parameters(
        ("not_finite", (0, 0), np.nan, "finite"),
        ("below_one", (0, 1), 0.5, "multiples of 1/2"),
        ("above_n", (4, 0), 5.5, "multiples of 1/2"),
        ("not_a_half", (1, 0), 2.25, "multiples of 1/2"),
        ("wrong_column_sum", (0, 1), 4.0, "sum to n"),
    )
    def test_bad_ranks_raise_value_error(self, index, value, message):
        """A direct call raises ValueError naming the failed check."""
        ranks = _RANKS.copy()
        ranks[index] = value
        with self.assertRaisesRegex(ValueError, message):
            _build(ranks=ranks)

    def test_bad_ranks_are_a_checkify_error_under_jit(self):
        """Under jax.jit the rank check comes back through checkify."""
        ranks = _RANKS.copy()
        ranks[0, 1] = 4.0
        error, _ = jax.jit(checkify.checkify(lambda r: _build(ranks=r)))(ranks)
        self.assertIn("sum to n", error.get())

    @parameterized.named_parameters(
        ("repeated_id", (101, 101), _ROW_STREAM_ID, "distinct"),
        ("row_stream_equals_an_id", _IDS, 205, "equal none"),
        ("negative_row_stream", _IDS, -1, "non-negative"),
    )
    def test_bad_stream_ids_raise_value_error(self, ids, row_stream_id, message):
        """The stream IDs go through _validate_stream_ids."""
        with self.assertRaisesRegex(ValueError, message):
            _build(ids=ids, row_stream_id=row_stream_id)

    def test_ranks_must_be_a_matrix(self):
        """One-dimensional ranks raise ValueError."""
        with self.assertRaisesRegex(ValueError, "matrix"):
            _build(ranks=_RANKS[:, 0])

    def test_family_and_estimator_are_fixed(self):
        """Replacing the family or the estimator raises ValueError."""
        model = _build()
        with self.assertRaisesRegex(ValueError, "family"):
            model.replace(family=CopulaFamily.STUDENT_T)
        with self.assertRaisesRegex(ValueError, "estimator"):
            model.replace(estimator=DependenceEstimator.KENDALL_TAU_B)


def _block(**overrides):
    """A saved parameters block of the tied ranks, with some entries replaced."""
    block = {
        "num_rows": _RANKS.shape[0],
        "ranks": _RANKS.tolist(),
        "row_stream_id": _ROW_STREAM_ID,
    }
    block.update(overrides)
    return block


def _from_block(block):
    """Build a model from a saved parameters block and two logistic marginals."""
    return EmpiricalBetaMetalogCopula._from_parameters_json(
        block,
        marginals=(_logistic(), _logistic()),
        variable_ids=jnp.asarray(_IDS, dtype=jnp.int64),
    )


class ParametersBlockTest(parameterized.TestCase):
    """The saved parameters block holds plain values and is checked on load."""

    def test_block_holds_plain_unpadded_values(self):
        """The block is n rows of Python floats and two Python ints."""
        block = _build()._parameters_json()
        self.assertEqual(block, _block())
        self.assertIs(type(block["num_rows"]), int)
        self.assertIs(type(block["row_stream_id"]), int)
        self.assertIs(type(block["ranks"][0][0]), float)

    def test_block_rebuilds_the_same_model(self):
        """Loading the block rebuilds the padded ranks and the constants."""
        expected = _build()
        model = _from_block(expected._parameters_json())
        self.assertEqual(model.num_padded_rows, expected.num_padded_rows)
        for name in ("ranks", "mask", "num_rows", "log_beta_norm", "lattice_log_norm"):
            np.testing.assert_array_equal(
                getattr(model, name), getattr(expected, name), err_msg=name
            )

    @parameterized.named_parameters(
        ("num_rows_zero", {"num_rows": 0, "ranks": []}, "positive integer"),
        ("num_rows_bool", {"num_rows": True}, "positive integer"),
        ("num_rows_float", {"num_rows": 5.0}, "positive integer"),
        ("ranks_not_a_list", {"ranks": {"0": [1.0, 5.0]}}, "rows of d"),
        ("row_not_a_list", {"ranks": [1.0, 2.5, 2.5, 4.0, 5.0]}, "rows of d"),
        ("value_a_string", {"ranks": [["1", 5.0], *_RANKS[1:].tolist()]}, "rows of d"),
        ("value_a_bool", {"ranks": [[True, 5.0], *_RANKS[1:].tolist()]}, "rows of d"),
    )
    def test_malformed_block_raises_value_error(self, overrides, message):
        """A bad row count or a malformed ranks list raises ValueError."""
        with self.assertRaisesRegex(ValueError, message):
            _from_block(_block(**overrides))

    def test_integer_ranks_load(self):
        """Whole-number ranks written as JSON integers load as floats."""
        ranks = [[1, 3], [2, 1], [3, 2]]
        model = _from_block(_block(num_rows=3, ranks=ranks))
        np.testing.assert_array_equal(model.ranks[:3], np.asarray(ranks, float))


@contextlib.contextmanager
def _row_tile(rows):
    """Patch ``_Blocks.ROW``, with JAX's caches cleared on entry and exit.

    Args:
        rows: The patched number of rows per tile.

    Yields:
        None: While the patch is in place.
    """
    with contextlib.ExitStack() as stack:
        stack.callback(jax.clear_caches)
        stack.enter_context(mock.patch.object(_Blocks.ROW, "_value_", rows))
        jax.clear_caches()
        yield


class DensityRowTileTest(parameterized.TestCase):
    """Row tiles that don't divide n_pad still count each real row once."""

    @parameterized.named_parameters(
        # 5 rows in 3-row tiles: two tiles, the second part padding
        ("tiles_end_before_the_padding", 5, 3),
        # 62 of 64 rows in 48-row tiles: the second tile starts at row 16,
        # overlapping the first, whose rows it must not count again
        ("last_tile_overlaps", 62, 48),
    )
    def test_copula_logpdf_matches_reference(self, num_rows, rows_per_tile):
        """copula_logpdf is within 1e-8 of the reference at 20 points."""
        rng = np.random.default_rng(0)
        ranks = np.stack([rng.permutation(num_rows) + 1.0 for _ in _IDS], axis=1)
        u = rng.uniform(0.01, 0.99, size=(20, len(_IDS)))
        with _row_tile(rows_per_tile):
            actual = _build(ranks=ranks).copula_logpdf(u)
        np.testing.assert_allclose(
            actual, reference.empirical_beta_logpdf(ranks, u), rtol=0.0, atol=1e-8
        )


def _cumulative_by_rank(ranks, weights, num_padded_rows):
    """Each column's cumulative weight along its rank lattice, in NumPy.

    Args:
        ranks: The (n, d) unpadded ranks.
        weights: The (n, d) row weights per column.
        num_padded_rows: The padded row count n_pad.

    Returns:
        The (d, 2 n_pad + 1) cumulative weights, entry (k, j) summing the rows
        whose lattice index 2 (R - 1) is below j.
    """
    num_columns = ranks.shape[1]
    lattice = np.zeros((num_columns, 2 * num_padded_rows))
    index = np.round(2.0 * (ranks - 1.0)).astype(int)
    for column in range(num_columns):
        np.add.at(lattice[column], index[:, column], weights[:, column])
    return np.concatenate([np.zeros((num_columns, 1)), lattice.cumsum(axis=1)], 1)


class ConditionLeavesTest(absltest.TestCase):
    """A scenario's cached row and lattice weights follow data-model.md."""

    def test_all_free_weights_are_one_over_n(self):
        """log_weights is log(1/n) on real rows, and each lattice sums to 1."""
        model = _build()
        free = [ConditionMode.FREE] * 2
        scenario = model.condition(free, [0.0, 0.0], [0.0, 0.0])
        n, n_pad = _RANKS.shape[0], model.num_padded_rows
        np.testing.assert_allclose(scenario.log_weights[:n], -np.log(n), rtol=1e-15)
        np.testing.assert_array_equal(scenario.log_weights[n:], -np.inf)
        np.testing.assert_allclose(float(scenario.log_normalizer), 0.0, atol=1e-15)
        self.assertEqual(float(scenario.log_interval_probability), 0.0)
        np.testing.assert_allclose(
            scenario.lattice_weights,
            _cumulative_by_rank(_RANKS, np.full(_RANKS.shape, 1 / n), n_pad),
            atol=1e-15,
        )

    def test_interval_lattice_leaves_out_its_own_mass(self):
        """An INTERVAL column's weights omit its mass and pair with it to 1."""
        model = _build()
        # The logistic marginal's CDF logit is the value itself
        lower = 0.5
        scenario = model.condition(
            [ConditionMode.INTERVAL, ConditionMode.FREE], [lower, 0.0], [np.inf, 0.0]
        )
        n = _RANKS.shape[0]
        a, b = _RANKS[:, 0], n + 1 - _RANKS[:, 0]
        masses = special.betainc(b, a, special.expit(-lower))
        np.testing.assert_allclose(
            float(scenario.log_interval_probability),
            np.log(masses.mean()),
            rtol=1e-12,
        )
        free_weights = masses / masses.sum()
        own_weights = np.full(n, 1 / masses.sum())
        expected = _cumulative_by_rank(
            _RANKS, np.stack([own_weights, free_weights], 1), model.num_padded_rows
        )
        np.testing.assert_allclose(scenario.lattice_weights, expected, rtol=1e-12)
        # The weight at lattice point a = 1 + j/2 times its mass sums to 1
        point_weights = np.diff(np.asarray(scenario.lattice_weights[0]))[: 2 * n - 1]
        points = 1.0 + 0.5 * np.arange(2 * n - 1)
        point_masses = special.betainc(n + 1 - points, points, special.expit(-lower))
        np.testing.assert_allclose(point_weights @ point_masses, 1.0, rtol=1e-12)


if __name__ == "__main__":
    absltest.main()
