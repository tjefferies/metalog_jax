# Copyright: Travis Jefferies 2026
"""Tests for building ``EmpiricalBetaMetalogCopula`` from unpadded ranks.

``EmpiricalBetaMetalogCopula.from_ranks`` (data-model.md
§ EmpiricalBetaMetalogCopula) pads the ranks, builds the row mask and the
per-model constants, and checks the ranks and stream IDs through
``assert_condition`` (FR-026). ``test_empirical_beta.py`` covers the kernels;
these tests cover the constructor alone: the field values, the padding, and
each check, on a direct call and under ``checkify.checkify(jax.jit(...))``.
"""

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
from metalog_jax.copula.enums import CopulaFamily, DependenceEstimator
from metalog_jax.metalog import Metalog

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


if __name__ == "__main__":
    absltest.main()
