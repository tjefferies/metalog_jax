# Copyright: Travis Jefferies 2026
"""Tests for the abstract MetalogCopula and its stream-ID check.

``metalog_jax.copula.base`` holds what both copula families share:

- ``MetalogCopula``, an abstract ``flax.struct.dataclass`` with the fields of
  data-model.md § MetalogCopula. ``marginals`` is a pytree node, ``dim``,
  ``family`` and ``estimator`` are static, and ``variable_ids`` is an int64
  leaf. Its constructor checks the static invariants (d >= 2, and
  ``len(marginals) == dim == variable_ids.shape[-1]``), and accepts tracers,
  ``None`` and ``jax.ShapeDtypeStruct`` leaves.
- ``_validate_stream_ids(variable_ids, row_stream_id=None)``, the one check of
  research.md R14 that ``fit_copula`` and ``loads`` share: the IDs are distinct
  and non-negative, and the row stream ID is non-negative and equals none of
  them. A direct call raises ``ValueError``, and under
  ``checkify.checkify(jax.jit(...))`` the error comes back through ``err.get()``.

The base class is abstract, so the tests use ``_Concrete``, a minimal subclass
with no fields of its own.
"""

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from flax import struct
from jax.experimental import checkify

from metalog_jax.base import MetalogBoundedness, MetalogFitMethod, MetalogParameters
from metalog_jax.copula.base import MetalogCopula, _validate_stream_ids
from metalog_jax.copula.enums import CopulaFamily, DependenceEstimator
from metalog_jax.metalog import Metalog

_IDS = (101, 205, 330)


@struct.dataclass
class _Concrete(MetalogCopula):
    """A minimal concrete copula, so the abstract base can be built."""


def _marginal(location=0.0):
    """A two-term unbounded metalog: a logistic distribution."""
    params = MetalogParameters(
        boundedness=MetalogBoundedness.UNBOUNDED,
        method=MetalogFitMethod.OLS,
        num_terms=2,
        lower_bound=0.0,
        upper_bound=0.0,
    )
    return Metalog(metalog_params=params, a=jnp.asarray([location, 1.0]))


def _model(num_marginals=3, variable_ids=_IDS, dim=3):
    """A concrete copula with the given sizes."""
    return _Concrete(
        marginals=tuple(_marginal(float(j)) for j in range(num_marginals)),
        dim=dim,
        family=CopulaFamily.EMPIRICAL_BETA,
        estimator=DependenceEstimator.EMPIRICAL_RANKS,
        variable_ids=variable_ids,
    )


class StreamIdValidationTest(parameterized.TestCase):
    """_validate_stream_ids: distinct non-negative IDs, a free row stream ID."""

    @parameterized.named_parameters(
        ("tuple", _IDS, None),
        ("list", list(_IDS), None),
        ("numpy", np.asarray(_IDS), None),
        ("jax", jnp.asarray(_IDS), None),
        ("zero_id", (0, 1), None),
        ("row_stream_id", _IDS, 7),
        ("zero_row_stream_id", (1, 2), 0),
        ("jax_row_stream_id", _IDS, jnp.asarray(331)),
    )
    def test_valid_ids_pass(self, variable_ids, row_stream_id):
        """Distinct non-negative IDs and a free non-negative row stream ID pass."""
        _validate_stream_ids(variable_ids, row_stream_id)

    @parameterized.named_parameters(
        ("repeated_id", (101, 205, 101), None, "distinct"),
        ("negative_id", (101, -1, 330), None, "non-negative"),
        ("negative_row_stream_id", _IDS, -1, "row_stream_id"),
        ("row_stream_id_equal_to_an_id", _IDS, 205, "row_stream_id"),
    )
    def test_bad_ids_raise_value_error(self, variable_ids, row_stream_id, pattern):
        """A direct call with bad IDs raises ValueError saying what is wrong."""
        with self.assertRaisesRegex(ValueError, pattern):
            _validate_stream_ids(variable_ids, row_stream_id)

    @parameterized.named_parameters(
        ("repeated_id", (101, 205, 101), 7),
        ("negative_id", (101, -1, 330), 7),
        ("negative_row_stream_id", _IDS, -1),
        ("row_stream_id_equal_to_an_id", _IDS, 205),
    )
    def test_bad_ids_surface_as_checkify_errors_under_jit(
        self, variable_ids, row_stream_id
    ):
        """Under a checkified jit, bad IDs give an error rather than raising."""
        checked = checkify.checkify(jax.jit(_validate_stream_ids))
        error, _ = checked(jnp.asarray(variable_ids), jnp.asarray(row_stream_id))
        self.assertIsNotNone(error.get())
        with self.assertRaises(checkify.JaxRuntimeError):
            error.throw()

    def test_valid_ids_give_no_checkify_error_under_jit(self):
        """Under a checkified jit, valid IDs give no error."""
        checked = checkify.checkify(jax.jit(_validate_stream_ids))
        error, _ = checked(jnp.asarray(_IDS), jnp.asarray(7))
        self.assertIsNone(error.get())

    def test_bad_ids_under_vmap_raise_a_checkify_error(self):
        """Under jax.vmap, one bad row of IDs raises a checkify error."""
        ids = jnp.asarray([_IDS, (101, 205, 101)])
        with self.assertRaises(checkify.JaxRuntimeError):
            jax.vmap(_validate_stream_ids)(ids)


class MetalogCopulaTest(parameterized.TestCase):
    """The abstract base's fields, static invariants and pytree behavior."""

    def test_base_class_cannot_be_instantiated(self):
        """MetalogCopula is abstract: only a family subclass can be built."""
        with self.assertRaisesRegex(TypeError, "abstract"):
            MetalogCopula(
                marginals=(_marginal(), _marginal()),
                dim=2,
                family=CopulaFamily.EMPIRICAL_BETA,
                estimator=DependenceEstimator.EMPIRICAL_RANKS,
                variable_ids=_IDS[:2],
            )

    @parameterized.named_parameters(
        ("tuple", _IDS),
        ("list", list(_IDS)),
        ("numpy", np.asarray(_IDS)),
        ("jax", jnp.asarray(_IDS)),
    )
    def test_variable_ids_are_stored_as_int64(self, variable_ids):
        """IDs given as a list, a tuple or an array are stored as an int64 array."""
        model = _model(variable_ids=variable_ids)
        self.assertEqual(model.variable_ids.dtype, jnp.int64)
        np.testing.assert_array_equal(model.variable_ids, _IDS)

    def test_marginals_given_as_a_list_are_stored_as_a_tuple(self):
        """A list of marginals is stored as a tuple, the pytree node of the model."""
        marginals = [_marginal(), _marginal(1.0), _marginal(2.0)]
        model = _model().replace(marginals=marginals)
        self.assertIsInstance(model.marginals, tuple)
        self.assertLen(model.marginals, 3)

    def test_static_fields_and_leaves(self):
        """dim, family, estimator and the marginals' settings are static."""
        model = _model()
        leaves = jax.tree.leaves(model)
        # Each marginal's coefficients and bounds, then the IDs
        self.assertLen(leaves, 3 * 3 + 1)
        np.testing.assert_array_equal(leaves[-1], _IDS)
        self.assertEqual(model.dim, 3)
        self.assertIs(model.family, CopulaFamily.EMPIRICAL_BETA)
        self.assertIs(model.estimator, DependenceEstimator.EMPIRICAL_RANKS)

    @parameterized.named_parameters(
        ("one_variable", 1, _IDS[:1], 1),
        ("too_few_marginals", 2, _IDS, 3),
        ("too_many_marginals", 4, _IDS, 3),
        ("too_few_ids", 3, _IDS[:2], 3),
        ("too_many_ids", 3, (*_IDS, 400), 3),
    )
    def test_static_invariants_raise_value_error(
        self, num_marginals, variable_ids, dim
    ):
        """Fewer than 2 variables, or mismatched sizes, raise ValueError."""
        with self.assertRaises(ValueError):
            _model(num_marginals, variable_ids, dim)

    def test_construction_does_not_check_id_values(self):
        """ID values are checked by fit and load, not by the constructor."""
        model = _model(variable_ids=(101, 101, -1))
        np.testing.assert_array_equal(model.variable_ids, (101, 101, -1))

    def test_jit_round_trips_the_model(self):
        """A model passes through jax.jit unchanged, with its IDs traced."""
        model = _model()
        returned = jax.jit(lambda m: m)(model)
        self.assertEqual(jax.tree.structure(returned), jax.tree.structure(model))
        np.testing.assert_array_equal(returned.variable_ids, _IDS)

    def test_eval_shape_builds_shape_dtype_struct_leaves(self):
        """eval_shape rebuilds the model with ShapeDtypeStruct leaves."""
        shapes = jax.eval_shape(lambda m: m, _model())
        self.assertIsInstance(shapes.variable_ids, jax.ShapeDtypeStruct)
        self.assertEqual(shapes.variable_ids.shape, (3,))
        self.assertEqual(shapes.dim, 3)

    def test_shape_dtype_struct_leaves_are_accepted(self):
        """The constructor accepts ShapeDtypeStruct IDs and checks their shape."""
        ids = jax.ShapeDtypeStruct((3,), jnp.int64)
        model = _model(variable_ids=ids)
        self.assertIs(model.variable_ids, ids)
        with self.assertRaises(ValueError):
            _model(variable_ids=jax.ShapeDtypeStruct((2,), jnp.int64))

    def test_none_leaves_are_accepted(self):
        """Pytree utilities that put None in the leaves can rebuild the model."""
        empty = jax.tree.map(lambda _: None, _model())
        self.assertIsNone(empty.variable_ids)

    def test_vmap_over_a_batched_model(self):
        """A batch of models stacks along a leading axis and vmaps."""
        batched = jax.tree.map(lambda *xs: jnp.stack(xs), _model(), _model())
        self.assertEqual(batched.variable_ids.shape, (2, 3))
        totals = jax.vmap(lambda m: jnp.sum(m.variable_ids))(batched)
        np.testing.assert_array_equal(totals, [sum(_IDS)] * 2)


if __name__ == "__main__":
    absltest.main()
