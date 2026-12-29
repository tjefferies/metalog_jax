# Copyright: Travis Jefferies 2026
"""Tests for the abstract MetalogCopula and its stream-ID check.

``metalog_jax.copula.base`` holds what both copula families share:

- ``MetalogCopula``, an abstract ``flax.struct.dataclass`` with the fields of a
  joint model. ``marginals`` is a pytree node, ``dim``, ``family`` and
  ``estimator`` are static, and ``variable_ids`` is an int64 leaf. Its
  constructor checks the static invariants (d >= 2, and ``len(marginals) == dim
  == variable_ids.shape[-1]``), and accepts tracers, ``None`` and
  ``jax.ShapeDtypeStruct`` leaves.
- ``_validate_stream_ids(variable_ids, row_stream_id=None)``, the one check of
  the stream IDs that ``fit_copula`` and ``loads`` share: the IDs are distinct
  and non-negative, and the row stream ID is non-negative and equals none of
  them. A direct call raises ``ValueError``, and under
  ``checkify.checkify(jax.jit(...))`` the error comes back through ``err.get()``.

The base class is abstract, so the tests use ``_Concrete``, a minimal subclass
with no fields of its own.

The logit-scale plumbing between the marginals and the copula is tested through
``_Independence``, the independence copula written as the three logit-scale
kernels a family
supplies: copula log density 0, copula CDF the product of the uniforms, and
samples whose logits are standard logistic draws. With it the joint evaluators
reduce to the marginals' own ``cdf`` and ``logpdf``, so the tests check the
conversion between values, logits and uniforms, the support, the CDF's range,
shapes, transforms, fixed-size query tiles and working memory, and the
sampler's clamp, all without a fitted dependence.

The saved-file envelope is tested through ``_Serializable``, a subclass whose
parameters block is one string, put in ``_FAMILY_LOADERS`` for the test in
place of the empirical beta family. The tests cover the round trip, the
envelope's key, format, family, estimator, ID and marginal checks, the
batched-model rejection, and the two parameters hooks that each family
implements.

Conditioning is tested through ``_Conditionable``, the independence model whose
``_condition_single`` hook wraps the condition in ``_IndependentScenario``: the
independence copula given its conditions, written as the four conditional
kernels a family supplies. Under independence each variable's conditional law
is its marginal truncated to its interval, so the tests check
``MetalogCopula.condition`` (its dtype and shape checks, the condition rules
every family shares directly, under jax.jit and under jax.vmap, the arrays
stored as given, and the (K, d) batch as a jax.vmap) and the scenario's
evaluators around the kernels: the EQUAL columns, the conditioned support, the
per-variable clamp, shapes and query tiles.

The scenario's saved-file envelope is tested through ``_SavableConditionable``,
the conditionable model with ``_Serializable``'s parameters block, put in
``_FAMILY_LOADERS``: the round trip, the bounds as given with infinities and
ignored NaNs as null, the dispatch to the family's scenario class, the
envelope's checks, the conditions checked again with ``condition``'s messages,
and the batched-scenario rejection.
"""

import contextlib
import json
import re
import tempfile
from pathlib import Path
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from flax import struct
from jax.experimental import checkify

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogParameters,
    MetalogRandomVariableParameters,
)
from metalog_jax.base._saved_files import _check_json_keys
from metalog_jax.base.core import _hdr_uniforms, _LogitScale
from metalog_jax.copula import _saved_files
from metalog_jax.copula import base as copula_base
from metalog_jax.copula._conditions import _assert_columns
from metalog_jax.copula._saved_files import _FamilyLoader, _load_family
from metalog_jax.copula.base import (
    MetalogCopula,
    _map_query_tiles,
    _stream_uniforms,
    _validate_stream_ids,
)
from metalog_jax.copula.enums import (
    ConditionMode,
    CopulaFamily,
    DependenceEstimator,
    _Blocks,
    _UniformClamp,
)
from metalog_jax.metalog import Metalog
from metalog_jax.utils import (
    HDRPRNGParameters,
    JaxUniformDistributionParameters,
    hdrprng,
)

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


# The plumbing tests' marginals: a logistic on the real line, a log-logistic on
# (0, inf) and a logit-logistic on (0, 1), one per kind of support. Each is a
# two-term metalog with a positive slope, so it is feasible.
_PLUMBING_IDS = (11, 22, 33)
_SEED = 5
_NUM_POINTS = 37
_NUM_DRAWS = 50

# Each evaluator against the marginals' own cdf and logpdf: the log density
# goes through the logit scale here and through y in the marginal's logpdf, two
# exact formulas that agree to rounding; the CDF bisects on the logit scale in
# both. 1e-10 leaves room for the rounding of y near 0 and 1 in the reference.
_ATOL = 1e-10
_EVALUATORS = ("logpdf", "pdf", "cdf", "copula_logpdf", "copula_pdf", "copula_cdf")
_SAMPLERS = ("rvs", "copula_rvs")
_JOINT = ("logpdf", "pdf", "cdf")

# Tiles far smaller than the defaults, and a query count that is a multiple of
# neither, so the last tile overlaps the one before it.
_SMALL_QUERY_TILE = 8
_SMALL_CDF_QUERY_TILE = 4

# Working memory: the compiled evaluator's temporaries at 2**10 and 2**14 points.
_FEW_QUERIES = 2**10
_MANY_QUERIES = 2**14

# A logit far outside the safe-range clamp, which is about +-36.7.
_HUGE_LOGIT = 1.0e3


def _plumbing_marginal(boundedness, upper_bound=0.0):
    """A feasible two-term metalog with its bounds at 0 (and upper_bound)."""
    params = MetalogParameters(
        boundedness=boundedness,
        method=MetalogFitMethod.OLS,
        num_terms=2,
        lower_bound=0.0,
        upper_bound=upper_bound,
    )
    return Metalog(metalog_params=params, a=jnp.asarray([0.25, 0.75]))


def _plumbing_marginals():
    """The three marginals: on the real line, on (0, inf) and on (0, 1)."""
    return (
        _plumbing_marginal(MetalogBoundedness.UNBOUNDED),
        _plumbing_marginal(MetalogBoundedness.STRICTLY_LOWER_BOUND),
        _plumbing_marginal(MetalogBoundedness.BOUNDED, upper_bound=1.0),
    )


@struct.dataclass
class _Independence(MetalogCopula):
    """The independence copula, as the logit-scale kernels a family supplies."""

    def _copula_logpdf_logits(self, t):
        """Log density 0 everywhere on the unit cube."""
        return jnp.zeros(t.shape[:-1])

    def _copula_cdf_logits(self, t):
        """C(u) is the product of the uniforms."""
        return jnp.prod(jax.nn.sigmoid(t), axis=-1)

    def _copula_sample_logits(self, rv_params):
        """Logits of independent uniforms: standard logistic draws."""
        key = jax.random.PRNGKey(rv_params.prng_params.seed)
        return jax.random.logistic(key, (rv_params.size, self.dim), jnp.float64)


@struct.dataclass
class _Overshoot(_Independence):
    """Kernels that overshoot: a CDF outside [0, 1], logits beyond the clamp."""

    def _copula_cdf_logits(self, t):
        """1 + 1e-12 where the first logit is positive, -1e-12 elsewhere."""
        return jnp.where(t[..., 0] > 0, 1.0 + 1e-12, -1e-12)

    def _copula_sample_logits(self, rv_params):
        """Alternating logits of +-1000 and +-inf, far outside the clamp."""
        signs = jnp.where(jnp.arange(rv_params.size) % 2 == 0, 1.0, -1.0)
        column = signs * _HUGE_LOGIT
        return jnp.stack([column, -column, signs * jnp.inf], axis=-1)


def _independence(model_class=_Independence):
    """A d = 3 model of the given class with the three plumbing marginals."""
    return model_class(
        marginals=_plumbing_marginals(),
        dim=3,
        family=CopulaFamily.EMPIRICAL_BETA,
        estimator=DependenceEstimator.EMPIRICAL_RANKS,
        variable_ids=_PLUMBING_IDS,
    )


def _uniforms(num_points=_NUM_POINTS, dim=3):
    """Fixed uniforms in [0.001, 0.999]."""
    rng = np.random.default_rng(_SEED)
    return rng.uniform(0.001, 0.999, size=(num_points, dim))


def _values(model, u):
    """Each column of u mapped through its marginal's quantile function."""
    return np.stack(
        [
            np.asarray(m.ppf(jnp.asarray(u[:, j])))
            for j, m in enumerate(model.marginals)
        ],
        axis=-1,
    )


def _inputs(model, method, u):
    """The evaluator's input for uniforms u: u itself, or the values at u."""
    return u if method.startswith("copula") else _values(model, u)


def _params(size=_NUM_DRAWS):
    """jax.random sampling parameters with the fixed seed."""
    return MetalogRandomVariableParameters(
        prng_params=JaxUniformDistributionParameters(seed=_SEED), size=size
    )


@contextlib.contextmanager
def _small_tiles():
    """Patch the query tiles to 8 and 4 points, with JAX's caches cleared."""
    with contextlib.ExitStack() as stack:
        stack.callback(jax.clear_caches)
        stack.enter_context(
            mock.patch.object(_Blocks.QUERY, "_value_", _SMALL_QUERY_TILE)
        )
        stack.enter_context(
            mock.patch.object(_Blocks.CDF_QUERY, "_value_", _SMALL_CDF_QUERY_TILE)
        )
        jax.clear_caches()
        yield


class MarginalPlumbingTest(parameterized.TestCase):
    """Values reach the copula as logits and come back through the marginals."""

    @classmethod
    def setUpClass(cls):
        """Builds the independence model and its points."""
        super().setUpClass()
        cls.model = _independence()
        cls.u = _uniforms()
        cls.x = _values(cls.model, cls.u)

    def _marginal_cdfs(self, x):
        """Each marginal's own cdf of its column, (m, d)."""
        return np.stack(
            [np.asarray(m.cdf(x[:, j])) for j, m in enumerate(self.model.marginals)],
            axis=-1,
        )

    def test_logpdf_is_the_sum_of_the_marginal_log_densities(self):
        """Under independence the joint log density adds the marginals' logpdf."""
        y = self._marginal_cdfs(self.x)
        expected = sum(
            np.asarray(m.logpdf(jnp.asarray(y[:, j])))
            for j, m in enumerate(self.model.marginals)
        )
        np.testing.assert_allclose(self.model.logpdf(self.x), expected, atol=_ATOL)
        np.testing.assert_allclose(self.model.pdf(self.x), np.exp(expected), rtol=_ATOL)

    def test_cdf_is_the_product_of_the_marginal_cdfs(self):
        """Under independence the joint CDF multiplies the marginals' cdf."""
        expected = np.prod(self._marginal_cdfs(self.x), axis=-1)
        np.testing.assert_allclose(self.model.cdf(self.x), expected, atol=_ATOL)

    def test_copula_evaluators_take_uniforms(self):
        """copula_logpdf is 0, copula_pdf 1 and copula_cdf the product of u."""
        np.testing.assert_allclose(self.model.copula_logpdf(self.u), 0.0, atol=0.0)
        np.testing.assert_allclose(self.model.copula_pdf(self.u), 1.0, atol=0.0)
        np.testing.assert_allclose(
            self.model.copula_cdf(self.u), np.prod(self.u, axis=-1), atol=_ATOL
        )

    def test_rvs_maps_clamped_logits_through_each_marginal(self):
        """Column j of rvs is marginal j's quantile at the kernel's logits."""
        params = _params()
        key = jax.random.PRNGKey(_SEED)
        t = jax.random.logistic(key, (_NUM_DRAWS, 3), jnp.float64)
        samples = self.model.rvs(params)
        self.assertEqual(samples.shape, (_NUM_DRAWS, 3))
        for j, marginal in enumerate(self.model.marginals):
            np.testing.assert_allclose(
                samples[:, j], marginal._ppf_logit(t[:, j]), rtol=1e-14
            )
        np.testing.assert_allclose(
            self.model.copula_rvs(params), jax.nn.sigmoid(t), rtol=1e-14
        )

    def test_nan_input_gives_nan(self):
        """A NaN coordinate gives a NaN result rather than -inf or 0."""
        x = self.x.copy()
        x[0, 1] = np.nan
        u = self.u.copy()
        u[0, 1] = np.nan
        self.assertTrue(np.isnan(self.model.logpdf(x)[0]))
        self.assertTrue(np.isnan(self.model.copula_logpdf(u)[0]))
        self.assertTrue(np.all(np.isfinite(self.model.logpdf(x)[1:])))


class SupportAndRangeTest(parameterized.TestCase):
    """-inf and 0 outside the support, without raising; CDFs in [0, 1]."""

    @classmethod
    def setUpClass(cls):
        """Builds the independence model and its points."""
        super().setUpClass()
        cls.model = _independence()
        cls.x = _values(cls.model, _uniforms())

    @parameterized.named_parameters(
        ("below_lower_bound", 1, -1.0),
        ("on_lower_bound", 1, 0.0),
        ("below_bounded_lower_bound", 2, -0.5),
        ("above_bounded_upper_bound", 2, 1.5),
        ("on_bounded_upper_bound", 2, 1.0),
    )
    def test_density_outside_the_support_is_zero(self, column, value):
        """A value outside, or on a bound of, one support gives -inf and 0."""
        x = self.x.copy()
        x[::2, column] = value
        log_density = np.asarray(self.model.logpdf(x))
        np.testing.assert_array_equal(log_density[::2], -np.inf)
        np.testing.assert_array_equal(self.model.pdf(x)[::2], 0.0)
        self.assertTrue(np.all(np.isfinite(log_density[1::2])))

    @parameterized.named_parameters(
        ("zero", 0.0), ("one", 1.0), ("negative", -0.1), ("above_one", 1.5)
    )
    def test_copula_density_off_the_open_cube_is_zero(self, value):
        """Uniforms on or off the edges of (0, 1)^d give -inf and 0."""
        u = _uniforms()
        u[:, 0] = value
        np.testing.assert_array_equal(self.model.copula_logpdf(u), -np.inf)
        np.testing.assert_array_equal(self.model.copula_pdf(u), 0.0)

    def test_cdf_below_and_above_the_support(self):
        """Below a lower bound the CDF is 0; above an upper bound u_j is 1."""
        below, above = self.x.copy(), self.x.copy()
        below[:, 1] = -1.0
        above[:, 2] = 1.5
        np.testing.assert_array_equal(self.model.cdf(below), 0.0)
        y = np.stack(
            [
                np.asarray(m.cdf(self.x[:, j]))
                for j, m in enumerate(self.model.marginals)
            ],
            axis=-1,
        )
        np.testing.assert_allclose(self.model.cdf(above), y[:, 0] * y[:, 1], atol=_ATOL)

    def test_copula_cdf_at_the_edges_of_the_cube(self):
        """A u of 1 drops a coordinate, 0 gives 0, and u off [0, 1] is clipped."""
        u = _uniforms()
        ones, zeros = u.copy(), u.copy()
        ones[:, 0] = 1.0
        zeros[:, 0] = 0.0
        np.testing.assert_allclose(
            self.model.copula_cdf(ones), u[:, 1] * u[:, 2], atol=_ATOL
        )
        np.testing.assert_array_equal(self.model.copula_cdf(zeros), 0.0)
        ones[:, 0] = 1.5
        zeros[:, 0] = -0.5
        np.testing.assert_allclose(
            self.model.copula_cdf(ones), u[:, 1] * u[:, 2], atol=_ATOL
        )
        np.testing.assert_array_equal(self.model.copula_cdf(zeros), 0.0)

    @parameterized.named_parameters(("cdf", "cdf"), ("copula_cdf", "copula_cdf"))
    def test_cdf_is_clipped_to_the_unit_interval(self, method):
        """A kernel's rounding past 0 or 1 is clipped: results lie in [0, 1]."""
        model = _independence(_Overshoot)
        u = _uniforms()
        values = np.asarray(getattr(model, method)(_inputs(model, method, u)))
        np.testing.assert_array_equal(values, np.where(u[:, 0] > 0.5, 1.0, 0.0))

    def test_samples_are_clamped_before_the_quantile(self):
        """Logits of +-1000 and +-inf give finite samples and u in [EPS, 1 - EPS]."""
        model = _independence(_Overshoot)
        eps = _UniformClamp.EPS.value
        samples = np.asarray(model.rvs(_params()))
        self.assertTrue(np.all(np.isfinite(samples)))
        uniforms = np.asarray(model.copula_rvs(_params()))
        self.assertTrue(np.all((uniforms >= eps) & (uniforms <= 1.0 - eps)))
        # sigmoid of the clamped logit lands within a few ulps of each edge
        np.testing.assert_allclose(uniforms[0], [1.0 - eps, eps, 1.0 - eps], rtol=1e-14)
        # Row 0's logits are (+, -, +), row 1's (-, +, -), and so on; each
        # clamped sample is its marginal's quantile at EPS or 1 - EPS, to the
        # rounding of the clamp on the logit scale
        upward = np.arange(_NUM_DRAWS) % 2 == 0
        for j, marginal in enumerate(model.marginals):
            low, high = np.asarray(marginal.ppf(jnp.asarray([eps, 1.0 - eps])))
            expected = np.where(upward == (j != 1), high, low)
            with self.subTest(column=j):
                np.testing.assert_allclose(samples[:, j], expected, rtol=1e-10)


class ShapesAndTransformsTest(parameterized.TestCase):
    """(..., d) inputs, jax.jit and jax.vmap."""

    @classmethod
    def setUpClass(cls):
        """Builds the independence model and its uniforms."""
        super().setUpClass()
        cls.model = _independence()
        cls.u = _uniforms()

    def _points(self, method):
        """The evaluator's (37, 3) inputs."""
        return jnp.asarray(_inputs(self.model, method, self.u))

    @parameterized.named_parameters(*((m, m) for m in _EVALUATORS))
    def test_leading_shapes(self, method):
        """(d,) gives (), (m, d) gives (m,), and (a, b, d) gives (a, b)."""
        evaluate = getattr(self.model, method)
        points = self._points(method)
        batch = np.asarray(evaluate(points))
        self.assertEqual(batch.shape, (_NUM_POINTS,))
        single = evaluate(points[3])
        self.assertEqual(single.shape, ())
        np.testing.assert_array_equal(single, batch[3])
        grid = evaluate(points[:36].reshape(4, 9, 3))
        np.testing.assert_array_equal(grid, batch[:36].reshape(4, 9))

    @parameterized.named_parameters(*((m, m) for m in _EVALUATORS))
    def test_wrong_last_axis_raises_value_error(self, method):
        """A last axis other than d, or a scalar, raises ValueError."""
        evaluate = getattr(self.model, method)
        for bad in (jnp.zeros((4, 2)), jnp.asarray(0.5)):
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                evaluate(bad)

    @parameterized.named_parameters(*((m, m) for m in _EVALUATORS))
    def test_jit_evaluation_is_identical_to_eager(self, method):
        """Under checkify(jax.jit(...)) each evaluator gives the eager bits."""
        points = self._points(method)
        error, jitted = checkify.checkify(
            jax.jit(lambda model, x: getattr(model, method)(x))
        )(self.model, points)
        error.throw()
        np.testing.assert_array_equal(jitted, getattr(self.model, method)(points))

    @parameterized.named_parameters(*((m, m) for m in _SAMPLERS))
    def test_jit_sampling_is_identical_to_eager(self, method):
        """Under checkify(jax.jit(...)) each sampler gives the eager bits."""
        params = _params()
        error, jitted = checkify.checkify(
            jax.jit(lambda model, rv_params: getattr(model, method)(rv_params))
        )(self.model, params)
        error.throw()
        np.testing.assert_array_equal(jitted, getattr(self.model, method)(params))

    @parameterized.named_parameters(*((m, m) for m in _EVALUATORS))
    def test_vmap_over_points_matches_the_batch(self, method):
        """jax.vmap over single (d,) points matches one batched call."""
        points = self._points(method)
        mapped = jax.vmap(getattr(self.model, method))(points)
        self.assertEqual(mapped.shape, (_NUM_POINTS,))
        np.testing.assert_allclose(
            mapped, getattr(self.model, method)(points), rtol=1e-14
        )

    @parameterized.named_parameters(*((m, m) for m in _JOINT))
    def test_infeasible_marginal_is_reported_under_checkify(self, method):
        """The joint evaluators check each marginal's fit, as cdf does."""
        error, _ = checkify.checkify(jax.jit(lambda m, x: getattr(m, method)(x)))(
            self._infeasible_model(), self._points(method)
        )
        self.assertIsNotNone(error.get())

    def _infeasible_model(self):
        """The model with its first marginal's slope negative: an infeasible fit."""
        bad = self.model.marginals[0].replace(a=jnp.asarray([0.0, -1.0]))
        return self.model.replace(marginals=(bad, *self.model.marginals[1:]))

    def _argument(self, method):
        """The method's argument: the (37, 3) points or the sampling parameters."""
        return _params() if method in _SAMPLERS else self._points(method)

    @parameterized.named_parameters(*((m, m) for m in (*_EVALUATORS, *_SAMPLERS)))
    def test_plain_jit_of_a_bound_method_is_identical_to_eager(self, method):
        """jax.jit of the bound method, the model's fits known: the eager bits."""
        argument = self._argument(method)
        np.testing.assert_array_equal(
            jax.jit(getattr(self.model, method))(argument),
            getattr(self.model, method)(argument),
        )

    def test_plain_jit_of_vmapped_rvs_over_seeds_is_each_seed_alone(self):
        """jax.jit of jax.vmap of rvs over seeds: each seed's eager samples."""
        seeds = jnp.arange(_SEED, _SEED + 3)

        def sample(seed):
            return self.model.rvs(
                MetalogRandomVariableParameters(
                    prng_params=JaxUniformDistributionParameters(seed=seed),
                    size=_NUM_DRAWS,
                )
            )

        mapped = jax.jit(jax.vmap(sample))(seeds)
        for index, seed in enumerate(seeds):
            with self.subTest(seed=int(seed)):
                np.testing.assert_array_equal(mapped[index], sample(seed))

    @parameterized.named_parameters(*((m, m) for m in (*_JOINT, "rvs")))
    def test_plain_jit_of_an_infeasible_model_raises_the_eager_error(self, method):
        """The fits are known when the call is traced, so the eager error is raised."""
        model = self._infeasible_model()
        argument = self._argument(method)
        with self.assertRaises(checkify.JaxRuntimeError) as eager:
            getattr(model, method)(argument)
        with self.assertRaises(checkify.JaxRuntimeError) as jitted:
            jax.jit(getattr(model, method))(argument)
        self.assertEqual(str(jitted.exception), str(eager.exception))

    def test_infeasible_marginal_is_reported_by_rvs_under_checkify(self):
        """A traced model's rvs checks each marginal's fit through checkify."""
        error, _ = checkify.checkify(jax.jit(lambda m, p: m.rvs(p)))(
            self._infeasible_model(), _params()
        )
        self.assertIsNotNone(error.get())


class QueryTileTest(parameterized.TestCase):
    """Fixed-size query tiles: small tiles match, memory doesn't grow."""

    @classmethod
    def setUpClass(cls):
        """Builds the independence model and its uniforms."""
        super().setUpClass()
        cls.model = _independence()
        cls.u = _uniforms()

    @parameterized.named_parameters(*((m, m) for m in _EVALUATORS))
    def test_small_tiles_match_one_tile(self, method):
        """37 queries over 8- or 4-point tiles match one default tile.

        The kernels work point by point, so the results are identical.
        """
        points = jnp.asarray(_inputs(self.model, method, self.u))
        expected = np.asarray(getattr(self.model, method)(points))
        with _small_tiles():
            actual = np.asarray(getattr(self.model, method)(points))
        np.testing.assert_array_equal(actual, expected)

    def _temp_bytes(self, method, num_queries):
        """The compiled evaluator's temporary memory at num_queries points."""
        points = jax.ShapeDtypeStruct((num_queries, 3), jnp.float64)
        compiled = (
            jax.jit(checkify.checkify(lambda model, x: getattr(model, method)(x)))
            .lower(self.model, points)
            .compile()
        )
        temp_bytes = getattr(compiled.memory_analysis(), "temp_size_in_bytes", None)
        if temp_bytes is None:
            self.skipTest(
                f"the {jax.default_backend()} backend doesn't report the compiled "
                "code's temporary memory"
            )
        return temp_bytes

    @parameterized.named_parameters(*((m, m) for m in _EVALUATORS))
    def test_working_memory_does_not_grow_with_the_queries(self, method):
        """2**10 and 2**14 query points compile to the same temporary memory."""
        self.assertEqual(
            self._temp_bytes(method, _MANY_QUERIES),
            self._temp_bytes(method, _FEW_QUERIES),
        )


class MapQueryTilesTest(absltest.TestCase):
    """_map_query_tiles runs a kernel over fixed-size tiles of the queries."""

    def test_every_tile_has_the_tile_size(self):
        """Few, many and an exact multiple of points all reach the kernel as (4, 2)."""
        shapes = set()

        def kernel(block):
            shapes.add(block.shape)
            return block.sum(axis=-1)

        for num in (1, 3, 4, 9, 12):
            points = jnp.arange(2.0 * num).reshape(num, 2)
            with self.subTest(num=num):
                np.testing.assert_array_equal(
                    _map_query_tiles(kernel, points, 4), points.sum(axis=-1)
                )
        self.assertEqual(shapes, {(4, 2)})

    def test_pytree_outputs_with_trailing_axes(self):
        """A kernel may return a tuple, with trailing axes on each part."""
        points = jnp.arange(18.0).reshape(9, 2)
        total, doubled = _map_query_tiles(
            lambda b: (b.sum(axis=-1), 2.0 * b), points, 4
        )
        np.testing.assert_array_equal(total, points.sum(axis=-1))
        np.testing.assert_array_equal(doubled, 2.0 * points)

    def test_no_points_give_empty_results(self):
        """Zero points give zero results of the kernel's dtype."""
        result = _map_query_tiles(lambda b: b.sum(axis=-1), jnp.zeros((0, 2)), 4)
        self.assertEqual(result.shape, (0,))


class AbstractKernelTest(parameterized.TestCase):
    """A subclass that leaves out a kernel fails when it is used."""

    @parameterized.named_parameters(
        ("copula_logpdf", "copula_logpdf"),
        ("copula_cdf", "copula_cdf"),
        ("copula_rvs", "copula_rvs"),
    )
    def test_missing_kernel_raises_not_implemented_error(self, method):
        """_Concrete has no kernels, so each copula method raises."""
        model = _model()
        argument = _params() if method == "copula_rvs" else _uniforms()
        with self.assertRaises(NotImplementedError):
            getattr(model, method)(argument)


class StreamUniformsChecksTest(parameterized.TestCase):
    """The uniform provider checks the draw count, and its seed is a leaf."""

    @parameterized.named_parameters(
        ("zero_size", 0, 10),
        ("size_above_max_draws", 11, 10),
    )
    def test_bad_size_raises(self, size, max_draws):
        """A size that isn't positive, or exceeds max_draws, is rejected."""
        params = JaxUniformDistributionParameters(seed=_SEED)
        with self.assertRaises(AssertionError):
            _stream_uniforms(params, jnp.asarray(_IDS), size, max_draws=max_draws)

    def test_size_equal_to_max_draws_is_allowed(self):
        """max_draws itself is an allowed size."""
        params = JaxUniformDistributionParameters(seed=_SEED)
        uniforms = _stream_uniforms(params, jnp.asarray(_IDS), 10, max_draws=10)
        self.assertEqual(uniforms.shape, (10, len(_IDS)))

    def test_a_new_seed_reuses_the_jitted_trace(self):
        """Under jax.jit the seed is traced, so a new seed doesn't retrace."""
        traces = []

        @jax.jit
        def draw(params):
            traces.append(None)
            return _stream_uniforms(params, jnp.asarray(_IDS), _NUM_DRAWS)

        first = draw(JaxUniformDistributionParameters(seed=1))
        second = draw(JaxUniformDistributionParameters(seed=2))
        self.assertLen(traces, 1)
        self.assertFalse(np.array_equal(first, second))


# The HDR coordinates the HDR stream tests draw at, away from the defaults
_HDR = HDRPRNGParameters(trial=7, variable=999, entity=3, time=11, agent=2)
# A batch of each HDR coordinate, for the jax.vmap tests
_HDR_BATCH = (1, 40, 7, 1_000)


class HdrStreamUniformsTest(parameterized.TestCase):
    """With HDR parameters, each column is the hdrprng stream of its ID."""

    def test_each_column_is_the_public_stream_of_its_id(self):
        """Draw i of column k is hdrprng at trial + i and variable ids[k]."""
        uniforms = _stream_uniforms(_HDR, jnp.asarray(_IDS), _NUM_DRAWS)
        expected = [
            [
                float(hdrprng(_HDR.replace(trial=_HDR.trial + i, variable=stream_id)))
                for stream_id in _IDS
            ]
            for i in range(_NUM_DRAWS)
        ]
        self.assertEqual(uniforms.dtype, jnp.float64)
        np.testing.assert_array_equal(uniforms, np.asarray(expected))

    def test_each_column_is_the_marginal_stream_of_its_id(self):
        """A column is what MetalogBase.rvs draws at that HDR variable."""
        uniforms = _stream_uniforms(_HDR, jnp.asarray(_IDS), _NUM_DRAWS)
        for column, stream_id in enumerate(_IDS):
            alone = _hdr_uniforms(_HDR.replace(variable=stream_id), _NUM_DRAWS)
            np.testing.assert_array_equal(uniforms[:, column], alone)

    def test_the_variable_coordinate_given_is_ignored(self):
        """The IDs replace the variable coordinate of the parameters."""
        ids = jnp.asarray(_IDS)
        first = _stream_uniforms(_HDR, ids, _NUM_DRAWS)
        second = _stream_uniforms(_HDR.replace(variable=0), ids, _NUM_DRAWS)
        np.testing.assert_array_equal(first, second)

    def test_a_column_depends_only_on_its_own_id(self):
        """Reordering the IDs, or adding one, changes no other column."""
        uniforms = _stream_uniforms(_HDR, jnp.asarray(_IDS), _NUM_DRAWS)
        reordered = _stream_uniforms(_HDR, jnp.asarray(_IDS[::-1]), _NUM_DRAWS)
        added = _stream_uniforms(_HDR, jnp.asarray((400, *_IDS)), _NUM_DRAWS)
        np.testing.assert_array_equal(reordered[:, ::-1], uniforms)
        np.testing.assert_array_equal(added[:, 1:], uniforms)

    def test_a_later_trial_continues_the_stream(self):
        """Starting at trial + n gives the draws from n on."""
        ids = jnp.asarray(_IDS)
        skipped = 20
        whole = _stream_uniforms(_HDR, ids, _NUM_DRAWS)
        later = _HDR.replace(trial=_HDR.trial + skipped)
        tail = _stream_uniforms(later, ids, _NUM_DRAWS - skipped)
        np.testing.assert_array_equal(tail, whole[skipped:])

    def test_the_id_dtype_doesnt_change_the_draws(self):
        """int32 IDs, int64 IDs and a tuple of ints give the same bits."""
        expected = _stream_uniforms(_HDR, jnp.asarray(_IDS, jnp.int64), _NUM_DRAWS)
        for ids in (jnp.asarray(_IDS, jnp.int32), _IDS):
            np.testing.assert_array_equal(
                _stream_uniforms(_HDR, ids, _NUM_DRAWS), expected
            )

    def test_the_draws_lie_inside_the_clamp(self):
        """Every uniform is in [EPS, 1 - EPS]."""
        eps = _UniformClamp.EPS.value
        uniforms = _stream_uniforms(_HDR, jnp.asarray(_IDS), _NUM_DRAWS)
        self.assertTrue(bool(jnp.all((uniforms >= eps) & (uniforms <= 1.0 - eps))))

    def test_a_draw_outside_the_clamp_is_clamped(self):
        """HDR draws of 0 and 1 come back as EPS and 1 - EPS."""
        eps = _UniformClamp.EPS.value
        ends = jnp.asarray([0.0, 1.0])
        with mock.patch.object(
            copula_base, "_hdr_uniforms", lambda prng_params, size: ends
        ):
            uniforms = _stream_uniforms(_HDR, jnp.asarray(_IDS), ends.size)
        np.testing.assert_array_equal(uniforms[:, 0], [eps, 1.0 - eps])

    @parameterized.named_parameters(
        ("zero_size", 0, 10),
        ("size_above_max_draws", 11, 10),
    )
    def test_bad_size_raises(self, size, max_draws):
        """A size that isn't positive, or exceeds max_draws, is rejected."""
        with self.assertRaises(AssertionError):
            _stream_uniforms(_HDR, jnp.asarray(_IDS), size, max_draws=max_draws)

    @parameterized.parameters("trial", "entity", "time", "agent")
    def test_vmap_over_a_coordinate_is_each_value_alone(self, coordinate):
        """jax.vmap over an HDR coordinate gives each value's draws, bit for bit."""
        ids = jnp.asarray(_IDS)

        def draw(value):
            params = _HDR.replace(**{coordinate: value})
            return _stream_uniforms(params, ids, _NUM_DRAWS)

        batched = jax.vmap(draw)(jnp.asarray(_HDR_BATCH))
        self.assertEqual(batched.shape, (len(_HDR_BATCH), _NUM_DRAWS, len(_IDS)))
        for row, value in zip(batched, _HDR_BATCH, strict=True):
            np.testing.assert_array_equal(row, draw(value))

    def test_new_coordinates_reuse_the_jitted_trace(self):
        """Under jax.jit the coordinates are traced, so new ones don't retrace."""
        traces = []

        @jax.jit
        def draw(params):
            traces.append(None)
            return _stream_uniforms(params, jnp.asarray(_IDS), _NUM_DRAWS)

        first = draw(_HDR)
        second = draw(_HDR.replace(trial=_HDR.trial + 1, entity=8))
        self.assertLen(traces, 1)
        self.assertFalse(np.array_equal(first, second))


# The envelope tests' family: a copula whose parameters block is one string
_NOTE = "independent"
_PARAMETER_KEYS = ("note",)


@struct.dataclass
class _Serializable(MetalogCopula):
    """A concrete copula that implements the two parameters hooks."""

    def _parameters_json(self):
        """The parameters block: one note."""
        return {"note": _NOTE}

    @classmethod
    def _from_parameters_json(cls, parameters, *, marginals, variable_ids):
        """Check the block's keys and build the model."""
        _check_json_keys("parameters", parameters, _PARAMETER_KEYS)
        return cls(
            marginals=marginals,
            dim=len(marginals),
            family=CopulaFamily.EMPIRICAL_BETA,
            estimator=DependenceEstimator.EMPIRICAL_RANKS,
            variable_ids=variable_ids,
        )


@struct.dataclass
class _NotFinite(_Serializable):
    """A copula whose parameters block holds a NaN."""

    def _parameters_json(self):
        """The parameters block: one NaN."""
        return {"note": float("nan")}


@struct.dataclass
class _OtherMetalog(Metalog):
    """A Metalog subclass that a file can't name."""


def _serializable(model_class=_Serializable):
    """A three-variable model of the envelope tests' family."""
    return model_class(
        marginals=tuple(_marginal(float(j)) for j in range(3)),
        dim=3,
        family=CopulaFamily.EMPIRICAL_BETA,
        estimator=DependenceEstimator.EMPIRICAL_RANKS,
        variable_ids=_IDS,
    )


def _serializable_loader(model_class=_Serializable):
    """Patch _FAMILY_LOADERS so EMPIRICAL_BETA files load as model_class."""
    loader = _FamilyLoader(
        module=__name__,
        name=model_class.__name__,
        estimator=DependenceEstimator.EMPIRICAL_RANKS,
    )
    return mock.patch.dict(
        _saved_files._FAMILY_LOADERS, {CopulaFamily.EMPIRICAL_BETA: loader}
    )


class _EnvelopeTestCase(parameterized.TestCase):
    """Saves the envelope tests' model, with its family's loader patched in."""

    def setUp(self):
        """Patch the loader and save the model."""
        super().setUp()
        self.enter_context(_serializable_loader())
        self.text = _serializable().dumps()

    def _edited(self, edit):
        """The saved JSON after ``edit`` changes its parsed object in place.

        Args:
            edit: A function that takes the parsed object and edits it.

        Returns:
            str: The edited JSON.
        """
        payload = json.loads(self.text)
        edit(payload)
        return json.dumps(payload)


class EnvelopeRoundTripTest(_EnvelopeTestCase):
    """dumps writes the envelope, and loads and load rebuild the model."""

    def _assert_same_model(self, loaded):
        """The loaded model has the original's class, IDs and marginals."""
        original = _serializable()
        self.assertIsInstance(loaded, _Serializable)
        np.testing.assert_array_equal(loaded.variable_ids, original.variable_ids)
        self.assertEqual(loaded.variable_ids.dtype, jnp.int64)
        for got, expected in zip(loaded.marginals, original.marginals, strict=True):
            self.assertIs(type(got), Metalog)
            np.testing.assert_array_equal(got.a, expected.a)
            self.assertEqual(got.metalog_params, expected.metalog_params)

    def test_dumps_writes_the_envelope(self):
        """The envelope holds the format, the enums by value, IDs and marginals."""
        payload = json.loads(self.text)
        self.assertEqual(list(payload), list(copula_base._SERIALIZED_KEYS))
        self.assertEqual(payload["format"], "metalog_jax.copula")
        self.assertEqual(payload["format_version"], 1)
        self.assertEqual((payload["family"], payload["estimator"]), (0, 0))
        self.assertEqual(payload["variable_ids"], list(_IDS))
        self.assertEqual(payload["parameters"], {"note": _NOTE})
        expected = [
            {"type": "Metalog", "model": json.loads(m.dumps())}
            for m in _serializable().marginals
        ]
        self.assertEqual(payload["marginals"], expected)

    def test_loads_rebuilds_the_model(self):
        """MetalogCopula.loads dispatches to the family and rebuilds the model."""
        self._assert_same_model(MetalogCopula.loads(self.text))

    def test_loads_on_the_family_class(self):
        """The family's own class can load its files too."""
        self._assert_same_model(_Serializable.loads(self.text))

    def test_save_writes_the_dumps_text_and_load_reads_it(self):
        """The file holds exactly the dumps text, and load rebuilds the model."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            _serializable().save(path)
            self.assertEqual(path.read_text(encoding="utf-8"), self.text)
            self._assert_same_model(MetalogCopula.load(path))


class EnvelopeErrorTest(_EnvelopeTestCase):
    """The envelope's checks raise ValueError, never KeyError."""

    @parameterized.named_parameters(
        *((key, key) for key in copula_base._SERIALIZED_KEYS)
    )
    def test_missing_key_raises_value_error(self, key):
        """Each top-level key is required."""
        with self.assertRaisesRegex(ValueError, "expects the keys"):
            MetalogCopula.loads(self._edited(lambda p: p.pop(key)))

    def test_unknown_key_raises_value_error(self):
        """A top-level key the format doesn't define is rejected."""
        with self.assertRaisesRegex(ValueError, "expects the keys"):
            MetalogCopula.loads(self._edited(lambda p: p.update(data=[1.0])))

    def test_json_that_isnt_an_object_raises_value_error(self):
        """A file that isn't a JSON object is rejected."""
        with self.assertRaisesRegex(ValueError, "JSON object"):
            MetalogCopula.loads("[]")

    @parameterized.named_parameters(
        ("format", "format", "metalog_jax.other"),
        ("version_2", "format_version", 2),
        ("version_0", "format_version", 0),
        ("version_bool", "format_version", True),
        ("version_string", "format_version", "1"),
    )
    def test_unsupported_format_raises_value_error(self, key, value):
        """An unknown format, or a version other than 1, is rejected."""
        with self.assertRaisesRegex(ValueError, "^format"):
            MetalogCopula.loads(self._edited(lambda p: p.update({key: value})))

    @parameterized.named_parameters(
        ("unknown_family", "family", 99),
        ("unknown_estimator", "estimator", 99),
        ("other_familys_estimator", "estimator", 1),
    )
    def test_bad_enum_value_raises_value_error(self, key, value):
        """An unknown enum value, or another family's estimator, is rejected."""
        with self.assertRaises(ValueError):
            MetalogCopula.loads(self._edited(lambda p: p.update({key: value})))

    def test_family_without_a_loader_raises_not_implemented_error(self):
        """A family with no entry in _FAMILY_LOADERS can't load yet."""
        text = self._edited(lambda p: p.update(family=1, estimator=1))
        loaders = dict(_saved_files._FAMILY_LOADERS)
        del loaders[CopulaFamily.STUDENT_T]
        with (
            mock.patch.dict(_saved_files._FAMILY_LOADERS, loaders, clear=True),
            self.assertRaisesRegex(NotImplementedError, "STUDENT_T"),
        ):
            MetalogCopula.loads(text)

    def test_loading_with_a_class_the_family_isnt_raises_value_error(self):
        """A file of another class can't load through an unrelated class."""
        with self.assertRaisesRegex(ValueError, "_Concrete.loads"):
            _Concrete.loads(self.text)

    @parameterized.named_parameters(
        ("not_a_list", 101),
        ("float", [101.0, 205, 330]),
        ("bool", [True, 205, 330]),
    )
    def test_variable_ids_that_arent_integers_raise_value_error(self, ids):
        """The variable IDs must be a list of integers."""
        text = self._edited(lambda p: p.update(variable_ids=ids))
        with self.assertRaisesRegex(ValueError, "list of integers"):
            MetalogCopula.loads(text)

    @parameterized.named_parameters(
        ("repeated_id", [101, 205, 101]),
        ("negative_id", [101, -1, 330]),
    )
    def test_bad_variable_ids_raise_the_fits_message(self, ids):
        """Bad IDs fail with _validate_stream_ids's exact message."""
        with self.assertRaises(ValueError) as expected:
            _validate_stream_ids(jnp.asarray(ids, dtype=jnp.int64))
        text = self._edited(lambda p: p.update(variable_ids=ids))
        with self.assertRaisesWithLiteralMatch(ValueError, str(expected.exception)):
            MetalogCopula.loads(text)

    def test_marginals_that_arent_a_list_raise_value_error(self):
        """The marginals must be a list."""
        text = self._edited(lambda p: p.update(marginals={}))
        with self.assertRaisesRegex(ValueError, "marginals must be a list"):
            MetalogCopula.loads(text)

    @parameterized.named_parameters(
        ("missing_type", lambda entry: entry.pop("type"), "expects the keys"),
        ("missing_model", lambda entry: entry.pop("model"), "expects the keys"),
        ("unknown_key", lambda entry: entry.update(name="x"), "expects the keys"),
        ("unknown_type", lambda entry: entry.update(type="Gamma"), "type must be"),
        ("type_not_a_string", lambda entry: entry.update(type=[1]), "type must be"),
        ("model_key", lambda entry: entry["model"].pop("a"), "model expects"),
        ("model_not_an_object", lambda entry: entry.update(model=[]), "JSON object"),
    )
    def test_bad_marginal_entry_raises_value_error(self, edit, pattern):
        """Each marginal entry needs its type tag and its metalog JSON."""
        text = self._edited(lambda p: edit(p["marginals"][1]))
        with self.assertRaisesRegex(ValueError, pattern):
            MetalogCopula.loads(text)

    def test_infeasible_marginal_fails_its_certificate(self):
        """A marginal edited to a decreasing quantile is re-certified, and fails."""
        text = self._edited(lambda p: p["marginals"][2]["model"].update(a=[0.0, -1.0]))
        with self.assertRaisesRegex(checkify.JaxRuntimeError, "^marginal 2: "):
            MetalogCopula.loads(text)

    def test_parameters_that_arent_an_object_raise_value_error(self):
        """The parameters block must be a JSON object."""
        text = self._edited(lambda p: p.update(parameters=[]))
        with self.assertRaisesRegex(ValueError, "parameters must be a JSON object"):
            MetalogCopula.loads(text)

    def test_family_hook_checks_its_parameters(self):
        """The family's hook sees the block, and rejects an unknown key."""
        text = self._edited(lambda p: p["parameters"].update(mask=[]))
        with self.assertRaisesRegex(ValueError, "parameters expects the keys"):
            MetalogCopula.loads(text)


class DumpsErrorTest(parameterized.TestCase):
    """dumps rejects what a file can't hold."""

    def test_batched_model_raises_value_error(self):
        """A model with a leading batch axis can't be serialized."""
        batched = jax.tree.map(
            lambda *xs: jnp.stack(xs), _serializable(), _serializable()
        )
        with self.assertRaisesRegex(ValueError, "batched"):
            batched.dumps()

    def test_unknown_marginal_class_raises_value_error(self):
        """A marginal whose class loads can't rebuild is rejected."""
        model = _serializable()
        other = _OtherMetalog(
            metalog_params=model.marginals[0].metalog_params, a=model.marginals[0].a
        )
        with self.assertRaisesRegex(ValueError, "_OtherMetalog"):
            model.replace(marginals=(other, *model.marginals[1:])).dumps()

    def test_non_finite_parameter_raises_value_error(self):
        """Only standard JSON is written: a NaN is rejected."""
        with self.assertRaises(ValueError):
            _serializable(_NotFinite).dumps()


class ParametersHooksTest(absltest.TestCase):
    """The base class's two hooks raise until a family implements them."""

    def test_parameters_json_raises_not_implemented_error(self):
        """A family without a parameters block can't be saved."""
        with self.assertRaisesRegex(NotImplementedError, "_Concrete"):
            _model().dumps()

    def test_from_parameters_json_raises_not_implemented_error(self):
        """A family without a parameters block can't be loaded."""
        model = _model()
        with self.assertRaisesRegex(NotImplementedError, "_Concrete"):
            _Concrete._from_parameters_json(
                {}, marginals=model.marginals, variable_ids=model.variable_ids
            )


# Conditioning. The base is tested through _IndependentScenario, the
# independence copula given its conditions, written as the four kernels a
# family supplies: under independence each variable's conditional law is its
# marginal, truncated to its interval, so the scenario's evaluators reduce to
# the marginals'.
_FREE = ConditionMode.FREE.value
_EQUAL = ConditionMode.EQUAL.value
_INTERVAL = ConditionMode.INTERVAL.value
_DIM = 3
# A condition on the plumbing marginals (supports R, (0, inf) and (0, 1)):
# column 0 in (-1, 2], column 1 EQUAL to 1.5, column 2 FREE. The entries the
# modes ignore are NaN, to show they are stored as given and never checked.
_MODES = (_INTERVAL, _EQUAL, _FREE)
_LOWER = (-1.0, 1.5, np.nan)
_UPPER = (2.0, np.nan, np.nan)
_INTERVAL_ENDS = (-1.0, 2.0)
# Conditions condition() accepts, as (modes, lower, upper).
_VALID_CONDITIONS = {
    "mixed": (_MODES, _LOWER, _UPPER),
    "all_free": ((_FREE,) * 3, (0.0,) * 3, (0.0,) * 3),
    "all_equal": ((_EQUAL,) * 3, (-3.0, 0.5, 0.5), (0.0,) * 3),
    "whole_line": ((_INTERVAL,) * 3, (-np.inf,) * 3, (np.inf,) * 3),
    "bounds_as_interval_ends": ((_FREE, _INTERVAL, _INTERVAL), (0, 0, 0), (0, 4, 1)),
    "partial_overlap": ((_FREE, _INTERVAL, _INTERVAL), (0, -5, -1), (0, 2, 0.5)),
}
# Conditions condition() rejects, each one bad column in an all-FREE condition:
# (column, mode, lower, upper).
_REJECTED_CONDITIONS = {
    "equal_below_column_1": (1, _EQUAL, -1.0, 0.0),
    "equal_on_the_lower_bound_of_column_1": (1, _EQUAL, 0.0, 0.0),
    "equal_below_column_2": (2, _EQUAL, -0.5, 0.0),
    "equal_on_the_lower_bound_of_column_2": (2, _EQUAL, 0.0, 0.0),
    "equal_on_the_upper_bound_of_column_2": (2, _EQUAL, 1.0, 0.0),
    "equal_above_column_2": (2, _EQUAL, 1.5, 0.0),
    "equal_to_minus_infinity": (0, _EQUAL, -np.inf, 0.0),
    "equal_to_nan": (0, _EQUAL, np.nan, 0.0),
    "empty_interval": (0, _INTERVAL, 1.0, 1.0),
    "reversed_interval": (0, _INTERVAL, 2.0, 1.0),
    "nan_interval": (0, _INTERVAL, np.nan, 1.0),
    "interval_below_the_support": (1, _INTERVAL, -5.0, -1.0),
    "interval_ending_on_the_lower_bound": (1, _INTERVAL, -5.0, 0.0),
    "interval_starting_on_the_upper_bound": (2, _INTERVAL, 1.0, 2.0),
    "interval_above_the_support": (2, _INTERVAL, 1.5, 3.0),
    "mode_above_the_last_value": (0, max(ConditionMode).value + 1, 0.0, 0.0),
    "negative_mode": (0, -1, 0.0, 0.0),
}
# An EQUAL value on a bound, and one past it on the same side.
_ON_AND_PAST_A_BOUND = (
    ("column_1_lower", "equal_on_the_lower_bound_of_column_1", "equal_below_column_1"),
    ("column_2_lower", "equal_on_the_lower_bound_of_column_2", "equal_below_column_2"),
    ("column_2_upper", "equal_on_the_upper_bound_of_column_2", "equal_above_column_2"),
)
# A number in an error message, as Python or NumPy prints it.
_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*(?:e[-+]?\d+)?|\binf\b|\bnan\b)")
# Shapes other than (d,) and (K, d), given to one argument at a time.
_BAD_SHAPES = (
    ("scalar", ()),
    ("one_short", (_DIM - 1,)),
    ("one_long", (_DIM + 1,)),
    ("batch_one_short", (2, _DIM - 1)),
    ("three_axes", (1, 2, _DIM)),
    ("batch_of_a_single_argument", (2, _DIM)),
)
_CONDITION_FIELDS = ("modes", "lower", "upper")
# A logit beyond the safe-range clamp, and the copula-scale logit of the tail
# interval's lower end in the clamp tests.
_TAIL_LOGIT = 100.0
_CONDITIONAL_EVALUATORS = ("logpdf", "pdf", "cdf", "ppf")
# The batch: K = 3 conditions, one per row.
_BATCH = ("mixed", "all_free", "partial_overlap")


@struct.dataclass
class _IndependentScenario(copula_base.ConditionalMetalogCopula):
    """The independence copula given its conditions, as the four kernels."""

    def _interval_uniforms(self):
        """Each interval's lower uniform and mass; 0 and 1 for the others."""
        low, high = self._interval_logits()
        interval = self.modes == _INTERVAL
        low_u = jnp.where(interval, jax.nn.sigmoid(low), 0.0)
        mass = jnp.where(interval, jax.nn.sigmoid(high) - jax.nn.sigmoid(low), 1.0)
        return low_u, mass

    def _conditional_logpdf_logits(self, t):
        """Minus the log interval masses, at every point."""
        _, mass = self._interval_uniforms()
        return jnp.broadcast_to(-jnp.sum(jnp.log(mass)), t.shape[:-1])

    def _conditional_cdf_logits(self, t):
        """Each marginal uniform, renormalized on its interval."""
        low_u, mass = self._interval_uniforms()
        return (jax.nn.sigmoid(t) - low_u) / mass

    def _conditional_ppf_logits(self, p):
        """The logit of each interval's quantile."""
        low_u, mass = self._interval_uniforms()
        u = low_u + p * mass
        return jnp.log(u) - jnp.log1p(-u)

    def _conditional_sample_logits(self, rv_params):
        """The quantile kernel at the uniforms of the variables' streams."""
        u = _stream_uniforms(
            rv_params.prng_params, self.parent.variable_ids, rv_params.size
        )
        return self._conditional_ppf_logits(u)


@struct.dataclass
class _OvershootScenario(_IndependentScenario):
    """Quantile and sample logits of +-1000, far beyond every clamp."""

    def _conditional_ppf_logits(self, p):
        """+1000 where p > 1/2, -1000 elsewhere."""
        return jnp.where(p > 0.5, _HUGE_LOGIT, -_HUGE_LOGIT)

    def _conditional_sample_logits(self, rv_params):
        """Alternating rows of +1000 and -1000."""
        signs = jnp.where(jnp.arange(rv_params.size) % 2 == 0, 1.0, -1.0)
        return jnp.broadcast_to(signs[:, None] * _HUGE_LOGIT, (rv_params.size, _DIM))


@struct.dataclass
class _BareScenario(copula_base.ConditionalMetalogCopula):
    """A scenario with no kernels, so each evaluator raises."""


@struct.dataclass
class _Conditionable(_Independence):
    """The independence model, conditioned into an _IndependentScenario."""

    def _condition_single(self, modes, lower, upper):
        """Wrap the condition, as a family's hook does after its own checks."""
        return _IndependentScenario(parent=self, modes=modes, lower=lower, upper=upper)


# The message of _RejectsIntervals's own check, as a family's hook words one.
_FAMILY_REJECTS_INTERVAL = "variable {} has mode INTERVAL, which this family rejects"


@struct.dataclass
class _RejectsIntervals(_Conditionable):
    """The conditionable model with a check of its own family: no INTERVAL."""

    def _condition_single(self, modes, lower, upper):
        """Reject every INTERVAL in the hook, as the Student-t family does."""
        _assert_columns(modes != _INTERVAL, _FAMILY_REJECTS_INTERVAL)
        return super()._condition_single(modes, lower, upper)


def _arrays(condition):
    """A condition's (modes, lower, upper) as JAX arrays."""
    modes, lower, upper = condition
    return (
        jnp.asarray(modes, dtype=jnp.int64),
        jnp.asarray(lower, dtype=jnp.float64),
        jnp.asarray(upper, dtype=jnp.float64),
    )


def _rejected(name):
    """The rejected condition's arrays: all FREE but its one bad column."""
    column, mode, lower, upper = _REJECTED_CONDITIONS[name]
    modes, lowers, uppers = [_FREE] * _DIM, [0.0] * _DIM, [0.0] * _DIM
    modes[column], lowers[column], uppers[column] = mode, lower, upper
    return _arrays((modes, lowers, uppers))


def _condition_call(model, modes, lower, upper):
    """Condition a model: the function the transform tests wrap."""
    return model.condition(modes, lower, upper)


def _scenario(name="mixed", scenario_class=_IndependentScenario):
    """The conditionable model conditioned on a named valid condition."""
    model = _independence(_Conditionable)
    scenario = model.condition(*_arrays(_VALID_CONDITIONS[name]))
    if scenario_class is _IndependentScenario:
        return scenario
    return scenario_class(
        parent=model, modes=scenario.modes, lower=scenario.lower, upper=scenario.upper
    )


def _without_numbers(message):
    """The message with every number replaced by '#'."""
    return _NUMBER.sub("#", message)


class ConditionTest(parameterized.TestCase):
    """condition() checks, stores and dispatches a condition to the family."""

    def test_conditional_base_class_cannot_be_instantiated(self):
        """ConditionalMetalogCopula is abstract."""
        model = _independence(_Conditionable)
        with self.assertRaisesRegex(TypeError, "abstract"):
            copula_base.ConditionalMetalogCopula(
                parent=model, modes=None, lower=None, upper=None
            )

    def test_condition_hook_raises_not_implemented_error(self):
        """A family without _condition_single can't be conditioned."""
        with self.assertRaisesRegex(NotImplementedError, "_Concrete"):
            _model().condition(*_arrays(_VALID_CONDITIONS["mixed"]))

    def test_nested_batch_raises_not_implemented_error(self):
        """A model with two batch axes is conditioned through jax.vmap."""
        model = _independence(_Conditionable)
        nested = jax.tree.map(
            lambda leaf: jnp.broadcast_to(leaf, (3, 2, *jnp.shape(leaf))), model
        )
        with self.assertRaisesRegex(NotImplementedError, "jax.vmap"):
            nested.condition(*_arrays(_VALID_CONDITIONS["mixed"]))

    def test_dispatches_to_the_family_and_stores_as_given(self):
        """The family's scenario holds the model and the arrays as given."""
        scenario = _scenario()
        self.assertIsInstance(scenario, _IndependentScenario)
        self.assertIsInstance(scenario, copula_base.ConditionalMetalogCopula)
        self.assertIs(scenario.parent.__class__, _Conditionable)
        np.testing.assert_array_equal(scenario.modes, _MODES)
        np.testing.assert_array_equal(scenario.lower, _LOWER)
        np.testing.assert_array_equal(scenario.upper, _UPPER)

    @parameterized.named_parameters(
        ("members", [ConditionMode.INTERVAL, ConditionMode.EQUAL, ConditionMode.FREE]),
        ("ints", list(_MODES)),
        ("numpy_int32", np.asarray(_MODES, dtype=np.int32)),
        ("jax", jnp.asarray(_MODES)),
    )
    def test_takes_lists_numpy_and_jax_arrays(self, modes):
        """Modes as ConditionMode members, ints or arrays; bounds as lists."""
        model = _independence(_Conditionable)
        scenario = model.condition(modes, list(_LOWER), np.asarray(_UPPER))
        np.testing.assert_array_equal(scenario.modes, _MODES)
        self.assertEqual(scenario.lower.dtype, jnp.float64)

    @parameterized.named_parameters(*((n, n) for n in _VALID_CONDITIONS))
    def test_valid_conditions_pass_every_check(self, name):
        """A valid condition passes directly, under jit and under vmap."""
        model = _independence(_Conditionable)
        modes, lower, upper = _arrays(_VALID_CONDITIONS[name])
        scenario = model.condition(modes, lower, upper)
        np.testing.assert_array_equal(scenario.lower, lower)
        np.testing.assert_array_equal(scenario.upper, upper)
        error, _ = jax.jit(checkify.checkify(_condition_call))(
            model, modes, lower, upper
        )
        self.assertIsNone(error.get())
        jax.vmap(_condition_call, in_axes=(None, 0, 0, 0))(
            model, modes[None], lower[None], upper[None]
        )

    def test_eval_shape(self):
        """jax.eval_shape traces condition() and gives the fields' shapes."""
        model = _independence(_Conditionable)
        _, scenario = jax.eval_shape(
            checkify.checkify(_condition_call),
            model,
            *_arrays(_VALID_CONDITIONS["mixed"]),
        )
        self.assertIsInstance(scenario, _IndependentScenario)
        for field in _CONDITION_FIELDS:
            self.assertEqual(getattr(scenario, field).shape, (_DIM,))

    def test_two_patterns_share_one_compiled_function(self):
        """The modes are a traced leaf: a new pattern doesn't compile anew."""
        model = _independence(_Conditionable)
        points = jnp.asarray(_values(model, _uniforms()))

        def evaluate(model, modes, lower, upper):
            scenario = model.condition(modes, lower, upper)
            return scenario.logpdf(points), scenario.cdf(points)

        checked = jax.jit(checkify.checkify(evaluate))
        for name in ("mixed", "partial_overlap"):
            error, _ = checked(model, *_arrays(_VALID_CONDITIONS[name]))
            error.throw()
        self.assertEqual(checked._cache_size(), 1)


class ConditionShapeTest(parameterized.TestCase):
    """Arrays of a shape other than (d,) or (K, d) raise ValueError."""

    def _arguments(self, field, shape):
        """An all-FREE condition with one argument of the given shape."""
        arguments = dict(
            zip(_CONDITION_FIELDS, _arrays(_VALID_CONDITIONS["all_free"]), strict=True)
        )
        arguments[field] = jnp.zeros(shape, dtype=arguments[field].dtype)
        return arguments

    @parameterized.product(field=_CONDITION_FIELDS, shape=[s for _, s in _BAD_SHAPES])
    def test_direct_and_traced_calls_raise_value_error(self, field, shape):
        """The shape check is static, so tracing raises it as well."""
        model = _independence(_Conditionable)
        arguments = self._arguments(field, shape)
        with self.assertRaises(ValueError):
            model.condition(**arguments)
        with self.assertRaises(ValueError):
            jax.jit(checkify.checkify(_condition_call))(model, **arguments)

    def test_float_modes_raise_value_error(self):
        """Modes must be integers, not floats that look like them."""
        model = _independence(_Conditionable)
        with self.assertRaisesRegex(ValueError, "modes"):
            model.condition([0.0, 1.0, 2.0], _LOWER, _UPPER)


class ConditionValidationTest(parameterized.TestCase):
    """A rejected condition never returns a scenario."""

    @classmethod
    def setUpClass(cls):
        """Builds the conditionable model and a checkified, jitted condition()."""
        super().setUpClass()
        cls.model = _independence(_Conditionable)
        cls.checked = staticmethod(jax.jit(checkify.checkify(_condition_call)))

    def _error(self, name):
        """The ValueError a direct call raises on a rejected condition."""
        with self.assertRaises(ValueError) as context:
            self.model.condition(*_rejected(name))
        return context.exception

    @parameterized.named_parameters(*((n, n) for n in _REJECTED_CONDITIONS))
    def test_direct_call_raises_value_error_naming_the_variable(self, name):
        """A direct call raises ValueError naming the bad column."""
        column = _REJECTED_CONDITIONS[name][0]
        self.assertIn(f"variable {column} ", str(self._error(name)))

    @parameterized.named_parameters(*((n, n) for n in _REJECTED_CONDITIONS))
    def test_jit_gives_a_checkify_error(self, name):
        """Under a checkified jax.jit the call returns an error."""
        error, _ = self.checked(self.model, *_rejected(name))
        self.assertIsNotNone(error.get())
        with self.assertRaises(checkify.JaxRuntimeError):
            error.throw()

    @parameterized.named_parameters(*((n, n) for n in _REJECTED_CONDITIONS))
    def test_vmap_raises_a_checkify_error(self, name):
        """Under jax.vmap, a batch of a valid and the bad condition fails."""
        rows = [_arrays(_VALID_CONDITIONS["all_free"]), _rejected(name)]
        modes, lower, upper = (jnp.stack(arrays) for arrays in zip(*rows, strict=True))
        with self.assertRaises(checkify.JaxRuntimeError):
            jax.vmap(_condition_call, in_axes=(None, 0, 0, 0))(
                self.model, modes, lower, upper
            )

    @parameterized.named_parameters(*((n, n) for n in _REJECTED_CONDITIONS))
    def test_a_batch_with_a_bad_row_raises_the_error_of_that_row_alone(self, name):
        """A direct (K, d) call raises the bad row's own ValueError."""
        rows = [_arrays(_VALID_CONDITIONS["all_free"]), _rejected(name)]
        modes, lower, upper = (jnp.stack(arrays) for arrays in zip(*rows, strict=True))
        with self.assertRaises(ValueError) as in_batch:
            self.model.condition(modes, lower, upper)
        # checkify.JaxRuntimeError is a ValueError, so compare the exact type
        self.assertIs(type(in_batch.exception), ValueError)
        self.assertEqual(str(in_batch.exception), str(self._error(name)))

    @parameterized.named_parameters(*_ON_AND_PAST_A_BOUND)
    def test_equal_on_a_bound_fails_as_a_value_past_it(self, on_bound, past):
        """A value on a bound and one past it get one message, but the numbers."""
        self.assertEqual(
            _without_numbers(str(self._error(on_bound))),
            _without_numbers(str(self._error(past))),
        )


def _stacked(*rows):
    """The (K, d) modes, lower and upper of (d,) rows, in order."""
    return tuple(jnp.stack(arrays) for arrays in zip(*rows, strict=True))


# Rows of a direct (K, d) batch: one the family's own check rejects, one a
# shared rule rejects, and one both pass.
_FAMILY_BAD_ROW = _arrays(_VALID_CONDITIONS["partial_overlap"])
_SHARED_BAD_ROW = _rejected("equal_below_column_2")
_GOOD_ROW = _arrays(_VALID_CONDITIONS["all_equal"])
_TWO_BAD_ROWS = (
    ("family_check_first", (_FAMILY_BAD_ROW, _SHARED_BAD_ROW)),
    ("shared_rule_first", (_SHARED_BAD_ROW, _FAMILY_BAD_ROW)),
)


class DirectBatchErrorTest(parameterized.TestCase):
    """A direct (K, d) batch with a bad row raises that row's own error.

    Whether the row breaks a shared rule or the family's own check, the first
    bad row in order raises the error it raises alone, of the same type and
    with the same message, and no scenario is returned.
    """

    @classmethod
    def setUpClass(cls):
        """Builds the model whose family rejects INTERVAL."""
        super().setUpClass()
        cls.model = _independence(_RejectsIntervals)

    def _error_alone(self, row):
        """The error a direct call raises on one row alone."""
        with self.assertRaises(ValueError) as alone:
            self.model.condition(*row)
        return alone.exception

    def assert_same_error(self, raised, expected):
        """Assert two errors have one exact type and one message."""
        self.assertIs(type(raised), type(expected))
        self.assertEqual(str(raised), str(expected))

    def test_family_check_alone_is_a_value_error(self):
        """The family's check raises a plain ValueError on one row alone."""
        error = self._error_alone(_FAMILY_BAD_ROW)
        self.assertIs(type(error), ValueError)
        self.assertEqual(str(error), _FAMILY_REJECTS_INTERVAL.format(1))

    def test_a_row_failing_the_family_check_raises_its_own_error(self):
        """A batch with one row the family rejects raises that row's ValueError."""
        arrays = _stacked(_GOOD_ROW, _FAMILY_BAD_ROW, _GOOD_ROW)
        with self.assertRaises(ValueError) as in_batch:
            self.model.condition(*arrays)
        self.assert_same_error(in_batch.exception, self._error_alone(_FAMILY_BAD_ROW))

    @parameterized.named_parameters(*_TWO_BAD_ROWS)
    def test_two_bad_rows_raise_the_first_rows_error(self, bad_rows):
        """Of two bad rows, the first in order raises its own error."""
        first, second = bad_rows
        arrays = _stacked(_GOOD_ROW, first, second)
        with self.assertRaises(ValueError) as in_batch:
            self.model.condition(*arrays)
        self.assert_same_error(in_batch.exception, self._error_alone(first))

    def test_a_good_batch_is_each_row_alone_bit_for_bit(self):
        """A batch of good rows gives each row's scenario alone, bit for bit."""
        rows = (_GOOD_ROW, _arrays(_VALID_CONDITIONS["all_free"]), _GOOD_ROW)
        batched = self.model.condition(*_stacked(*rows))
        for k, row in enumerate(rows):
            alone = self.model.condition(*row)
            for leaf, expected in zip(
                jax.tree.leaves(jax.tree.map(lambda leaf, k=k: leaf[k], batched)),
                jax.tree.leaves(alone),
                strict=True,
            ):
                np.testing.assert_array_equal(leaf, expected)

    def test_a_batch_error_no_row_gives_alone_still_fails_the_batch(self):
        """If every row passes alone, the batch's own error is raised."""
        validate = copula_base._validate_condition

        def failing_only_in_a_batch(marginals, modes, lower, upper):
            # Stands for a check on its edge, which the batch could fail while
            # every row alone passes
            if modes.ndim > 1:
                raise checkify.JaxRuntimeError("fails only in a batch")
            validate(marginals, modes, lower, upper)

        arrays = _stacked(_GOOD_ROW, _GOOD_ROW)
        with (
            mock.patch.object(
                copula_base, "_validate_condition", failing_only_in_a_batch
            ),
            self.assertRaisesRegex(checkify.JaxRuntimeError, "fails only in a batch"),
        ):
            self.model.condition(*arrays)

    def test_a_traced_batch_still_gives_one_checkify_error(self):
        """Under a checkified jax.jit, the family's row is the batch's error."""
        arrays = _stacked(_GOOD_ROW, _FAMILY_BAD_ROW)
        error, _ = jax.jit(checkify.checkify(_condition_call))(self.model, *arrays)
        self.assertIn(str(self._error_alone(_FAMILY_BAD_ROW)), error.get())


class ConditionalEvaluatorTest(parameterized.TestCase):
    """The scenario's evaluators around the kernels, under independence."""

    @classmethod
    def setUpClass(cls):
        """Conditions the model on the mixed condition, and builds points."""
        super().setUpClass()
        cls.scenario = _scenario()
        cls.marginals = cls.scenario.parent.marginals
        u = _uniforms()
        cls.x = _values(cls.scenario.parent, u)
        low, high = _INTERVAL_ENDS
        cls.x[:, 0] = np.linspace(low + 0.01, high, _NUM_POINTS)

    def _marginal_cdf(self, j, x):
        """Marginal j's own CDF at x."""
        return np.asarray(self.marginals[j].cdf(jnp.asarray(x)))

    def test_logpdf_truncates_the_interval_and_drops_the_equal_column(self):
        """The log density is log f0 - log mass0 + log f2; column 1 (EQUAL) doesn't count."""
        low, high = _INTERVAL_ENDS
        mass = self._marginal_cdf(0, high) - self._marginal_cdf(0, low)
        expected = sum(
            np.asarray(self.marginals[j].logpdf(self._marginal_cdf(j, self.x[:, j])))
            for j in (0, 2)
        ) - np.log(mass)
        np.testing.assert_allclose(self.scenario.logpdf(self.x), expected, atol=1e-9)
        np.testing.assert_allclose(
            self.scenario.pdf(self.x), np.exp(expected), rtol=1e-9
        )

    def test_equal_columns_are_ignored_bit_for_bit(self):
        """Replacing the EQUAL column, even by NaN, leaves logpdf identical."""
        moved = self.x.copy()
        moved[:, 1] = np.nan
        np.testing.assert_array_equal(
            self.scenario.logpdf(moved), self.scenario.logpdf(self.x)
        )

    def test_outside_the_interval_is_minus_inf_and_its_upper_end_inside(self):
        """At or below the lower end, or above the upper end, logpdf is -inf."""
        low, high = _INTERVAL_ENDS
        points = np.repeat(self.x[:1], 4, axis=0)
        points[:, 0] = (low, low - 1.0, high + 1.0, high)
        logpdf = np.asarray(self.scenario.logpdf(points))
        np.testing.assert_array_equal(logpdf[:3], -np.inf)
        self.assertTrue(np.isfinite(logpdf[3]))
        np.testing.assert_array_equal(self.scenario.pdf(points)[:3], 0.0)

    def test_outside_the_support_is_minus_inf_and_nan_gives_nan(self):
        """A FREE value outside its support gives -inf, a NaN value NaN."""
        points = np.repeat(self.x[:1], 2, axis=0)
        points[:, 2] = (1.5, np.nan)
        logpdf = np.asarray(self.scenario.logpdf(points))
        self.assertEqual(logpdf[0], -np.inf)
        self.assertTrue(np.isnan(logpdf[1]))

    def test_cdf_is_per_variable(self):
        """Truncated, a step at the EQUAL value, and the FREE marginal's CDF."""
        low, high = _INTERVAL_ENDS
        cdf = np.asarray(self.scenario.cdf(self.x))
        self.assertEqual(cdf.shape, (_NUM_POINTS, _DIM))
        truncated = (
            self._marginal_cdf(0, self.x[:, 0]) - self._marginal_cdf(0, low)
        ) / (self._marginal_cdf(0, high) - self._marginal_cdf(0, low))
        np.testing.assert_allclose(cdf[:, 0], truncated, atol=1e-10)
        np.testing.assert_array_equal(cdf[:, 1], self.x[:, 1] >= _LOWER[1])
        np.testing.assert_allclose(
            cdf[:, 2], self._marginal_cdf(2, self.x[:, 2]), atol=1e-10
        )

    def test_cdf_is_0_below_and_1_above_and_nan_at_nan(self):
        """Below an interval or support 0, above 1, the step at the value 1."""
        low, high = _INTERVAL_ENDS
        points = np.asarray(
            [[low, _LOWER[1], -1.0], [high + 1.0, 2.0, 2.0], [np.nan] * 3]
        )
        cdf = np.asarray(self.scenario.cdf(points))
        np.testing.assert_array_equal(cdf[0], (0.0, 1.0, 0.0))
        np.testing.assert_array_equal(cdf[1], (1.0, 1.0, 1.0))
        self.assertTrue(np.all(np.isnan(cdf[2])))

    def test_ppf_inverts_cdf_and_returns_the_equal_value(self):
        """cdf(ppf(p)) = p on the non-EQUAL columns; the EQUAL one is its value."""
        p = _uniforms()
        quantiles = np.asarray(self.scenario.ppf(p))
        np.testing.assert_array_equal(quantiles[:, 1], _LOWER[1])
        cdf = np.asarray(self.scenario.cdf(quantiles))
        np.testing.assert_allclose(cdf[:, [0, 2]], p[:, [0, 2]], atol=1e-10)

    def test_rvs_repeat_the_value_and_lie_in_the_interval(self):
        """EQUAL repeats its value; INTERVAL samples lie in (lower, upper]."""
        low, high = _INTERVAL_ENDS
        samples = np.asarray(self.scenario.rvs(_params()))
        self.assertEqual(samples.shape, (_NUM_DRAWS, _DIM))
        np.testing.assert_array_equal(samples[:, 1], _LOWER[1])
        self.assertTrue(np.all((samples[:, 0] > low) & (samples[:, 0] <= high)))
        self.assertTrue(np.all((samples[:, 2] > 0.0) & (samples[:, 2] < 1.0)))

    def test_all_free_matches_the_model(self):
        """With every mode FREE, logpdf is the model's and cdf the marginals'."""
        scenario = _scenario("all_free")
        model = scenario.parent
        np.testing.assert_allclose(
            scenario.logpdf(self.x), model.logpdf(self.x), atol=1e-12
        )
        expected = np.stack([self._marginal_cdf(j, self.x[:, j]) for j in range(3)], -1)
        np.testing.assert_allclose(scenario.cdf(self.x), expected, atol=1e-10)

    def test_all_equal_logpdf_is_zero(self):
        """With every mode EQUAL, logpdf is 0 and rvs repeat the values."""
        scenario = _scenario("all_equal")
        np.testing.assert_array_equal(scenario.logpdf(self.x), 0.0)
        values = _VALID_CONDITIONS["all_equal"][1]
        np.testing.assert_array_equal(
            scenario.rvs(_params()), np.broadcast_to(values, (_NUM_DRAWS, _DIM))
        )

    @parameterized.named_parameters(*((m, m) for m in _CONDITIONAL_EVALUATORS))
    def test_leading_shapes_and_wrong_last_axis(self, method):
        """(d,) and (a, b, d) inputs; a last axis other than d raises."""
        evaluate = getattr(self.scenario, method)
        points = jnp.asarray(_uniforms() if method == "ppf" else self.x)
        batch = np.asarray(evaluate(points))
        trailing = batch.shape[1:]
        np.testing.assert_array_equal(evaluate(points[3]), batch[3])
        grid = evaluate(points[:36].reshape(4, 9, _DIM))
        np.testing.assert_array_equal(grid, batch[:36].reshape(4, 9, *trailing))
        with self.assertRaises(ValueError):
            evaluate(jnp.zeros((4, 2)))

    @parameterized.named_parameters(*((m, m) for m in _CONDITIONAL_EVALUATORS))
    def test_small_tiles_match_one_tile(self, method):
        """37 queries over small tiles give the bits of one tile."""
        points = jnp.asarray(_uniforms() if method == "ppf" else self.x)
        expected = np.asarray(getattr(self.scenario, method)(points))
        with _small_tiles():
            actual = np.asarray(getattr(self.scenario, method)(points))
        np.testing.assert_array_equal(actual, expected)

    def test_the_scenario_is_a_jit_argument(self):
        """Under checkify(jax.jit(...)) the evaluators give the eager bits."""
        error, jitted = checkify.checkify(
            jax.jit(
                lambda scenario, x, params: (scenario.logpdf(x), scenario.rvs(params))
            )
        )(self.scenario, jnp.asarray(self.x), _params())
        error.throw()
        np.testing.assert_array_equal(jitted[0], self.scenario.logpdf(self.x))
        np.testing.assert_array_equal(jitted[1], self.scenario.rvs(_params()))

    @parameterized.named_parameters(
        *((m, m) for m in (*_CONDITIONAL_EVALUATORS, "rvs"))
    )
    def test_plain_jit_of_a_bound_method_is_identical_to_eager(self, method):
        """jax.jit of the scenario's bound method: the eager bits."""
        if method == "rvs":
            argument = _params()
        else:
            argument = jnp.asarray(_uniforms() if method == "ppf" else self.x)
        np.testing.assert_array_equal(
            jax.jit(getattr(self.scenario, method))(argument),
            getattr(self.scenario, method)(argument),
        )

    @parameterized.named_parameters(
        *((m, m) for m in (*_CONDITIONAL_EVALUATORS, "rvs"))
    )
    def test_missing_kernel_raises_not_implemented_error(self, method):
        """A scenario without kernels fails when it is used."""
        scenario = _scenario(scenario_class=_BareScenario)
        argument = _params() if method == "rvs" else jnp.asarray(_uniforms())
        with self.assertRaises(NotImplementedError):
            getattr(scenario, method)(argument)

    def test_missing_marginal_density_kernel_raises_not_implemented_error(self):
        """Plotting's per-variable density kernel is a family's to supply."""
        scenario = _scenario(scenario_class=_BareScenario)
        with self.assertRaises(NotImplementedError):
            scenario._conditional_marginal_logpdf_logits(jnp.asarray(_uniforms()))


class ConditionalClampTest(absltest.TestCase):
    """The safe-range clamp, widened to reach an INTERVAL in a far tail."""

    def test_clamp_bounds_per_mode(self):
        """FREE and EQUAL keep +-L; INTERVAL reaches its ends, capped at 700."""
        clamp = copula_base._clamp_bound()
        modes = jnp.asarray([_FREE, _EQUAL, _INTERVAL, _INTERVAL, _INTERVAL])
        lower_logit = jnp.asarray([5.0, 5.0, 1.0, _TAIL_LOGIT, -jnp.inf])
        upper_logit = jnp.asarray([6.0, 6.0, 2.0, jnp.inf, -_TAIL_LOGIT])
        low, high = copula_base._conditional_clamp(modes, lower_logit, upper_logit)
        bound = _LogitScale.BOUND.value
        np.testing.assert_array_equal(low, [-clamp, -clamp, -clamp, -clamp, -bound])
        np.testing.assert_array_equal(high, [clamp, clamp, clamp, bound, clamp])

    def test_quantiles_and_samples_are_clamped_per_column(self):
        """A tail interval keeps logits beyond L; FREE ones stop at +-L."""
        model = _independence(_Conditionable)
        tail_value = float(model.marginals[0]._ppf_logit(jnp.asarray(_TAIL_LOGIT)))
        modes = jnp.asarray([_INTERVAL, _FREE, _FREE])
        lower = jnp.asarray([tail_value, 0.0, 0.0])
        upper = jnp.asarray([jnp.inf, 0.0, 0.0])
        condition = model.condition(modes, lower, upper)
        scenario = _OvershootScenario(
            parent=model, modes=condition.modes, lower=lower, upper=upper
        )
        clamp = copula_base._clamp_bound()
        bound = _LogitScale.BOUND.value
        p = jnp.asarray([[0.9, 0.9, 0.9], [0.1, 0.1, 0.1]])
        for values in (scenario.ppf(p), scenario.rvs(_params(size=2))):
            t = np.asarray(model._marginal_logits(jnp.asarray(values)))
            np.testing.assert_allclose(t[:, 0], [bound, -clamp], rtol=1e-9)
            np.testing.assert_allclose(t[:, 1], [clamp, -clamp], rtol=1e-9)


class ConditionBatchTest(absltest.TestCase):
    """(K, d) conditions: a jax.vmap of the single-condition path."""

    @classmethod
    def setUpClass(cls):
        """Conditions the model on a batch of three, and on each alone."""
        super().setUpClass()
        cls.model = _independence(_Conditionable)
        rows = [_arrays(_VALID_CONDITIONS[name]) for name in _BATCH]
        cls.arrays = [jnp.stack(arrays) for arrays in zip(*rows, strict=True)]
        cls.batched = cls.model.condition(*cls.arrays)
        cls.singles = [cls.model.condition(*row) for row in rows]

    def test_every_leaf_has_the_leading_batch_axis(self):
        """Every leaf, the parent's included, is a single leaf with a K axis."""
        batched_leaves, batched_tree = jax.tree.flatten(self.batched)
        single_leaves, single_tree = jax.tree.flatten(self.singles[0])
        self.assertEqual(batched_tree, single_tree)
        for batched_leaf, single_leaf in zip(
            batched_leaves, single_leaves, strict=True
        ):
            self.assertEqual(
                np.shape(batched_leaf), (len(_BATCH), *np.shape(single_leaf))
            )

    def test_slices_match_the_single_conditions(self):
        """Slice k stores row k and the model, and evaluates as row k alone."""
        points = jnp.asarray(_values(self.model, _uniforms()))
        logpdf = jax.vmap(lambda scenario: scenario.logpdf(points))(self.batched)
        cdf = jax.vmap(lambda scenario: scenario.cdf(points))(self.batched)
        for k, single in enumerate(self.singles):
            sliced = jax.tree.map(lambda leaf, k=k: leaf[k], self.batched)
            for got, want in zip(
                jax.tree.leaves(sliced), jax.tree.leaves(single), strict=True
            ):
                np.testing.assert_array_equal(got, want)
            np.testing.assert_allclose(logpdf[k], single.logpdf(points), atol=1e-12)
            np.testing.assert_allclose(cdf[k], single.cdf(points), atol=1e-12)


class FamilyLoaderTest(absltest.TestCase):
    """_FAMILY_LOADERS finds a family's class without importing it up front."""

    def test_empirical_beta_loads_as_its_model_class(self):
        """The empirical beta entry imports its module and returns its class."""
        model_class = _load_family(0, 0, MetalogCopula)
        self.assertEqual(model_class.__name__, "EmpiricalBetaMetalogCopula")
        self.assertTrue(issubclass(model_class, MetalogCopula))


# The scenario envelope
_CONDITIONAL_FORMAT = "metalog_jax.copula.conditional"
# The mixed condition's bounds as the file writes them: its ignored NaNs are null
_MIXED_LOWER_JSON = [-1.0, 1.5, None]
_MIXED_UPPER_JSON = [2.0, None, None]
# ... and as they reload: each null is its bound's infinity
_MIXED_LOWER_LOADED = (-1.0, 1.5, -np.inf)
_MIXED_UPPER_LOADED = (2.0, np.inf, np.inf)


@struct.dataclass
class _SavableConditionable(_Serializable, _Conditionable):
    """The conditionable independence model, with a parameters block."""


class _ScenarioEnvelopeTestCase(parameterized.TestCase):
    """Saves the mixed scenario, with the savable family's loader patched in."""

    def setUp(self):
        """Patch the loader, and condition and save the model."""
        super().setUp()
        self.enter_context(_serializable_loader(_SavableConditionable))
        self.model = _independence(_SavableConditionable)
        self.scenario = self.model.condition(*_arrays(_VALID_CONDITIONS["mixed"]))
        self.text = self.scenario.dumps()

    def _edited(self, edit):
        """The saved JSON after ``edit`` changes its parsed object in place.

        Args:
            edit: A function that takes the parsed object and edits it.

        Returns:
            str: The edited JSON.
        """
        payload = json.loads(self.text)
        edit(payload)
        return json.dumps(payload)


class ScenarioRoundTripTest(_ScenarioEnvelopeTestCase):
    """dumps writes the scenario's envelope, and loads and load rebuild it."""

    def _assert_reloaded(self, loaded):
        """The reloaded mixed scenario: its class, parent and conditions."""
        self.assertIsInstance(loaded, _IndependentScenario)
        self.assertIsInstance(loaded.parent, _SavableConditionable)
        self.assertEqual(
            json.loads(loaded.parent.dumps()), json.loads(self.text)["parent"]
        )
        np.testing.assert_array_equal(loaded.modes, _MODES)
        self.assertEqual(loaded.modes.dtype, jnp.int64)
        np.testing.assert_array_equal(loaded.lower, _MIXED_LOWER_LOADED)
        np.testing.assert_array_equal(loaded.upper, _MIXED_UPPER_LOADED)

    def test_dumps_writes_the_envelope(self):
        """The format, the parent's JSON, the modes and the bounds as given."""
        payload = json.loads(self.text)
        self.assertEqual(list(payload), list(copula_base._CONDITIONAL_SERIALIZED_KEYS))
        self.assertEqual(payload["format"], _CONDITIONAL_FORMAT)
        self.assertEqual(payload["format_version"], 1)
        self.assertEqual(payload["parent"], json.loads(self.model.dumps()))
        self.assertEqual(payload["modes"], list(_MODES))
        self.assertEqual(payload["lower"], _MIXED_LOWER_JSON)
        self.assertEqual(payload["upper"], _MIXED_UPPER_JSON)

    def test_finite_ignored_entries_are_written_as_given(self):
        """An ignored entry that is finite is kept, not replaced by null."""
        scenario = self.model.condition(*_arrays(_VALID_CONDITIONS["all_free"]))
        payload = json.loads(scenario.dumps())
        self.assertEqual(payload["lower"], [0.0] * _DIM)
        self.assertEqual(payload["upper"], [0.0] * _DIM)

    def test_infinite_bounds_are_written_as_null(self):
        """-inf in lower and +inf in upper are null, read back as infinities."""
        scenario = self.model.condition(*_arrays(_VALID_CONDITIONS["whole_line"]))
        payload = json.loads(scenario.dumps())
        self.assertEqual(payload["lower"], [None] * _DIM)
        self.assertEqual(payload["upper"], [None] * _DIM)
        loaded = copula_base.ConditionalMetalogCopula.loads(scenario.dumps())
        np.testing.assert_array_equal(loaded.lower, scenario.lower)
        np.testing.assert_array_equal(loaded.upper, scenario.upper)

    def test_loads_dispatches_to_the_familys_scenario(self):
        """ConditionalMetalogCopula.loads rebuilds the family's scenario."""
        self._assert_reloaded(copula_base.ConditionalMetalogCopula.loads(self.text))

    def test_loads_on_the_family_scenario_class(self):
        """The family's own scenario class can load its files too."""
        self._assert_reloaded(_IndependentScenario.loads(self.text))

    def test_save_writes_the_dumps_text_and_load_reads_it(self):
        """The file holds exactly the dumps text, and load rebuilds it."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scenario.json"
            self.scenario.save(path)
            self.assertEqual(path.read_text(encoding="utf-8"), self.text)
            self._assert_reloaded(copula_base.ConditionalMetalogCopula.load(path))


class ScenarioDumpsErrorTest(_ScenarioEnvelopeTestCase):
    """dumps rejects what a scenario's file can't hold."""

    def test_batched_scenario_raises_value_error(self):
        """A scenario from (K, d) conditions can't be serialized."""
        rows = [_VALID_CONDITIONS[name] for name in _BATCH]
        modes, lower, upper = (jnp.asarray(r) for r in zip(*rows, strict=True))
        batched = self.model.condition(modes, lower, upper)
        with self.assertRaisesRegex(ValueError, "batched"):
            batched.dumps()

    @parameterized.named_parameters(
        ("nan_interval_end", "lower", 0, np.nan),
        ("plus_infinity_as_a_lower_end", "lower", 0, np.inf),
        ("minus_infinity_as_an_upper_end", "upper", 0, -np.inf),
        ("nan_equal_value", "lower", 1, np.nan),
    )
    def test_bad_entry_a_mode_reads_raises_value_error(self, field, column, value):
        """NaN, or the other infinity, in an entry a mode reads is rejected."""
        bounds = getattr(self.scenario, field).at[column].set(value)
        scenario = self.scenario.replace(**{field: bounds})
        with self.assertRaisesRegex(ValueError, f"^{field}\\[{column}\\]"):
            scenario.dumps()


class ScenarioLoadErrorTest(_ScenarioEnvelopeTestCase):
    """loads checks the envelope, the JSON types and the conditions."""

    @parameterized.named_parameters(
        *((key, key) for key in copula_base._CONDITIONAL_SERIALIZED_KEYS)
    )
    def test_missing_key_raises_value_error(self, key):
        """Each top-level key is required."""
        with self.assertRaisesRegex(ValueError, "expects the keys"):
            copula_base.ConditionalMetalogCopula.loads(
                self._edited(lambda p: p.pop(key))
            )

    def test_joint_model_file_raises_value_error(self):
        """A joint model's file isn't a scenario's."""
        with self.assertRaisesRegex(ValueError, "expects the keys"):
            copula_base.ConditionalMetalogCopula.loads(self.model.dumps())

    @parameterized.named_parameters(
        ("joint_model_format", "format", "metalog_jax.copula"),
        ("version_2", "format_version", 2),
        ("version_bool", "format_version", True),
    )
    def test_unsupported_format_raises_value_error(self, key, value):
        """Only the scenario format, version 1, loads."""
        with self.assertRaisesRegex(ValueError, "^format"):
            copula_base.ConditionalMetalogCopula.loads(
                self._edited(lambda p: p.update({key: value}))
            )

    def test_parent_that_isnt_an_object_raises_value_error(self):
        """The parent must be a joint model object."""
        text = self._edited(lambda p: p.update(parent=[]))
        with self.assertRaisesRegex(ValueError, "JSON object"):
            copula_base.ConditionalMetalogCopula.loads(text)

    def test_parent_is_checked_as_a_model(self):
        """The parent goes through the model's own checks."""
        text = self._edited(lambda p: p["parent"].update(variable_ids=[1, 1, 2]))
        with self.assertRaisesRegex(ValueError, "distinct"):
            copula_base.ConditionalMetalogCopula.loads(text)

    @parameterized.named_parameters(
        ("modes_not_a_list", "modes", 0, "modes must be a list of integers"),
        ("mode_bool", "modes", [True, 1, 0], "modes must be a list of integers"),
        ("mode_float", "modes", [2.0, 1, 0], "modes must be a list of integers"),
        ("lower_not_a_list", "lower", None, "lower must be a list of numbers"),
        ("lower_string", "lower", ["a", 1.5, None], "lower must be a list of numbers"),
        ("upper_bool", "upper", [2.0, None, False], "upper must be a list of numbers"),
        (
            "upper_nested",
            "upper",
            [[2.0], None, None],
            "upper must be a list of numbers",
        ),
    )
    def test_conditions_of_the_wrong_json_type_raise_value_error(
        self, key, value, message
    ):
        """The modes are integers; the bounds are numbers and nulls."""
        text = self._edited(lambda p: p.update({key: value}))
        with self.assertRaisesRegex(ValueError, f"^{message}"):
            copula_base.ConditionalMetalogCopula.loads(text)

    def test_conditions_of_the_wrong_length_raise_conditions_error(self):
        """A condition list of the wrong length fails condition()'s shape check."""
        modes, lower, upper = ([_FREE] * 2, [0.0] * 2, [0.0] * 2)
        with self.assertRaises(ValueError) as expected:
            self.model.condition(modes, lower, upper)
        text = self._edited(lambda p: p.update(modes=modes, lower=lower, upper=upper))
        with self.assertRaisesWithLiteralMatch(ValueError, str(expected.exception)):
            copula_base.ConditionalMetalogCopula.loads(text)

    @parameterized.named_parameters(
        *(
            (name, name)
            for name in ("equal_below_column_1", "empty_interval", "negative_mode")
        )
    )
    def test_invalid_condition_raises_the_conditions_error(self, name):
        """An edited condition fails with condition()'s exact message."""
        modes, lower, upper = _rejected(name)
        with self.assertRaises(ValueError) as expected:
            self.model.condition(modes, lower, upper)
        text = self._edited(
            lambda p: p.update(
                modes=modes.tolist(), lower=lower.tolist(), upper=upper.tolist()
            )
        )
        with self.assertRaisesWithLiteralMatch(ValueError, str(expected.exception)):
            copula_base.ConditionalMetalogCopula.loads(text)

    def test_loading_with_another_scenario_class_raises_value_error(self):
        """A file of the family's scenario can't load through an unrelated class."""
        with self.assertRaisesRegex(ValueError, "_OvershootScenario.loads"):
            _OvershootScenario.loads(self.text)


if __name__ == "__main__":
    absltest.main()
