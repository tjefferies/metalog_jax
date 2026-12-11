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

The marginal plumbing of research.md R20 is tested through ``_Independence``,
the independence copula written as the three logit-scale kernels a family
supplies: copula log density 0, copula CDF the product of the uniforms, and
samples whose logits are standard logistic draws. With it the joint evaluators
reduce to the marginals' own ``cdf`` and ``logpdf``, so the tests check the
conversion between values, logits and uniforms, the support, the CDF's range,
shapes, transforms, fixed-size query tiles and working memory (FR-015), and the
sampler's clamp (FR-019), all without a fitted dependence.

The saved-file envelope of contracts/json-format.md is tested through
``_Serializable``, a subclass whose parameters block is one string, put in
``_FAMILY_LOADERS`` for the test in place of the empirical beta family. The
tests cover the round trip, the envelope's key, format, family, estimator, ID
and marginal checks, the batched-model rejection, and the two parameters hooks
that each family implements.
"""

import contextlib
import json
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
from metalog_jax.copula import base as copula_base
from metalog_jax.copula.base import (
    MetalogCopula,
    _check_json_keys,
    _FamilyLoader,
    _load_family,
    _map_query_tiles,
    _stream_uniforms,
    _validate_stream_ids,
)
from metalog_jax.copula.enums import (
    CopulaFamily,
    DependenceEstimator,
    _Blocks,
    _UniformClamp,
)
from metalog_jax.metalog import Metalog
from metalog_jax.utils import HDRPRNGParameters, JaxUniformDistributionParameters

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
# neither, so the last tile overlaps the one before it (FR-015).
_SMALL_QUERY_TILE = 8
_SMALL_CDF_QUERY_TILE = 4

# Working memory: the compiled evaluator's temporaries at 2**10 and 2**14 points.
_FEW_QUERIES = 2**10
_MANY_QUERIES = 2**14

# A logit far outside the clamp of FR-019, which is about +-36.7.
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
    """(..., d) inputs, jax.jit and jax.vmap (research.md R16, R22)."""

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
        bad = self.model.marginals[0].replace(a=jnp.asarray([0.0, -1.0]))
        model = self.model.replace(marginals=(bad, *self.model.marginals[1:]))
        error, _ = checkify.checkify(jax.jit(lambda m, x: getattr(m, method)(x)))(
            model, self._points(method)
        )
        self.assertIsNotNone(error.get())


class QueryTileTest(parameterized.TestCase):
    """Fixed-size query tiles: small tiles match, memory doesn't grow (FR-015)."""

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

    def test_hdr_parameters_raise_not_implemented_error(self):
        """HDR sampling isn't built yet for copulas."""
        with self.assertRaises(NotImplementedError):
            _stream_uniforms(HDRPRNGParameters(), jnp.asarray(_IDS), _NUM_DRAWS)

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


def _serializable_loader():
    """Patch _FAMILY_LOADERS so EMPIRICAL_BETA files load as _Serializable."""
    loader = _FamilyLoader(
        module=__name__,
        name=_Serializable.__name__,
        estimator=DependenceEstimator.EMPIRICAL_RANKS,
    )
    return mock.patch.dict(
        copula_base._FAMILY_LOADERS, {CopulaFamily.EMPIRICAL_BETA: loader}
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
        with self.assertRaisesRegex(NotImplementedError, "STUDENT_T"):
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


class FamilyLoaderTest(absltest.TestCase):
    """_FAMILY_LOADERS finds a family's class without importing it up front."""

    def test_empirical_beta_loads_as_its_model_class(self):
        """The empirical beta entry imports its module and returns its class."""
        model_class = _load_family(0, 0, MetalogCopula)
        self.assertEqual(model_class.__name__, "EmpiricalBetaMetalogCopula")
        self.assertTrue(issubclass(model_class, MetalogCopula))


if __name__ == "__main__":
    absltest.main()
