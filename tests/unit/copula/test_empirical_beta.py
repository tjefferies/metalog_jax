# Copyright: Travis Jefferies 2026
"""Tests for the empirical beta metalog copula's evaluators and sampler.

``EmpiricalBetaMetalogCopula`` (data-model.md § EmpiricalBetaMetalogCopula)
evaluates the empirical beta copula of Segers, Sibuya & Tsukahara (2017) and
joins it to metalog marginals (contracts/python-api.md § MetalogCopula):

- ``copula_logpdf``, ``copula_pdf`` and ``copula_cdf`` take (m, d) uniforms;
- ``logpdf``, ``pdf`` and ``cdf`` take (m, d) values, mapped to the copula by
  each marginal's CDF, with the marginal log densities added to the density;
- each returns (m,); ``rvs`` and ``copula_rvs`` return (size, d).

Most tests build the model straight from unpadded average ranks with the
constructor ``EmpiricalBetaMetalogCopula.from_ranks(ranks=..., marginals=...,
variable_ids=..., row_stream_id=...)``, which pads the ranks and precomputes the
normalizers ``log_beta_norm`` and ``lattice_log_norm``. The marginals are four
cheap fits, one per boundedness type, made once and shared, so the tests don't
pay for fitting.

They compare with the NumPy reference of ``tests/unit/copula/reference.py``
for d in {2, 4}, independent, +0.8 and -0.6 dependence, with and without ties,
and check padding and tiling against the default evaluation, working memory
(FR-015), the support (FR-014), the CDF's range and monotonicity, the uniform
margins and unit mass of SC-003, the sampler (FR-019) and the transforms of
research.md R16.

Tuning Enums are patched by setting a member's ``_value_``, which is what
``.value`` reads, and JAX's caches are cleared around each patch so that every
kernel is traced again with the patched value. The library must read each
tuning value through ``.value`` when it traces, never at import.

"Identical" means bit-for-bit, asserted with ``numpy.testing.assert_array_equal``
(research.md R22). Padded against unpadded and tiled against untiled are held
to the tolerances table instead, because a new tile or padding changes the
shapes that sums reduce over.
"""

import contextlib
import functools
import itertools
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
)
from metalog_jax.copula._ranks import padded_row_count
from metalog_jax.copula.empirical_beta import EmpiricalBetaMetalogCopula
from metalog_jax.copula.enums import _Blocks, _RankPadding
from metalog_jax.metalog import fit
from metalog_jax.utils import DEFAULT_Y, JaxUniformDistributionParameters
from tests.unit.copula import reference

_DATA_SEED = 20261211
_MARGINAL_SEED = 20261212
_POINTS_SEED = 11
_SAMPLE_SEED = 7

_IDS = (101, 205, 330, 412)
_ROW_STREAM_ID = 999

# Reference comparisons use n = 200 rows (n_pad = 256) and 30 query points:
# enough rows for half ranks and strong dependence, and cheap for the
# reference's one scipy call per row and point.
_NUM_ROWS = 200
_NUM_POINTS = 30

# Query points on the copula scale lie in [0.001, 0.999]. At 0.999, 1 - u
# keeps a relative 1e-13 of precision, so log(1 - u) times the largest beta
# exponent (n - 1 = 199) is off by about 2e-11, inside every tolerance below.
_POINT_LOW = 0.001
_POINT_HIGH = 0.999

# Tied data: values rounded to the nearest 1 / _TIE_GRID, about a dozen
# distinct values per column of 200 standard normals, so half ranks abound.
_TIE_GRID = 2.0

_DEPENDENCE = (("independent", 0.0), ("positive", 0.8), ("negative", -0.6))
_DIMS = (2, 4)

_COPULA_METHODS = ("copula_logpdf", "copula_pdf", "copula_cdf")
_JOINT_METHODS = ("logpdf", "pdf", "cdf")
_EVALUATORS = _COPULA_METHODS + _JOINT_METHODS
_DENSITIES = ("copula_logpdf", "logpdf")
_CDFS = ("copula_cdf", "cdf")
_SAMPLERS = ("rvs", "copula_rvs")

# contracts/python-api.md § Tolerances, one entry per evaluator:
# - log densities: absolute 1e-8 against the NumPy reference (scipy.stats.beta);
#   the joint log density adds each marginal's log density, which the library
#   takes from the logit scale and the reference from logpdf, held to the same
#   1e-8 by the marginal's own tests;
# - densities: a relative 1e-8, what an absolute 1e-8 on the log means;
# - CDFs: absolute 1e-10 against scipy.special.betainc row by row.
# Padded and tiled evaluation are held to the same values (research.md R22).
_TOLERANCES = {
    "copula_logpdf": {"atol": 1e-8, "rtol": 0.0},
    "logpdf": {"atol": 1e-8, "rtol": 0.0},
    "copula_pdf": {"atol": 0.0, "rtol": 1e-8},
    "pdf": {"atol": 0.0, "rtol": 1e-8},
    "copula_cdf": {"atol": 1e-10, "rtol": 0.0},
    "cdf": {"atol": 1e-10, "rtol": 0.0},
}

# Uniform copula margins, C(1, ..., u, ..., 1) = u on tie-free data: absolute
# 1e-10 (contracts/python-api.md § Tolerances).
_MARGIN_ATOL = 1e-10
_MARGIN_POINTS = 25

# Unit mass of the d = 2 density: absolute 1e-6, set by the quadrature
# (contracts/python-api.md § Tolerances). Tie-free densities with n = 20 are
# polynomials of degree 19 per coordinate, which 200 Gauss-Legendre nodes
# integrate exactly. Half ranks bring u^(1/2)-type factors at the edges, where
# the NumPy reference measured an error of 2.5e-7 at 200 nodes on this data.
_MASS_ATOL = 1e-6
_MASS_ROWS = 20
_QUADRATURE_NODES = 200

# A CDF sums positive products, so it is non-decreasing up to rounding: a few
# ulps of values at most 1. 1e-14 allows that and no real decrease.
_MONOTONE_SLACK = 1e-14
_CDF_STEP = 0.04
_CDF_POINT_HIGH = 0.95

# Interior points for strictly positive densities: deep in the tails a density
# such as u^199 underflows to 0 in float64 though the log density is finite.
_INTERIOR_LOW = 0.01
_INTERIOR_HIGH = 0.99
_COPULA_TAILS = (1e-12, 1.0 - 1e-12)

# Tiling: tiles far smaller than the defaults, and a query count that is no
# multiple of either query tile, so the last query tile ends at the last query
# and overlaps the one before (nothing is padded), and the 200 rows, padded to
# 256, span four row tiles.
_SMALL_QUERY_TILE = 8
_SMALL_CDF_QUERY_TILE = 4
_SMALL_ROW_TILE = 64
_TILED_QUERIES = 37

# Padding: n = 200 pads to 256 by default and to 1,024 under this minimum.
_LARGE_MIN_ROWS = 1024

# Working memory (FR-015, research.md R6 and R21), measured at d = 2 on
# compiled code only: nothing at these sizes is allocated or run.
_MEMORY_DIM = 2
_SMALL_PADDED_ROWS = 2**12
_LARGE_PADDED_ROWS = 2**16
_FEW_QUERIES = 2**10
_MANY_QUERIES = 2**14
# A rank-lattice window holds WINDOW x sqrt(n_pad) points, so the CDF's
# working memory may grow by sqrt(2**16 / 2**12) = 4 and no more (R21).
_CDF_MEMORY_GROWTH = 4

# Sampling: the support check draws enough to reach far into the tails; the
# Kendall's tau check uses the sizes of the tolerances table, where tau of the
# samples is within 0.03 of the data's at 5,000 rows and 10,000 draws.
_SUPPORT_DRAWS = 10_000
_TAU_ROWS = 5_000
_TAU_DRAWS = 10_000
_TAU_ATOL = 0.03

_FLOAT64 = jnp.float64


def _marginal_parameters(boundedness, upper_bound=0.0):
    """Five-term Feasible metalog parameters with bounds at 0 (and upper_bound).

    Args:
        boundedness: The marginal's boundedness type.
        upper_bound: The upper bound, used by BOUNDED only.

    Returns:
        MetalogParameters: The parameters.
    """
    return MetalogParameters(
        boundedness=boundedness,
        method=MetalogFitMethod.Feasible,
        lower_bound=0.0,
        upper_bound=upper_bound,
        num_terms=5,
    )


# One marginal per boundedness type, with the support each one has. Column j of
# a model uses entry j, so d = 2 has a lower-bounded and an unbounded marginal,
# and d = 4 all four types.
_SUPPORTS = (
    (0.0, np.inf),
    (-np.inf, np.inf),
    (0.0, 1.0),
    (-np.inf, 0.0),
)


@functools.cache
def _marginals():
    """Four fitted marginals, one per boundedness type, fitted once.

    Returns:
        tuple[Metalog, ...]: Lower-bounded at 0 (lognormal data), unbounded
        (normal), bounded on [0, 1] (beta(2, 3)) and upper-bounded at 0
        (negated lognormal), each fitted on 500 values.
    """
    rng = np.random.default_rng(_MARGINAL_SEED)
    size = 500
    entries = (
        (
            _marginal_parameters(MetalogBoundedness.STRICTLY_LOWER_BOUND),
            np.exp(rng.standard_normal(size)),
        ),
        (
            _marginal_parameters(MetalogBoundedness.UNBOUNDED),
            rng.standard_normal(size),
        ),
        (
            _marginal_parameters(MetalogBoundedness.BOUNDED, upper_bound=1.0),
            rng.beta(2.0, 3.0, size),
        ),
        (
            _marginal_parameters(MetalogBoundedness.STRICTLY_UPPER_BOUND),
            -np.exp(rng.standard_normal(size)),
        ),
    )
    return tuple(
        fit(MetalogInputData.from_values(jnp.asarray(values), DEFAULT_Y, False), p)
        for p, values in entries
    )


def _dependent_normals(rng, num_rows, dim, dependence):
    """Normal data with one shared factor that sets the pairwise dependence.

    Column j is s_j sqrt(|rho|) z + sqrt(1 - |rho|) e_j. For rho >= 0 every
    s_j is +1, so every pair has correlation rho. For rho < 0 the signs
    alternate, so neighbouring columns have correlation rho (-0.6) and columns
    two apart |rho|: an equicorrelation of -0.6 isn't positive definite at d = 4.

    Args:
        rng: The NumPy generator.
        num_rows: The number of rows n.
        dim: The number of columns d.
        dependence: The correlation rho of columns 0 and 1.

    Returns:
        np.ndarray: The (n, d) data.
    """
    signs = np.where(np.arange(dim) % 2 == 0, 1.0, np.sign(dependence) or 1.0)
    shared = rng.standard_normal((num_rows, 1))
    own = rng.standard_normal((num_rows, dim))
    weight = abs(dependence)
    return np.sqrt(weight) * signs * shared + np.sqrt(1.0 - weight) * own


def _ranks(dim, dependence, ties, num_rows=_NUM_ROWS):
    """Average ranks of fixed dependent data, unpadded, (n, d).

    Args:
        dim: The number of columns d.
        dependence: The correlation of columns 0 and 1.
        ties: Whether to round the data so that it has ties.
        num_rows: The number of rows n.

    Returns:
        np.ndarray: scipy's average ranks, column by column.
    """
    data = _dependent_normals(
        np.random.default_rng(_DATA_SEED), num_rows, dim, dependence
    )
    if ties:
        data = np.round(data * _TIE_GRID) / _TIE_GRID
    return stats.rankdata(data, axis=0)


def _model(ranks):
    """The empirical beta model of the given ranks and the shared marginals.

    Args:
        ranks: Unpadded average ranks, (n, d).

    Returns:
        EmpiricalBetaMetalogCopula: The model.
    """
    dim = np.shape(ranks)[1]
    return EmpiricalBetaMetalogCopula.from_ranks(
        ranks=jnp.asarray(ranks, dtype=_FLOAT64),
        marginals=_marginals()[:dim],
        variable_ids=jnp.asarray(_IDS[:dim]),
        row_stream_id=_ROW_STREAM_ID,
    )


def _copula_points(num_points, dim, low=_POINT_LOW, high=_POINT_HIGH):
    """Fixed uniform query points on the copula scale.

    Args:
        num_points: The number of points m.
        dim: The number of columns d.
        low: The smallest coordinate.
        high: The largest coordinate.

    Returns:
        np.ndarray: The (m, d) points.
    """
    rng = np.random.default_rng(_POINTS_SEED)
    return rng.uniform(low, high, size=(num_points, dim))


def _values(model, u):
    """Each column's marginal quantile at the copula points.

    Args:
        model: The model whose marginals map the points.
        u: The (m, d) copula points.

    Returns:
        np.ndarray: The (m, d) values.
    """
    return np.column_stack(
        [
            np.asarray(marginal.ppf(jnp.asarray(u[:, column])))
            for column, marginal in enumerate(model.marginals)
        ]
    )


def _inputs(model, method, u):
    """The points an evaluator takes: u itself, or its values for x methods.

    Args:
        model: The model.
        method: The evaluator's name.
        u: The (m, d) copula points.

    Returns:
        np.ndarray: The (m, d) inputs.
    """
    return u if method in _COPULA_METHODS else _values(model, u)


def _expected(model, ranks, method, points):
    """The NumPy reference of an evaluator at its own inputs.

    The joint methods compose the reference copula at u_j = F_j(x_j), each
    marginal's CDF, and add the marginal log densities to the log density. A
    metalog's ``logpdf`` takes the probability, so log f_j(x_j) is
    ``logpdf(u_j)``.

    Args:
        model: The model, for its marginals.
        ranks: Unpadded average ranks, (n, d).
        method: The evaluator's name.
        points: The (m, d) inputs the evaluator takes.

    Returns:
        np.ndarray: The (m,) reference values.
    """
    if method in _COPULA_METHODS:
        u = points
        marginal_log_density = 0.0
    else:
        u = np.column_stack(
            [
                np.asarray(marginal.cdf(jnp.asarray(points[:, column])))
                for column, marginal in enumerate(model.marginals)
            ]
        )
        marginal_log_density = sum(
            np.asarray(marginal.logpdf(jnp.asarray(u[:, column])))
            for column, marginal in enumerate(model.marginals)
        )
    if method.endswith("cdf"):
        return reference.empirical_beta_cdf(ranks, u)
    log_density = reference.empirical_beta_logpdf(ranks, u) + marginal_log_density
    return log_density if method.endswith("logpdf") else np.exp(log_density)


def _evaluate(model, method, points):
    """Call an evaluator by name.

    Args:
        model: The model.
        method: The evaluator's name.
        points: The (m, d) inputs.

    Returns:
        np.ndarray: The (m,) results.
    """
    return np.asarray(getattr(model, method)(jnp.asarray(points)))


def _assert_matches(method, actual, expected):
    """Assert an evaluator's results within its tolerance.

    Args:
        method: The evaluator's name.
        actual: The results under test.
        expected: The reference results.
    """
    np.testing.assert_allclose(actual, expected, **_TOLERANCES[method])


@contextlib.contextmanager
def _patched_values(*overrides):
    """Patch tuning Enum members' values, with JAX's caches cleared around it.

    Each member's ``_value_`` is what ``.value`` reads. Clearing the caches on
    entry and on exit makes every kernel trace again, with the patched value
    inside and the real value after.

    Args:
        *overrides: (member, value) pairs.

    Yields:
        None: While the patches are in place.
    """
    with contextlib.ExitStack() as stack:
        stack.callback(jax.clear_caches)
        for member, value in overrides:
            stack.enter_context(mock.patch.object(member, "_value_", value))
        jax.clear_caches()
        yield


def _jax_params(size):
    """jax.random sampling parameters with the fixed sample seed.

    Args:
        size: The number of draws.

    Returns:
        MetalogRandomVariableParameters: The parameters.
    """
    return MetalogRandomVariableParameters(
        prng_params=JaxUniformDistributionParameters(seed=_SAMPLE_SEED), size=size
    )


def _reference_cases():
    """Every d, dependence and tie setting, each with every evaluator.

    Returns:
        list[tuple]: (name, dim, dependence, ties, method) named parameters.
    """
    return [
        (
            f"d{dim}_{dependence_name}_{'tied' if ties else 'tie_free'}_{method}",
            dim,
            dependence,
            ties,
            method,
        )
        for dim, (dependence_name, dependence), ties, method in itertools.product(
            _DIMS, _DEPENDENCE, (False, True), _EVALUATORS
        )
    ]


def _band_cases(methods=_EVALUATORS):
    """Each method on a tie-free d = 2 and a tied d = 4 model.

    Args:
        methods: The evaluators' names.

    Returns:
        list[tuple]: (name, dim, ties, method) named parameters.
    """
    return [
        (f"d{dim}_{'tied' if ties else 'tie_free'}_{method}", dim, ties, method)
        for (dim, ties), method in itertools.product(((2, False), (4, True)), methods)
    ]


class ReferenceTest(parameterized.TestCase):
    """Every evaluator matches the NumPy reference (Segers et al. 2017)."""

    @parameterized.named_parameters(*_reference_cases())
    def test_matches_reference(self, dim, dependence, ties, method):
        """The evaluator at 30 points is within its tolerance of the reference."""
        ranks = _ranks(dim, dependence, ties)
        model = _model(ranks)
        points = _inputs(model, method, _copula_points(_NUM_POINTS, dim))
        _assert_matches(
            method,
            _evaluate(model, method, points),
            _expected(model, ranks, method, points),
        )

    @parameterized.named_parameters(("d2", 2), ("d4", 4))
    def test_only_tied_data_has_half_ranks(self, dim):
        """The tied fixtures exercise half ranks, and the tie-free ones don't."""
        for _, dependence in _DEPENDENCE:
            with self.subTest(dependence=dependence):
                self.assertTrue(np.any(_ranks(dim, dependence, True) % 1 == 0.5))
                self.assertFalse(np.any(_ranks(dim, dependence, False) % 1 == 0.5))


class PaddingTest(parameterized.TestCase):
    """A larger padding band matches the default one (research.md R22)."""

    @parameterized.named_parameters(*_band_cases())
    def test_larger_padding_matches_default(self, dim, ties, method):
        """Padding n = 200 to 1,024 rows matches padding it to 256."""
        ranks = _ranks(dim, dependence=0.8, ties=ties)
        model = _model(ranks)
        points = _inputs(model, method, _copula_points(_NUM_POINTS, dim))
        expected = _evaluate(model, method, points)
        with _patched_values((_RankPadding.MIN_ROWS, _LARGE_MIN_ROWS)):
            padded = _model(ranks)
            actual = _evaluate(padded, method, points)
        self.assertEqual(model.num_padded_rows, padded_row_count(_NUM_ROWS))
        self.assertEqual(padded.num_padded_rows, _LARGE_MIN_ROWS)
        _assert_matches(method, actual, expected)


class TilingTest(parameterized.TestCase):
    """Many query and row tiles match one tile of each (FR-015, R22)."""

    @parameterized.named_parameters(*_band_cases())
    def test_small_tiles_match_one_tile(self, dim, ties, method):
        """37 queries over 8- or 4-point tiles and 64-row tiles match one tile."""
        ranks = _ranks(dim, dependence=0.8, ties=ties)
        model = _model(ranks)
        points = _inputs(model, method, _copula_points(_TILED_QUERIES, dim))
        expected = _evaluate(model, method, points)
        with _patched_values(
            (_Blocks.QUERY, _SMALL_QUERY_TILE),
            (_Blocks.CDF_QUERY, _SMALL_CDF_QUERY_TILE),
            (_Blocks.ROW, _SMALL_ROW_TILE),
        ):
            actual = _evaluate(model, method, points)
        _assert_matches(method, actual, expected)


class WorkingMemoryTest(parameterized.TestCase):
    """Working memory doesn't grow with the queries, nor with rows for densities.

    Each case compiles the evaluation on abstract shapes, a model built by
    ``jax.eval_shape`` and ``jax.ShapeDtypeStruct`` queries, and reads
    ``memory_analysis().temp_size_in_bytes``; nothing is allocated or run.
    """

    def _temp_bytes(self, method, num_padded_rows, num_queries):
        """The compiled evaluation's temporary memory, in bytes.

        Args:
            method: The evaluator's name.
            num_padded_rows: The model's row count, a power of two at or above
                the padding minimum, so it is also n_pad.
            num_queries: The number of query points.

        Returns:
            int: ``temp_size_in_bytes`` of the compiled evaluation.
        """
        marginals = _marginals()[:_MEMORY_DIM]
        variable_ids = jnp.asarray(_IDS[:_MEMORY_DIM])

        def build(ranks):
            return EmpiricalBetaMetalogCopula.from_ranks(
                ranks=ranks,
                marginals=marginals,
                variable_ids=variable_ids,
                row_stream_id=_ROW_STREAM_ID,
            )

        def evaluate(model, points):
            return getattr(model, method)(points)

        ranks = jax.ShapeDtypeStruct((num_padded_rows, _MEMORY_DIM), _FLOAT64)
        _, model = jax.eval_shape(checkify.checkify(build), ranks)
        points = jax.ShapeDtypeStruct((num_queries, _MEMORY_DIM), _FLOAT64)
        compiled = jax.jit(checkify.checkify(evaluate)).lower(model, points).compile()
        temp_bytes = getattr(compiled.memory_analysis(), "temp_size_in_bytes", None)
        if temp_bytes is None:
            self.skipTest(
                f"the {jax.default_backend()} backend doesn't report the compiled "
                "code's temporary memory"
            )
        return temp_bytes

    @parameterized.named_parameters(*((method, method) for method in _DENSITIES))
    def test_density_memory_is_the_same_at_more_rows_and_queries(self, method):
        """(n_pad, M) = (2**12, 2**10) and (2**16, 2**14) need the same memory."""
        self.assertEqual(
            self._temp_bytes(method, _LARGE_PADDED_ROWS, _MANY_QUERIES),
            self._temp_bytes(method, _SMALL_PADDED_ROWS, _FEW_QUERIES),
        )

    @parameterized.named_parameters(*((method, method) for method in _CDFS))
    def test_cdf_memory_is_the_same_at_more_queries(self, method):
        """At n_pad = 2**12, 2**10 and 2**14 queries need the same memory."""
        self.assertEqual(
            self._temp_bytes(method, _SMALL_PADDED_ROWS, _MANY_QUERIES),
            self._temp_bytes(method, _SMALL_PADDED_ROWS, _FEW_QUERIES),
        )

    @parameterized.named_parameters(*((method, method) for method in _CDFS))
    def test_cdf_memory_grows_at_most_with_the_window(self, method):
        """n_pad = 2**16 needs at most 4 times the memory of n_pad = 2**12."""
        self.assertLessEqual(
            self._temp_bytes(method, _LARGE_PADDED_ROWS, _FEW_QUERIES),
            _CDF_MEMORY_GROWTH
            * self._temp_bytes(method, _SMALL_PADDED_ROWS, _FEW_QUERIES),
        )


class SupportTest(parameterized.TestCase):
    """Densities are positive inside the support and zero outside (FR-014)."""

    @classmethod
    def setUpClass(cls):
        """Builds the tied d = 4 model, with all four boundedness types."""
        super().setUpClass()
        cls.model = _model(_ranks(4, dependence=0.8, ties=True))

    def test_density_is_positive_inside_the_support(self):
        """Interior points have positive densities and finite log densities."""
        u = _copula_points(_NUM_POINTS, 4, _INTERIOR_LOW, _INTERIOR_HIGH)
        for density, log_density in (
            ("copula_pdf", "copula_logpdf"),
            ("pdf", "logpdf"),
        ):
            points = _inputs(self.model, density, u)
            with self.subTest(density=density):
                self.assertTrue(np.all(_evaluate(self.model, density, points) > 0))
                log_values = _evaluate(self.model, log_density, points)
                self.assertTrue(np.all(np.isfinite(log_values)))

    def test_copula_log_density_is_finite_in_the_tails(self):
        """Coordinates at 1e-12 and 1 - 1e-12 still give a finite log density."""
        u = _copula_points(_NUM_POINTS, 4)
        rng = np.random.default_rng(_POINTS_SEED)
        in_tail = rng.random(u.shape) < 0.5
        u = np.where(in_tail, rng.choice(_COPULA_TAILS, size=u.shape), u)
        self.assertTrue(np.all(np.isfinite(_evaluate(self.model, "copula_logpdf", u))))

    @parameterized.named_parameters(
        ("below_lower_bound", 0, -1.0),
        ("below_bounded_lower_bound", 2, -0.5),
        ("above_bounded_upper_bound", 2, 1.5),
        ("above_upper_bound", 3, 0.5),
    )
    def test_density_is_zero_outside_the_support(self, column, value):
        """A value outside one marginal's support gives -inf and 0."""
        x = _values(self.model, _copula_points(_NUM_POINTS, 4))
        x[::2, column] = value
        log_density = _evaluate(self.model, "logpdf", x)
        density = _evaluate(self.model, "pdf", x)
        np.testing.assert_array_equal(log_density[::2], -np.inf)
        np.testing.assert_array_equal(density[::2], 0.0)
        self.assertTrue(np.all(np.isfinite(log_density[1::2])))


class CdfValidityTest(parameterized.TestCase):
    """The CDFs lie in [0, 1] and never decrease in any coordinate."""

    @parameterized.named_parameters(*_band_cases(_CDFS))
    def test_cdf_is_a_valid_cdf(self, dim, ties, method):
        """Values in [0, 1]; a step up in coordinate j never lowers the CDF."""
        model = _model(_ranks(dim, dependence=-0.6, ties=ties))
        u = _copula_points(_NUM_POINTS, dim, high=_CDF_POINT_HIGH)
        base = _evaluate(model, method, _inputs(model, method, u))
        self.assertGreaterEqual(base.min(), 0.0)
        self.assertLessEqual(base.max(), 1.0)
        for column in range(dim):
            with self.subTest(column=column):
                stepped_u = u.copy()
                stepped_u[:, column] += _CDF_STEP
                stepped = _evaluate(model, method, _inputs(model, method, stepped_u))
                self.assertLessEqual(stepped.max(), 1.0)
                self.assertTrue(np.all(stepped >= base - _MONOTONE_SLACK))


class SklarInvariantTest(parameterized.TestCase):
    """Uniform margins on tie-free data, and unit mass either way (SC-003)."""

    @parameterized.named_parameters(("d2", 2), ("d4", 4))
    def test_copula_margins_are_uniform_without_ties(self, dim):
        """C(1, ..., u, ..., 1) = u for every column on tie-free data (R6)."""
        model = _model(_ranks(dim, dependence=0.8, ties=False))
        u = np.linspace(_POINT_LOW, _POINT_HIGH, _MARGIN_POINTS)
        for column in range(dim):
            with self.subTest(column=column):
                points = np.ones((_MARGIN_POINTS, dim))
                points[:, column] = u
                np.testing.assert_allclose(
                    _evaluate(model, "copula_cdf", points), u, atol=_MARGIN_ATOL
                )

    @parameterized.named_parameters(("tie_free", False), ("tied", True))
    def test_d2_density_integrates_to_one(self, ties):
        """Gauss-Legendre quadrature of the d = 2 density over the unit square."""
        ranks = _ranks(2, dependence=0.8, ties=ties, num_rows=_MASS_ROWS)
        self.assertEqual(np.any(ranks % 1 == 0.5), ties)
        nodes, weights = np.polynomial.legendre.leggauss(_QUADRATURE_NODES)
        nodes, weights = (nodes + 1.0) / 2.0, weights / 2.0
        grid = np.stack(np.meshgrid(nodes, nodes, indexing="ij"), axis=-1)
        density = _evaluate(_model(ranks), "copula_pdf", grid.reshape(-1, 2))
        mass = np.outer(weights, weights).ravel() @ density
        np.testing.assert_allclose(mass, 1.0, atol=_MASS_ATOL)


class SamplingTest(parameterized.TestCase):
    """Samples have the right shape, stay in every support, and keep tau."""

    def test_rvs_are_finite_and_inside_every_support(self):
        """10,000 draws of d = 4: shape (size, 4), finite, inside each support.

        The supports are checked closed: near a nonzero bound such as 1 a value
        can round onto the bound (research.md R20), and the clamp of FR-019
        keeps every value finite.
        """
        model = _model(_ranks(4, dependence=0.8, ties=False))
        samples = np.asarray(model.rvs(_jax_params(_SUPPORT_DRAWS)))
        self.assertEqual(samples.shape, (_SUPPORT_DRAWS, 4))
        self.assertTrue(np.all(np.isfinite(samples)))
        for column, (lower, upper) in enumerate(_SUPPORTS):
            with self.subTest(column=column):
                self.assertTrue(np.all(samples[:, column] >= lower))
                self.assertTrue(np.all(samples[:, column] <= upper))

    def test_copula_rvs_shape(self):
        """copula_rvs returns (size, d) uniforms strictly inside (0, 1)."""
        model = _model(_ranks(2, dependence=0.8, ties=True))
        samples = np.asarray(model.copula_rvs(_jax_params(_SUPPORT_DRAWS)))
        self.assertEqual(samples.shape, (_SUPPORT_DRAWS, 2))
        self.assertTrue(np.all((samples > 0.0) & (samples < 1.0)))

    @parameterized.named_parameters(("positive", 0.8), ("negative", -0.6))
    def test_rvs_keep_the_datas_kendall_tau(self, dependence):
        """Kendall tau of 10,000 draws is within 0.03 of the 5,000 data rows'."""
        data = _dependent_normals(
            np.random.default_rng(_DATA_SEED), _TAU_ROWS, 2, dependence
        )
        model = _model(stats.rankdata(data, axis=0))
        samples = np.asarray(model.rvs(_jax_params(_TAU_DRAWS)))
        data_tau = stats.kendalltau(data[:, 0], data[:, 1]).statistic
        sample_tau = stats.kendalltau(samples[:, 0], samples[:, 1]).statistic
        np.testing.assert_allclose(sample_tau, data_tau, atol=_TAU_ATOL)


class TransformTest(parameterized.TestCase):
    """Evaluators and samplers under jax.jit, jax.vmap and jax.eval_shape (R16).

    The model is a jit argument, so its marginals' feasibility checks are
    traced, and the jitted call is functionalized with ``checkify.checkify``,
    as for the marginal library's own methods.
    """

    @classmethod
    def setUpClass(cls):
        """Builds the tied d = 2 model the tests share."""
        super().setUpClass()
        cls.ranks = _ranks(2, dependence=0.8, ties=True)
        cls.model = _model(cls.ranks)

    def _points(self, method):
        """The evaluator's inputs at 30 fixed points.

        Args:
            method: The evaluator's name.

        Returns:
            jax.Array: The (30, 2) inputs.
        """
        return jnp.asarray(_inputs(self.model, method, _copula_points(_NUM_POINTS, 2)))

    @parameterized.named_parameters(*((method, method) for method in _EVALUATORS))
    def test_jit_evaluation_is_identical_to_eager(self, method):
        """The jitted evaluator gives bit-for-bit the eager results."""
        points = self._points(method)
        error, jitted = checkify.checkify(
            jax.jit(lambda model, x: getattr(model, method)(x))
        )(self.model, points)
        error.throw()
        np.testing.assert_array_equal(jitted, getattr(self.model, method)(points))

    @parameterized.named_parameters(*((method, method) for method in _EVALUATORS))
    def test_vmap_over_points_matches_the_batch(self, method):
        """Mapping the evaluator over single (d,) points matches one batch call."""
        points = self._points(method)
        mapped = jax.vmap(getattr(self.model, method))(points)
        self.assertEqual(mapped.shape, (_NUM_POINTS,))
        _assert_matches(
            method, np.asarray(mapped), _evaluate(self.model, method, points)
        )

    @parameterized.named_parameters(*((method, method) for method in _SAMPLERS))
    def test_jit_sampling_is_identical_to_eager(self, method):
        """The jitted sampler gives bit-for-bit the eager samples."""
        params = _jax_params(_NUM_POINTS)
        error, jitted = checkify.checkify(
            jax.jit(lambda model, rv_params: getattr(model, method)(rv_params))
        )(self.model, params)
        error.throw()
        np.testing.assert_array_equal(jitted, getattr(self.model, method)(params))

    def test_eval_shape_builds_the_model(self):
        """jax.eval_shape on the constructor gives the padded shapes."""
        marginals = _marginals()[:2]

        def build(ranks):
            return EmpiricalBetaMetalogCopula.from_ranks(
                ranks=ranks,
                marginals=marginals,
                variable_ids=jnp.asarray(_IDS[:2]),
                row_stream_id=_ROW_STREAM_ID,
            )

        _, model = jax.eval_shape(checkify.checkify(build), jnp.asarray(self.ranks))
        num_padded_rows = padded_row_count(_NUM_ROWS)
        self.assertEqual(model.num_padded_rows, num_padded_rows)
        self.assertEqual(model.dim, 2)
        self.assertEqual(model.ranks.shape, (num_padded_rows, 2))
        self.assertEqual(model.mask.shape, (num_padded_rows,))
        self.assertEqual(model.num_rows.shape, ())
        self.assertEqual(model.log_beta_norm.shape, (num_padded_rows,))
        self.assertEqual(model.lattice_log_norm.shape, (2 * num_padded_rows,))


if __name__ == "__main__":
    absltest.main()
