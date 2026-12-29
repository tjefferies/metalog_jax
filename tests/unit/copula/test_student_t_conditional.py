# Copyright: Travis Jefferies 2026
"""Tests for the Student-t conditioned scenario.

``MetalogCopula.condition(modes, lower, upper)`` on a Student-t model returns a
``StudentTConditionalMetalogCopula``:

- ``EQUAL`` reads its value from ``lower``; ``FREE`` ignores both bounds; any
  ``INTERVAL`` mode is rejected, whatever its bounds;
- the scenario stores ``parent``, ``modes``, ``lower`` and ``upper`` as given,
  and caches ``location`` (d,), ``scale_cholesky`` (d, d) and ``df``, the
  conditional degrees of freedom nu + k.

The scenarios are compared with the index-sliced NumPy reference of
``tests/unit/copula/reference.py`` (Kotz & Nadarajah 2004, section 1.11), which
works on the t scale, q = t_nu^-1(F(x)). The test-local ``_ValueReference``
maps values to that scale through each marginal's ``_cdf_logit`` and back
through ``_ppf_logit``, as the empirical beta reference does. Only the free
variables' entries of ``location`` and of the scale are compared: the masked
matrices' ``EQUAL`` entries are the implementation's own.

The classes check the cached leaves and the per-dimension ``cdf`` and ``ppf``,
``logpdf`` and ``pdf`` against the reference, the samples, every mode ``FREE``
and every mode ``EQUAL``, rejected conditions, (K, d) batches against the
conditions one at a time, a batched model of B fits conditioned on (d,) arrays,
shared by every fit, and on (B, d) arrays, one per fit, one compiled function
for every mask, and working memory. Two more classes check the batched model's
errors, its checkified jax.jit route and its compilations, and a (K, d) batch
under a checkified jax.jit and with one bad row. The last class checks each
variable's conditional density from the private
``_conditional_marginal_logpdf_logits``, on models of independence and of
positive and negative correlation, against the reference conditional t and the
central difference of the scenario's ``cdf``.

"Identical" means bit-for-bit, asserted with
``numpy.testing.assert_array_equal``; "matches" means within the copula's
stated tolerance.
"""

import functools
import itertools

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from jax.experimental import checkify
from scipy import special, stats

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogInputData,
    MetalogParameters,
    MetalogRandomVariableParameters,
)
from metalog_jax.base.core import _LogitScale
from metalog_jax.copula import base
from metalog_jax.copula.enums import (
    ConditionMode,
    CopulaFamily,
    DegreesOfFreedomMethod,
)
from metalog_jax.copula.fit import fit_copula
from metalog_jax.copula.student_t import (
    StudentTConditionalMetalogCopula,
    StudentTMetalogCopula,
)
from metalog_jax.metalog import fit
from metalog_jax.utils import DEFAULT_Y, JaxUniformDistributionParameters
from tests.unit.copula import reference
from tests.unit.copula.test_fit import _compilations

_FREE = ConditionMode.FREE.value
_EQUAL = ConditionMode.EQUAL.value
_INTERVAL = ConditionMode.INTERVAL.value

_DATA_SEED = 20261213
_MARGINAL_SEED = 20261212
_SAMPLE_SEED = 7

_IDS = (101, 205, 330, 412)

# n = 500 rows of a multivariate t with nu = 5 and a correlation with
# positive and negative entries, fitted with a fixed df = 5 (FIXED), so the
# model's nu is known and its correlation is the fitted one.
_NUM_ROWS = 500
_DF = 5.0
_CORRELATION = np.array(
    [
        [1.0, 0.6, 0.3, -0.2],
        [0.6, 1.0, 0.5, 0.1],
        [0.3, 0.5, 1.0, 0.4],
        [-0.2, 0.1, 0.4, 1.0],
    ]
)
# The data's copula uniforms are kept this far from 0 and 1, so no value lands
# on a marginal's bound.
_DATA_CLAMP = 1e-6

_FLOAT64 = jnp.float64

# Tolerances, for the Student-t EQUAL conditionals against the index-sliced
# reference: cdf absolute 1e-10, ppf relative 1e-8, logpdf absolute 1e-8; pdf
# the relative 1e-8 that an absolute 1e-8 on its log means. The same values
# hold a scenario with every mode FREE to the unconditional model and its
# marginals.
_CDF_ATOL = 1e-10
_PPF_RTOL = 1e-8
_LOG_DENSITY_ATOL = 1e-8
_DENSITY_RTOL = 1e-8
# The cached location and scale are a few solves against correlation blocks
# of condition number below 10, of entries at most a few units: a few ulps
# each, so 1e-12 leaves a wide margin, and is far inside what would move the
# log density by 1e-8.
_PARAMETER_ATOL = 1e-12

# The range of p the quantile's accuracy covers, 0.001 to 0.999, and interior
# probabilities whose reference quantiles are query points for the densities.
_PROBABILITIES = np.array([0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999])
_INTERIOR_PROBABILITIES = np.array([0.05, 0.3, 0.6, 0.95])
# Copula-scale points mapped through each marginal's quantile, for the CDFs.
_GRID = np.array([0.02, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 0.98])

# Conditions, one entry per column: (mode,) for FREE and (mode, p) for EQUAL
# at the marginal's quantile p. Columns use one marginal per boundedness type:
# lower-bounded at 0, unbounded, bounded on [0, 1], upper-bounded at 0. Across
# the cases each column is both EQUAL and FREE, with values in both tails.
_CONDITIONS = {
    "d2_equal_free": ((_EQUAL, 0.3), (_FREE,)),
    "d2_free_equal": ((_FREE,), (_EQUAL, 0.85)),
    "d4_equal_free_free_free": ((_EQUAL, 0.4), (_FREE,), (_FREE,), (_FREE,)),
    "d4_free_equal_free_equal": ((_FREE,), (_EQUAL, 0.05), (_FREE,), (_EQUAL, 0.9)),
    "d4_equal_equal_equal_free": (
        (_EQUAL, 0.2),
        (_EQUAL, 0.7),
        (_EQUAL, 0.97),
        (_FREE,),
    ),
    "d4_free_free_equal_free": ((_FREE,), (_FREE,), (_EQUAL, 0.6), (_FREE,)),
}
_ALL_FREE = ((_FREE,),) * 4
_ALL_EQUAL = ((_EQUAL, 0.3), (_EQUAL, 0.45), (_EQUAL, 0.6), (_EQUAL, 0.8))
# A step either side of an EQUAL value, on the value scale.
_EQUAL_STEP = 1e-3

# Sampling: two FREE columns and two EQUAL ones. Each FREE column's t-scale
# samples are compared with its conditional t law by KS, and the pair's
# Kendall's tau with (2 / pi) arcsin of its conditional correlation, which
# holds for every elliptical law. At 10,000 draws tau's standard error is about
# 0.006, so 0.03 is the copula's sampling-error bound with room; a KS p-value
# below 1e-3 at a fixed seed would mean a wrong law.
_SAMPLE_CONDITION = "d4_free_equal_free_equal"
_SAMPLE_SIZE = 10_000
_KS_MIN_P_VALUE = 1e-3
_TAU_ATOL = 0.03
_STREAM_SIZE = 500

# Working memory (measured as in the joint model's tests): the compiled
# conditional evaluators at 2**10 and 2**14 query rows.
_FEW_QUERIES = 2**10
_MANY_QUERIES = 2**14
_MEMORY_CONDITION = "d4_free_equal_free_equal"
_MEMORY_METHODS = ("logpdf", "cdf", "ppf")

# Rejected conditions as (mode, lower, upper) value triples, one per column
# of the d = 4 model, whose supports are (0, +inf), the real line, (0, 1) and
# (-inf, 0). An EQUAL value on a bound, or outside the support.
_FREE_COLUMN = (_FREE, 0.0, 0.0)


def _with_column(column, entry):
    """A d = 4 condition with one column set and the others FREE.

    Args:
        column: The column to set.
        entry: Its (mode, lower, upper) triple.

    Returns:
        tuple: The four triples.
    """
    return tuple(entry if j == column else _FREE_COLUMN for j in range(4))


_EQUAL_OUTSIDE = {
    "below_column_0": _with_column(0, (_EQUAL, -1.0, 0.0)),
    "on_the_lower_bound_of_column_0": _with_column(0, (_EQUAL, 0.0, 0.0)),
    "below_column_2": _with_column(2, (_EQUAL, -0.5, 0.0)),
    "on_the_lower_bound_of_column_2": _with_column(2, (_EQUAL, 0.0, 0.0)),
    "on_the_upper_bound_of_column_2": _with_column(2, (_EQUAL, 1.0, 0.0)),
    "above_column_2": _with_column(2, (_EQUAL, 1.5, 0.0)),
    "on_the_upper_bound_of_column_3": _with_column(3, (_EQUAL, 0.0, 0.0)),
    "above_column_3": _with_column(3, (_EQUAL, 1.0, 0.0)),
}
# INTERVAL modes whose bounds the empirical beta family would accept: every one
# is rejected for the t family, the whole line included.
_INTERVALS = {
    "whole_line": _with_column(1, (_INTERVAL, -np.inf, np.inf)),
    "bounded": _with_column(1, (_INTERVAL, -0.5, 0.5)),
    "lower_tail": _with_column(0, (_INTERVAL, -np.inf, 1.0)),
    "upper_tail": _with_column(3, (_INTERVAL, -1.0, np.inf)),
    "partly_overlapping": _with_column(2, (_INTERVAL, -1.0, 0.5)),
    "with_equal_columns": (
        (_EQUAL, 1.0, 0.0),
        (_INTERVAL, 0.0, 1.0),
        _FREE_COLUMN,
        (_EQUAL, -1.0, 0.0),
    ),
    "every_column": (
        (_INTERVAL, 0.5, 2.0),
        (_INTERVAL, -1.0, 1.0),
        (_INTERVAL, 0.2, 0.8),
        (_INTERVAL, -2.0, -0.5),
    ),
}
# The rejection must point to the family that conditions on intervals.
_EMPIRICAL_BETA_MESSAGE = r"(?i)empirical[ _]beta"
_VALID_CONDITION = ((_EQUAL, 1.0, 0.0), _FREE_COLUMN, (_EQUAL, 0.5, 0.0), _FREE_COLUMN)

# Batches: K = 3 conditions on the d = 4 model.
_BATCH_CONDITIONS = (
    "d4_equal_free_free_free",
    "d4_free_equal_free_equal",
    "d4_equal_equal_equal_free",
)
_BATCH_SIZE = len(_BATCH_CONDITIONS)
_CACHED_FIELDS = ("location", "scale_cholesky", "df")

# A batched model: B = 3 datasets of 300 rows and d = 3, fitted in one call
# with nu chosen by profile likelihood. The datasets' own nu are far apart, so
# each fit chooses its own nu, and a slice conditioned with another fit's nu
# would fail.
_FIT_SEED = 20261214
_FIT_ROWS = 300
_FIT_DIM = 3
_FIT_DATA_DFS = (2.5, 8.0, 50.0)
_NUM_FITS = len(_FIT_DATA_DFS)
# One condition shared by every fit, and one per fit, each with its own mask.
# The EQUAL values are quantiles of the marginals that made the data, whose
# bounds every fit's marginals share.
_SHARED_CONDITION = ((_EQUAL, 0.3), (_FREE,), (_EQUAL, 0.85))
_PER_FIT_CONDITIONS = (
    ((_EQUAL, 0.4), (_FREE,), (_FREE,)),
    ((_FREE,), (_EQUAL, 0.05), (_EQUAL, 0.9)),
    ((_FREE,), (_FREE,), (_EQUAL, 0.6)),
)
_FIT_CONDITION_KINDS = (("shared", "shared"), ("per_fit", "per_fit"))
# Against the same dataset fitted alone, the fitted marginals' coefficients are
# only within 1e-7 of the largest coefficient. The log density keeps the
# copula's absolute 1e-8. A sample is its marginal's quantile function, which
# is linear in the coefficients: within 1e-7 of the largest sample in size,
# times 10 for the sum of the five basis terms.
_SAMPLE_RELATIVE_TOLERANCE = 1e-6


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


def _t_copula_data(rng, shape, df):
    """Multivariate t data mapped through the marginals, (n, d).

    Args:
        rng: The NumPy generator.
        shape: The data's shape, (n, d).
        df: The t copula's degrees of freedom nu.

    Returns:
        np.ndarray: Values inside every marginal's support, with a t copula of
        ``df`` and the leading d x d block of ``_CORRELATION``.
    """
    num_rows, dim = shape
    cholesky = np.linalg.cholesky(_CORRELATION[:dim, :dim])
    normal = rng.standard_normal((num_rows, dim)) @ cholesky.T
    mixing = np.sqrt(rng.chisquare(df, (num_rows, 1)) / df)
    u = np.clip(stats.t.cdf(normal / mixing, df), _DATA_CLAMP, 1.0 - _DATA_CLAMP)
    return np.column_stack(
        [
            np.asarray(marginal.ppf(jnp.asarray(u[:, column])))
            for column, marginal in enumerate(_marginals()[:dim])
        ]
    )


def _data(dim):
    """Fixed multivariate t data mapped through the marginals, (n, d).

    Args:
        dim: The number of columns d.

    Returns:
        np.ndarray: Values inside every marginal's support, with a t copula of
        nu = 5 and the leading d x d block of ``_CORRELATION``.
    """
    return _t_copula_data(np.random.default_rng(_DATA_SEED), (_NUM_ROWS, dim), _DF)


@functools.cache
def _model(dim):
    """The Student-t model of the fixed data, with nu fixed at 5, fitted once.

    Args:
        dim: The number of columns d.

    Returns:
        StudentTMetalogCopula: The model.
    """
    return fit_copula(
        jnp.asarray(_data(dim), dtype=_FLOAT64),
        _marginals()[:dim],
        _IDS[:dim],
        family=CopulaFamily.STUDENT_T,
        df=_DF,
    )


def _condition(marginals, spec):
    """The modes, lower and upper arrays of a condition spec.

    Args:
        marginals: The model's marginals.
        spec: One entry per column, as in ``_CONDITIONS``.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: (modes, lower, upper), each
        (d,); entries a mode ignores are 0.
    """
    modes = np.asarray([mode for mode, *_ in spec], dtype=np.int64)
    lower = np.asarray(
        [
            float(marginal.ppf(jnp.asarray(entry[1]))) if entry[0] == _EQUAL else 0.0
            for marginal, entry in zip(marginals, spec, strict=True)
        ],
        dtype=np.float64,
    )
    return modes, lower, np.zeros_like(lower)


def _condition_model(model, spec):
    """Condition a model on a spec.

    Args:
        model: The Student-t model.
        spec: One entry per column, as in ``_CONDITIONS``.

    Returns:
        StudentTConditionalMetalogCopula: The scenario.
    """
    modes, lower, upper = _condition(model.marginals, spec)
    return model.condition(jnp.asarray(modes), jnp.asarray(lower), jnp.asarray(upper))


def _logits(marginals, x):
    """Each column's copula-scale logit, logit(F_j(x_j)), from ``_cdf_logit``.

    Args:
        marginals: The fitted marginals.
        x: Values, (m, d).

    Returns:
        np.ndarray: The (m, d) logits.
    """
    x = np.asarray(x, dtype=np.float64)
    return np.column_stack(
        [
            np.asarray(marginal._cdf_logit(jnp.asarray(x[:, column])))
            for column, marginal in enumerate(marginals)
        ]
    )


def _t_scale(logits, df):
    """The t-scale points q = t_nu^-1(u) of copula-scale logits.

    Each tail is taken from its own side, so neither rounds near 1.

    Args:
        logits: Copula-scale logits, (m, d).
        df: The degrees of freedom nu.

    Returns:
        np.ndarray: The (m, d) t-scale points.
    """
    lower_side = stats.t.ppf(special.expit(logits), df)
    upper_side = stats.t.isf(special.expit(-logits), df)
    return np.where(logits < 0.0, lower_side, upper_side)


class _ValueReference:
    """The reference conditional on the value scale.

    Values become t-scale points through ``_cdf_logit`` and t_nu^-1; t-scale
    quantiles become values through t_nu and ``_ppf_logit``. Everything
    between is ``reference.StudentTConditionalReference``.

    Attributes:
        marginals: The fitted marginals.
        modes: The ``ConditionMode`` value of each variable, (d,).
        lower: The ``EQUAL`` values on the value scale, (d,).
        equal: The ``EQUAL`` mask, (d,).
        t: The conditional on the t scale.
    """

    def __init__(self, model, spec):
        """Condition the reference on a spec, with the model's P and nu.

        Args:
            model: The Student-t model.
            spec: One entry per column, as in ``_CONDITIONS``.
        """
        self.marginals = model.marginals
        self.modes, self.lower, _ = _condition(self.marginals, spec)
        self.equal = self.modes == _EQUAL
        parent_df = float(model.df)
        values = _t_scale(_logits(self.marginals, self.lower[None, :]), parent_df)[0]
        self.t = reference.StudentTConditionalReference(
            np.asarray(model.correlation),
            parent_df,
            self.modes,
            np.where(self.equal, values, 0.0),
        )

    def cdf(self, x):
        """Each variable's conditional CDF; a step at an ``EQUAL`` value.

        Args:
            x: Values, (m, d).

        Returns:
            np.ndarray: The (m, d) CDFs.
        """
        x = np.asarray(x, dtype=np.float64)
        q = _t_scale(_logits(self.marginals, x), self.t.parent_df)
        step = (x >= self.lower).astype(np.float64)
        return np.where(self.equal, step, self.t.cdf(q))

    def ppf(self, p):
        """Each variable's conditional quantile; the value for ``EQUAL``.

        Args:
            p: Probabilities, (m, d).

        Returns:
            np.ndarray: The (m, d) quantiles.
        """
        q = self.t.ppf(p)
        df = self.t.parent_df
        logits = stats.t.logcdf(q, df) - stats.t.logsf(q, df)
        values = np.column_stack(
            [
                np.asarray(marginal._ppf_logit(jnp.asarray(logits[:, column])))
                for column, marginal in enumerate(self.marginals)
            ]
        )
        return np.where(self.equal, self.lower, values)

    def logpdf(self, x):
        """The free variables' conditional log density; ``EQUAL`` ignored.

        The conditional copula log density plus each free marginal's log
        density, from ``_logpdf_logit``.

        Args:
            x: Values inside the conditioned support, (m, d).

        Returns:
            np.ndarray: The (m,) log densities; 0 when every mode is ``EQUAL``.
        """
        logits = _logits(self.marginals, x)
        log_density = self.t.copula_logpdf(_t_scale(logits, self.t.parent_df))
        for column in self.t.free_index:
            marginal = self.marginals[column]
            log_density = log_density + np.asarray(
                marginal._logpdf_logit(jnp.asarray(logits[:, column]))
            )
        return log_density

    def pdf(self, x):
        """The free variables' conditional density.

        Args:
            x: Values inside the conditioned support, (m, d).

        Returns:
            np.ndarray: The (m,) densities.
        """
        return np.exp(self.logpdf(x))


def _probabilities(probabilities, dim):
    """The same probabilities in every column.

    Args:
        probabilities: The (m,) probabilities.
        dim: The number of columns d.

    Returns:
        np.ndarray: The (m, d) probabilities.
    """
    return np.column_stack([probabilities] * dim)


def _grid_values(model):
    """Each marginal's quantile at the copula-scale grid.

    Args:
        model: The model whose marginals map the grid.

    Returns:
        np.ndarray: The (len(_GRID), d) values.
    """
    return np.column_stack(
        [np.asarray(marginal.ppf(jnp.asarray(_GRID))) for marginal in model.marginals]
    )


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


def _assert_trees_identical(first, second):
    """Assert that two pytrees have one structure and identical leaves.

    Args:
        first: A pytree.
        second: Another pytree.
    """
    first_leaves, first_tree = jax.tree.flatten(first)
    second_leaves, second_tree = jax.tree.flatten(second)
    assert first_tree == second_tree, (first_tree, second_tree)
    for first_leaf, second_leaf in zip(first_leaves, second_leaves, strict=True):
        np.testing.assert_array_equal(first_leaf, second_leaf)


def _assert_quantiles_match(actual, expected, err_msg=""):
    """Quantiles within a relative 1e-8 of each column's largest magnitude.

    A value near 0 in an unbounded column has no meaningful relative error of
    its own, so each column is scaled by its largest magnitude.

    Args:
        actual: (..., d) quantiles.
        expected: (..., d) quantiles.
        err_msg: Context for a failure.
    """
    expected = np.asarray(expected)
    scale = np.max(np.abs(expected.reshape(-1, expected.shape[-1])), axis=0)
    error = np.abs(np.asarray(actual) - expected)
    bound = _PPF_RTOL * scale + np.finfo(np.float64).tiny
    np.testing.assert_array_less(
        error, np.broadcast_to(bound, error.shape), err_msg=err_msg
    )


def _free_scale(scenario, free):
    """The free block of the scenario's conditional scale, L L^T.

    Args:
        scenario: A single (unbatched) scenario.
        free: The free variables' indices.

    Returns:
        np.ndarray: The (f, f) scale over the free variables.
    """
    cholesky = np.asarray(scenario.scale_cholesky)
    return (cholesky @ cholesky.T)[np.ix_(free, free)]


@functools.cache
def _case(name):
    """The model, scenario and reference of a named condition, built once.

    Args:
        name: A key of ``_CONDITIONS``.

    Returns:
        tuple: (model, scenario, value-scale reference).
    """
    spec = _CONDITIONS[name]
    model = _model(len(spec))
    return model, _condition_model(model, spec), _ValueReference(model, spec)


_REFERENCE_CASES = tuple((name, name) for name in _CONDITIONS)


class CachedLeavesTest(parameterized.TestCase):
    """The condition is stored as given; location, scale and df match NumPy."""

    @parameterized.named_parameters(*_REFERENCE_CASES)
    def test_stores_the_condition_as_given(self, name):
        """parent, modes, lower and upper are the model and arrays given."""
        model, scenario, _ = _case(name)
        modes, lower, upper = _condition(model.marginals, _CONDITIONS[name])
        self.assertIsInstance(scenario, StudentTConditionalMetalogCopula)
        self.assertIsInstance(scenario, base.ConditionalMetalogCopula)
        _assert_trees_identical(scenario.parent, model)
        np.testing.assert_array_equal(scenario.modes, modes)
        np.testing.assert_array_equal(scenario.lower, lower)
        np.testing.assert_array_equal(scenario.upper, upper)

    @parameterized.named_parameters(*_REFERENCE_CASES)
    def test_df_is_nu_plus_the_equal_count(self, name):
        """The conditional df is nu + k, k the number of EQUAL variables."""
        _, scenario, expected = _case(name)
        self.assertEqual(np.shape(scenario.df), ())
        self.assertEqual(float(scenario.df), expected.t.df)

    @parameterized.named_parameters(*_REFERENCE_CASES)
    def test_location_matches(self, name):
        """The free variables' conditional location matches."""
        _, scenario, expected = _case(name)
        self.assertEqual(np.shape(scenario.location), (expected.modes.size,))
        np.testing.assert_allclose(
            np.asarray(scenario.location)[expected.t.free_index],
            expected.t.location,
            rtol=0,
            atol=_PARAMETER_ATOL,
        )

    @parameterized.named_parameters(*_REFERENCE_CASES)
    def test_scale_matches(self, name):
        """The free block of L L^T is the conditional scale matrix."""
        _, scenario, expected = _case(name)
        dim = expected.modes.size
        self.assertEqual(np.shape(scenario.scale_cholesky), (dim, dim))
        np.testing.assert_allclose(
            _free_scale(scenario, expected.t.free_index),
            expected.t.scale,
            rtol=0,
            atol=_PARAMETER_ATOL,
        )


class ReferenceTest(parameterized.TestCase):
    """Per-dimension cdf and ppf, logpdf and pdf match the reference."""

    @parameterized.named_parameters(*_REFERENCE_CASES)
    def test_ppf_matches(self, name):
        """Quantiles at p from 0.001 to 0.999 match; EQUAL columns are the value."""
        _, scenario, expected = _case(name)
        p = _probabilities(_PROBABILITIES, expected.modes.size)
        actual = np.asarray(scenario.ppf(jnp.asarray(p)))
        _assert_quantiles_match(actual, expected.ppf(p))
        np.testing.assert_array_equal(
            actual[:, expected.equal],
            np.tile(expected.lower[expected.equal], (p.shape[0], 1)),
        )

    @parameterized.named_parameters(*_REFERENCE_CASES)
    def test_cdf_inverts_ppf(self, name):
        """cdf(ppf(p)) = p within 1e-10 for every free variable."""
        _, scenario, expected = _case(name)
        p = _probabilities(_PROBABILITIES, expected.modes.size)
        cdf = np.asarray(scenario.cdf(scenario.ppf(jnp.asarray(p))))
        free = ~expected.equal
        np.testing.assert_allclose(cdf[:, free], p[:, free], rtol=0, atol=_CDF_ATOL)

    @parameterized.named_parameters(*_REFERENCE_CASES)
    def test_cdf_matches(self, name):
        """Per-dimension CDFs on a grid match; EQUAL columns step at the value."""
        model, scenario, expected = _case(name)
        x = _grid_values(model)
        np.testing.assert_allclose(
            np.asarray(scenario.cdf(jnp.asarray(x))),
            expected.cdf(x),
            rtol=0,
            atol=_CDF_ATOL,
        )

    @parameterized.named_parameters(*_REFERENCE_CASES)
    def test_logpdf_matches(self, name):
        """The joint conditional log density of the free variables matches."""
        _, scenario, expected = _case(name)
        x = expected.ppf(_probabilities(_INTERIOR_PROBABILITIES, expected.modes.size))
        np.testing.assert_allclose(
            np.asarray(scenario.logpdf(jnp.asarray(x))),
            expected.logpdf(x),
            rtol=0,
            atol=_LOG_DENSITY_ATOL,
        )

    @parameterized.named_parameters(*_REFERENCE_CASES)
    def test_pdf_matches(self, name):
        """The joint conditional density of the free variables matches."""
        _, scenario, expected = _case(name)
        x = expected.ppf(_probabilities(_INTERIOR_PROBABILITIES, expected.modes.size))
        np.testing.assert_allclose(
            np.asarray(scenario.pdf(jnp.asarray(x))),
            expected.pdf(x),
            rtol=_DENSITY_RTOL,
        )


class SamplingTest(absltest.TestCase):
    """Samples repeat EQUAL values and follow the reference's conditional t."""

    @classmethod
    def setUpClass(cls):
        """Draws from the d = 4 model with columns 1 and 3 EQUAL."""
        super().setUpClass()
        _, scenario, cls.expected = _case(_SAMPLE_CONDITION)
        cls.samples = np.asarray(scenario.rvs(_jax_params(_SAMPLE_SIZE)))
        cls.t_samples = _t_scale(
            _logits(cls.expected.marginals, cls.samples), cls.expected.t.parent_df
        )

    def test_shape_and_finite(self):
        """Samples are (size, d) and finite."""
        self.assertEqual(self.samples.shape, (_SAMPLE_SIZE, 4))
        self.assertTrue(np.all(np.isfinite(self.samples)))

    def test_equal_columns_repeat_their_value(self):
        """Every row of an EQUAL column is the given value."""
        for column in np.flatnonzero(self.expected.equal):
            with self.subTest(column=column):
                np.testing.assert_array_equal(
                    self.samples[:, column], self.expected.lower[column]
                )

    def test_free_columns_follow_their_conditional_t(self):
        """Each free column's t-scale samples pass KS against its conditional t."""
        t = self.expected.t
        scales = np.sqrt(np.diag(t.scale))
        for k, column in enumerate(t.free_index):
            with self.subTest(column=column):
                law = stats.t(t.df, t.location[k], scales[k])
                result = stats.kstest(self.t_samples[:, column], law.cdf)
                self.assertGreater(result.pvalue, _KS_MIN_P_VALUE)

    def test_free_pair_has_the_conditional_tau(self):
        """The free pair's Kendall's tau is (2 / pi) arcsin of its correlation."""
        t = self.expected.t
        first, second = t.free_index
        correlation = t.scale[0, 1] / np.sqrt(t.scale[0, 0] * t.scale[1, 1])
        tau = stats.kendalltau(
            self.samples[:, first], self.samples[:, second]
        ).statistic
        self.assertAlmostEqual(
            tau, 2.0 / np.pi * np.arcsin(correlation), delta=_TAU_ATOL
        )


class SpecialCasesTest(absltest.TestCase):
    """Every mode FREE and every mode EQUAL."""

    @classmethod
    def setUpClass(cls):
        """Builds the d = 4 model."""
        super().setUpClass()
        cls.model = _model(4)

    def test_all_free_has_the_parent_parameters(self):
        """With no EQUAL variable: location 0, scale P and df nu."""
        scenario = _condition_model(self.model, _ALL_FREE)
        self.assertEqual(float(scenario.df), float(self.model.df))
        np.testing.assert_allclose(
            np.asarray(scenario.location), 0.0, rtol=0, atol=_PARAMETER_ATOL
        )
        np.testing.assert_allclose(
            _free_scale(scenario, np.arange(4)),
            np.asarray(self.model.correlation),
            rtol=0,
            atol=_PARAMETER_ATOL,
        )

    def test_all_free_matches_the_unconditional_model(self):
        """The densities are the model's; cdf and ppf are the marginals'."""
        model = self.model
        scenario = _condition_model(model, _ALL_FREE)
        x = jnp.asarray(_grid_values(model))
        np.testing.assert_allclose(
            np.asarray(scenario.logpdf(x)),
            np.asarray(model.logpdf(x)),
            rtol=0,
            atol=_LOG_DENSITY_ATOL,
        )
        np.testing.assert_allclose(
            np.asarray(scenario.pdf(x)), np.asarray(model.pdf(x)), rtol=_DENSITY_RTOL
        )
        p = _probabilities(_PROBABILITIES, 4)
        cdf = np.asarray(scenario.cdf(x))
        ppf = np.asarray(scenario.ppf(jnp.asarray(p)))
        expected_ppf = np.column_stack(
            [
                np.asarray(m.ppf(jnp.asarray(p[:, j])))
                for j, m in enumerate(model.marginals)
            ]
        )
        _assert_quantiles_match(ppf, expected_ppf)
        for column, marginal in enumerate(model.marginals):
            with self.subTest(column=column):
                np.testing.assert_allclose(
                    cdf[:, column],
                    np.asarray(marginal.cdf(x[:, column])),
                    rtol=0,
                    atol=_CDF_ATOL,
                )

    def test_all_equal_is_degenerate(self):
        """Samples repeat, CDFs step, quantiles are the values, logpdf is 0.

        The log density is held to the log-density tolerance: it's the empty
        sum over free variables.
        """
        _, values, _ = _condition(self.model.marginals, _ALL_EQUAL)
        scenario = _condition_model(self.model, _ALL_EQUAL)
        self.assertEqual(float(scenario.df), float(self.model.df) + 4)
        samples = np.asarray(scenario.rvs(_jax_params(_STREAM_SIZE)))
        np.testing.assert_array_equal(samples, np.tile(values, (_STREAM_SIZE, 1)))
        x = np.vstack([values - _EQUAL_STEP, values, values + _EQUAL_STEP])
        np.testing.assert_array_equal(
            np.asarray(scenario.cdf(jnp.asarray(x))),
            np.repeat([[0.0], [1.0], [1.0]], 4, axis=1),
        )
        p = jnp.asarray(_probabilities(_PROBABILITIES, 4))
        np.testing.assert_array_equal(
            np.asarray(scenario.ppf(p)), np.tile(values, (_PROBABILITIES.size, 1))
        )
        np.testing.assert_allclose(
            np.asarray(scenario.logpdf(jnp.asarray(x))),
            0.0,
            rtol=0,
            atol=_LOG_DENSITY_ATOL,
        )


def _raw_condition(columns):
    """The modes, lower and upper arrays of (mode, lower, upper) triples.

    Args:
        columns: The d triples.

    Returns:
        tuple[jax.Array, jax.Array, jax.Array]: (modes, lower, upper), each
        (d,).
    """
    modes, lower, upper = zip(*columns, strict=True)
    return (
        jnp.asarray(modes, dtype=jnp.int64),
        jnp.asarray(lower, dtype=_FLOAT64),
        jnp.asarray(upper, dtype=_FLOAT64),
    )


def _condition_call(model, modes, lower, upper):
    """Condition a model: the function the transform tests wrap.

    Args:
        model: The model.
        modes: The modes.
        lower: The lower bounds.
        upper: The upper bounds.

    Returns:
        ConditionalMetalogCopula: The scenario.
    """
    return model.condition(modes, lower, upper)


def _with_valid_row(columns):
    """A (2, d) batch of a valid condition and the given one.

    Args:
        columns: The d (mode, lower, upper) triples of the second row.

    Returns:
        tuple[jax.Array, jax.Array, jax.Array]: (modes, lower, upper), each
        (2, d).
    """
    rows = (_raw_condition(_VALID_CONDITION), _raw_condition(columns))
    return tuple(jnp.stack(arrays) for arrays in zip(*rows, strict=True))


_EQUAL_OUTSIDE_CASES = tuple((name, name) for name in _EQUAL_OUTSIDE)
_INTERVAL_CASES = tuple((name, name) for name in _INTERVALS)


class RejectionTest(parameterized.TestCase):
    """Rejected conditions never return a scenario.

    A direct call raises ValueError; under jax.jit the checkified call returns
    an error, and under jax.vmap a batch with one bad row raises a checkify
    error.
    """

    @classmethod
    def setUpClass(cls):
        """Builds the d = 4 model and one checkified, jitted condition()."""
        super().setUpClass()
        cls.model = _model(4)
        cls.checked = staticmethod(jax.jit(checkify.checkify(_condition_call)))

    @parameterized.named_parameters(*_EQUAL_OUTSIDE_CASES)
    def test_equal_outside_raises_value_error(self, name):
        """An EQUAL value on a bound or outside the support raises ValueError."""
        with self.assertRaises(ValueError):
            self.model.condition(*_raw_condition(_EQUAL_OUTSIDE[name]))

    @parameterized.named_parameters(*_EQUAL_OUTSIDE_CASES)
    def test_equal_outside_gives_a_checkify_error_under_jit(self, name):
        """Under a checkified jax.jit the call returns an error."""
        error, _ = self.checked(self.model, *_raw_condition(_EQUAL_OUTSIDE[name]))
        self.assertIsNotNone(error.get())
        with self.assertRaises(checkify.JaxRuntimeError):
            error.throw()

    @parameterized.named_parameters(*_EQUAL_OUTSIDE_CASES)
    def test_equal_outside_raises_a_checkify_error_under_vmap(self, name):
        """Under jax.vmap, a batch of a valid and the bad condition fails."""
        with self.assertRaises(checkify.JaxRuntimeError):
            jax.vmap(_condition_call, in_axes=(None, 0, 0, 0))(
                self.model, *_with_valid_row(_EQUAL_OUTSIDE[name])
            )

    @parameterized.named_parameters(*_INTERVAL_CASES)
    def test_interval_raises_value_error_naming_empirical_beta(self, name):
        """Any INTERVAL raises ValueError pointing to the empirical beta family."""
        with self.assertRaisesRegex(ValueError, _EMPIRICAL_BETA_MESSAGE):
            self.model.condition(*_raw_condition(_INTERVALS[name]))

    @parameterized.named_parameters(*_INTERVAL_CASES)
    def test_interval_gives_a_checkify_error_under_jit(self, name):
        """Under a checkified jax.jit the error points to the empirical beta family."""
        error, _ = self.checked(self.model, *_raw_condition(_INTERVALS[name]))
        self.assertIsNotNone(error.get())
        self.assertRegex(error.get(), _EMPIRICAL_BETA_MESSAGE)
        with self.assertRaises(checkify.JaxRuntimeError):
            error.throw()

    @parameterized.named_parameters(*_INTERVAL_CASES)
    def test_interval_raises_a_checkify_error_under_vmap(self, name):
        """Under jax.vmap, a batch with one INTERVAL row fails with the message."""
        with self.assertRaisesRegex(checkify.JaxRuntimeError, _EMPIRICAL_BETA_MESSAGE):
            jax.vmap(_condition_call, in_axes=(None, 0, 0, 0))(
                self.model, *_with_valid_row(_INTERVALS[name])
            )

    def test_valid_condition_passes_every_check(self):
        """A valid EQUAL and FREE condition raises nothing, directly or transformed."""
        arrays = _raw_condition(_VALID_CONDITION)
        self.model.condition(*arrays)
        error, _ = self.checked(self.model, *arrays)
        self.assertIsNone(error.get())
        jax.vmap(_condition_call, in_axes=(None, 0, 0, 0))(
            self.model, *(array[None] for array in arrays)
        )


def _batch_arrays(model, names):
    """The stacked modes, lower and upper arrays of named conditions.

    Args:
        model: The model whose marginals map the conditions.
        names: Keys of ``_CONDITIONS``, one per batch row.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: (modes, lower, upper), each
        (K, d).
    """
    parts = [_condition(model.marginals, _CONDITIONS[name]) for name in names]
    return tuple(np.stack(field) for field in zip(*parts, strict=True))


@functools.cache
def _batch_case():
    """The model, the batched scenario and the K single scenarios, built once.

    Returns:
        tuple: (model, batched scenario, tuple of the K single scenarios).
    """
    model = _model(4)
    modes, lower, upper = _batch_arrays(model, _BATCH_CONDITIONS)
    batched = model.condition(
        jnp.asarray(modes), jnp.asarray(lower), jnp.asarray(upper)
    )
    singles = tuple(_condition_model(model, _CONDITIONS[n]) for n in _BATCH_CONDITIONS)
    return model, batched, singles


def _batch_outputs(model):
    """The evaluations compared between a batch and its single conditions.

    logpdf takes each condition's own interior points as a second, batched
    argument; the others share their queries across the batch.

    Args:
        model: One model, whose marginals map the CDF grid.

    Returns:
        dict[str, Callable]: Each output as a function of (scenario, points).
    """
    x = jnp.asarray(_grid_values(model))
    p = jnp.asarray(_probabilities(_PROBABILITIES, model.dim))
    rv_params = _jax_params(_STREAM_SIZE)
    return {
        "logpdf": lambda scenario, points: scenario.logpdf(points),
        "cdf": lambda scenario, _: scenario.cdf(x),
        "ppf": lambda scenario, _: scenario.ppf(p),
        "rvs": lambda scenario, _: scenario.rvs(rv_params),
    }


class BatchTest(absltest.TestCase):
    """A (K, d) batch of conditions matches the K conditions one at a time.

    Every leaf of the batched scenario, the parent's included, carries the
    leading K axis, so the batch is used through ``jax.vmap``.
    """

    @classmethod
    def setUpClass(cls):
        """Builds the batched and single scenarios."""
        super().setUpClass()
        cls.model, cls.batched, cls.singles = _batch_case()

    def test_every_leaf_has_the_leading_batch_axis(self):
        """Each leaf is the single scenario's leaf with a leading K axis."""
        self.assertIsInstance(self.batched, StudentTConditionalMetalogCopula)
        batched_leaves, batched_tree = jax.tree.flatten(self.batched)
        single_leaves, single_tree = jax.tree.flatten(self.singles[0])
        self.assertEqual(batched_tree, single_tree)
        for batched_leaf, single_leaf in zip(
            batched_leaves, single_leaves, strict=True
        ):
            self.assertEqual(
                np.shape(batched_leaf), (_BATCH_SIZE, *np.shape(single_leaf))
            )

    def test_slices_store_their_condition(self):
        """The batch stores the (K, d) arrays as given."""
        modes, lower, upper = _batch_arrays(self.model, _BATCH_CONDITIONS)
        np.testing.assert_array_equal(self.batched.modes, modes)
        np.testing.assert_array_equal(self.batched.lower, lower)
        np.testing.assert_array_equal(self.batched.upper, upper)

    def test_cached_leaves_match(self):
        """Each slice's location, scale and df match its single condition's."""
        for k, single in enumerate(self.singles):
            free = np.flatnonzero(np.asarray(single.modes) != _EQUAL)
            sliced = jax.tree.map(lambda leaf, k=k: leaf[k], self.batched)
            with self.subTest(k=k):
                self.assertEqual(float(sliced.df), float(single.df))
                np.testing.assert_allclose(
                    np.asarray(sliced.location)[free],
                    np.asarray(single.location)[free],
                    rtol=0,
                    atol=_PARAMETER_ATOL,
                )
                np.testing.assert_allclose(
                    _free_scale(sliced, free),
                    _free_scale(single, free),
                    rtol=0,
                    atol=_PARAMETER_ATOL,
                )

    def test_vmapped_outputs_match(self):
        """logpdf, cdf, ppf and rvs of each slice match its single condition."""
        p = jnp.asarray(_probabilities(_INTERIOR_PROBABILITIES, 4))
        points = jnp.stack([single.ppf(p) for single in self.singles])
        outputs = _batch_outputs(self.model)
        batched = {
            name: np.asarray(jax.vmap(output)(self.batched, points))
            for name, output in outputs.items()
        }
        for k, single in enumerate(self.singles):
            expected = {
                name: np.asarray(output(single, points[k]))
                for name, output in outputs.items()
            }
            with self.subTest(k=k, output="logpdf"):
                np.testing.assert_allclose(
                    batched["logpdf"][k],
                    expected["logpdf"],
                    rtol=0,
                    atol=_LOG_DENSITY_ATOL,
                )
            with self.subTest(k=k, output="cdf"):
                np.testing.assert_allclose(
                    batched["cdf"][k], expected["cdf"], rtol=0, atol=_CDF_ATOL
                )
            for name in ("ppf", "rvs"):
                with self.subTest(k=k, output=name):
                    _assert_quantiles_match(
                        batched[name][k], expected[name], err_msg=name
                    )


def _fit_entries():
    """The batched model's marginal entries, one of each kind that it mixes.

    Returns:
        tuple: Column 0 fitted lower-bounded at 0, column 1 the unbounded
        marginal that made the data, broadcast to every fit unchanged, and
        column 2 fitted bounded on [0, 1].
    """
    return (
        _marginal_parameters(MetalogBoundedness.STRICTLY_LOWER_BOUND),
        _marginals()[1],
        _marginal_parameters(MetalogBoundedness.BOUNDED, upper_bound=1.0),
    )


@functools.cache
def _fit_data():
    """The (B, n, d) batch of datasets, each with its own nu.

    Returns:
        np.ndarray: The B datasets stacked.
    """
    rng = np.random.default_rng(_FIT_SEED)
    return np.stack(
        [_t_copula_data(rng, (_FIT_ROWS, _FIT_DIM), df) for df in _FIT_DATA_DFS]
    )


def _fit_student_t(data):
    """Fit the Student-t model of the batch's entries, nu by profile likelihood.

    Args:
        data: One (n, d) dataset, or the (B, n, d) batch.

    Returns:
        StudentTMetalogCopula: The model, batched when the data are.
    """
    return fit_copula(
        jnp.asarray(data, dtype=_FLOAT64),
        _fit_entries(),
        _IDS[:_FIT_DIM],
        family=CopulaFamily.STUDENT_T,
    )


@functools.cache
def _batched_model():
    """The batch of datasets fitted in one call, once.

    Returns:
        StudentTMetalogCopula: The model of B fits, B first on every leaf.
    """
    return _fit_student_t(_fit_data())


def _member(batched, index):
    """One member of a batched pytree: every leaf at ``index`` of its batch axis.

    Args:
        batched: A batched model or scenario.
        index: The member's index.

    Returns:
        The single model or scenario.
    """
    return jax.tree.map(lambda leaf: leaf[index], batched)


def _fit_condition(kind):
    """The condition arrays of a kind, as given and as each fit reads them.

    Args:
        kind: ``shared`` for (d,) arrays, or ``per_fit`` for (B, d) arrays.

    Returns:
        tuple: (given, rows). ``given`` holds the modes, lower and upper arrays
        passed to ``condition``; ``rows`` holds the same three as (B, d)
        arrays, row b being fit b's condition.
    """
    marginals = _marginals()[:_FIT_DIM]
    if kind == "shared":
        given = _condition(marginals, _SHARED_CONDITION)
        rows = tuple(np.broadcast_to(a, (_NUM_FITS, _FIT_DIM)) for a in given)
        return given, rows
    parts = [_condition(marginals, spec) for spec in _PER_FIT_CONDITIONS]
    rows = tuple(np.stack(field) for field in zip(*parts, strict=True))
    return rows, rows


def _condition_each(models, kind):
    """Condition single models, model b on fit b's condition alone.

    Args:
        models: The B single models.
        kind: ``shared`` or ``per_fit``.

    Returns:
        tuple[StudentTConditionalMetalogCopula, ...]: The B single scenarios.
    """
    _, rows = _fit_condition(kind)
    return tuple(
        model.condition(*(jnp.asarray(array[b]) for array in rows))
        for b, model in enumerate(models)
    )


@functools.cache
def _batched_model_case(kind):
    """The batched scenario of a kind and its fits conditioned alone, built once.

    Args:
        kind: ``shared`` or ``per_fit``.

    Returns:
        tuple: (batched scenario, tuple of the B single scenarios). Scenario b
        conditions member b of the batched model, so its parent's parameters
        are the slice's own, bit for bit.
    """
    model = _batched_model()
    given, _ = _fit_condition(kind)
    batched = model.condition(*(jnp.asarray(array) for array in given))
    members = [_member(model, b) for b in range(_NUM_FITS)]
    return batched, _condition_each(members, kind)


@functools.cache
def _refitted_scenarios(kind):
    """Each dataset fitted alone and conditioned on its condition, built once.

    Args:
        kind: ``shared`` or ``per_fit``.

    Returns:
        tuple[StudentTConditionalMetalogCopula, ...]: The B single scenarios.
    """
    return _condition_each([_fit_student_t(data) for data in _fit_data()], kind)


class BatchedModelTest(parameterized.TestCase):
    """A model of B fits conditioned at once, against each fit conditioned alone.

    The model comes from ``fit_copula`` on (B, n, d) data. It takes (d,)
    arrays, shared by every fit, or (B, d) arrays, one per fit; either way
    every leaf of the scenario carries the leading B axis, and its methods are
    called through ``jax.vmap``.
    """

    @parameterized.named_parameters(*_FIT_CONDITION_KINDS)
    def test_every_leaf_has_the_leading_batch_axis(self, kind):
        """Each leaf is a single fit's scenario leaf with a leading B axis."""
        batched, singles = _batched_model_case(kind)
        self.assertIsInstance(batched, StudentTConditionalMetalogCopula)
        batched_leaves, batched_tree = jax.tree.flatten(batched)
        single_leaves, single_tree = jax.tree.flatten(singles[0])
        self.assertEqual(batched_tree, single_tree)
        for batched_leaf, single_leaf in zip(
            batched_leaves, single_leaves, strict=True
        ):
            self.assertEqual(
                np.shape(batched_leaf), (_NUM_FITS, *np.shape(single_leaf))
            )

    @parameterized.named_parameters(*_FIT_CONDITION_KINDS)
    def test_slices_store_their_condition_and_their_fit(self, kind):
        """Slice b stores fit b's condition as given, and fit b as its parent."""
        batched, _ = _batched_model_case(kind)
        _, (modes, lower, upper) = _fit_condition(kind)
        np.testing.assert_array_equal(batched.modes, modes)
        np.testing.assert_array_equal(batched.lower, lower)
        np.testing.assert_array_equal(batched.upper, upper)
        _assert_trees_identical(batched.parent, _batched_model())

    def test_each_fit_has_its_own_df(self):
        """Profile likelihood gives the fits different nu, so slices can't share one."""
        fitted = np.asarray(_batched_model().df)
        self.assertLen(set(fitted.tolist()), _NUM_FITS)

    @parameterized.named_parameters(*_FIT_CONDITION_KINDS)
    def test_cached_leaves_match(self, kind):
        """Each slice's df is its fit's nu + k; location and scale match."""
        batched, singles = _batched_model_case(kind)
        fitted = np.asarray(_batched_model().df)
        for b, single in enumerate(singles):
            equal = np.asarray(single.modes) == _EQUAL
            free = np.flatnonzero(~equal)
            sliced = _member(batched, b)
            with self.subTest(b=b):
                self.assertEqual(float(sliced.df), fitted[b] + equal.sum())
                np.testing.assert_allclose(
                    np.asarray(sliced.location)[free],
                    np.asarray(single.location)[free],
                    rtol=0,
                    atol=_PARAMETER_ATOL,
                )
                np.testing.assert_allclose(
                    _free_scale(sliced, free),
                    _free_scale(single, free),
                    rtol=0,
                    atol=_PARAMETER_ATOL,
                )

    @parameterized.named_parameters(*_FIT_CONDITION_KINDS)
    def test_vmapped_outputs_match(self, kind):
        """logpdf, cdf, ppf and rvs of each slice match its fit conditioned alone."""
        batched, singles = _batched_model_case(kind)
        p = jnp.asarray(_probabilities(_INTERIOR_PROBABILITIES, _FIT_DIM))
        points = jnp.stack([single.ppf(p) for single in singles])
        outputs = _batch_outputs(singles[0].parent)
        mapped = {
            name: np.asarray(jax.vmap(output)(batched, points))
            for name, output in outputs.items()
        }
        for b, single in enumerate(singles):
            expected = {
                name: np.asarray(output(single, points[b]))
                for name, output in outputs.items()
            }
            with self.subTest(b=b, output="logpdf"):
                np.testing.assert_allclose(
                    mapped["logpdf"][b],
                    expected["logpdf"],
                    rtol=0,
                    atol=_LOG_DENSITY_ATOL,
                )
            with self.subTest(b=b, output="cdf"):
                np.testing.assert_allclose(
                    mapped["cdf"][b], expected["cdf"], rtol=0, atol=_CDF_ATOL
                )
            for name in ("ppf", "rvs"):
                with self.subTest(b=b, output=name):
                    _assert_quantiles_match(
                        mapped[name][b], expected[name], err_msg=name
                    )

    @parameterized.named_parameters(*_FIT_CONDITION_KINDS)
    def test_slices_match_each_dataset_fitted_alone(self, kind):
        """Each slice has the df, log density and samples of its dataset's own fit."""
        batched, _ = _batched_model_case(kind)
        refitted = _refitted_scenarios(kind)
        p = jnp.asarray(_probabilities(_INTERIOR_PROBABILITIES, _FIT_DIM))
        points = jnp.stack([single.ppf(p) for single in refitted])
        rv_params = _jax_params(_STREAM_SIZE)
        log_density = jax.vmap(lambda scenario, x: scenario.logpdf(x))(batched, points)
        samples = jax.vmap(lambda scenario: scenario.rvs(rv_params))(batched)
        for b, single in enumerate(refitted):
            expected = np.asarray(single.rvs(rv_params))
            with self.subTest(b=b):
                # nu comes from an argmax, so the conditional nu + k is exact
                self.assertEqual(float(batched.df[b]), float(single.df))
                np.testing.assert_allclose(
                    log_density[b],
                    single.logpdf(points[b]),
                    rtol=0,
                    atol=_LOG_DENSITY_ATOL,
                )
                np.testing.assert_allclose(
                    samples[b],
                    expected,
                    rtol=0,
                    atol=_SAMPLE_RELATIVE_TOLERANCE * np.max(np.abs(expected)),
                )

    @parameterized.named_parameters(*_FIT_CONDITION_KINDS)
    def test_dumps_of_the_batched_scenario_raises_value_error(self, kind):
        """A batched scenario can't be serialized."""
        batched, _ = _batched_model_case(kind)
        with self.assertRaises(ValueError):
            batched.dumps()


def _masks(dim):
    """Every pattern of EQUAL and FREE over d variables.

    Args:
        dim: The number of variables d.

    Returns:
        list[tuple]: The 2**d condition specs, EQUAL at each marginal's median.
    """
    return [
        tuple((_EQUAL, 0.5) if equal else (_FREE,) for equal in pattern)
        for pattern in itertools.product((False, True), repeat=dim)
    ]


class CompilationTest(absltest.TestCase):
    """Every mask shares one compiled function."""

    def test_every_mask_shares_one_compiled_function(self):
        """A jitted condition-and-evaluate compiles once for all 16 masks."""
        model = _model(4)

        def evaluate(model, modes, lower, upper, x, p):
            scenario = model.condition(modes, lower, upper)
            return scenario.logpdf(x), scenario.cdf(x), scenario.ppf(p)

        jitted = jax.jit(checkify.checkify(evaluate))
        x = jnp.asarray(_grid_values(model))
        p = jnp.asarray(_probabilities(_PROBABILITIES, 4))
        for spec in _masks(4):
            modes, lower, upper = _condition(model.marginals, spec)
            error, _ = jitted(
                model, jnp.asarray(modes), jnp.asarray(lower), jnp.asarray(upper), x, p
            )
            error.throw()
        self.assertEqual(jitted._cache_size(), 1)


def _eager_conditions(model, names):
    """The (d,) arrays of named conditions, and the (K, d) batch of them all.

    Args:
        model: The model whose marginals map the conditions.
        names: Keys of ``_CONDITIONS``, each for a d-column condition.

    Returns:
        tuple: One (modes, lower, upper) JAX triple per name, then the triple
        of their (K, d) stack.
    """
    singles = [
        tuple(jnp.asarray(array) for array in _condition(model.marginals, spec))
        for spec in (_CONDITIONS[name] for name in names)
    ]
    return singles, tuple(jnp.stack(arrays) for arrays in zip(*singles, strict=True))


def _use_every_evaluator(scenario, model):
    """Run every conditional evaluator and the sampler on a scenario.

    Args:
        scenario: The conditioned scenario.
        model: Its model, whose marginals map the query grid.

    Returns:
        list[jax.Array]: The results, computed.
    """
    x = jnp.asarray(_grid_values(model))
    p = jnp.asarray(_probabilities(_PROBABILITIES, model.dim))
    results = [scenario.logpdf(x), scenario.pdf(x), scenario.cdf(x), scenario.ppf(p)]
    return jax.block_until_ready([*results, scenario.rvs(_jax_params(_STREAM_SIZE))])


class EagerCompilationTest(absltest.TestCase):
    """A direct call with new values compiles nothing.

    Each test runs a direct call once, then again with a new pattern of modes
    and new values, and reads ``jax.log_compiles`` across the second call.
    """

    _NAMES = (
        "d4_equal_free_free_free",
        "d4_free_equal_free_equal",
        "d4_equal_equal_equal_free",
    )

    @classmethod
    def setUpClass(cls):
        """Fits the d = 4 model and maps three of its conditions."""
        super().setUpClass()
        cls.model = _model(4)
        cls.singles, cls.batch = _eager_conditions(cls.model, cls._NAMES)

    def test_second_condition_compiles_nothing(self):
        """A second condition, new modes and values, compiles nothing."""
        jax.block_until_ready(self.model.condition(*self.singles[0]))
        with _compilations() as compiled:
            jax.block_until_ready(self.model.condition(*self.singles[1]))
        self.assertEqual(compiled, [])

    def test_second_batch_of_conditions_compiles_nothing(self):
        """A second (K, d) batch, its rows reordered, compiles nothing."""
        jax.block_until_ready(self.model.condition(*self.batch))
        rolled = tuple(jnp.roll(array, 1, axis=0) for array in self.batch)
        with _compilations() as compiled:
            jax.block_until_ready(self.model.condition(*rolled))
        self.assertEqual(compiled, [])

    def test_evaluators_on_a_second_scenario_compile_nothing(self):
        """Every evaluator on a second scenario with new values compiles nothing."""
        _use_every_evaluator(self.model.condition(*self.singles[0]), self.model)
        second = self.model.condition(*self.singles[2])
        with _compilations() as compiled:
            _use_every_evaluator(second, self.model)
        self.assertEqual(compiled, [])


class WorkingMemoryTest(parameterized.TestCase):
    """The conditional evaluators' working memory doesn't grow with queries.

    Each case compiles the evaluation on ``jax.ShapeDtypeStruct`` queries and
    reads ``memory_analysis().temp_size_in_bytes``, as the joint model's memory
    tests do; nothing is run at these sizes.
    """

    @classmethod
    def setUpClass(cls):
        """Conditions the d = 4 model on a mixed condition."""
        super().setUpClass()
        _, cls.scenario, _ = _case(_MEMORY_CONDITION)

    def _temp_bytes(self, method, num_queries):
        """The compiled conditional evaluation's temporary memory, in bytes.

        Args:
            method: ``logpdf``, ``cdf`` or ``ppf``.
            num_queries: The number of query rows.

        Returns:
            int: ``temp_size_in_bytes`` of the compiled evaluation.
        """

        def evaluate(scenario, points):
            return getattr(scenario, method)(points)

        points = jax.ShapeDtypeStruct((num_queries, 4), _FLOAT64)
        compiled = (
            jax.jit(checkify.checkify(evaluate)).lower(self.scenario, points).compile()
        )
        temp_bytes = getattr(compiled.memory_analysis(), "temp_size_in_bytes", None)
        if temp_bytes is None:
            self.skipTest(
                f"the {jax.default_backend()} backend doesn't report the compiled "
                "code's temporary memory"
            )
        return temp_bytes

    @parameterized.named_parameters(*((method, method) for method in _MEMORY_METHODS))
    def test_memory_is_the_same_at_more_queries(self, method):
        """2**10 and 2**14 query rows need the same working memory."""
        self.assertEqual(
            self._temp_bytes(method, _MANY_QUERIES),
            self._temp_bytes(method, _FEW_QUERIES),
        )


# Fit 1 of the batched model given an INTERVAL on its column 0, which is
# lower-bounded at 0: inside the support, so only the family rejects it.
_BAD_FIT = 1
_BAD_INTERVAL = (0.1, 0.5)
# The batch conditioned in a transform runs its fits one after another, not
# side by side, so the cached leaves may differ from the direct call's by
# rounding, and by no more.
_IN_TURN_RTOL = 1e-12


def _bad_fit_rows():
    """The per-fit condition with an INTERVAL on fit 1's column 0.

    Returns:
        tuple[jax.Array, jax.Array, jax.Array]: The (B, d) modes, lower and
        upper.
    """
    _, rows = _fit_condition("per_fit")
    modes, lower, upper = (np.array(array) for array in rows)
    modes[_BAD_FIT, 0] = _INTERVAL
    lower[_BAD_FIT, 0], upper[_BAD_FIT, 0] = _BAD_INTERVAL
    return tuple(jnp.asarray(array) for array in (modes, lower, upper))


class BatchedModelChecksTest(parameterized.TestCase):
    """A batched model's condition: one bad fit, jit and compiling.

    A rejected row fails the whole batch with the error that fit gives alone
    and returns no scenario. Under a checkified jax.jit the fits are
    conditioned one after another, since checkify can't take a jax.vmap of the
    t quantile's while-loop, and give the direct call's scenario. New condition
    values compile nothing.
    """

    @classmethod
    def setUpClass(cls):
        """Builds the batched model of the B datasets."""
        super().setUpClass()
        cls.model = _batched_model()

    def test_one_interval_raises_the_error_of_that_fit_alone(self):
        """An INTERVAL in one fit's row raises that fit's own ValueError."""
        modes, lower, upper = _bad_fit_rows()
        fit = _member(self.model, _BAD_FIT)
        with self.assertRaisesRegex(ValueError, _EMPIRICAL_BETA_MESSAGE) as alone:
            fit.condition(modes[_BAD_FIT], lower[_BAD_FIT], upper[_BAD_FIT])
        with self.assertRaises(ValueError) as in_batch:
            self.model.condition(modes, lower, upper)
        # checkify.JaxRuntimeError is a ValueError, so compare the exact types
        self.assertIs(type(in_batch.exception), type(alone.exception))
        self.assertEqual(str(in_batch.exception), str(alone.exception))

    @parameterized.named_parameters(*_FIT_CONDITION_KINDS)
    def test_checkified_jit_matches_the_direct_call(self, kind):
        """Under checkify(jax.jit(...)) the scenario is the direct call's."""
        given, _ = _fit_condition(kind)
        checked = checkify.checkify(jax.jit(_condition_call))
        error, scenario = checked(self.model, *(jnp.asarray(a) for a in given))
        self.assertIsNone(error.get())
        direct, _ = _batched_model_case(kind)
        np.testing.assert_array_equal(scenario.df, direct.df)
        for leaf, expected in zip(
            jax.tree.leaves(scenario), jax.tree.leaves(direct), strict=True
        ):
            np.testing.assert_allclose(leaf, expected, rtol=_IN_TURN_RTOL, atol=0)

    def test_checkified_jit_reports_one_interval(self):
        """Under checkify(jax.jit(...)) one INTERVAL is the batch's error."""
        checked = checkify.checkify(jax.jit(_condition_call))
        error, _ = checked(self.model, *_bad_fit_rows())
        with self.assertRaisesRegex(checkify.JaxRuntimeError, _EMPIRICAL_BETA_MESSAGE):
            error.throw()

    def test_new_values_and_patterns_compile_nothing(self):
        """Once conditioned, new values, patterns and a shared row compile nothing."""
        shared = tuple(jnp.asarray(a) for a in _fit_condition("shared")[0])
        per_fit = tuple(jnp.asarray(a) for a in _fit_condition("per_fit")[0])
        # Rows rolled: every fit gets a new pattern of modes and new values
        rolled = tuple(jnp.roll(array, 1, axis=0) for array in per_fit)
        rolled_row = tuple(array[1] for array in rolled)
        self.model.condition(*shared)
        self.model.condition(*per_fit)
        with _compilations() as compiled:
            self.model.condition(*rolled)
            self.model.condition(*rolled_row)
        self.assertEqual(compiled, [])


# Row 1 of the (K, d) batch with an INTERVAL on its column 0, which is
# lower-bounded at 0: inside the support, so only the family rejects it.
_BAD_ROW = 1


def _batch_with_one_interval():
    """The batch's (K, d) conditions with an INTERVAL in row 1, column 0.

    Returns:
        tuple[jax.Array, jax.Array, jax.Array]: The (K, d) modes, lower and
        upper.
    """
    model, _, _ = _batch_case()
    modes, lower, upper = _batch_arrays(model, _BATCH_CONDITIONS)
    modes[_BAD_ROW, 0] = _INTERVAL
    lower[_BAD_ROW, 0], upper[_BAD_ROW, 0] = _BAD_INTERVAL
    return tuple(jnp.asarray(array) for array in (modes, lower, upper))


# A second bad row, which a rule every family shares rejects: an EQUAL value
# of NaN in column 1. Before the INTERVAL row, then after it.
_SHARED_BAD_COLUMN = 1
_TWO_BAD_ROWS = (
    ("shared_rule_first", _BAD_ROW - 1, _BAD_ROW - 1),
    ("family_check_first", _BAD_ROW + 1, _BAD_ROW),
)


def _batch_with_two_bad_rows(shared_row):
    """The INTERVAL batch with an EQUAL value of NaN in another row too.

    Args:
        shared_row: The row whose column 1 becomes EQUAL to NaN.

    Returns:
        tuple[jax.Array, jax.Array, jax.Array]: The (K, d) modes, lower and
        upper.
    """
    modes, lower, upper = (np.array(array) for array in _batch_with_one_interval())
    modes[shared_row, _SHARED_BAD_COLUMN] = _EQUAL
    lower[shared_row, _SHARED_BAD_COLUMN] = np.nan
    return tuple(jnp.asarray(array) for array in (modes, lower, upper))


class BatchChecksTest(parameterized.TestCase):
    """A (K, d) batch of conditions under a checkified jax.jit, and a bad row.

    Under checkify(jax.jit(...)) the conditions are taken one after another,
    since checkify can't take a jax.vmap of the t quantile's while-loop, and
    give the direct call's scenario. One bad row fails the batch with the
    message that row gives alone, directly or as the batch's checkify error,
    and returns no scenario.
    """

    @classmethod
    def setUpClass(cls):
        """Builds the d = 4 model, its direct (K, d) scenario and the jitted call."""
        super().setUpClass()
        cls.model, cls.batched, _ = _batch_case()
        cls.checked = staticmethod(checkify.checkify(jax.jit(_condition_call)))

    def _alone_message(self, modes, lower, upper):
        """The message of the bad row conditioned alone.

        Args:
            modes: The (K, d) modes.
            lower: The (K, d) lower bounds.
            upper: The (K, d) upper bounds.

        Returns:
            str: The ValueError's message.
        """
        with self.assertRaisesRegex(ValueError, _EMPIRICAL_BETA_MESSAGE) as alone:
            self.model.condition(modes[_BAD_ROW], lower[_BAD_ROW], upper[_BAD_ROW])
        return str(alone.exception)

    def test_checkified_jit_matches_the_direct_call(self):
        """Under checkify(jax.jit(...)) the scenario is the direct call's."""
        arrays = (self.batched.modes, self.batched.lower, self.batched.upper)
        error, scenario = self.checked(self.model, *arrays)
        self.assertIsNone(error.get())
        for leaf, expected in zip(
            jax.tree.leaves(scenario), jax.tree.leaves(self.batched), strict=True
        ):
            np.testing.assert_allclose(leaf, expected, rtol=_IN_TURN_RTOL, atol=0)

    def test_checkified_jit_reports_one_interval_with_its_message(self):
        """Under checkify(jax.jit(...)) one INTERVAL row is the batch's error."""
        arrays = _batch_with_one_interval()
        error, _ = self.checked(self.model, *arrays)
        self.assertIsNotNone(error.get())
        self.assertIn(self._alone_message(*arrays), error.get())

    def test_direct_call_raises_the_error_of_the_row_alone(self):
        """A direct call on the batch raises the INTERVAL row's own ValueError."""
        arrays = _batch_with_one_interval()
        with self.assertRaises(ValueError) as in_batch:
            self.model.condition(*arrays)
        # checkify.JaxRuntimeError is a ValueError, so compare the exact type
        self.assertIs(type(in_batch.exception), ValueError)
        self.assertEqual(str(in_batch.exception), self._alone_message(*arrays))

    def test_a_good_batch_is_each_row_alone_bit_for_bit(self):
        """On a direct call, slice k is row k conditioned alone, bit for bit."""
        arrays = (self.batched.modes, self.batched.lower, self.batched.upper)
        for k in range(_BATCH_SIZE):
            with self.subTest(k=k):
                _assert_trees_identical(
                    jax.tree.map(lambda leaf, k=k: leaf[k], self.batched),
                    self.model.condition(*(array[k] for array in arrays)),
                )

    @parameterized.named_parameters(*_TWO_BAD_ROWS)
    def test_two_bad_rows_raise_the_first_rows_error(self, shared_row, first):
        """Of two bad rows, the first in order raises its own error."""
        arrays = _batch_with_two_bad_rows(shared_row)
        with self.assertRaises(ValueError) as alone:
            self.model.condition(*(array[first] for array in arrays))
        with self.assertRaises(ValueError) as in_batch:
            self.model.condition(*arrays)
        self.assertIs(type(in_batch.exception), type(alone.exception))
        self.assertEqual(str(in_batch.exception), str(alone.exception))


# Each variable's conditional density on the copula scale, from the private
# ``_conditional_marginal_logpdf_logits``, on models built from a correlation
# matrix rather than fitted, so each has exactly the dependence asked for, with
# nu = 5 and the four marginals. The d = 2 models take each matrix's leading
# 2 x 2 block: independence, a correlation of +0.8 and one of -0.6. No 4 x 4
# correlation matrix has -0.6 in every entry (an equal correlation must be at
# least -1/3), so the negative one pairs (0, 1) and (2, 3) at -0.6, with weaker
# entries between the pairs.
_CONDITIONAL_DENSITY_CORRELATIONS = {
    "independent": np.eye(4),
    "positive": np.full((4, 4), 0.8) + 0.2 * np.eye(4),
    "negative": np.array(
        [
            [1.0, -0.6, 0.3, -0.2],
            [-0.6, 1.0, -0.2, 0.3],
            [0.3, -0.2, 1.0, -0.6],
            [-0.2, 0.3, -0.6, 1.0],
        ]
    ),
}
# Conditions as in ``_CONDITIONS``, with EQUAL values off the median, so the
# conditional location isn't 0. In d = 4 a free variable follows another free
# one, so its scale is the norm of a Cholesky row of several entries, not the
# row's diagonal entry. With every mode FREE each margin is uniform; with every
# mode EQUAL there is no density at all.
_CONDITIONAL_DENSITY_CONDITIONS = {
    "d2_equal_free": ((_EQUAL, 0.7), (_FREE,)),
    "d2_free_equal": ((_FREE,), (_EQUAL, 0.2)),
    "d4_free_equal_free_free": ((_FREE,), (_EQUAL, 0.7), (_FREE,), (_FREE,)),
    "d4_equal_free_equal_free": ((_EQUAL, 0.7), (_FREE,), (_EQUAL, 0.2), (_FREE,)),
    "d4_every_free": _ALL_FREE,
    "d4_every_equal": _ALL_EQUAL,
}
# Copula-scale logits of the query points, both tails included. Column j takes
# them rotated by j places, so each row mixes them and a swap of columns shows.
_CONDITIONAL_DENSITY_LOGITS = np.array(
    [-20.0, -8.0, -3.0, -0.7, 0.0, 0.4, 2.5, 8.0, 20.0]
)
# Logits an EQUAL column may hold, infinite ones included: its log density is 0
# whatever they are.
_EQUAL_COLUMN_LOGITS = np.array([-np.inf, -700.0, -3.0, 0.0, 2.5, 700.0, np.inf])
# Free columns at +-40, where sigmoid(t) rounds to 0 or 1 in float64, and at
# +-_LogitScale.BOUND, the cap of the library's copula-scale logits.
_EXTREME_LOGITS = np.array(
    [-_LogitScale.BOUND.value, -40.0, 40.0, _LogitScale.BOUND.value]
)
# The density against the conditional t reference and against the central
# difference of the scenario's cdf: a relative 1e-6, the tolerance the library's
# densities are held to. Measured with a direct implementation: within 1.1e-14 of
# the reference and 3.4e-8 of the central difference, whose step is 1e-5 in
# probability (1e-5 over the marginal's density, in the variable's units),
# leaving a truncation error of h^2 / 6 times the density's relative curvature.
_CONDITIONAL_DENSITY_RTOL = 1e-6
_CONDITIONAL_DENSITY_STEP = 1e-5
# A jax.vmap compiles to a batched program whose last bits can differ from a
# slice's own call: measured 4.4e-16 on log densities of order 10, so 1e-12
# leaves a wide margin and is far inside the density's relative 1e-6.
_VMAP_LOG_DENSITY_ATOL = 1e-12
# The batch under jax.vmap: K = 3 conditions of the d = 4 positive model.
_VMAP_DEPENDENCE = "positive"
_VMAP_CONDITIONS = (
    "d4_free_equal_free_free",
    "d4_equal_free_equal_free",
    "d4_every_free",
)


@functools.cache
def _correlation_model(dependence, dim):
    """The Student-t model of a test correlation, nu fixed at 5, built once.

    Args:
        dependence: A key of ``_CONDITIONAL_DENSITY_CORRELATIONS``.
        dim: The number of variables d; the model takes the leading d x d block.

    Returns:
        StudentTMetalogCopula: The model.
    """
    correlation = _CONDITIONAL_DENSITY_CORRELATIONS[dependence][:dim, :dim]
    return StudentTMetalogCopula.from_correlation(
        correlation=jnp.asarray(correlation),
        df=_DF,
        df_method=DegreesOfFreedomMethod.FIXED,
        projected=False,
        marginals=_marginals()[:dim],
        variable_ids=_IDS[:dim],
    )


@functools.cache
def _density_scenario(dependence, name):
    """A named condition of a test correlation's model, built once.

    Args:
        dependence: A key of ``_CONDITIONAL_DENSITY_CORRELATIONS``.
        name: A key of ``_CONDITIONAL_DENSITY_CONDITIONS``.

    Returns:
        StudentTConditionalMetalogCopula: The scenario.
    """
    spec = _CONDITIONAL_DENSITY_CONDITIONS[name]
    return _condition_model(_correlation_model(dependence, len(spec)), spec)


def _density_batch(dependence, names):
    """A (K, d) batch of named conditions of a test correlation's model.

    Args:
        dependence: A key of ``_CONDITIONAL_DENSITY_CORRELATIONS``.
        names: Keys of ``_CONDITIONAL_DENSITY_CONDITIONS`` of one d, one per
            batch row.

    Returns:
        StudentTConditionalMetalogCopula: The batched scenario, K first on
        every leaf.
    """
    model = _correlation_model(
        dependence, len(_CONDITIONAL_DENSITY_CONDITIONS[names[0]])
    )
    parts = [
        _condition(model.marginals, _CONDITIONAL_DENSITY_CONDITIONS[name])
        for name in names
    ]
    modes, lower, upper = (np.stack(field) for field in zip(*parts, strict=True))
    return model.condition(jnp.asarray(modes), jnp.asarray(lower), jnp.asarray(upper))


def _density_cases(mode, *, present):
    """Named (dependence, condition) cases, chosen by whether a mode is present.

    Args:
        mode: A ``ConditionMode`` value.
        present: Keep the conditions with a variable of that mode, or without.

    Returns:
        tuple[tuple[str, str, str], ...]: One (name, dependence, condition)
        entry per dependence and kept condition.
    """
    return tuple(
        (f"{dependence}_{name}", dependence, name)
        for dependence in _CONDITIONAL_DENSITY_CORRELATIONS
        for name, spec in _CONDITIONAL_DENSITY_CONDITIONS.items()
        if any(entry[0] == mode for entry in spec) == present
    )


_FREE_DENSITY_CASES = _density_cases(_FREE, present=True)
_EQUAL_DENSITY_CASES = _density_cases(_EQUAL, present=True)
_JIT_DENSITY_CASES = (
    ("independent_d2", "independent", "d2_equal_free"),
    ("positive_d4", "positive", "d4_free_equal_free_free"),
    ("negative_d4", "negative", "d4_equal_free_equal_free"),
)


def _rotated_logits(dim):
    """The query logits, column j rotated by j places.

    Args:
        dim: The number of columns d.

    Returns:
        np.ndarray: The (9, d) logits.
    """
    return np.column_stack(
        [np.roll(_CONDITIONAL_DENSITY_LOGITS, column) for column in range(dim)]
    )


def _same_logits(logits, dim):
    """The same logits in every column.

    Args:
        logits: The (m,) logits.
        dim: The number of columns d.

    Returns:
        np.ndarray: The (m, d) logits.
    """
    return np.column_stack([logits] * dim)


def _kernel(scenario, t):
    """The scenario's conditional log densities of each variable, as NumPy.

    Args:
        scenario: A single (unbatched) scenario.
        t: Copula-scale logits, (m, d).

    Returns:
        np.ndarray: The (m, d) log densities.
    """
    return np.asarray(scenario._conditional_marginal_logpdf_logits(jnp.asarray(t)))


@jax.jit
def _jitted_kernel(scenario, t):
    """The kernel under jax.jit, compiled once per shape.

    Args:
        scenario: A scenario.
        t: Copula-scale logits, (m, d).

    Returns:
        jax.Array: The (m, d) log densities.
    """
    return scenario._conditional_marginal_logpdf_logits(t)


def _free_columns(scenario):
    """The (d,) mask of the variables that aren't EQUAL.

    Args:
        scenario: A single (unbatched) scenario.

    Returns:
        np.ndarray: True where the mode isn't EQUAL.
    """
    return np.asarray(scenario.modes) != _EQUAL


def _reference_density(scenario, t):
    """The conditional t reference at the scenario's parent and condition.

    Args:
        scenario: A single (unbatched) scenario.
        t: Copula-scale logits, (m, d).

    Returns:
        np.ndarray: The (m, d) densities with respect to u; nan in the EQUAL
        columns.
    """
    parent = scenario.parent
    lower = np.asarray(scenario.lower, dtype=np.float64)
    return reference.student_t_conditional_marginal_pdf(
        np.asarray(parent.correlation),
        float(parent.df),
        np.asarray(scenario.modes),
        _logits(parent.marginals, lower[None, :])[0],
        t,
    )


def _cdf_difference(scenario):
    """Each variable's copula-scale density from the scenario's own cdf.

    The central difference of ``scenario.cdf`` at each marginal's quantiles of
    ``_INTERIOR_PROBABILITIES`` is the density on the variable's own scale,
    c(F_j(x)) f_j(x); dividing by the marginal's density f_j(x) gives c.

    Args:
        scenario: A single (unbatched) scenario.

    Returns:
        tuple[np.ndarray, np.ndarray]: The (4, d) logits of the query points
        and the densities there with respect to u.
    """
    p = jnp.asarray(_INTERIOR_PROBABILITIES)
    marginals = scenario.parent.marginals
    x = np.column_stack([np.asarray(marginal.ppf(p)) for marginal in marginals])
    density = np.column_stack([np.asarray(marginal.pdf(p)) for marginal in marginals])

    def cdf(values):
        return np.asarray(scenario.cdf(jnp.asarray(values)))

    slopes = reference.central_difference(cdf, x, _CONDITIONAL_DENSITY_STEP / density)
    return _logits(marginals, x), slopes / density


class ConditionalMarginalDensityTest(parameterized.TestCase):
    """Each variable's conditional density, from the private kernel.

    ``_conditional_marginal_logpdf_logits`` maps (T, d) copula-scale logits to
    the (T, d) log densities, with respect to u, of each variable given the
    EQUAL ones: the univariate conditional t with the scenario's ``df``,
    ``location`` and scale, over the t_nu density at the same point. An EQUAL
    variable's column is exactly 0.
    """

    @parameterized.named_parameters(*_FREE_DENSITY_CASES)
    def test_matches_the_conditional_t(self, dependence, name):
        """The free columns' densities match the conditional t reference."""
        scenario = _density_scenario(dependence, name)
        t = _rotated_logits(len(scenario.modes))
        log_density = _kernel(scenario, t)
        self.assertEqual(log_density.shape, t.shape)
        self.assertEqual(log_density.dtype, np.float64)
        free = _free_columns(scenario)
        np.testing.assert_allclose(
            np.exp(log_density[:, free]),
            _reference_density(scenario, t)[:, free],
            rtol=_CONDITIONAL_DENSITY_RTOL,
        )

    @parameterized.named_parameters(*_FREE_DENSITY_CASES)
    def test_is_the_derivative_of_the_scenario_cdf(self, dependence, name):
        """The free columns' densities match the central difference of ``cdf``."""
        scenario = _density_scenario(dependence, name)
        t, expected = _cdf_difference(scenario)
        free = _free_columns(scenario)
        np.testing.assert_allclose(
            np.exp(_kernel(scenario, t)[:, free]),
            expected[:, free],
            rtol=_CONDITIONAL_DENSITY_RTOL,
        )

    @parameterized.named_parameters(*_EQUAL_DENSITY_CASES)
    def test_equal_columns_are_zero_whatever_the_logits(self, dependence, name):
        """An EQUAL column is exactly 0, at finite and infinite logits alike."""
        scenario = _density_scenario(dependence, name)
        t = _same_logits(_EQUAL_COLUMN_LOGITS, len(scenario.modes))
        equal = ~_free_columns(scenario)
        np.testing.assert_array_equal(_kernel(scenario, t)[:, equal], 0.0)

    @parameterized.named_parameters(*_FREE_DENSITY_CASES)
    def test_is_finite_at_extreme_logits(self, dependence, name):
        """Every column is finite at +-40 and at the logit cap."""
        scenario = _density_scenario(dependence, name)
        log_density = _kernel(
            scenario, _same_logits(_EXTREME_LOGITS, len(scenario.modes))
        )
        self.assertTrue(np.all(np.isfinite(log_density)), log_density)

    @parameterized.named_parameters(*_JIT_DENSITY_CASES)
    def test_jit_is_identical_to_eager(self, dependence, name):
        """Under jax.jit the log densities are the eager call's, bit for bit."""
        scenario = _density_scenario(dependence, name)
        t = _rotated_logits(len(scenario.modes))
        np.testing.assert_array_equal(
            _jitted_kernel(scenario, jnp.asarray(t)), _kernel(scenario, t)
        )

    def test_vmap_over_a_batch_matches_each_condition(self):
        """Under jax.vmap each slice of a (K, d) batch is its condition's own call."""
        batched = _density_batch(_VMAP_DEPENDENCE, _VMAP_CONDITIONS)
        logits = np.stack(
            [
                np.roll(_rotated_logits(4), k, axis=0)
                for k in range(len(_VMAP_CONDITIONS))
            ]
        )
        log_density = np.asarray(
            jax.vmap(
                lambda scenario, t: scenario._conditional_marginal_logpdf_logits(t)
            )(batched, jnp.asarray(logits))
        )
        self.assertEqual(log_density.shape, logits.shape)
        for k, name in enumerate(_VMAP_CONDITIONS):
            with self.subTest(condition=name):
                np.testing.assert_allclose(
                    log_density[k],
                    _kernel(_density_scenario(_VMAP_DEPENDENCE, name), logits[k]),
                    rtol=0,
                    atol=_VMAP_LOG_DENSITY_ATOL,
                )


if __name__ == "__main__":
    absltest.main()
