# Copyright: Travis Jefferies 2026
"""Tests for the Student-t metalog copula's fit, densities, CDFs and sampler.

``fit_copula(..., family=CopulaFamily.STUDENT_T, df=...)`` returns a
``StudentTMetalogCopula`` with:

- ``correlation``: rho = sin(pi tau_b / 2) from exact Kendall's tau-b, repaired
  by Higham's (2002) projection when it isn't positive definite against
  ``_Floors.EIGENVALUE``, with ``projected`` saying so;
- ``cholesky``: its lower Cholesky factor;
- ``df``: a fixed nu (``df_method`` ``FIXED``), or the argmax of the profile
  likelihood over ``_DfGrid.VALUES`` on the pseudo-observations R / (n + 1)
  (``PROFILE_LIKELIHOOD``).

The densities are compared with ``scipy.stats.multivariate_t`` divided by its
t marginals, the copula density of Demarta & McNeil (2005), and the joint
density adds each metalog marginal's log density. Samples are checked by KS
against their marginals, by Kendall's tau against (2/pi) arcsin rho, and by the
upper and lower tail dependence against its closed form.

The CDFs are numerical, so they are held to an absolute 1e-4 for 2 to 20
variables: against Dunnett & Sobel's (1954) closed form at d = 2 and
``scipy.stats.multivariate_t.cdf`` on a raised lattice above it.
``cdf_with_error`` and ``copula_cdf_with_error`` return the same probabilities
with their error estimates. The CDF models are built from a correlation matrix
with ``StudentTMetalogCopula.from_correlation``, so no CDF test pays for a fit.

Most models are fitted on data drawn from a t copula and mapped through four
supplied marginals, one per boundedness type, so the data lie inside every
support and no test pays for fitting marginals. Messages that the docstrings
say name the column are matched against ``column <j>``, with j the zero-based
column index.

"Identical" means bit-for-bit, asserted with
``numpy.testing.assert_array_equal``. Jitted and batched fits are held to the
Feasible solver's tolerance on fitted marginal coefficients, as for every
batched fit, and the copula parameters are identical.
"""

import functools
import itertools
import json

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
from metalog_jax.copula._ranks import (
    average_ranks,
    kendall_tau_b,
    pad_rows,
    padded_row_count,
)
from metalog_jax.copula.base import MetalogCopula
from metalog_jax.copula.enums import (
    CopulaFamily,
    DegreesOfFreedomMethod,
    DependenceEstimator,
    _Blocks,
    _DfGrid,
    _Floors,
    _Higham,
)
from metalog_jax.copula.fit import fit_copula
from metalog_jax.copula.student_t import (
    StudentTMetalogCopula,
    _correlation_from_tau,
    _df_profile,
    _estimate_correlation,
    _is_valid_correlation,
    _profile_df,
)
from metalog_jax.metalog import fit
from metalog_jax.utils import DEFAULT_Y, JaxUniformDistributionParameters
from tests.unit.copula import reference

_DATA_SEED = 20261211
_MARGINAL_SEED = 20261212
_POINTS_SEED = 11
_SAMPLE_SEED = 7

_IDS = (101, 205, 330, 412)
_STUDENT_T = CopulaFamily.STUDENT_T

# Reference comparisons fit n = 300 rows and evaluate 30 query points on the
# copula scale in [0.001, 0.999], with a fixed nu of 4 or a profiled one.
_NUM_ROWS = 300
_NUM_POINTS = 30
_POINT_LOW = 0.001
_POINT_HIGH = 0.999
_FIXED_DF = 4.0

# The t copula the data are drawn from: every pair at +0.8, or neighbouring
# columns at -0.6 with columns two apart at +0.6, as in the empirical beta tests.
_DEPENDENCE = (("positive", 0.8), ("negative", -0.6))
_DIMS = (2, 4)
_TRUE_DF = 5.0

_COPULA_DENSITIES = ("copula_logpdf", "copula_pdf")
_JOINT_DENSITIES = ("logpdf", "pdf")
_DENSITIES = _COPULA_DENSITIES + _JOINT_DENSITIES
_LOG_DENSITIES = ("copula_logpdf", "logpdf")
_SAMPLERS = ("rvs", "copula_rvs")
_PLAIN_CDFS = ("cdf", "copula_cdf")
_CDFS_WITH_ERROR = ("cdf_with_error", "copula_cdf_with_error")
_CDFS = _PLAIN_CDFS + _CDFS_WITH_ERROR

# Tolerances: the Student-t copula_logpdf and logpdf within an absolute 1e-8 of
# scipy.stats.multivariate_t with t marginals; the densities to a relative
# 1e-8, what an absolute 1e-8 on the log means. The joint log density adds each
# marginal's log density, which the library takes from the logit scale and the
# reference from logpdf, held to the same 1e-8 by the marginal's own tests.
_TOLERANCES = {
    "copula_logpdf": {"atol": 1e-8, "rtol": 0.0},
    "logpdf": {"atol": 1e-8, "rtol": 0.0},
    "copula_pdf": {"atol": 0.0, "rtol": 1e-8},
    "pdf": {"atol": 0.0, "rtol": 1e-8},
}

# rho = sin(pi tau_b / 2): tau_b is a ratio of exact pair counts, so the
# library's and scipy's agree to the last bit or two, and one sine of an
# argument below pi / 2 adds an ulp: 1e-14 allows that and nothing more.
_RHO_ATOL = 1e-14

# Samples mapped over seeds against each seed sampled alone, in units in the
# last place. On x86-64 Linux the two compilations round differently: some rvs
# samples differ by one ulp, while copula_rvs stays equal. Four allows that; a
# wrong seed or stream moves a sample by far more.
_VMAP_NULP = 4

# The Higham projection runs the same fixed 100 iterations as the NumPy
# reference. Each step is a projection, so it doesn't amplify the differences
# of eigh rounding (about 1e-15 a step); 1e-10 leaves room for them and for the
# floor's rescaling, and is far below any change a wrong step would make.
_HIGHAM_ATOL = 1e-10

# The Cholesky factor is cached from the correlation: LAPACK and the library's
# factorization of the same matrix agree to rounding.
_CHOLESKY_ATOL = 1e-12

# Data of d = 4 whose tau_b-implied matrix has an eigenvalue of -0.33: five rows
# of permutations, found by a search over small integer samples.
_NOT_POSITIVE_DEFINITE = np.array(
    [[0, 4, 0, 0], [1, 2, 3, 4], [4, 1, 1, 1], [3, 3, 4, 2], [2, 0, 2, 3]],
    dtype=np.float64,
)

# Correlation matrices the estimate must repair, as tau_b matrices: every pair
# at -0.6 at d = 4 is indefinite (eigenvalue -0.8); a matrix of ones and the
# correlation of three columns with x_3 = x_1 + x_2 are singular, smallest
# eigenvalue 0 up to rounding, below the floor.
_SINGULAR_THIRD = 1.0 / np.sqrt(2.0)
_REPAIRED_RHO = {
    "indefinite": 1.6 * np.eye(4) - 0.6,
    "ones": np.ones((3, 3)),
    "sum_of_two": np.array(
        [
            [1.0, 0.0, _SINGULAR_THIRD],
            [0.0, 1.0, _SINGULAR_THIRD],
            [_SINGULAR_THIRD, _SINGULAR_THIRD, 1.0],
        ]
    ),
}

# A positive definite matrix whose smallest eigenvalue, 1 - rho = 1e-11, is
# below the 1e-10 floor by far more than rounding
_BELOW_FLOOR_RHO = 1.0 - 1e-11

# Recovering nu: 5,000 rows of a d = 3 t copula with nu = 5. Over six seeds the
# reference profile's argmax was 5 each time, with the neighbours 4 and 6 at
# least 1.7 log units lower. The test accepts the neighbouring grid values, the
# sampling error of the argmax.
_RECOVERY_ROWS = 5_000
_RECOVERY_CORRELATION = np.array([[1.0, 0.5, -0.3], [0.5, 1.0, 0.2], [-0.3, 0.2, 1.0]])
_RECOVERY_DF_RANGE = (4.0, 6.0)

# The profile likelihood sums one copula log density per row, each held to the
# Student-t log density's absolute 1e-8, so the sum over n rows is held to n x
# 1e-8. Measured: about 1e-10 at n = 300.
_PROFILE_ATOL_PER_ROW = 1e-8

# Values written into padded rows' ranks, which the mask must ignore.
_PADDING_JUNK = 7.5

# Interior points for strictly positive densities, and copula coordinates deep
# in the tails where the log density must stay finite.
_INTERIOR_LOW = 0.01
_INTERIOR_HIGH = 0.99
_COPULA_TAILS = (1e-12, 1.0 - 1e-12)

# Working memory, measured at d = 2 on compiled code only: nothing at these
# sizes is allocated or run. The CDFs are measured at fewer queries, one query
# tile of ``_Blocks.CDF_QUERY`` points against sixteen.
_FEW_QUERIES = 2**10
_MANY_QUERIES = 2**14
_FEW_CDF_QUERIES = 2**6
_MANY_CDF_QUERIES = 2**10

# Tolerances: the Student-t cdf and copula_cdf within an absolute 1e-4 of the
# reference for 2 <= d <= 20, and the integration's stopping rule holds the
# error estimate to the same number. Against the closed form the whole
# tolerance belongs to the library. Against scipy it also covers the
# reference's own error, see _SCIPY_REFERENCE_ERROR.
_CDF_ATOL = 1e-4

# The CDF cases, as (name, d, dependence, nu): the correlation matrix is
# ``_dependence_matrix(d, dependence)``, so a negative dependence alternates the
# variables' signs, and nu is an integer, as the closed form needs. They cover d
# in {2, 3, 5, 10, 20}, correlations of 0.5 and 0.95 in size and nu in {2, 4,
# 10, 50}, the range the lattice is sized for. Each is a case of the
# special-function tests' grid, where the reference's error was measured. A
# scipy reference at d = 20 costs about five seconds a case, so d = 20 has two
# cases only.
_CDF_CASES = (
    ("d2_positive_0_95_df2", 2, 0.95, 2),
    ("d2_negative_0_95_df10", 2, -0.95, 10),
    ("d3_positive_0_5_df50", 3, 0.5, 50),
    ("d5_alternating_0_95_df4", 5, -0.95, 4),
    ("d10_positive_0_95_df2", 10, 0.95, 2),
    ("d20_positive_0_5_df10", 20, 0.5, 10),
    ("d20_alternating_0_95_df2", 20, -0.95, 2),
)

# Each case's three query points, on the copula scale: every variable at its
# median (an orthant probability), a ramp from 0.6 to 0.99 across the
# variables, and every variable at 0.9.
_CDF_MEDIAN = 0.5
_CDF_RAMP = (0.6, 0.99)
_CDF_UPPER = 0.9

# scipy's maxpts by dimension and its seed, the special-function tests' values.
# scipy.stats.multivariate_t.cdf has no abseps argument, so the lattice size is
# its one accuracy setting, and the seed makes the reference repeatable.
_CDF_REFERENCE_MAXPTS = {3: 400_000, 5: 400_000, 10: 1_000_000, 20: 2_000_000}
_CDF_REFERENCE_SEED = 0

# What each reference can be wrong by. scipy integrates over a randomized
# lattice too: at these sizes its own error estimate (three standard errors) is
# at most about 4e-5 on the special-function tests' grid, and on the cases here
# seeds 0, 1 and 2 agree within 1.1e-5. The closed form is exact; its allowance
# covers the rounding of the t quantiles on both sides and of the joint CDF's
# marginal round trip (see ``_cdf_reference``), each far below it.
_CLOSED_FORM_DIM = 2
_SCIPY_REFERENCE_ERROR = 4e-5
_CLOSED_FORM_REFERENCE_ERROR = 1e-7

# The error estimate is three standard errors, with the standard error itself
# estimated from a few lattice shifts. Such a bound misses the true value for
# a few points in a hundred by chance (a Student-t ratio beyond 3), and the
# checks below run on dozens of fixed points, so a check against one bound
# would fail for a correct integrator. The reference must instead lie within
# twice the estimate (six estimated standard errors, which chance exceeds for
# under one point in a thousand at eight shifts or more), plus the reference's
# own error. The estimate is separately held to _CDF_ATOL, so this still ties
# the size of the estimate to the error it reports.
_ERROR_BOUND_FACTOR = 2.0

# The edge cases' model, as (d, dependence, nu). The base class's kernel and
# copula_cdf integrate the same limits over the same lattice; they differ only
# in the rounding of a logit computed here against one computed by the library.
_EDGE_CASE = (2, 0.95, 2)
_KERNEL_ATOL = 1e-12

# Above d = 20 the result is returned and repeatable, and its accuracy is
# best-effort, so the d = 25 checks don't compare it with anything.
_BEST_EFFORT_CASE = (25, 0.5, 4)

# A point alone against the same point in a batch: the batch is one query tile
# and part of another, and the rows compared are the first, the first of the
# second tile and the last, at d = 5.
_BATCH_CASE = (5, -0.95, 4)
_BATCH_QUERIES = _Blocks.CDF_QUERY.value + 6
_ALONE_ROWS = (0, _Blocks.CDF_QUERY.value, _BATCH_QUERIES - 1)

# Sampling. The support check draws enough to reach into the tails. The tau
# check uses the sizes the tolerance is stated for: tau within 0.03 at 10,000
# draws. KS of each margin is rejected below a p-value of 1e-3, at fixed seeds.
_SUPPORT_DRAWS = 10_000
_TAU_DRAWS = 10_000
_TAU_ATOL = 0.03
_KS_DRAWS = 10_000
_KS_MIN_PVALUE = 1e-3

# Tail dependence of a d = 2 t copula with nu = 2 and rho = 0.5: the closed
# form lambda = 2 t_{nu+1}(-sqrt((nu + 1)(1 - rho) / (1 + rho))) = 0.391 is the
# limit as q -> 1 of P(U_2 > q | U_1 > q). At q = 0.99 the Dunnett-Sobel
# reference gives 0.395, a bias of 0.004. Pooling both tails of 100,000 draws
# leaves a standard error of sqrt(0.39 * 0.61 / 2,000) = 0.011, so 0.05 is
# four standard errors plus the bias.
_TAIL_DF = 2.0
_TAIL_RHO = 0.5
_TAIL_DRAWS = 100_000
_TAIL_QUANTILE = 0.99
_TAIL_ATOL = 0.05

# Marginal coefficients of a jitted or batched fit agree with the eager single
# fit to within 1e-7 of the largest coefficient.
_COEFFICIENT_RELATIVE_TOLERANCE = 1e-7

_COPULA_PARAMETERS = ("correlation", "cholesky", "df", "projected", "variable_ids")
_STATIC_FIELDS = ("dim", "family", "estimator", "df_method")

_FLOAT64 = jnp.float64

_UNBOUNDED = MetalogParameters(
    boundedness=MetalogBoundedness.UNBOUNDED,
    method=MetalogFitMethod.Feasible,
    lower_bound=0.0,
    upper_bound=0.0,
    num_terms=5,
)

_JIT_FIT = checkify.checkify(jax.jit(fit_copula, static_argnames=("family",)))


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


def _dependence_matrix(dim, dependence):
    """A correlation matrix with one pairwise strength and alternating signs.

    For rho >= 0 every pair has correlation rho. For rho < 0 the signs
    alternate, so neighbouring columns have correlation rho and columns two
    apart |rho|: an equicorrelation of -0.6 isn't positive definite at d = 4.

    Args:
        dim: The number of columns d.
        dependence: The correlation rho of columns 0 and 1.

    Returns:
        np.ndarray: The (d, d) correlation matrix.
    """
    signs = np.where(np.arange(dim) % 2 == 0, 1.0, np.sign(dependence) or 1.0)
    matrix = abs(dependence) * np.outer(signs, signs)
    np.fill_diagonal(matrix, 1.0)
    return matrix


def _t_copula_uniforms(correlation, df, num_rows, seed=_DATA_SEED):
    """Draws of the t copula with the given correlation and nu, by scipy.

    Args:
        correlation: The (d, d) correlation matrix.
        df: The degrees of freedom nu.
        num_rows: The number of draws n.
        seed: The NumPy seed.

    Returns:
        np.ndarray: The (n, d) uniforms t_nu(X_j) of X ~ multivariate t.
    """
    draws = stats.multivariate_t(shape=correlation, df=df).rvs(
        num_rows, random_state=np.random.default_rng(seed)
    )
    return stats.t.cdf(draws, df)


def _values(marginals, u):
    """Each column's marginal quantile at the copula points.

    Args:
        marginals: The marginals, one per column.
        u: The (m, d) copula points.

    Returns:
        np.ndarray: The (m, d) values.
    """
    return np.column_stack(
        [
            np.asarray(marginal.ppf(jnp.asarray(u[:, column])))
            for column, marginal in enumerate(marginals)
        ]
    )


def _data(dim, dependence, num_rows=_NUM_ROWS):
    """Draw t copula data and map it onto the shared marginals' scales.

    Args:
        dim: The number of columns d.
        dependence: The dependence passed to ``_dependence_matrix``.
        num_rows: The number of rows n.

    Returns:
        np.ndarray: The (n, d) data, inside every marginal's support.
    """
    u = _t_copula_uniforms(_dependence_matrix(dim, dependence), _TRUE_DF, num_rows)
    return _values(_marginals()[:dim], u)


@functools.cache
def _model(dim, dependence, df):
    """The Student-t model of ``_data`` with the shared marginals supplied.

    Args:
        dim: The number of columns d.
        dependence: The dependence of the data.
        df: A fixed nu, or None to profile it.

    Returns:
        StudentTMetalogCopula: The fitted model.
    """
    return fit_copula(
        _data(dim, dependence),
        list(_marginals()[:dim]),
        _IDS[:dim],
        family=_STUDENT_T,
        df=df,
    )


def _implied_correlation(data):
    """Compute rho = sin(pi tau_b / 2) of every pair, with scipy's tau-b.

    Args:
        data: The (n, d) data.

    Returns:
        np.ndarray: The (d, d) matrix, with a unit diagonal.
    """
    dim = data.shape[1]
    rho = np.eye(dim)
    for j, k in itertools.combinations(range(dim), 2):
        tau = stats.kendalltau(data[:, j], data[:, k], variant="b").statistic
        rho[j, k] = rho[k, j] = np.sin(np.pi * tau / 2.0)
    return rho


def _copula_log_density(u, correlation, df):
    """The t copula log density: multivariate t over its t marginals.

    Args:
        u: The (m, d) copula points.
        correlation: The (d, d) correlation matrix.
        df: The degrees of freedom nu.

    Returns:
        np.ndarray: The (m,) log densities.
    """
    q = stats.t.ppf(u, df)
    joint = stats.multivariate_t(shape=correlation, df=df).logpdf(q)
    return np.atleast_1d(joint) - stats.t.logpdf(q, df).sum(axis=-1)


def _profile_log_likelihood(data, correlation):
    """The profile log likelihood of every grid nu, evaluated cell by cell.

    The pseudo-observations are R / (n + 1) with average ranks R, and each
    cell's t quantile is computed on its own.

    Args:
        data: The (n, d) data.
        correlation: The (d, d) correlation matrix held fixed.

    Returns:
        np.ndarray: The log likelihood at each value of ``_DfGrid.VALUES``.
    """
    u = stats.rankdata(data, axis=0) / (data.shape[0] + 1)
    return np.array(
        [_copula_log_density(u, correlation, df).sum() for df in _DfGrid.VALUES.value]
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


def _inputs(model, method, u):
    """The points an evaluator takes: u itself, or its values for x methods.

    Args:
        model: The model.
        method: The evaluator's name.
        u: The (m, d) copula points.

    Returns:
        np.ndarray: The (m, d) inputs.
    """
    return u if method.startswith("copula_") else _values(model.marginals, u)


def _expected(model, method, points):
    """The scipy reference of a density at its own inputs.

    The joint methods compose the reference copula at u_j = F_j(x_j), each
    marginal's CDF, and add the marginal log densities. A metalog's ``logpdf``
    takes the probability, so log f_j(x_j) is ``logpdf(u_j)``.

    Args:
        model: The model, for its marginals, correlation and nu.
        method: The evaluator's name.
        points: The (m, d) inputs the evaluator takes.

    Returns:
        np.ndarray: The (m,) reference values.
    """
    if method.startswith("copula_"):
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
    log_density = (
        _copula_log_density(u, np.asarray(model.correlation), float(model.df))
        + marginal_log_density
    )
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


@functools.cache
def _cdf_model(dim, dependence, df):
    """A Student-t model built from a correlation matrix, for the CDF tests.

    Args:
        dim: The number of columns d.
        dependence: The dependence passed to ``_dependence_matrix``.
        df: The degrees of freedom nu.

    Returns:
        StudentTMetalogCopula: The model, with the four shared marginals
        repeated across its columns.
    """
    marginals = _marginals()
    return StudentTMetalogCopula.from_correlation(
        correlation=_dependence_matrix(dim, dependence),
        df=float(df),
        df_method=DegreesOfFreedomMethod.FIXED,
        projected=False,
        marginals=[marginals[column % len(marginals)] for column in range(dim)],
        variable_ids=tuple(range(dim)),
    )


def _cdf_uniforms(dim):
    """The three copula-scale query points of a CDF case.

    Args:
        dim: The number of columns d.

    Returns:
        np.ndarray: The (3, d) points: the median, ramp and upper uniforms.
    """
    return np.stack(
        [
            np.full(dim, _CDF_MEDIAN),
            np.linspace(*_CDF_RAMP, dim),
            np.full(dim, _CDF_UPPER),
        ]
    )


@functools.cache
def _cdf_reference(dim, dependence, df):
    """The reference t copula CDF at a case's query points, computed once.

    The copula CDF at u is the multivariate t CDF at b_j = t_nu^{-1}(u_j):
    Dunnett & Sobel's closed form at d = 2, scipy on a raised lattice above it.
    The joint CDF at x_j = F_j^{-1}(u_j) has the same reference, since
    F_j(x_j) = u_j to the marginal round trip, within 1e-12 and so far below
    the tolerance; that keeps scipy to one run a case.

    Args:
        dim: The number of columns d.
        dependence: The dependence passed to ``_dependence_matrix``.
        df: The degrees of freedom nu, an integer.

    Returns:
        np.ndarray: The (3,) reference CDF values.
    """
    upper = stats.t.ppf(_cdf_uniforms(dim), df)
    if dim == _CLOSED_FORM_DIM:
        return reference.dunnett_sobel_cdf(upper, dependence, df)
    return stats.multivariate_t.cdf(
        upper,
        shape=_dependence_matrix(dim, dependence),
        df=df,
        maxpts=_CDF_REFERENCE_MAXPTS[dim],
        random_state=_CDF_REFERENCE_SEED,
    )


def _cdf_reference_error(dim):
    """What a case's reference can be wrong by.

    Args:
        dim: The number of columns d.

    Returns:
        float: The closed form's allowance at d = 2, scipy's above it.
    """
    if dim == _CLOSED_FORM_DIM:
        return _CLOSED_FORM_REFERENCE_ERROR
    return _SCIPY_REFERENCE_ERROR


def _evaluate_with_error(model, method, points):
    """Call a CDF that returns its error estimate, by name.

    Args:
        model: The model.
        method: ``cdf_with_error`` or ``copula_cdf_with_error``.
        points: The (..., d) inputs.

    Returns:
        tuple[np.ndarray, np.ndarray]: The (...) probabilities and their
        error estimates.
    """
    p, error = getattr(model, method)(jnp.asarray(points))
    return np.asarray(p), np.asarray(error)


@functools.cache
def _cdf_probability(dim, dependence, df, method):
    """A case's ``cdf`` or ``copula_cdf`` at its query points, computed once.

    Args:
        dim: The number of columns d.
        dependence: The dependence passed to ``_dependence_matrix``.
        df: The degrees of freedom nu.
        method: ``cdf`` or ``copula_cdf``.

    Returns:
        np.ndarray: The (3,) probabilities.
    """
    model = _cdf_model(dim, dependence, df)
    return _evaluate(model, method, _inputs(model, method, _cdf_uniforms(dim)))


@functools.cache
def _cdf_with_error(dim, dependence, df, method):
    """A case's probabilities and error estimates, computed once.

    Args:
        dim: The number of columns d.
        dependence: The dependence passed to ``_dependence_matrix``.
        df: The degrees of freedom nu.
        method: ``cdf_with_error`` or ``copula_cdf_with_error``.

    Returns:
        tuple[np.ndarray, np.ndarray]: The (3,) probabilities and their
        error estimates.
    """
    model = _cdf_model(dim, dependence, df)
    points = _inputs(model, method, _cdf_uniforms(dim))
    return _evaluate_with_error(model, method, points)


def _cdf_cases(methods):
    """Every CDF case with each of the given methods, as named parameters.

    Args:
        methods: The CDF methods' names.

    Returns:
        list[tuple]: (name, dim, dependence, df, method) named parameters.
    """
    return [
        (f"{name}_{method}", dim, dependence, df, method)
        for (name, dim, dependence, df), method in itertools.product(
            _CDF_CASES, methods
        )
    ]


def _jax_params(size, seed=_SAMPLE_SEED):
    """jax.random sampling parameters.

    Args:
        size: The number of draws.
        seed: The seed.

    Returns:
        MetalogRandomVariableParameters: The parameters.
    """
    return MetalogRandomVariableParameters(
        prng_params=JaxUniformDistributionParameters(seed=seed), size=size
    )


def _assert_copula_parameters_identical(actual, expected):
    """Assert the Student-t parameters and static fields are identical.

    Args:
        actual: The model under test.
        expected: The reference model.
    """
    for name in _COPULA_PARAMETERS:
        np.testing.assert_array_equal(
            getattr(actual, name), getattr(expected, name), err_msg=name
        )
    for name in _STATIC_FIELDS:
        np.testing.assert_equal(getattr(actual, name), getattr(expected, name))


def _assert_coefficients_match(actual_marginals, expected_marginals):
    """Assert each marginal's coefficients within the Feasible solver tolerance.

    Args:
        actual_marginals: The marginals under test.
        expected_marginals: The reference marginals, in the same order.
    """
    for actual, expected in zip(actual_marginals, expected_marginals, strict=True):
        scale = float(jnp.max(jnp.abs(expected.a)))
        np.testing.assert_allclose(
            actual.a, expected.a, rtol=0, atol=_COEFFICIENT_RELATIVE_TOLERANCE * scale
        )


def _reference_cases():
    """Every d, dependence and nu setting, each with every density.

    Returns:
        list[tuple]: (name, dim, dependence, df, method) named parameters.
    """
    return [
        (
            f"d{dim}_{dependence_name}_{'profiled' if df is None else 'fixed'}_"
            f"{method}",
            dim,
            dependence,
            df,
            method,
        )
        for dim, (dependence_name, dependence), df, method in itertools.product(
            _DIMS, _DEPENDENCE, (_FIXED_DF, None), _DENSITIES
        )
    ]


class StudentTModelTest(parameterized.TestCase):
    """The fitted model's class, family, estimator and nu settings."""

    @parameterized.named_parameters(
        ("fixed", _FIXED_DF, DegreesOfFreedomMethod.FIXED),
        ("profiled", None, DegreesOfFreedomMethod.PROFILE_LIKELIHOOD),
    )
    def test_model_records_its_family_estimator_and_df_method(self, df, df_method):
        """A Student-t fit stores its family, KENDALL_TAU_B and how nu was set."""
        model = _model(2, 0.8, df)
        self.assertIsInstance(model, StudentTMetalogCopula)
        self.assertEqual(model.family, _STUDENT_T)
        self.assertEqual(model.estimator, DependenceEstimator.KENDALL_TAU_B)
        self.assertEqual(model.df_method, df_method)
        self.assertEqual(model.dim, 2)
        np.testing.assert_array_equal(model.variable_ids, _IDS[:2])

    def test_fixed_df_is_stored_as_given(self):
        """A given df is used unchanged: nu = 4 and df_method FIXED."""
        model = _model(4, -0.6, _FIXED_DF)
        self.assertEqual(model.df.shape, ())
        self.assertEqual(model.df.dtype, _FLOAT64)
        self.assertEqual(float(model.df), _FIXED_DF)

    def test_profiled_df_is_a_grid_value(self):
        """Without df, nu is one of the documented candidates."""
        self.assertIn(float(_model(4, -0.6, None).df), _DfGrid.VALUES.value)

    def test_cholesky_is_the_lower_factor_of_the_correlation(self):
        """The cached factor is lower triangular and reproduces the correlation."""
        model = _model(4, -0.6, _FIXED_DF)
        cholesky = np.asarray(model.cholesky)
        np.testing.assert_array_equal(cholesky, np.tril(cholesky))
        np.testing.assert_allclose(
            cholesky, np.linalg.cholesky(model.correlation), atol=_CHOLESKY_ATOL
        )


class CorrelationTest(parameterized.TestCase):
    """rho = sin(pi tau_b / 2), and Higham's repair when it isn't PD."""

    @parameterized.named_parameters(("tie_free", False), ("tied", True))
    def test_correlation_is_the_sine_of_tau_b(self, ties):
        """A positive-definite estimate is stored unchanged, not projected."""
        u = _t_copula_uniforms(_dependence_matrix(4, -0.6), _TRUE_DF, _NUM_ROWS)
        data = stats.norm.ppf(u)
        if ties:
            # Rounding to the nearest 1/2 leaves about a dozen values a column
            data = np.round(data * 2.0) / 2.0
        supplied = _marginals()[1]
        model = fit_copula(data, supplied, _IDS, family=_STUDENT_T, df=_FIXED_DF)
        expected = _implied_correlation(data)
        self.assertGreater(np.linalg.eigvalsh(expected).min(), _Floors.EIGENVALUE.value)
        self.assertFalse(bool(model.projected))
        np.testing.assert_allclose(model.correlation, expected, atol=_RHO_ATOL)

    def test_non_positive_definite_estimate_is_repaired_as_higham(self):
        """An indefinite estimate is projected and floored, as the reference does."""
        data = _NOT_POSITIVE_DEFINITE
        implied = _implied_correlation(data)
        self.assertLess(np.linalg.eigvalsh(implied).min(), 0.0)
        supplied = _marginals()[1]
        model = fit_copula(data, supplied, _IDS, family=_STUDENT_T, df=_FIXED_DF)
        projected = reference.higham_nearest_correlation(
            implied, iterations=_Higham.ITERATIONS.value
        )
        expected = reference.floor_eigenvalues(projected, _Floors.EIGENVALUE.value)
        self.assertTrue(bool(model.projected))
        np.testing.assert_allclose(model.correlation, expected, atol=_HIGHAM_ATOL)
        correlation = np.asarray(model.correlation)
        np.testing.assert_array_equal(correlation, correlation.T)
        np.testing.assert_array_equal(np.diag(correlation), 1.0)
        # The repaired matrix's smallest eigenvalue is near the 1e-10 floor, so
        # its last Cholesky pivot is ill-conditioned: the factor is checked by
        # the product it must reproduce, which Cholesky gives to rounding.
        cholesky = np.asarray(model.cholesky)
        np.testing.assert_array_equal(cholesky, np.tril(cholesky))
        np.testing.assert_allclose(
            cholesky @ cholesky.T, correlation, atol=_CHOLESKY_ATOL
        )


class CorrelationEstimateTest(parameterized.TestCase):
    """The estimate's functions directly: rho, the floor check and the repair.

    fit_copula and loads both go through these, so they are held to the
    reference here without a fit.
    """

    @staticmethod
    def _tau(data):
        """Exact tau_b of data padded past their rows, as a fit computes it.

        Args:
            data: The (n, d) data.

        Returns:
            jax.Array: The (d, d) tau_b matrix.
        """
        num_rows = data.shape[0]
        padded, _ = pad_rows(data, 2 * padded_row_count(num_rows))
        return kendall_tau_b(padded, num_rows)

    @staticmethod
    def _repaired_reference(rho):
        """The NumPy reference repair: 100 Higham steps, then the floor.

        The reference's ``tolerance`` of 0 stops only when an iterate repeats
        exactly, so it runs the same ``_Higham.ITERATIONS`` steps as the library.

        Args:
            rho: The (d, d) matrix to repair.

        Returns:
            np.ndarray: The (d, d) repaired matrix.
        """
        projected = reference.higham_nearest_correlation(
            rho, iterations=_Higham.ITERATIONS.value, tolerance=0.0
        )
        return reference.floor_eigenvalues(projected, _Floors.EIGENVALUE.value)

    @parameterized.named_parameters(("tie_free", False), ("tied", True))
    def test_rho_is_the_sine_of_scipy_tau_b(self, ties):
        """The sine of pi tau_b / 2 agrees with scipy's tau-b, ties included."""
        u = _t_copula_uniforms(_dependence_matrix(4, -0.6), _TRUE_DF, _NUM_ROWS)
        data = stats.norm.ppf(u)
        if ties:
            data = np.round(data * 2.0) / 2.0
        rho = _correlation_from_tau(self._tau(data))
        np.testing.assert_allclose(rho, _implied_correlation(data), atol=_RHO_ATOL)
        np.testing.assert_array_equal(np.diag(rho), 1.0)

    def test_positive_definite_estimate_is_left_alone(self):
        """A valid rho is returned bit for bit, with projected False."""
        u = _t_copula_uniforms(_dependence_matrix(4, 0.8), _TRUE_DF, _NUM_ROWS)
        tau = self._tau(stats.norm.ppf(u))
        correlation, projected = _estimate_correlation(tau)
        self.assertFalse(bool(projected))
        np.testing.assert_array_equal(correlation, _correlation_from_tau(tau))

    def test_non_positive_definite_data_are_repaired_as_the_reference(self):
        """Data whose rho is indefinite give the reference's repaired matrix."""
        rho = _implied_correlation(_NOT_POSITIVE_DEFINITE)
        self.assertLess(np.linalg.eigvalsh(rho).min(), 0.0)
        correlation, projected = _estimate_correlation(
            self._tau(_NOT_POSITIVE_DEFINITE)
        )
        self.assertTrue(bool(projected))
        np.testing.assert_allclose(
            correlation, self._repaired_reference(rho), atol=_HIGHAM_ATOL
        )

    @parameterized.named_parameters(*_REPAIRED_RHO.items())
    def test_repaired_matrix_matches_the_reference_and_passes_the_check(self, rho):
        """Every repaired matrix is the reference's, and passes the floor check."""
        tau = 2.0 / np.pi * np.arcsin(rho)
        correlation, projected = _estimate_correlation(tau)
        self.assertTrue(bool(projected))
        np.testing.assert_allclose(
            correlation, self._repaired_reference(rho), atol=_HIGHAM_ATOL
        )
        correlation = np.asarray(correlation)
        np.testing.assert_array_equal(correlation, correlation.T)
        np.testing.assert_array_equal(np.diag(correlation), 1.0)
        self.assertTrue(bool(_is_valid_correlation(correlation)))

    def test_floor_check_accepts_a_positive_definite_correlation(self):
        """A symmetric, unit-diagonal matrix well above the floor passes."""
        self.assertTrue(bool(_is_valid_correlation(_dependence_matrix(4, 0.8))))

    @parameterized.named_parameters(
        ("below_floor", [[1.0, _BELOW_FLOOR_RHO], [_BELOW_FLOOR_RHO, 1.0]]),
        ("indefinite", _REPAIRED_RHO["indefinite"]),
        ("not_symmetric", [[1.0, 0.5], [0.4, 1.0]]),
        ("not_unit_diagonal", [[2.0, 0.5], [0.5, 1.0]]),
        ("nan", [[1.0, np.nan], [np.nan, 1.0]]),
    )
    def test_floor_check_rejects(self, matrix):
        """A matrix that isn't a correlation matrix above the floor fails."""
        self.assertFalse(bool(_is_valid_correlation(jnp.asarray(matrix))))

    def test_estimate_under_jit_is_identical(self):
        """Jitted, the estimate gives the eager values bit for bit."""
        tau = self._tau(_NOT_POSITIVE_DEFINITE)
        eager = _estimate_correlation(tau)
        jitted = jax.jit(_estimate_correlation)(tau)
        for expected, actual in zip(eager, jitted, strict=True):
            np.testing.assert_array_equal(actual, expected)

    def test_estimate_under_vmap_selects_each_branch(self):
        """Batched, a valid and a repaired estimate equal their single runs bit for bit."""
        u = _t_copula_uniforms(_dependence_matrix(4, 0.8), _TRUE_DF, _NUM_ROWS)
        taus = jnp.stack(
            [self._tau(stats.norm.ppf(u)), self._tau(_NOT_POSITIVE_DEFINITE)]
        )
        correlations, projected = jax.vmap(_estimate_correlation)(taus)
        np.testing.assert_array_equal(projected, [False, True])
        for tau, correlation in zip(taus, correlations, strict=True):
            np.testing.assert_array_equal(correlation, _estimate_correlation(tau)[0])


class ProfileLikelihoodTest(parameterized.TestCase):
    """nu by profile likelihood over the grid recovers a known nu."""

    @classmethod
    def setUpClass(cls):
        """Fit 5,000 rows of a nu = 5 t copula with nu profiled."""
        super().setUpClass()
        u = _t_copula_uniforms(_RECOVERY_CORRELATION, _TRUE_DF, _RECOVERY_ROWS)
        cls.data = stats.norm.ppf(u)
        supplied = _marginals()[1]
        cls.model = fit_copula(cls.data, supplied, _IDS[:3], family=_STUDENT_T)

    def test_profile_likelihood_recovers_nu(self):
        """nu-hat lies on the grid next to the true nu = 5."""
        self.assertEqual(
            self.model.df_method, DegreesOfFreedomMethod.PROFILE_LIKELIHOOD
        )
        low, high = _RECOVERY_DF_RANGE
        self.assertBetween(float(self.model.df), low, high)

    def test_chosen_nu_is_the_per_cell_argmax(self):
        """A per-cell evaluation of the same grid chooses the same nu."""
        likelihood = _profile_log_likelihood(
            self.data, np.asarray(self.model.correlation)
        )
        expected = _DfGrid.VALUES.value[int(np.argmax(likelihood))]
        self.assertEqual(float(self.model.df), expected)


class DfProfileTest(parameterized.TestCase):
    """The profile likelihood function directly, without a fit."""

    @staticmethod
    def _inputs(data, num_padded_rows=None):
        """Padded average ranks and the implied correlation of data.

        Args:
            data: The (n, d) data.
            num_padded_rows: The padded row count, or None for the fit's.

        Returns:
            tuple: The (n_pad, d) ranks and the (d, d) correlation.
        """
        num_rows = data.shape[0]
        padded, _ = pad_rows(data, num_padded_rows or padded_row_count(num_rows))
        correlation, _ = _estimate_correlation(kendall_tau_b(padded, num_rows))
        return average_ranks(padded, num_rows), correlation

    @parameterized.named_parameters(("tie_free", False), ("tied", True))
    def test_profile_matches_the_per_cell_reference(self, ties):
        """Every grid value matches scipy cell by cell, with the same argmax."""
        u = _t_copula_uniforms(_dependence_matrix(4, -0.6), _TRUE_DF, _NUM_ROWS)
        data = stats.norm.ppf(u)
        if ties:
            data = np.round(data * 2.0) / 2.0
        ranks, correlation = self._inputs(data)
        df, profile = _profile_df(ranks, _NUM_ROWS, correlation)
        expected = _profile_log_likelihood(data, np.asarray(correlation))
        np.testing.assert_allclose(
            profile, expected, atol=_NUM_ROWS * _PROFILE_ATOL_PER_ROW, rtol=0.0
        )
        self.assertEqual(float(df), _DfGrid.VALUES.value[int(np.argmax(expected))])

    def test_profile_recovers_a_known_nu(self):
        """At 5,000 rows of a nu = 5 t copula, nu-hat is 5 or a neighbour."""
        u = _t_copula_uniforms(_RECOVERY_CORRELATION, _TRUE_DF, _RECOVERY_ROWS)
        ranks, correlation = self._inputs(stats.norm.ppf(u))
        df, _ = _profile_df(ranks, _RECOVERY_ROWS, correlation)
        low, high = _RECOVERY_DF_RANGE
        self.assertBetween(float(df), low, high)

    def test_padded_rows_contribute_nothing(self):
        """Junk in padded rows, or more padding, leaves the profile unchanged."""
        data = _data(3, 0.8)
        ranks, correlation = self._inputs(data)
        expected = _df_profile(ranks, _NUM_ROWS, correlation)
        junk = ranks.at[_NUM_ROWS:].set(_PADDING_JUNK)
        np.testing.assert_array_equal(
            _df_profile(junk, _NUM_ROWS, correlation), expected
        )
        wider, _ = self._inputs(data, 2 * ranks.shape[0])
        np.testing.assert_allclose(
            _df_profile(wider, _NUM_ROWS, correlation),
            expected,
            atol=_NUM_ROWS * _PROFILE_ATOL_PER_ROW,
            rtol=0.0,
        )

    def test_jit_chooses_the_eager_nu(self):
        """Jitted with a traced row count, nu-hat is the eager one exactly.

        The profile values are held to the reference tolerance, not bit for
        bit: XLA fuses the jitted sums differently from eager dispatch.
        """
        ranks, correlation = self._inputs(_data(3, 0.8))
        df, profile = _profile_df(ranks, _NUM_ROWS, correlation)
        jitted_df, jitted_profile = jax.jit(_profile_df)(ranks, _NUM_ROWS, correlation)
        np.testing.assert_array_equal(jitted_df, df)
        np.testing.assert_allclose(
            jitted_profile, profile, atol=_NUM_ROWS * _PROFILE_ATOL_PER_ROW, rtol=0.0
        )

    def test_vmap_over_datasets_matches_each_dataset(self):
        """Batched over datasets of different n, each result is its own run's."""
        datasets = (_data(3, 0.8), _data(3, -0.6, num_rows=_NUM_ROWS - 50))
        num_padded_rows = padded_row_count(_NUM_ROWS)
        inputs = [self._inputs(data, num_padded_rows) for data in datasets]
        ranks = jnp.stack([rank for rank, _ in inputs])
        correlations = jnp.stack([correlation for _, correlation in inputs])
        num_rows = jnp.array([data.shape[0] for data in datasets])
        dfs, profiles = jax.vmap(_profile_df)(ranks, num_rows, correlations)
        for index, data in enumerate(datasets):
            df, profile = _profile_df(ranks[index], data.shape[0], correlations[index])
            np.testing.assert_allclose(
                profiles[index],
                profile,
                atol=_NUM_ROWS * _PROFILE_ATOL_PER_ROW,
                rtol=0.0,
            )
            np.testing.assert_array_equal(dfs[index], df)


class ReferenceTest(parameterized.TestCase):
    """Densities against scipy.stats.multivariate_t with t marginals."""

    @parameterized.named_parameters(*_reference_cases())
    def test_matches_reference(self, dim, dependence, df, method):
        """The evaluator matches the reference within its tolerance."""
        model = _model(dim, dependence, df)
        points = _inputs(model, method, _copula_points(_NUM_POINTS, dim))
        np.testing.assert_allclose(
            _evaluate(model, method, points),
            _expected(model, method, points),
            **_TOLERANCES[method],
        )


class SupportTest(parameterized.TestCase):
    """Densities are positive inside the support, zero outside."""

    @classmethod
    def setUpClass(cls):
        """Fit the d = 4 model, with all four boundedness types."""
        super().setUpClass()
        cls.model = _model(4, -0.6, _FIXED_DF)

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
        x = _values(self.model.marginals, _copula_points(_NUM_POINTS, 4))
        x[::2, column] = value
        log_density = _evaluate(self.model, "logpdf", x)
        density = _evaluate(self.model, "pdf", x)
        np.testing.assert_array_equal(log_density[::2], -np.inf)
        np.testing.assert_array_equal(density[::2], 0.0)
        self.assertTrue(np.all(np.isfinite(log_density[1::2])))


class WorkingMemoryTest(parameterized.TestCase):
    """No evaluator's working memory grows with the queries.

    Measured as the empirical beta's is: the evaluation is compiled on
    ``jax.ShapeDtypeStruct`` queries and ``memory_analysis().temp_size_in_bytes``
    is read; nothing is allocated or run. The Student-t model holds no rows, so
    a fitted model serves at every size.
    """

    def _temp_bytes(self, method, num_queries):
        """The compiled evaluation's temporary memory, in bytes.

        Args:
            method: The evaluator's name.
            num_queries: The number of query points.

        Returns:
            int: ``temp_size_in_bytes`` of the compiled evaluation.
        """

        def evaluate(model, points):
            return getattr(model, method)(points)

        model = _model(2, 0.8, _FIXED_DF)
        points = jax.ShapeDtypeStruct((num_queries, 2), _FLOAT64)
        compiled = jax.jit(checkify.checkify(evaluate)).lower(model, points).compile()
        temp_bytes = getattr(compiled.memory_analysis(), "temp_size_in_bytes", None)
        if temp_bytes is None:
            self.skipTest(
                f"the {jax.default_backend()} backend doesn't report the compiled "
                "code's temporary memory"
            )
        return temp_bytes

    @parameterized.named_parameters(*((method, method) for method in _LOG_DENSITIES))
    def test_density_memory_is_the_same_at_more_queries(self, method):
        """2**10 and 2**14 query points need the same memory."""
        self.assertEqual(
            self._temp_bytes(method, _MANY_QUERIES),
            self._temp_bytes(method, _FEW_QUERIES),
        )

    @parameterized.named_parameters(*((method, method) for method in _CDFS))
    def test_cdf_memory_is_the_same_at_more_queries(self, method):
        """2**6 and 2**10 query points need the same memory."""
        self.assertEqual(
            self._temp_bytes(method, _MANY_CDF_QUERIES),
            self._temp_bytes(method, _FEW_CDF_QUERIES),
        )


class SamplingTest(parameterized.TestCase):
    """Samples stay in every support, follow their marginals, and keep tau."""

    @classmethod
    def setUpClass(cls):
        """Fit the d = 4 model, with all four boundedness types."""
        super().setUpClass()
        cls.model = _model(4, -0.6, _FIXED_DF)

    def test_rvs_are_finite_and_inside_every_support(self):
        """10,000 draws of d = 4: shape (size, 4), finite, inside each support.

        The supports are checked closed: near a nonzero bound such as 1 a value
        can round onto the bound, and the safe-range clamp keeps every value
        finite.
        """
        samples = np.asarray(self.model.rvs(_jax_params(_SUPPORT_DRAWS)))
        self.assertEqual(samples.shape, (_SUPPORT_DRAWS, 4))
        self.assertTrue(np.all(np.isfinite(samples)))
        for column, (lower, upper) in enumerate(_SUPPORTS):
            with self.subTest(column=column):
                self.assertTrue(np.all(samples[:, column] >= lower))
                self.assertTrue(np.all(samples[:, column] <= upper))

    def test_copula_rvs_are_uniforms_inside_the_unit_cube(self):
        """copula_rvs returns (size, d) values strictly inside (0, 1)."""
        samples = np.asarray(self.model.copula_rvs(_jax_params(_SUPPORT_DRAWS)))
        self.assertEqual(samples.shape, (_SUPPORT_DRAWS, 4))
        self.assertTrue(np.all((samples > 0.0) & (samples < 1.0)))

    def test_rvs_margins_follow_their_marginals(self):
        """KS of each column of 10,000 draws against its marginal's CDF."""
        samples = np.asarray(self.model.rvs(_jax_params(_KS_DRAWS)))
        for column, marginal in enumerate(self.model.marginals):
            with self.subTest(column=column):
                result = stats.kstest(
                    samples[:, column],
                    lambda x, marginal=marginal: np.asarray(
                        marginal.cdf(jnp.asarray(x))
                    ),
                )
                self.assertGreater(result.pvalue, _KS_MIN_PVALUE)

    def test_copula_rvs_tau_is_the_arcsine_of_rho(self):
        """Kendall's tau of each pair is within 0.03 of (2/pi) arcsin rho."""
        samples = np.asarray(self.model.copula_rvs(_jax_params(_TAU_DRAWS)))
        correlation = np.asarray(self.model.correlation)
        for j, k in itertools.combinations(range(4), 2):
            with self.subTest(pair=(j, k)):
                tau = stats.kendalltau(samples[:, j], samples[:, k]).statistic
                expected = 2.0 / np.pi * np.arcsin(correlation[j, k])
                np.testing.assert_allclose(tau, expected, atol=_TAU_ATOL)

    def test_tail_dependence_is_the_closed_form(self):
        """Joint exceedances of q = 0.99 in both tails give lambda."""
        correlation = np.array([[1.0, _TAIL_RHO], [_TAIL_RHO, 1.0]])
        u = _t_copula_uniforms(correlation, _TAIL_DF, _NUM_ROWS)
        model = fit_copula(
            stats.norm.ppf(u), _marginals()[1], _IDS[:2], family=_STUDENT_T, df=_TAIL_DF
        )
        rho = float(model.correlation[0, 1])
        expected = 2.0 * stats.t.cdf(
            -np.sqrt((_TAIL_DF + 1.0) * (1.0 - rho) / (1.0 + rho)), _TAIL_DF + 1.0
        )
        samples = np.asarray(model.copula_rvs(_jax_params(_TAIL_DRAWS)))
        upper = np.all(samples > _TAIL_QUANTILE, axis=1).sum()
        lower = np.all(samples < 1.0 - _TAIL_QUANTILE, axis=1).sum()
        estimate = (upper + lower) / (2.0 * _TAIL_DRAWS * (1.0 - _TAIL_QUANTILE))
        np.testing.assert_allclose(estimate, expected, atol=_TAIL_ATOL)


class StudentTRaisesTest(parameterized.TestCase):
    """The Student-t rows of the Raises table, and the constant-column rule."""

    @classmethod
    def setUpClass(cls):
        """Draw d = 3 data and an unbounded marginal to supply."""
        super().setUpClass()
        cls.data = stats.norm.ppf(
            _t_copula_uniforms(_dependence_matrix(3, 0.8), _TRUE_DF, _NUM_ROWS)
        )
        cls.supplied = _marginals()[1]

    @parameterized.named_parameters(("eager", False), ("jit", True))
    def test_row_stream_id_for_student_t_raises_value_error(self, jit):
        """row_stream_id is for the empirical beta only: ValueError when traced."""
        call = _JIT_FIT if jit else fit_copula
        with self.assertRaises(ValueError):
            call(
                jnp.asarray(self.data),
                self.supplied,
                jnp.asarray(_IDS[:3]),
                family=_STUDENT_T,
                row_stream_id=999,
            )

    @parameterized.named_parameters(("zero", 0.0), ("negative", -2.0))
    def test_non_positive_df_raises_value_error(self, df):
        """A df of zero or below raises ValueError."""
        with self.assertRaises(ValueError):
            fit_copula(self.data, self.supplied, _IDS[:3], family=_STUDENT_T, df=df)

    @parameterized.named_parameters(
        ("fitted_marginal", False),
        ("supplied_marginal", True),
    )
    def test_constant_column_is_rejected_naming_the_column(self, supplied):
        """A constant column raises ValueError naming it, never a NaN rho."""
        data = self.data.copy()
        data[:, 1] = 0.25
        entry = self.supplied if supplied else _UNBOUNDED
        with self.assertRaisesRegex(ValueError, r"column 1\b"):
            fit_copula(
                data, [_UNBOUNDED, entry, _UNBOUNDED], _IDS[:3], family=_STUDENT_T
            )

    @parameterized.named_parameters(
        ("fitted_marginal", False),
        ("supplied_marginal", True),
    )
    def test_constant_column_under_jit_is_a_checkify_error_naming_it(self, supplied):
        """Under a checkified jit a constant column is an error naming it."""
        data = self.data.copy()
        data[:, 1] = 0.25
        entry = self.supplied if supplied else _UNBOUNDED
        error, _ = _JIT_FIT(
            jnp.asarray(data),
            [_UNBOUNDED, entry, _UNBOUNDED],
            jnp.asarray(_IDS[:3]),
            family=_STUDENT_T,
        )
        self.assertRegex(error.get(), r"column 1\b")


class ModelInvariantsTest(parameterized.TestCase):
    """A model that breaks a static invariant can't be built or rebuilt."""

    @classmethod
    def setUpClass(cls):
        """Fit a d = 2 model with a fixed nu."""
        super().setUpClass()
        cls.model = _model(2, 0.8, _FIXED_DF)

    def _from_correlation(self, correlation, df):
        """Build a model on the fitted marginals from a correlation and a nu.

        Args:
            correlation: The correlation matrix to build from.
            df: The degrees of freedom to build with.

        Returns:
            StudentTMetalogCopula: The model, when the inputs are valid.
        """
        return StudentTMetalogCopula.from_correlation(
            correlation=correlation,
            df=df,
            df_method=DegreesOfFreedomMethod.FIXED,
            projected=False,
            marginals=self.model.marginals,
            variable_ids=_IDS[:2],
        )

    def test_family_and_estimator_are_fixed(self):
        """Replacing the family or the estimator raises ValueError."""
        with self.assertRaisesRegex(ValueError, "family must be STUDENT_T"):
            self.model.replace(family=CopulaFamily.EMPIRICAL_BETA)
        with self.assertRaisesRegex(ValueError, "estimator must be KENDALL_TAU_B"):
            self.model.replace(estimator=DependenceEstimator.EMPIRICAL_RANKS)

    def test_df_method_must_be_an_enum_member(self):
        """A df_method given by its integer value raises ValueError."""
        with self.assertRaisesRegex(ValueError, "df_method must be a"):
            self.model.replace(df_method=DegreesOfFreedomMethod.FIXED.value)

    @parameterized.named_parameters(
        ("correlation", "correlation"), ("cholesky", "cholesky")
    )
    def test_matrix_leaf_of_another_dimension_raises_value_error(self, name):
        """A (3, 3) correlation or Cholesky factor on a d = 2 model is rejected."""
        with self.assertRaisesRegex(ValueError, rf"{name} must be a \(2, 2\) matrix"):
            self.model.replace(**{name: jnp.eye(3)})

    @parameterized.named_parameters(
        ("another_dimension", np.eye(3)),
        ("a_vector", np.ones(2)),
    )
    def test_from_correlation_rejects_a_correlation_that_is_not_d_by_d(self, matrix):
        """from_correlation raises ValueError unless the correlation is (d, d)."""
        with self.assertRaisesRegex(ValueError, r"correlation must be a \(2, 2\)"):
            self._from_correlation(matrix, _FIXED_DF)

    def test_from_correlation_rejects_a_df_that_is_not_a_scalar(self):
        """from_correlation raises ValueError for a vector of nu values."""
        with self.assertRaisesRegex(ValueError, "df must be a scalar"):
            self._from_correlation(self.model.correlation, [_FIXED_DF, _FIXED_DF])

    @parameterized.named_parameters(
        ("indefinite", [[1.0, 1.5], [1.5, 1.0]]),
        ("singular", [[1.0, 1.0], [1.0, 1.0]]),
        ("not_symmetric", [[1.0, 0.5], [0.4, 1.0]]),
        ("diagonal_not_one", [[2.0, 0.5], [0.5, 1.0]]),
        ("asymmetric_beyond_rounding", [[1.0, 0.5], [0.5 + 1e-12, 1.0]]),
        ("diagonal_beyond_rounding", [[1.0 + 1e-12, 0.5], [0.5, 1.0]]),
        ("nan", [[1.0, np.nan], [np.nan, 1.0]]),
    )
    def test_from_correlation_rejects_an_invalid_correlation(self, matrix):
        """from_correlation raises ValueError, as loads does, not a NaN model."""
        with self.assertRaisesRegex(ValueError, "correlation must be exactly symm"):
            self._from_correlation(matrix, _FIXED_DF)

    def test_from_correlation_makes_a_rounded_correlation_exact(self):
        """A matrix off by rounding, as np.corrcoef's is, is stored exact."""
        ulp = np.finfo(np.float64).eps
        rounded = np.array([[1.0 - ulp, 0.5 + ulp], [0.5 - ulp, 1.0 + ulp]])
        model = self._from_correlation(rounded, _FIXED_DF)
        np.testing.assert_array_equal(model.correlation, [[1.0, 0.5], [0.5, 1.0]])

    @parameterized.parameters(0.0, -1.0, np.inf, np.nan)
    def test_from_correlation_rejects_a_df_outside_its_domain(self, df):
        """from_correlation raises ValueError unless nu is positive and finite."""
        with self.assertRaisesRegex(ValueError, "df must be positive and finite"):
            self._from_correlation(self.model.correlation, df)

    def test_from_correlation_rejects_an_infeasible_marginal(self):
        """A marginal that isn't a distribution raises, as in fit_copula."""
        good, other = self.model.marginals
        with self.assertRaisesRegex(checkify.JaxRuntimeError, "marginal 1: "):
            StudentTMetalogCopula.from_correlation(
                correlation=self.model.correlation,
                df=_FIXED_DF,
                df_method=DegreesOfFreedomMethod.FIXED,
                projected=False,
                marginals=(good, other.replace(a=-other.a)),
                variable_ids=_IDS[:2],
            )

    def test_replacing_the_correlation_replaces_its_factor(self):
        """A new correlation brings its own factor, unless one is given."""
        correlation = jnp.array([[1.0, -0.9], [-0.9, 1.0]])
        built = self._from_correlation(correlation, _FIXED_DF)
        moved = self.model.replace(correlation=correlation)
        np.testing.assert_array_equal(moved.cholesky, built.cholesky)
        given = self.model.replace(correlation=correlation, cholesky=jnp.eye(2))
        np.testing.assert_array_equal(given.cholesky, jnp.eye(2))


class SavedScalarTypesTest(parameterized.TestCase):
    """A saved df, df_method or projected of the wrong JSON type fails to load."""

    @parameterized.named_parameters(
        ("df_as_a_string", "df", "4.0", "df must be a number"),
        ("df_as_a_bool", "df", True, "df must be a number"),
        ("df_method_as_a_float", "df_method", 0.5, "df_method must be an integer"),
        ("df_method_as_a_bool", "df_method", True, "df_method must be an integer"),
        ("projected_as_an_integer", "projected", 0, "projected must be true or false"),
    )
    def test_wrong_json_type_raises_value_error(self, key, value, message):
        """Loading names the parameter whose JSON type is wrong."""
        payload = json.loads(_model(2, 0.8, _FIXED_DF).dumps())
        payload["parameters"][key] = value
        with self.assertRaisesRegex(ValueError, message):
            MetalogCopula.loads(json.dumps(payload))


class CdfTest(parameterized.TestCase):
    """The numerical CDFs against their references for 2 <= d <= 20."""

    @parameterized.named_parameters(*_cdf_cases(_PLAIN_CDFS))
    def test_cdf_matches_reference(self, dim, dependence, df, method):
        """The CDF is within 1e-4 of the reference; see _CDF_ATOL."""
        np.testing.assert_allclose(
            _cdf_probability(dim, dependence, df, method),
            _cdf_reference(dim, dependence, df),
            rtol=0,
            atol=_CDF_ATOL,
        )

    @parameterized.named_parameters(*_cdf_cases(_CDFS_WITH_ERROR))
    def test_probability_with_error_is_identical_to_the_cdf(
        self, dim, dependence, df, method
    ):
        """``p`` of a CDF with its error is the plain CDF, bit for bit."""
        p, _ = _cdf_with_error(dim, dependence, df, method)
        plain = _cdf_probability(
            dim, dependence, df, method.removesuffix("_with_error")
        )
        np.testing.assert_array_equal(p, plain)

    @parameterized.named_parameters(*_cdf_cases(_CDFS_WITH_ERROR))
    def test_error_estimate_is_within_the_target(self, dim, dependence, df, method):
        """Each point has an error estimate from 0 to 1e-4; see _CDF_ATOL."""
        p, error = _cdf_with_error(dim, dependence, df, method)
        self.assertEqual(error.shape, p.shape)
        self.assertGreaterEqual(error.min(), 0.0)
        self.assertLessEqual(error.max(), _CDF_ATOL)

    @parameterized.named_parameters(*_cdf_cases(_CDFS_WITH_ERROR))
    def test_reference_is_inside_the_error_bound(self, dim, dependence, df, method):
        """The reference lies within the estimate; see _ERROR_BOUND_FACTOR."""
        p, error = _cdf_with_error(dim, dependence, df, method)
        distance = np.abs(p - _cdf_reference(dim, dependence, df))
        bound = _ERROR_BOUND_FACTOR * error + _cdf_reference_error(dim)
        np.testing.assert_array_less(distance, bound)


class CdfDeterminismTest(parameterized.TestCase):
    """The CDFs are deterministic at every d."""

    @parameterized.named_parameters(*((method, method) for method in _PLAIN_CDFS))
    def test_point_alone_is_identical_to_the_point_in_a_batch(self, method):
        """A (d,) point gives the bits of its row in a batch of two tiles."""
        model = _cdf_model(*_BATCH_CASE)
        dim = _BATCH_CASE[0]
        points = _inputs(model, method, _copula_points(_BATCH_QUERIES, dim))
        batch = _evaluate(model, method, points)
        for row in _ALONE_ROWS:
            with self.subTest(row=row):
                alone = _evaluate(model, method, points[row])
                np.testing.assert_array_equal(alone, batch[row])

    @parameterized.named_parameters(*((method, method) for method in _CDFS_WITH_ERROR))
    def test_point_alone_has_the_error_estimate_it_has_in_a_batch(self, method):
        """A (d,) point gives the bits of its row's ``p`` and ``err``."""
        model = _cdf_model(*_BATCH_CASE)
        dim = _BATCH_CASE[0]
        points = _inputs(model, method, _copula_points(_BATCH_QUERIES, dim))
        batch_p, batch_error = _evaluate_with_error(model, method, points)
        for row in _ALONE_ROWS:
            with self.subTest(row=row):
                p, error = _evaluate_with_error(model, method, points[row])
                np.testing.assert_array_equal(p, batch_p[row])
                np.testing.assert_array_equal(error, batch_error[row])

    @parameterized.named_parameters(*((method, method) for method in _PLAIN_CDFS))
    def test_cdf_above_twenty_variables_is_valid_and_repeatable(self, method):
        """At d = 25 the CDF is finite, in [0, 1] and the same on a second call."""
        dim = _BEST_EFFORT_CASE[0]
        model = _cdf_model(*_BEST_EFFORT_CASE)
        points = _inputs(model, method, _cdf_uniforms(dim))
        first = _evaluate(model, method, points)
        self.assertEqual(first.shape, points.shape[:-1])
        self.assertTrue(np.all(np.isfinite(first)))
        self.assertTrue(np.all((first >= 0.0) & (first <= 1.0)))
        np.testing.assert_array_equal(_evaluate(model, method, points), first)

    @parameterized.named_parameters(*((method, method) for method in _CDFS_WITH_ERROR))
    def test_error_estimate_above_twenty_variables_is_returned(self, method):
        """At d = 25 ``p`` is the plain CDF and ``err`` a repeatable estimate."""
        dim = _BEST_EFFORT_CASE[0]
        model = _cdf_model(*_BEST_EFFORT_CASE)
        points = _inputs(model, method, _cdf_uniforms(dim))
        p, error = _evaluate_with_error(model, method, points)
        plain = _evaluate(model, method.removesuffix("_with_error"), points)
        np.testing.assert_array_equal(p, plain)
        self.assertEqual(error.shape, p.shape)
        self.assertTrue(np.all(np.isfinite(error)))
        self.assertGreaterEqual(error.min(), 0.0)
        again_p, again_error = _evaluate_with_error(model, method, points)
        np.testing.assert_array_equal(again_p, p)
        np.testing.assert_array_equal(again_error, error)


class CdfEdgeTest(parameterized.TestCase):
    """The CDFs at the edges of the unit cube and of the supports, at d = 2."""

    @classmethod
    def setUpClass(cls):
        """Build the d = 2 model the tests share."""
        super().setUpClass()
        cls.model = _cdf_model(*_EDGE_CASE)

    @parameterized.named_parameters(("at_zero", 0.0), ("below_zero", -1.0))
    def test_uniform_at_or_below_zero_gives_exactly_zero(self, low):
        """C(u) and its error estimate are exactly 0 when a uniform is 0."""
        p, error = _evaluate_with_error(
            self.model, "copula_cdf_with_error", np.array([low, _CDF_UPPER])
        )
        self.assertEqual(p, 0.0)
        self.assertEqual(error, 0.0)

    @parameterized.named_parameters(("at_one", 1.0), ("above_one", 2.0))
    def test_uniform_at_or_above_one_drops_out(self, high):
        """C(u, 1) = u, the other variable's uniform."""
        p = _evaluate(self.model, "copula_cdf", np.array([_CDF_UPPER, high]))
        np.testing.assert_allclose(p, _CDF_UPPER, rtol=0, atol=_CDF_ATOL)

    def test_every_uniform_at_one_gives_one(self):
        """C(1, 1) = 1."""
        self.assertEqual(_evaluate(self.model, "copula_cdf", np.ones(2)), 1.0)

    @parameterized.named_parameters(*((method, method) for method in _CDFS_WITH_ERROR))
    def test_nan_input_gives_nan(self, method):
        """A point with a NaN has a NaN probability and a NaN error estimate."""
        p, error = _evaluate_with_error(self.model, method, np.array([0.5, np.nan]))
        self.assertTrue(np.isnan(p))
        self.assertTrue(np.isnan(error))

    def test_value_below_a_support_gives_exactly_zero(self):
        """F(x) = 0 when a value lies below its marginal's support."""
        below = np.array([_SUPPORTS[0][0] - 1.0, 0.0])
        p, error = _evaluate_with_error(self.model, "cdf_with_error", below)
        self.assertEqual(p, 0.0)
        self.assertEqual(error, 0.0)

    def test_base_class_kernel_gives_the_copula_cdf(self):
        """The family's CDF kernel, on a tile of logits, is ``copula_cdf``."""
        u = _copula_points(_Blocks.CDF_QUERY.value, 2)
        logits = jnp.asarray(np.log(u) - np.log1p(-u))
        np.testing.assert_allclose(
            np.asarray(self.model._copula_cdf_logits(logits)),
            _evaluate(self.model, "copula_cdf", u),
            rtol=0,
            atol=_KERNEL_ATOL,
        )


# The degrees of freedom where the density's Stirling corrections, at nu / 2 and
# (nu + 1) / 2, switch from lgamma to their series, at 10; and one between them
_SWITCH_DF = (19.0, 19.5, 20.0)
_SWITCH_CORRELATION = np.array([[1.0, -0.6], [-0.6, 1.0]])
_SWITCH_UNIFORMS = np.array([[0.2, 0.7], [0.55, 0.1], [0.9, 0.85]])
# Five-point central differences of the exact log density, with a step of 1e-3
# of nu, are within about 1e-11 of its derivative; a halved Stirling term moved
# the derivative by up to 1e-3
_SWITCH_STEP = 1e-3
_SWITCH_ATOL = 1e-9


def _exact_copula_logpdf(df):
    """Scipy's t copula log density at _SWITCH_UNIFORMS.

    Args:
        df: The degrees of freedom nu.

    Returns:
        np.ndarray: The log density at each point.
    """
    q = stats.t.ppf(_SWITCH_UNIFORMS, df)
    joint = stats.multivariate_t(shape=_SWITCH_CORRELATION, df=df).logpdf(q)
    return joint - stats.t.logpdf(q, df).sum(axis=-1)


class DfDerivativeTest(parameterized.TestCase):
    """The joint log density's derivative in the degrees of freedom."""

    @parameterized.parameters(*_SWITCH_DF)
    def test_derivative_matches_the_exact_density_where_a_series_switches(self, df):
        """At nu = 19 and 20 the derivative is as right as between them.

        The values are the marginals' quantiles, which do not move with nu, so
        the derivative is the copula log density's.

        Args:
            df: The degrees of freedom nu.
        """
        model = StudentTMetalogCopula.from_correlation(
            correlation=_SWITCH_CORRELATION,
            df=df,
            df_method=DegreesOfFreedomMethod.FIXED,
            projected=False,
            marginals=_marginals()[:2],
            variable_ids=_IDS[:2],
        )
        x = jnp.stack(
            [
                m.ppf(u)
                for m, u in zip(model.marginals, _SWITCH_UNIFORMS.T, strict=True)
            ],
            axis=-1,
        )
        h = _SWITCH_STEP * df
        near = _exact_copula_logpdf(df + h) - _exact_copula_logpdf(df - h)
        far = _exact_copula_logpdf(df + 2 * h) - _exact_copula_logpdf(df - 2 * h)

        _, derivative = jax.jvp(
            lambda nu: model.replace(df=nu).logpdf(x), (jnp.asarray(df),), (1.0,)
        )

        np.testing.assert_allclose(
            derivative, (8 * near - far) / (12 * h), rtol=0, atol=_SWITCH_ATOL
        )


class TransformTest(parameterized.TestCase):
    """Densities, samplers and the fit under jax.jit, jax.vmap and eval_shape.

    The model is a jit argument, so its marginals' feasibility checks are
    traced, and the jitted call is functionalized with ``checkify.checkify``,
    as for the marginal library's own methods.
    """

    @classmethod
    def setUpClass(cls):
        """Fit the d = 2 model the tests share."""
        super().setUpClass()
        cls.model = _model(2, 0.8, _FIXED_DF)

    def _points(self, method):
        """The evaluator's inputs at 30 fixed points.

        Args:
            method: The evaluator's name.

        Returns:
            jax.Array: The (30, 2) inputs.
        """
        return jnp.asarray(_inputs(self.model, method, _copula_points(_NUM_POINTS, 2)))

    @parameterized.named_parameters(*((method, method) for method in _DENSITIES))
    def test_jit_evaluation_is_identical_to_eager(self, method):
        """The jitted evaluator gives bit-for-bit the eager results."""
        points = self._points(method)
        error, jitted = checkify.checkify(
            jax.jit(lambda model, x: getattr(model, method)(x))
        )(self.model, points)
        error.throw()
        np.testing.assert_array_equal(jitted, getattr(self.model, method)(points))

    @parameterized.named_parameters(*((method, method) for method in _DENSITIES))
    def test_vmap_over_points_matches_the_batch(self, method):
        """Mapping the evaluator over single (d,) points matches one batch call."""
        points = self._points(method)
        mapped = jax.vmap(getattr(self.model, method))(points)
        self.assertEqual(mapped.shape, (_NUM_POINTS,))
        np.testing.assert_allclose(
            np.asarray(mapped),
            _evaluate(self.model, method, points),
            **_TOLERANCES[method],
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

    @parameterized.named_parameters(*((method, method) for method in _SAMPLERS))
    def test_vmap_over_seeds_matches_each_seed(self, method):
        """Sampling mapped over seeds gives each seed's own samples, to rounding."""
        seeds = jnp.arange(3)

        def sample(seed):
            return getattr(self.model, method)(_jax_params(_NUM_POINTS, seed))

        mapped = jax.vmap(sample)(seeds)
        self.assertEqual(mapped.shape, (3, _NUM_POINTS, 2))
        for index, seed in enumerate(seeds):
            np.testing.assert_array_almost_equal_nulp(
                np.asarray(mapped[index]), np.asarray(sample(seed)), nulp=_VMAP_NULP
            )

    @parameterized.named_parameters(("fixed", _FIXED_DF), ("profiled", None))
    def test_checkified_jit_fit_matches_the_eager_fit(self, df):
        """A jitted Student-t fit reports no error and gives the eager model."""
        data = _data(2, 0.8)
        ids = jnp.asarray(_IDS[:2])
        eager = fit_copula(data, _UNBOUNDED, ids, family=_STUDENT_T, df=df)
        error, jitted = _JIT_FIT(
            jnp.asarray(data), _UNBOUNDED, ids, family=_STUDENT_T, df=df
        )
        error.throw()
        _assert_copula_parameters_identical(jitted, eager)
        _assert_coefficients_match(jitted.marginals, eager.marginals)

    @parameterized.named_parameters(("fixed", _FIXED_DF), ("profiled", None))
    def test_vmap_fit_over_data_matches_the_per_dataset_fits(self, df):
        """jax.vmap of the Student-t fit over datasets gives each one's fit."""
        datasets = np.stack(
            [
                stats.norm.ppf(
                    _t_copula_uniforms(
                        _dependence_matrix(3, 0.8), _TRUE_DF, _NUM_ROWS, seed
                    )
                )
                for seed in range(_DATA_SEED, _DATA_SEED + 3)
            ]
        )
        ids = jnp.asarray(_IDS[:3])
        batched = jax.vmap(
            lambda data: fit_copula(data, _UNBOUNDED, ids, family=_STUDENT_T, df=df)
        )(jnp.asarray(datasets))
        for b, data in enumerate(datasets):
            single = fit_copula(data, _UNBOUNDED, ids, family=_STUDENT_T, df=df)
            sliced = jax.tree_util.tree_map(lambda leaf, b=b: leaf[b], batched)
            _assert_copula_parameters_identical(sliced, single)
            _assert_coefficients_match(sliced.marginals, single.marginals)

    def test_eval_shape_builds_the_model(self):
        """jax.eval_shape on a Student-t fit gives the model's shapes."""
        marginals = list(_marginals()[:2])
        ids = jnp.asarray(_IDS[:2])

        def build(data):
            return fit_copula(data, marginals, ids, family=_STUDENT_T, df=_FIXED_DF)

        data = jax.ShapeDtypeStruct((_NUM_ROWS, 2), _FLOAT64)
        _, model = jax.eval_shape(checkify.checkify(build), data)
        self.assertEqual(model.dim, 2)
        self.assertEqual(model.family, _STUDENT_T)
        self.assertEqual(model.df_method, DegreesOfFreedomMethod.FIXED)
        self.assertEqual(model.correlation.shape, (2, 2))
        self.assertEqual(model.cholesky.shape, (2, 2))
        self.assertEqual(model.df.shape, ())
        self.assertEqual(model.projected.shape, ())
        self.assertEqual(model.variable_ids.shape, (2,))


if __name__ == "__main__":
    absltest.main()
