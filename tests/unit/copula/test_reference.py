# Copyright: Travis Jefferies 2026
"""Self-checks of the empirical beta conditional reference in reference.py.

The conditional tests compare the library against
``EmpiricalBetaConditionalCopula`` and ``EmpiricalBetaConditionalReference``,
so the reference has to be trustworthy first. These tests check it against
identities that hold whatever the implementation:

- every mode ``FREE`` gives the unconditional copula, with uniform margins on
  data without ties;
- an ``INTERVAL`` from -inf to +inf gives the same results as ``FREE``;
- a conditional CDF is 0 at its interval's lower end and 1 at its upper end,
  and its derivative is the conditional density;
- a tail row mass matches its exact binomial sum, and a tail interval's
  quantiles invert its CDF;
- every mode ``EQUAL`` gives a log density of 0 and step CDFs.

``empirical_beta_margin_cdf`` is checked the same way: it is uniform on data
without ties, 0 and 1 at the ends, nondecreasing, and equal to the copula CDF
with every other coordinate at 1 on data with ties.

The Student-t tests use ``higham_nearest_correlation``, ``floor_eigenvalues``,
``dunnett_sobel_cdf`` and ``StudentTConditionalReference``, checked here
against Higham's (2002) worked example, ``scipy.stats.multivariate_t``, known
orthant probabilities, the bivariate closed form and quadrature.
"""

import math

import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from scipy import integrate, special, stats

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogInputData,
    MetalogParameters,
)
from metalog_jax.copula.enums import ConditionMode
from metalog_jax.metalog import fit
from metalog_jax.utils import DEFAULT_Y
from tests.unit.copula import reference

_FREE = ConditionMode.FREE.value
_EQUAL = ConditionMode.EQUAL.value
_INTERVAL = ConditionMode.INTERVAL.value

_DATA_SEED = 20261213
_MARGINAL_SEED = 20261214
# 40 rows keep the reference's scipy call per row cheap, and the shared factor
# gives a strong dependence (correlation 0.8) between every pair of columns.
_NUM_ROWS = 40
_DIM = 3
_DEPENDENCE = 0.8

# Logits of interior query points and of an EQUAL value.
_LOGITS = np.array([-4.0, -1.0, 0.0, 0.5, 3.0])
_EQUAL_LOGIT = 0.7

# Tail intervals of probability 1e-12: logit(1 - 1e-12) is their end. On data
# without ties the margins are exactly uniform, so P is exactly 1e-12.
_TAIL_PROBABILITY = 1e-12
_TAIL_LOGIT = math.log1p(-_TAIL_PROBABILITY) - math.log(_TAIL_PROBABILITY)
# The range of p, 0.001 to 0.999, where the conditional quantile is held to a
# relative 1e-8.
_PROBABILITIES = np.array([0.001, 0.01, 0.5, 0.9, 0.99, 0.999])

# Agreement of two evaluations of one formula, or of formulas equal in exact
# arithmetic: a few ulps of each log term, summed over 40 rows.
_IDENTITY_ATOL = 1e-12
# Uniform margins, G(t) = sigmoid(t) on tie-free data: the copula's absolute
# 1e-10 for C(1, ..., u, ..., 1) = u, which the reference meets at 1e-15.
_MARGIN_ATOL = 1e-10
# A tail row mass against its binomial sum: scipy's betainc keeps a relative
# 1e-13 or so (2.3e-13 measured at n = 200), and 1e-11 leaves room for it.
_MASS_RTOL = 1e-11
# cdf(ppf(p)) = p in a 1e-12 tail interval: the brentq root is resolved to the
# float64 spacing of a logit near 27.6, 3.6e-15, which moves G by a relative
# 1.5e-12 at p = 0.001 (measured). 1e-10 is the check the conditional tests
# need, 100 times tighter than the 1e-8 on quantiles.
_ROUND_TRIP_RTOL = 1e-10
# The CDF's central difference against the density: step h = 1e-5 on u leaves
# a truncation error of order h^2 = 1e-10 times the density's curvature, plus
# rounding of order eps / h = 2e-11; 1e-6 relative covers both.
_DERIVATIVE_STEP = 1e-5
_DERIVATIVE_RTOL = 1e-6
_DERIVATIVE_POINTS = np.array([0.1, 0.35, 0.6, 0.9])
# The value-scale log density against one composed from the public marginal cdf
# and logpdf: absolute 1e-8, the copula's log-density tolerance, which also
# holds _logpdf_logit to logpdf in the marginal's own tests.
_LOG_DENSITY_ATOL = 1e-8


def _ranks():
    """Tie-free average ranks of dependent normal data.

    Returns:
        np.ndarray: The (40, 3) ranks, each column a permutation of 1 to 40.
    """
    rng = np.random.default_rng(_DATA_SEED)
    shared = rng.standard_normal((_NUM_ROWS, 1))
    own = rng.standard_normal((_NUM_ROWS, _DIM))
    data = np.sqrt(_DEPENDENCE) * shared + np.sqrt(1.0 - _DEPENDENCE) * own
    return np.column_stack([stats.rankdata(column) for column in data.T])


def _copula(modes, lower_logit=None, upper_logit=None):
    """The conditioned copula of the test ranks.

    Args:
        modes: The ``ConditionMode`` values.
        lower_logit: The lower logits; zeros when None.
        upper_logit: The upper logits; zeros when None.

    Returns:
        reference.EmpiricalBetaConditionalCopula: The conditioned copula.
    """
    zeros = np.zeros(_DIM)
    return reference.EmpiricalBetaConditionalCopula(
        _ranks(),
        np.asarray(modes),
        zeros if lower_logit is None else np.asarray(lower_logit, dtype=float),
        zeros if upper_logit is None else np.asarray(upper_logit, dtype=float),
    )


def _query_logits():
    """Query logits, one column per variable.

    Returns:
        np.ndarray: The (5, 3) logits, each column a shifted copy of the first.
    """
    return np.column_stack([_LOGITS + 0.25 * column for column in range(_DIM)])


def _logit(u):
    """logit(u).

    Args:
        u: Probabilities.

    Returns:
        np.ndarray: log(u) - log(1 - u).
    """
    return special.logit(np.asarray(u, dtype=float))


class AllFreeTest(absltest.TestCase):
    """Every mode FREE gives the unconditional empirical beta copula."""

    def test_weights_are_uniform(self):
        """Each row weighs 1/n, and the interval probability is 1."""
        copula = _copula([_FREE] * _DIM)
        np.testing.assert_allclose(
            copula.log_weights, -np.log(_NUM_ROWS), atol=_IDENTITY_ATOL
        )
        self.assertAlmostEqual(copula.log_normalizer, 0.0, delta=_IDENTITY_ATOL)
        self.assertEqual(copula.log_interval_probability, 0.0)

    def test_cdf_is_uniform(self):
        """On tie-free data each conditional CDF is sigmoid(t)."""
        t = _query_logits()
        np.testing.assert_allclose(
            _copula([_FREE] * _DIM).copula_cdf(t), special.expit(t), atol=_MARGIN_ATOL
        )

    def test_logpdf_is_unconditional(self):
        """The log density is reference.py's unconditional copula log density."""
        t = _query_logits()
        expected = reference.empirical_beta_logpdf(_ranks(), special.expit(t))
        np.testing.assert_allclose(
            _copula([_FREE] * _DIM).copula_logpdf(t), expected, atol=_IDENTITY_ATOL
        )


class WholeLineIntervalTest(absltest.TestCase):
    """An INTERVAL from -inf to +inf gives the same results as FREE."""

    def test_matches_free(self):
        """Weights, CDFs, log densities and quantiles match FREE."""
        modes = [_EQUAL, _INTERVAL, _FREE]
        lower = [_EQUAL_LOGIT, -np.inf, 0.0]
        upper = [0.0, np.inf, 0.0]
        whole_line = _copula(modes, lower, upper)
        free = _copula([_EQUAL, _FREE, _FREE], lower, upper)
        t = _query_logits()
        p = np.column_stack([_PROBABILITIES] * _DIM)
        np.testing.assert_allclose(
            whole_line.log_weights, free.log_weights, atol=_IDENTITY_ATOL
        )
        self.assertAlmostEqual(whole_line.log_interval_probability, 0.0)
        np.testing.assert_allclose(
            whole_line.copula_cdf(t), free.copula_cdf(t), atol=_IDENTITY_ATOL
        )
        np.testing.assert_allclose(
            whole_line.copula_logpdf(t), free.copula_logpdf(t), atol=_IDENTITY_ATOL
        )
        np.testing.assert_allclose(
            whole_line.copula_ppf_logit(p),
            free.copula_ppf_logit(p),
            atol=_IDENTITY_ATOL,
        )


class IntervalTest(parameterized.TestCase):
    """A finite interval's CDF, density and quantiles."""

    def setUp(self):
        """Condition variable 0 on (-0.5, 1.2] given variable 1 EQUAL."""
        super().setUp()
        self.copula = _copula(
            [_INTERVAL, _EQUAL, _FREE], [-0.5, _EQUAL_LOGIT, 0.0], [1.2, 0.0, 0.0]
        )

    def test_cdf_is_zero_and_one_at_the_ends(self):
        """G is 0 at and below the lower end, 1 at and above the upper end."""
        t = np.array([[-3.0, 0.0, 0.0], [-0.5, 0.0, 0.0], [1.2, 0.0, 0.0]])
        t = np.vstack([t, [[4.0, 0.0, 0.0]]])
        np.testing.assert_array_equal(
            self.copula.copula_cdf(t)[:, 0], [0.0, 0.0, 1.0, 1.0]
        )

    def test_logpdf_is_minus_inf_outside(self):
        """The density is -inf at the lower end and beyond the upper end."""
        t = np.array([[-0.5, 0.0, 0.1], [1.3, 0.0, 0.1], [1.2, 0.0, 0.1]])
        log_density = self.copula.copula_logpdf(t)
        np.testing.assert_array_equal(log_density[:2], [-np.inf, -np.inf])
        self.assertTrue(np.isfinite(log_density[2]))

    def test_quantiles_lie_inside_and_invert(self):
        """Each quantile lies in (lower, upper], and G at it is p."""
        p = np.column_stack([_PROBABILITIES] * _DIM)
        logits = self.copula.copula_ppf_logit(p)
        self.assertTrue(np.all((logits[:, 0] > -0.5) & (logits[:, 0] <= 1.2)))
        np.testing.assert_array_equal(logits[:, 1], _EQUAL_LOGIT)
        cdf = self.copula.copula_cdf(logits)
        np.testing.assert_allclose(cdf[:, [0, 2]], p[:, [0, 2]], rtol=_ROUND_TRIP_RTOL)

    def test_cdf_derivative_is_density(self):
        """With one non-EQUAL variable, dG/du is the conditional copula density."""
        copula = _copula(
            [_EQUAL, _INTERVAL, _EQUAL], [_EQUAL_LOGIT, -0.5, -1.0], [0.0, 1.2, 0.0]
        )
        u = special.expit(-0.5) + _DERIVATIVE_POINTS * (
            special.expit(1.2) - special.expit(-0.5)
        )
        h = _DERIVATIVE_STEP

        def cdf_at(points):
            t = np.zeros((points.size, _DIM))
            t[:, 1] = _logit(points)
            return copula.copula_cdf(t)[:, 1]

        derivative = (cdf_at(u + h) - cdf_at(u - h)) / (2 * h)
        t = np.zeros((u.size, _DIM))
        t[:, 1] = _logit(u)
        np.testing.assert_allclose(
            derivative, np.exp(copula.copula_logpdf(t)), rtol=_DERIVATIVE_RTOL
        )


class TailIntervalTest(parameterized.TestCase):
    """Intervals of probability 1e-12 keep their relative accuracy."""

    def test_row_mass_matches_binomial_sum(self):
        """1 - I_u(a, n + 1 - a) = P(Binomial(n, u) < a), summed in log space."""
        n = _NUM_ROWS
        t = _TAIL_LOGIT
        log_u = -np.logaddexp(0.0, -t)
        log_one_minus_u = -np.logaddexp(0.0, t)
        for a in range(n - 2, n + 1):
            k = np.arange(a)
            log_terms = (
                special.gammaln(n + 1)
                - special.gammaln(k + 1)
                - special.gammaln(n - k + 1)
                + k * log_u
                + (n - k) * log_one_minus_u
            )
            exact = special.logsumexp(log_terms)
            mass = reference._log_interval_mass(float(a), float(n + 1 - a), t, np.inf)
            np.testing.assert_allclose(np.exp(mass - exact), 1.0, rtol=_MASS_RTOL)

    @parameterized.named_parameters(
        ("upper_tail", _TAIL_LOGIT, np.inf),
        ("lower_tail", -np.inf, -_TAIL_LOGIT),
    )
    def test_quantiles_invert_cdf(self, lower, upper):
        """P is 1e-12, and G(ppf(p)) = p within a relative 1e-10."""
        copula = _copula(
            [_FREE, _INTERVAL, _FREE], [0.0, lower, 0.0], [0.0, upper, 0.0]
        )
        np.testing.assert_allclose(
            np.exp(copula.log_interval_probability),
            _TAIL_PROBABILITY,
            rtol=_ROUND_TRIP_RTOL,
        )
        p = np.column_stack([_PROBABILITIES] * _DIM)
        logits = copula.copula_ppf_logit(p)
        self.assertTrue(np.all((logits[:, 1] > lower) & (logits[:, 1] <= upper)))
        np.testing.assert_allclose(copula.copula_cdf(logits), p, rtol=_ROUND_TRIP_RTOL)


class AllEqualTest(absltest.TestCase):
    """Every mode EQUAL gives a log density of 0 and step CDFs."""

    def test_degenerate_results(self):
        """The log density is 0, each CDF steps at its value, each quantile is it."""
        points = np.array([_EQUAL_LOGIT, -1.0, 2.0])
        copula = _copula([_EQUAL] * _DIM, points)
        t = np.vstack([points - 0.1, points, points + 0.1])
        np.testing.assert_allclose(copula.copula_logpdf(t), 0.0, atol=_IDENTITY_ATOL)
        np.testing.assert_array_equal(
            copula.copula_cdf(t), np.repeat([[0.0], [1.0], [1.0]], _DIM, axis=1)
        )
        p = np.full((2, _DIM), 0.3)
        np.testing.assert_array_equal(copula.copula_ppf_logit(p), [points, points])


def _tied_ranks():
    """Average ranks of data with ties in every column.

    Returns:
        np.ndarray: The (40, 3) ranks of the dependent normal data rounded to
            one decimal, with half-integer ranks where values repeat.
    """
    rng = np.random.default_rng(_DATA_SEED)
    shared = rng.standard_normal((_NUM_ROWS, 1))
    own = rng.standard_normal((_NUM_ROWS, _DIM))
    data = np.sqrt(_DEPENDENCE) * shared + np.sqrt(1.0 - _DEPENDENCE) * own
    return np.column_stack([stats.rankdata(column) for column in data.round(1).T])


class MarginTest(absltest.TestCase):
    """The empirical beta copula's one-variable margins."""

    def setUp(self):
        """Points across [0, 1], both ends included."""
        super().setUp()
        self.points = np.linspace(0.0, 1.0, 21)

    def test_is_uniform_without_ties(self):
        """Ranks that are a permutation of 1 to n give C_j(u) = u."""
        margin = reference.empirical_beta_margin_cdf(_ranks(), self.points)
        self.assertEqual(margin.shape, (self.points.size, _DIM))
        expected = np.tile(self.points[:, None], (1, _DIM))
        np.testing.assert_allclose(margin, expected, rtol=0.0, atol=_MARGIN_ATOL)

    def test_is_zero_and_one_at_the_ends(self):
        """With or without ties, C_j(0) = 0 and C_j(1) = 1 exactly."""
        for ranks in (_ranks(), _tied_ranks()):
            margin = reference.empirical_beta_margin_cdf(ranks, np.array([0.0, 1.0]))
            np.testing.assert_array_equal(margin[0], np.zeros(_DIM))
            np.testing.assert_array_equal(margin[1], np.ones(_DIM))

    def test_is_nondecreasing_with_ties(self):
        """A mean of beta CDFs never decreases in u."""
        margin = reference.empirical_beta_margin_cdf(_tied_ranks(), self.points)
        self.assertTrue(np.all(np.diff(margin, axis=0) >= 0.0))

    def test_matches_the_copula_cdf_with_ties(self):
        """C_j(u) is the copula CDF with every other coordinate at 1."""
        ranks = _tied_ranks()
        self.assertTrue(np.any(ranks != np.floor(ranks)))
        margin = reference.empirical_beta_margin_cdf(ranks, self.points)
        for column in range(_DIM):
            query = np.ones((self.points.size, _DIM))
            query[:, column] = self.points
            np.testing.assert_allclose(
                margin[:, column],
                reference.empirical_beta_cdf(ranks, query),
                rtol=0.0,
                atol=_IDENTITY_ATOL,
            )

    def test_is_not_uniform_with_ties(self):
        """Tied ranks move the margin away from u by more than the tolerance."""
        margin = reference.empirical_beta_margin_cdf(_tied_ranks(), self.points)
        gap = np.max(np.abs(margin - self.points[:, None]), axis=0)
        self.assertTrue(np.all(gap > _MARGIN_ATOL))


def _marginals():
    """Three fitted marginals: lower-bounded at 0, unbounded, bounded on [0, 1].

    Returns:
        tuple[Metalog, ...]: Five-term Feasible fits to 300 values each.
    """
    rng = np.random.default_rng(_MARGINAL_SEED)
    entries = (
        (MetalogBoundedness.STRICTLY_LOWER_BOUND, np.exp(rng.standard_normal(300))),
        (MetalogBoundedness.UNBOUNDED, rng.standard_normal(300)),
        (MetalogBoundedness.BOUNDED, rng.beta(2.0, 3.0, 300)),
    )
    return tuple(
        fit(
            MetalogInputData.from_values(jnp.asarray(values), DEFAULT_Y, False),
            MetalogParameters(
                boundedness=boundedness,
                method=MetalogFitMethod.Feasible,
                lower_bound=0.0,
                upper_bound=1.0,
                num_terms=5,
            ),
        )
        for boundedness, values in entries
    )


class ValueScaleTest(absltest.TestCase):
    """The value-scale reference composes the copula with the marginals."""

    def setUp(self):
        """Variable 0 EQUAL, variable 1 in (-0.3, +inf), variable 2 FREE."""
        super().setUp()
        self.marginals = _marginals()
        self.equal_value = float(self.marginals[0].ppf(0.4))
        self.model = reference.EmpiricalBetaConditionalReference(
            _ranks(),
            self.marginals,
            np.array([_EQUAL, _INTERVAL, _FREE]),
            np.array([self.equal_value, -0.3, np.nan]),
            np.array([np.nan, np.inf, np.nan]),
        )

    def test_logits_come_from_the_marginals(self):
        """The copula's bounds are the marginals' logits of the given values."""
        expected = [
            float(self.marginals[0]._cdf_logit(jnp.asarray(self.equal_value))),
            float(self.marginals[1]._cdf_logit(jnp.asarray(-0.3))),
            -np.inf,
        ]
        np.testing.assert_array_equal(self.model.copula.lower_logit, expected)
        np.testing.assert_array_equal(self.model.copula.upper_logit, np.inf)

    def test_ppf_and_cdf(self):
        """EQUAL returns its value, and the others' CDFs invert their quantiles."""
        p = np.column_stack([_PROBABILITIES] * _DIM)
        x = self.model.ppf(p)
        np.testing.assert_array_equal(x[:, 0], self.equal_value)
        self.assertTrue(np.all(x[:, 1] > -0.3))
        cdf = self.model.cdf(x)
        np.testing.assert_array_equal(cdf[:, 0], 1.0)
        np.testing.assert_allclose(cdf[:, 1:], p[:, 1:], rtol=_ROUND_TRIP_RTOL)

    def test_logpdf_adds_marginal_densities(self):
        """The log density adds each non-EQUAL marginal's to the copula's."""
        x = np.array([[self.equal_value, 0.2, 0.4], [self.equal_value, 1.0, 0.7]])
        u = np.column_stack(
            [
                np.asarray(m.cdf(jnp.asarray(x[:, j])))
                for j, m in enumerate(self.marginals)
            ]
        )
        marginal_terms = sum(
            np.asarray(self.marginals[j].logpdf(jnp.asarray(u[:, j]))) for j in (1, 2)
        )
        expected = self.model.copula.copula_logpdf(_logit(u)) + marginal_terms
        np.testing.assert_allclose(
            self.model.logpdf(x), expected, atol=_LOG_DENSITY_ATOL
        )
        below = np.array([[self.equal_value, -0.3, 0.4]])
        np.testing.assert_array_equal(self.model.logpdf(below), -np.inf)


# Higham (2002), section 4: the nearest correlation matrix to this
# indefinite unit-diagonal matrix, printed to 4 decimals in the paper.
_HIGHAM_EXAMPLE = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]])
_HIGHAM_NEAREST = np.array(
    [[1.0, 0.7607, 0.1573], [0.7607, 1.0, 0.7607], [0.1573, 0.7607, 1.0]]
)
_HIGHAM_PRINTED_ATOL = 5e-5
# A converged run: alternating projections converge linearly, and 10,000
# iterations with a relative step of 1e-14 reach the fixed point.
_CONVERGED_ITERATIONS = 10_000
_CONVERGED_TOLERANCE = 1e-14
# A projection that changes nothing: one eigendecomposition and its
# reconstruction, a few ulps of each entry.
_PROJECTION_ATOL = 1e-14
# The library's eigenvalue floor (_Floors.EIGENVALUE).
_EIGENVALUE_FLOOR = 1e-10
_POSITIVE_DEFINITE = np.array([[1.0, 0.5, 0.2], [0.5, 1.0, -0.3], [0.2, -0.3, 1.0]])
# Pairwise correlations no correlation matrix can have together.
_INDEFINITE = np.array(
    [
        [1.0, 0.9, 0.7, -0.4],
        [0.9, 1.0, -0.6, 0.5],
        [0.7, -0.6, 1.0, 0.8],
        [-0.4, 0.5, 0.8, 1.0],
    ]
)


class HighamTest(absltest.TestCase):
    """The Higham projection returns the nearest correlation matrix."""

    def test_matches_the_paper_example(self):
        """Higham's section 4 example converges to the printed matrix."""
        nearest = reference.higham_nearest_correlation(
            _HIGHAM_EXAMPLE,
            iterations=_CONVERGED_ITERATIONS,
            tolerance=_CONVERGED_TOLERANCE,
        )
        np.testing.assert_allclose(nearest, _HIGHAM_NEAREST, atol=_HIGHAM_PRINTED_ATOL)

    def test_leaves_a_correlation_matrix_unchanged(self):
        """A positive definite correlation matrix is its own projection."""
        np.testing.assert_allclose(
            reference.higham_nearest_correlation(_POSITIVE_DEFINITE),
            _POSITIVE_DEFINITE,
            atol=_PROJECTION_ATOL,
        )

    def test_output_is_a_correlation_matrix(self):
        """The default 100 iterations give a symmetric, unit-diagonal PSD matrix."""
        nearest = reference.higham_nearest_correlation(_INDEFINITE)
        self.assertLess(np.linalg.eigvalsh(_INDEFINITE).min(), 0.0)
        np.testing.assert_array_equal(nearest, nearest.T)
        np.testing.assert_array_equal(np.diag(nearest), 1.0)
        self.assertGreater(np.linalg.eigvalsh(nearest).min(), -_PROJECTION_ATOL)

    def test_is_nearer_than_clipping(self):
        """The projection is nearer the input than clipping and rescaling it."""
        nearest = reference.higham_nearest_correlation(
            _INDEFINITE,
            iterations=_CONVERGED_ITERATIONS,
            tolerance=_CONVERGED_TOLERANCE,
        )
        clipped = reference.floor_eigenvalues(_INDEFINITE, _EIGENVALUE_FLOOR)
        self.assertLess(
            np.linalg.norm(nearest - _INDEFINITE),
            np.linalg.norm(clipped - _INDEFINITE),
        )

    def test_floor_gives_a_positive_definite_correlation_matrix(self):
        """After the floor, the matrix has a unit diagonal and a Cholesky factor."""
        repaired = reference.floor_eigenvalues(
            reference.higham_nearest_correlation(_INDEFINITE), _EIGENVALUE_FLOOR
        )
        np.testing.assert_array_equal(repaired, repaired.T)
        np.testing.assert_array_equal(np.diag(repaired), 1.0)
        self.assertGreater(np.linalg.eigvalsh(repaired).min(), 0.0)
        np.linalg.cholesky(repaired)


# scipy's multivariate_t CDF is randomized quasi-Monte Carlo: at a million
# points its error is near 1e-8 at d = 2 (4e-8 measured over these cases), so
# 1e-6 checks the closed form well inside the library's 1e-4.
_SCIPY_MAXPTS = 1_000_000
_SCIPY_SEED = 1
_SCIPY_CDF_ATOL = 1e-6
# Two evaluations of a closed form: a few ulps over a df // 2-term series.
_CLOSED_FORM_ATOL = 1e-14


class DunnettSobelTest(parameterized.TestCase):
    """The Dunnett-Sobel closed form is the bivariate t CDF."""

    @parameterized.product(df=(1, 2, 3, 4, 7), rho=(-0.8, 0.0, 0.6))
    def test_matches_scipy(self, df, rho):
        """It matches scipy's multivariate_t CDF, for even and odd df."""
        points = np.array([[1.0, -0.5], [-2.0, 1.5]])
        expected = [
            stats.multivariate_t(shape=[[1.0, rho], [rho, 1.0]], df=df).cdf(
                point, maxpts=_SCIPY_MAXPTS, random_state=_SCIPY_SEED
            )
            for point in points
        ]
        np.testing.assert_allclose(
            reference.dunnett_sobel_cdf(points, rho, df),
            expected,
            atol=_SCIPY_CDF_ATOL,
        )

    @parameterized.product(df=(1, 2, 5, 10), rho=(-0.9, -0.3, 0.0, 0.5, 0.95))
    def test_orthant_probability(self, df, rho):
        """P(X_1 <= 0, X_2 <= 0) = 1/4 + arcsin(rho) / (2 pi), for any df."""
        np.testing.assert_allclose(
            reference.dunnett_sobel_cdf([[0.0, 0.0]], rho, df),
            0.25 + np.arcsin(rho) / (2 * np.pi),
            atol=_CLOSED_FORM_ATOL,
        )

    @parameterized.product(df=(1, 2, 3, 6))
    def test_uncorrelated_half_line(self, df):
        """At rho = 0, X_1's sign is independent of X_2: P = t_df(k) / 2."""
        k = np.array([-1.7, 0.4, 2.5])
        points = np.column_stack([np.zeros(3), k])
        np.testing.assert_allclose(
            reference.dunnett_sobel_cdf(points, 0.0, df),
            stats.t.cdf(k, df) / 2,
            atol=_CLOSED_FORM_ATOL,
        )

    def test_symmetric_and_infinite_limits(self):
        """Swapping h and k changes nothing, and an infinite limit gives a margin."""
        points = np.array([[0.7, -1.2], [-1.2, 0.7]])
        swapped = reference.dunnett_sobel_cdf(points, 0.4, 3)
        self.assertAlmostEqual(swapped[0], swapped[1], delta=_CLOSED_FORM_ATOL)
        limits = np.array([[np.inf, 0.7], [0.7, np.inf], [-np.inf, 0.7]])
        np.testing.assert_allclose(
            reference.dunnett_sobel_cdf(limits, 0.4, 3),
            [stats.t.cdf(0.7, 3), stats.t.cdf(0.7, 3), 0.0],
        )

    @parameterized.named_parameters(
        ("fractional_df", 2.5, 0.3),
        ("zero_df", 0, 0.3),
        ("unit_rho", 3, 1.0),
    )
    def test_rejects_invalid_parameters(self, df, rho):
        """A df that isn't a positive integer, or |rho| = 1, raises."""
        with self.assertRaises(ValueError):
            reference.dunnett_sobel_cdf([[0.0, 0.0]], rho, df)


_T_DF = 4.0
_T_MODES = np.array([_FREE, _EQUAL, _FREE])
_T_VALUES = np.array([np.nan, 0.8, np.nan])
_T_POINTS = np.array([[0.1, 0.0, -0.4], [1.5, 0.0, 2.0], [-2.2, 0.0, 0.3]])
# Two log densities from the same formula through different factorizations:
# a few ulps of each term.
_T_LOGPDF_ATOL = 1e-12
# Quadrature of the conditional density, to scipy quad's absolute 1e-14;
# 1e-12 is 100 times tighter than the library's 1e-10.
_QUAD_EPSABS = 1e-14
_QUAD_ATOL = 1e-12
# A quantile inverted by scipy.stats.t: the CDF at it is p within a few ulps
# of the incomplete beta function.
_T_ROUND_TRIP_RTOL = 1e-12


class StudentTConditionalTest(parameterized.TestCase):
    """The index-sliced conditional is the multivariate t conditional."""

    def setUp(self):
        """Condition the d = 3 test model on variable 1 = 0.8."""
        super().setUp()
        self.conditional = reference.StudentTConditionalReference(
            _POSITIVE_DEFINITE, _T_DF, _T_MODES, _T_VALUES
        )

    def test_bivariate_closed_form(self):
        """At d = 2, X_2 | X_1 = a ~ t_{nu+1}(rho a, (nu + a^2)(1 - rho^2) / (nu + 1))."""
        rho, a = 0.6, -1.3
        conditional = reference.StudentTConditionalReference(
            np.array([[1.0, rho], [rho, 1.0]]),
            _T_DF,
            np.array([_EQUAL, _FREE]),
            np.array([a, np.nan]),
        )
        self.assertEqual(conditional.df, _T_DF + 1)
        np.testing.assert_allclose(conditional.location, [rho * a])
        np.testing.assert_allclose(
            conditional.scale,
            [[(_T_DF + a * a) * (1 - rho * rho) / (_T_DF + 1)]],
        )

    def test_logpdf_is_joint_over_marginal(self):
        """The conditional log density is the joint's minus the EQUAL margin's."""
        full = _T_POINTS.copy()
        full[:, 1] = _T_VALUES[1]
        joint = stats.multivariate_t(shape=_POSITIVE_DEFINITE, df=_T_DF).logpdf(full)
        margin = stats.t.logpdf(_T_VALUES[1], _T_DF)
        np.testing.assert_allclose(
            self.conditional.logpdf(_T_POINTS), joint - margin, atol=_T_LOGPDF_ATOL
        )

    def test_two_equal_variables(self):
        """With two EQUAL variables, the density is the joint over their pair's."""
        values = np.array([-0.5, 1.1, np.nan])
        conditional = reference.StudentTConditionalReference(
            _POSITIVE_DEFINITE, _T_DF, np.array([_EQUAL, _EQUAL, _FREE]), values
        )
        self.assertEqual(conditional.df, _T_DF + 2)
        free = np.array([-1.0, 0.2, 2.4])
        full = np.column_stack([np.full(3, -0.5), np.full(3, 1.1), free])
        joint = stats.multivariate_t(shape=_POSITIVE_DEFINITE, df=_T_DF).logpdf(full)
        pair = stats.multivariate_t(shape=_POSITIVE_DEFINITE[:2, :2], df=_T_DF).logpdf(
            values[:2]
        )
        np.testing.assert_allclose(
            conditional.logpdf(full), joint - pair, atol=_T_LOGPDF_ATOL
        )

    @parameterized.named_parameters(("variable_0", 0), ("variable_2", 2))
    def test_cdf_matches_quadrature(self, column):
        """Each free CDF is the integral of the joint over the EQUAL margin."""
        pair = [column, 1]
        joint = stats.multivariate_t(
            shape=_POSITIVE_DEFINITE[np.ix_(pair, pair)], df=_T_DF
        )
        margin = stats.t.pdf(_T_VALUES[1], _T_DF)

        def density(x):
            return joint.pdf([x, _T_VALUES[1]]) / margin

        cdf = self.conditional.cdf(_T_POINTS)
        for row, point in enumerate(_T_POINTS[:, column]):
            expected, _ = integrate.quad(density, -np.inf, point, epsabs=_QUAD_EPSABS)
            self.assertAlmostEqual(cdf[row, column], expected, delta=_QUAD_ATOL)

    def test_ppf_inverts_cdf_and_equal_is_a_step(self):
        """Free quantiles invert the CDF; the EQUAL column is its value and a step."""
        p = np.column_stack([_PROBABILITIES] * 3)
        quantiles = self.conditional.ppf(p)
        np.testing.assert_array_equal(quantiles[:, 1], _T_VALUES[1])
        cdf = self.conditional.cdf(quantiles)
        np.testing.assert_allclose(
            cdf[:, [0, 2]], p[:, [0, 2]], rtol=_T_ROUND_TRIP_RTOL
        )
        np.testing.assert_array_equal(cdf[:, 1], 1.0)
        below = self.conditional.cdf(quantiles - 0.1)
        np.testing.assert_array_equal(below[:, 1], 0.0)

    def test_all_free_is_unconditional(self):
        """With every mode FREE, the law is the parent t and its copula."""
        conditional = reference.StudentTConditionalReference(
            _POSITIVE_DEFINITE, _T_DF, np.full(3, _FREE), np.full(3, np.nan)
        )
        self.assertEqual(conditional.df, _T_DF)
        np.testing.assert_array_equal(conditional.location, 0.0)
        np.testing.assert_allclose(conditional.scale, _POSITIVE_DEFINITE)
        np.testing.assert_allclose(
            conditional.cdf(_T_POINTS), stats.t.cdf(_T_POINTS, _T_DF)
        )
        joint = stats.multivariate_t(shape=_POSITIVE_DEFINITE, df=_T_DF)
        margins = np.sum(stats.t.logpdf(_T_POINTS, _T_DF), axis=1)
        np.testing.assert_allclose(
            conditional.copula_logpdf(_T_POINTS),
            joint.logpdf(_T_POINTS) - margins,
            atol=_T_LOGPDF_ATOL,
        )

    def test_all_equal_is_degenerate(self):
        """With every mode EQUAL, both log densities are 0."""
        values = np.array([0.3, -0.2, 1.0])
        conditional = reference.StudentTConditionalReference(
            _POSITIVE_DEFINITE, _T_DF, np.full(3, _EQUAL), values
        )
        np.testing.assert_array_equal(conditional.logpdf(_T_POINTS), 0.0)
        np.testing.assert_array_equal(conditional.copula_logpdf(_T_POINTS), 0.0)
        np.testing.assert_array_equal(
            conditional.ppf(np.full((2, 3), 0.3)), [values] * 2
        )


if __name__ == "__main__":
    absltest.main()
