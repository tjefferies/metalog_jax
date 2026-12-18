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

``empirical_beta_pair_grid`` is checked against the copula CDF with every
other coordinate at 1, against exact binomial sums in 50-digit decimal
arithmetic, against inclusion-exclusion and the reflection u -> 1 - u for its
survival values, and against one sum over all the rows when the rows span
several of its chunks.

The Student-t tests use ``higham_nearest_correlation``, ``floor_eigenvalues``,
``dunnett_sobel_cdf`` and ``StudentTConditionalReference``, checked here
against Higham's (2002) worked example, ``scipy.stats.multivariate_t``, known
orthant probabilities, the bivariate closed form and quadrature.

``bivariate_t_copula_cdf`` (closed form, integer df) and
``bivariate_t_copula_cdf_quad`` (``dblquad``, any df of at least 1) are checked
against each other for df from 1 to 50 and correlations out to +-0.999,
against a one-dimensional integral of the conditional t CDF at a df that
isn't an integer, and against the copula's symmetries and margins.
``kendall_tau_b`` is checked against a hand count and a count of every pair
of rows, with ties.

``empirical_beta_conditional_marginal_pdf`` and
``student_t_conditional_marginal_pdf``, each variable's conditional density on
the copula scale, are checked against what defines a conditional density:
each integrates to 1 over its support, and each is the derivative of the
library scenario's own ``cdf``, taken by ``central_difference`` and divided by
the marginal's density, on data with independence, positive and negative
dependence, with ties and without. Without conditions they are the uniform
density, 1.
"""

import decimal
import functools
import itertools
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
from metalog_jax.copula.empirical_beta import EmpiricalBetaMetalogCopula
from metalog_jax.copula.enums import ConditionMode, DegreesOfFreedomMethod
from metalog_jax.copula.student_t import StudentTMetalogCopula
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


# Grid lines for the pair grid: both ends of [0, 1], the plot window's ends
# 0.001 and 0.999, and points between.
_PAIR_POINTS = np.array([0.0, 0.001, 0.03, 0.25, 0.5, 0.8, 0.97, 0.999, 1.0])
# The pair grid against exact binomial tails: its values agree with exact
# arithmetic to 7e-16 (measured, n from 300 to 100,000); 1e-13 leaves room for
# scipy's betainc, whose single entries are off by up to 1e-13 at n = 500.
_EXACT_ATOL = 1e-13
# A survival value in the upper tail against exact arithmetic or against the
# reflected copula: relative 1e-11, far tighter than a subtraction from 1
# could keep at values near 1e-6 (measured: 2e-14).
_TAIL_RTOL = 1e-11
# Rows for the exact check, and for more than one chunk of 4,096 rows.
_EXACT_ROWS = 300
_CHUNKED_ROWS = 5000
_DECIMAL_DIGITS = 50


def _dependent_ranks(num_rows, dependence):
    """Tie-free average ranks of two columns with a given dependence.

    Args:
        num_rows: The number of rows n.
        dependence: The correlation of the normal data, negative allowed.

    Returns:
        np.ndarray: The (n, 2) ranks, each column a permutation of 1 to n.
    """
    rng = np.random.default_rng(_DATA_SEED)
    first = rng.standard_normal(num_rows)
    noise = rng.standard_normal(num_rows)
    second = dependence * first + np.sqrt(1.0 - dependence**2) * noise
    return np.column_stack([stats.rankdata(first), stats.rankdata(second)])


def _exact_beta_tails(num_rows, point):
    """Exact beta CDFs and survival values of every integer rank at one point.

    I_u(r, n + 1 - r) = P(Binomial(n, u) >= r), so both tails are sums of
    binomial probabilities, built by recurrence in 50-digit decimal arithmetic
    from the float's exact value: nothing here comes from an incomplete beta
    function.

    Args:
        num_rows: n.
        point: u, in (0, 1).

    Returns:
        tuple[np.ndarray, np.ndarray]: The CDFs and the survival values for
            ranks 1 to n, each of shape (n,), rounded to float64.
    """
    with decimal.localcontext() as context:
        context.prec = _DECIMAL_DIGITS
        u = decimal.Decimal(float(point))
        odds = u / (1 - u)
        masses = [(1 - u) ** num_rows]
        for k in range(num_rows):
            masses.append(masses[-1] * (num_rows - k) / (k + 1) * odds)
        below = list(itertools.accumulate(masses))
        above = list(itertools.accumulate(reversed(masses)))[::-1]
        cdf = [float(value) for value in above[1:]]
        survival = [float(value) for value in below[:-1]]
    return np.array(cdf), np.array(survival)


class PairGridTest(parameterized.TestCase):
    """The empirical beta copula's pair margins on a product grid."""

    def test_matches_the_copula_cdf_with_ties(self):
        """C_ij(u_a, u_b) is the copula CDF with every other coordinate at 1."""
        ranks = _tied_ranks()
        cumulative, survival = reference.empirical_beta_pair_grid(ranks, _PAIR_POINTS)
        size = _PAIR_POINTS.size
        self.assertEqual(cumulative.shape, (_DIM, _DIM, size, size))
        self.assertEqual(survival.shape, (_DIM, _DIM, size, size))
        first, second = np.meshgrid(_PAIR_POINTS, _PAIR_POINTS, indexing="ij")
        for i, j in ((0, 1), (0, 2), (2, 1)):
            query = np.ones((size * size, _DIM))
            query[:, i] = first.ravel()
            query[:, j] = second.ravel()
            np.testing.assert_allclose(
                cumulative[i, j].ravel(),
                reference.empirical_beta_cdf(ranks, query),
                rtol=0.0,
                atol=_IDENTITY_ATOL,
            )

    def test_swapping_the_variables_transposes(self):
        """Entry [j, i] is the transpose of entry [i, j], for both arrays."""
        for values in reference.empirical_beta_pair_grid(_tied_ranks(), _PAIR_POINTS):
            np.testing.assert_array_equal(values, values.transpose(1, 0, 3, 2))

    def test_ends_give_zero_one_and_the_margins(self):
        """A grid line at 0 or 1 gives 0, 1, or the other variable's margin."""
        ranks = _tied_ranks()
        cumulative, survival = reference.empirical_beta_pair_grid(ranks, _PAIR_POINTS)
        margin = reference.empirical_beta_margin_cdf(ranks, _PAIR_POINTS)
        np.testing.assert_array_equal(cumulative[0, 1, 0], 0.0)
        np.testing.assert_array_equal(survival[0, 1, -1], 0.0)
        np.testing.assert_allclose(
            cumulative[0, 1, -1], margin[:, 1], rtol=0.0, atol=_IDENTITY_ATOL
        )
        np.testing.assert_allclose(
            survival[0, 1, 0], 1.0 - margin[:, 1], rtol=0.0, atol=_IDENTITY_ATOL
        )

    @parameterized.named_parameters(
        ("positive", 0.8), ("negative", -0.6), ("independent", 0.0)
    )
    def test_matches_exact_binomial_tails(self, dependence):
        """Both arrays match sums of exact binomial tails, row by row."""
        ranks = _dependent_ranks(_EXACT_ROWS, dependence)
        points = _PAIR_POINTS[1:-1]
        cumulative, survival = reference.empirical_beta_pair_grid(ranks, points)
        tails = [_exact_beta_tails(_EXACT_ROWS, point) for point in points]
        rows = ranks.astype(np.int64) - 1
        for values, side in ((cumulative, 0), (survival, 1)):
            table = np.column_stack([tail[side] for tail in tails])
            expected = table[rows[:, 0]].T @ table[rows[:, 1]] / _EXACT_ROWS
            np.testing.assert_allclose(
                values[0, 1], expected, rtol=0.0, atol=_EXACT_ATOL
            )
        if dependence > 0.0:
            # Both variables above 0.999: near 3e-5 here, with nothing lost.
            self.assertLess(expected[-1, -1], 1e-3)
            np.testing.assert_allclose(
                survival[0, 1, -1, -1], expected[-1, -1], rtol=_TAIL_RTOL
            )

    def test_survival_matches_inclusion_exclusion(self):
        """S_ij = 1 - C_i - C_j + C_ij, where the subtraction loses nothing."""
        ranks = _tied_ranks()
        points = _PAIR_POINTS[2:-2]
        cumulative, survival = reference.empirical_beta_pair_grid(ranks, points)
        margin = reference.empirical_beta_margin_cdf(ranks, points)
        for i, j in ((0, 1), (1, 2), (2, 2)):
            expected = 1.0 - margin[:, i, None] - margin[None, :, j] + cumulative[i, j]
            np.testing.assert_allclose(
                survival[i, j], expected, rtol=0.0, atol=_IDENTITY_ATOL
            )

    def test_survival_is_the_reflected_copula(self):
        """S(u, v) of ranks R is C(1 - u, 1 - v) of ranks n + 1 - R, tails included."""
        ranks = _tied_ranks()
        points = _PAIR_POINTS[1:-1]
        _, survival = reference.empirical_beta_pair_grid(ranks, points)
        reflected, _ = reference.empirical_beta_pair_grid(
            _NUM_ROWS + 1 - ranks, 1.0 - points
        )
        np.testing.assert_allclose(survival, reflected, rtol=_TAIL_RTOL)

    def test_rows_beyond_one_chunk(self):
        """More rows than one chunk give the sum over all the rows at once."""
        self.assertGreater(_CHUNKED_ROWS, reference._PAIR_GRID_ROW_CHUNK)
        ranks = _dependent_ranks(_CHUNKED_ROWS, 0.8)
        points = _PAIR_POINTS[1:-1]
        cumulative, survival = reference.empirical_beta_pair_grid(ranks, points)
        lower = special.betainc(
            ranks[:, :, None], _CHUNKED_ROWS + 1 - ranks[:, :, None], points
        )
        for values, table in ((cumulative, lower), (survival, 1.0 - lower)):
            expected = np.einsum("rig,rjh->ijgh", table, table) / _CHUNKED_ROWS
            np.testing.assert_allclose(values, expected, rtol=0.0, atol=_IDENTITY_ATOL)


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


# The correlations and degrees of freedom the plots' bivariate t values are
# held to: |rho| up to 0.999, df from 1 to 50.
_COPULA_RHOS = (-0.999, -0.95, -0.6, 0.0, 0.3, 0.8, 0.99, 0.999)
_COPULA_INTEGER_DFS = (1, 2, 5, 10, 30, 50)
_COPULA_FRACTIONAL_DFS = (1.5, 3.7, 25.2)
# Copula-scale points: the plot window's corners 0.001 and 0.999, the center,
# and points beside the diagonal, where a strong correlation puts its step.
_COPULA_POINTS = np.array(
    [
        [0.001, 0.001],
        [0.001, 0.999],
        [0.999, 0.999],
        [0.5, 0.5],
        [0.3, 0.7],
        [0.9, 0.05],
        [0.4, 0.41],
        [0.97, 0.969],
    ]
)
# The closed form against dblquad, and dblquad against a one-dimensional
# integral: they agree to 1.3e-15 over this whole sweep, and to 3.9e-14 on a
# 9 x 9 grid across the window (measured; the largest gap is dblquad's, at
# df = 50 and |rho| = 0.999). 1e-12 is 1,000 times tighter than the absolute
# 1e-9 the plots' values are held to.
_COPULA_ATOL = 1e-12
# dblquad's error estimate: at most 6.2e-13 over the sweep (measured); 1e-11
# keeps it 100 times below that 1e-9.
_COPULA_ERROR_BOUND = 1e-11
# scipy.integrate.quad's tolerances for the one-dimensional check, and the
# most subintervals it may use.
_CONDITIONAL_QUAD_EPS = 1e-14
_CONDITIONAL_QUAD_LIMIT = 200


def _conditional_integral(point, rho, df):
    """The bivariate t copula CDF as an integral of the conditional t CDF.

    Given X_1 = x, X_2 is a t with df + 1 degrees of freedom, location rho x
    and scale sqrt((1 - rho^2)(df + x^2) / (df + 1)), so
    P(X_1 <= h, X_2 <= k) is the integral of X_1's density times that CDF at
    k, over x up to h (Kotz & Nadarajah 2004), split at x = 0 and where the
    CDF's argument crosses 0.

    Args:
        point: The copula-scale point (u, v).
        rho: The correlation.
        df: The degrees of freedom.

    Returns:
        float: C(u, v) from ``scipy.integrate.quad``.
    """
    h, k = stats.t.ppf(point, df)

    def integrand(x):
        scale = math.sqrt((1.0 - rho * rho) * (df + x * x) / (df + 1.0))
        return stats.t.pdf(x, df) * stats.t.cdf((k - rho * x) / scale, df + 1.0)

    breaks = {0.0, k / rho} if rho else {0.0}
    edges = [-np.inf, *sorted(x for x in breaks if x < h), h]
    return sum(
        integrate.quad(
            integrand,
            start,
            stop,
            epsabs=_CONDITIONAL_QUAD_EPS,
            epsrel=_CONDITIONAL_QUAD_EPS,
            limit=_CONDITIONAL_QUAD_LIMIT,
        )[0]
        for start, stop in itertools.pairwise(edges)
    )


class BivariateTCopulaTest(parameterized.TestCase):
    """The bivariate t copula's CDF, in closed form and by dblquad."""

    @parameterized.product(df=_COPULA_INTEGER_DFS, rho=_COPULA_RHOS)
    def test_closed_form_matches_dblquad(self, df, rho):
        """At an integer df the two agree, with a small error estimate."""
        closed = reference.bivariate_t_copula_cdf(_COPULA_POINTS, rho, df)
        quadrature, error = reference.bivariate_t_copula_cdf_quad(
            _COPULA_POINTS, rho, df
        )
        self.assertEqual(closed.shape, (_COPULA_POINTS.shape[0],))
        self.assertEqual(error.shape, closed.shape)
        self.assertLess(error.max(), _COPULA_ERROR_BOUND)
        np.testing.assert_allclose(closed, quadrature, rtol=0.0, atol=_COPULA_ATOL)

    @parameterized.product(df=_COPULA_FRACTIONAL_DFS, rho=_COPULA_RHOS)
    def test_dblquad_matches_the_conditional_integral(self, df, rho):
        """At a df that isn't an integer, dblquad matches a 1-D integral."""
        quadrature, error = reference.bivariate_t_copula_cdf_quad(
            _COPULA_POINTS, rho, df
        )
        expected = [_conditional_integral(point, rho, df) for point in _COPULA_POINTS]
        self.assertLess(error.max(), _COPULA_ERROR_BOUND)
        np.testing.assert_allclose(quadrature, expected, rtol=0.0, atol=_COPULA_ATOL)

    @parameterized.product(df=(1, 2, 5, 50))
    def test_uncorrelated_identities(self, df):
        """At rho = 0, C(1/2, v) = v / 2 and C(u, v) + C(u, 1 - v) = u.

        Uncorrelated t variables aren't independent, so C(u, v) isn't u v.
        But (X_1, X_2) and (X_1, -X_2) have one law, which gives both
        identities.
        """
        v = _COPULA_POINTS[:, 1]
        half = np.column_stack([np.full(v.size, 0.5), v])
        np.testing.assert_allclose(
            reference.bivariate_t_copula_cdf(half, 0.0, df),
            v / 2,
            rtol=0.0,
            atol=_CLOSED_FORM_ATOL,
        )
        mirrored = np.column_stack([_COPULA_POINTS[:, 0], 1.0 - v])
        total = reference.bivariate_t_copula_cdf(
            _COPULA_POINTS, 0.0, df
        ) + reference.bivariate_t_copula_cdf(mirrored, 0.0, df)
        np.testing.assert_allclose(
            total, _COPULA_POINTS[:, 0], rtol=0.0, atol=_COPULA_ATOL
        )
        if df == 1:
            # Not independence: at (0.3, 0.7), C is 0.016 below 0.3 * 0.7.
            point = reference.bivariate_t_copula_cdf([[0.3, 0.7]], 0.0, df)
            self.assertGreater(abs(point[0] - 0.21), 1e-3)

    @parameterized.product(df=(1, 4, 30), rho=(-0.999, -0.6, 0.3, 0.999))
    def test_symmetries(self, df, rho):
        """C(u, v) = C(v, u), and C(u, v) = u + v - 1 + C(1 - u, 1 - v)."""
        values = reference.bivariate_t_copula_cdf(_COPULA_POINTS, rho, df)
        swapped = reference.bivariate_t_copula_cdf(_COPULA_POINTS[:, ::-1], rho, df)
        np.testing.assert_allclose(values, swapped, rtol=0.0, atol=_COPULA_ATOL)
        survival = reference.bivariate_t_copula_cdf(1.0 - _COPULA_POINTS, rho, df)
        np.testing.assert_allclose(
            values,
            _COPULA_POINTS.sum(axis=1) - 1.0 + survival,
            rtol=0.0,
            atol=_COPULA_ATOL,
        )

    def test_edges_give_zero_and_the_margins(self):
        """C(0, v) = 0, C(1, v) = v and C(u, 1) = u, for both references."""
        edges = np.array([[0.0, 0.4], [0.4, 0.0], [1.0, 0.4], [0.4, 1.0], [1.0, 1.0]])
        expected = [0.0, 0.0, 0.4, 0.4, 1.0]
        np.testing.assert_allclose(
            reference.bivariate_t_copula_cdf(edges, 0.8, 3),
            expected,
            rtol=0.0,
            atol=_COPULA_ATOL,
        )
        quadrature, error = reference.bivariate_t_copula_cdf_quad(edges, 0.8, 3.7)
        self.assertLess(error.max(), _COPULA_ERROR_BOUND)
        np.testing.assert_allclose(quadrature, expected, rtol=0.0, atol=_COPULA_ATOL)

    @parameterized.named_parameters(
        ("df_below_one", 0.5, 0.3),
        ("unit_rho", 3.0, -1.0),
    )
    def test_dblquad_rejects_invalid_parameters(self, df, rho):
        """A df below 1, where the integrand is unbounded, or |rho| = 1, raises."""
        with self.assertRaises(ValueError):
            reference.bivariate_t_copula_cdf_quad([[0.5, 0.5]], rho, df)


# Hand-counted: of the 10 pairs of rows, 7 are concordant and 1 is discordant
# (rows 2 and 4); rows 2 and 3 tie in the first column only, rows 3 and 4 in
# the second only. tau-b = (7 - 1) / sqrt((10 - 1) (10 - 1)) = 2 / 3.
_TAU_FIRST = np.array([1.0, 2.0, 2.0, 3.0, 4.0])
_TAU_SECOND = np.array([1.0, 3.0, 2.0, 2.0, 5.0])
_TAU_HAND_COUNT = 2.0 / 3.0
# tau-b is a ratio of small integers and one square root: a few ulps.
_TAU_ATOL = 1e-14


def _tau_b_by_counting(first, second):
    """Kendall's tau-b from a count over every pair of rows.

    Args:
        first: One column, shape (n,).
        second: The other column, shape (n,).

    Returns:
        float: (C - D) / sqrt((n0 - n1) (n0 - n2)).
    """
    upper = np.triu_indices(first.size, k=1)
    first_sign = np.sign(first[:, None] - first[None, :])[upper]
    second_sign = np.sign(second[:, None] - second[None, :])[upper]
    untied_first = np.count_nonzero(first_sign)
    untied_second = np.count_nonzero(second_sign)
    return np.sum(first_sign * second_sign) / math.sqrt(untied_first * untied_second)


class KendallTauBTest(absltest.TestCase):
    """Kendall's tau-b of two columns."""

    def test_matches_a_hand_count_with_ties(self):
        """Five rows with a tie in each column give 2/3."""
        self.assertAlmostEqual(
            reference.kendall_tau_b(_TAU_FIRST, _TAU_SECOND),
            _TAU_HAND_COUNT,
            delta=_TAU_ATOL,
        )

    def test_average_ranks_give_the_data_value(self):
        """Half-integer average ranks give the same tau-b as the data."""
        first = stats.rankdata(_TAU_FIRST)
        second = stats.rankdata(_TAU_SECOND)
        self.assertTrue(np.any(first != np.floor(first)))
        self.assertAlmostEqual(
            reference.kendall_tau_b(first, second), _TAU_HAND_COUNT, delta=_TAU_ATOL
        )

    def test_matches_a_count_of_every_pair(self):
        """On heavily tied rank columns it matches the count over all pairs."""
        ranks = _tied_ranks()
        for i, j in ((0, 1), (0, 2), (1, 2)):
            self.assertAlmostEqual(
                reference.kendall_tau_b(ranks[:, i], ranks[:, j]),
                _tau_b_by_counting(ranks[:, i], ranks[:, j]),
                delta=_TAU_ATOL,
            )

    def test_monotone_columns_give_plus_and_minus_one(self):
        """A column against itself gives 1, and against its negative -1."""
        column = _tied_ranks()[:, 0]
        self.assertAlmostEqual(
            reference.kendall_tau_b(column, column), 1.0, delta=_TAU_ATOL
        )
        self.assertAlmostEqual(
            reference.kendall_tau_b(column, -column), -1.0, delta=_TAU_ATOL
        )


_DENSITY_SEED = 20261218
_DENSITY_IDS = (101, 205, 330)
_DENSITY_ROW_STREAM_ID = 999
# Correlations of the normal data behind the ranks, and of the Student-t
# models: independence, strong positive dependence and negative dependence.
_DENSITY_CORRELATIONS = {
    "independent": np.eye(_DIM),
    "positive": np.full((_DIM, _DIM), 0.8) + 0.2 * np.eye(_DIM),
    "negative": np.array([[1.0, -0.6, -0.5], [-0.6, 1.0, 0.2], [-0.5, 0.2, 1.0]]),
}
# Rounding the data to halves ties about a fifth of each column's 40 values.
_DENSITY_TIE_GRID = 2.0
# The empirical beta scenario: variable 0 EQUAL to its 0.4 quantile, variable 1
# between its 0.3 and 0.8 quantiles, variable 2 FREE.
_DENSITY_MODES = np.array([_EQUAL, _INTERVAL, _FREE])
_DENSITY_EQUAL_PROBABILITY = 0.4
_DENSITY_INTERVAL = (0.3, 0.8)
# Query points as marginal probabilities, all inside the interval.
_DENSITY_PROBABILITIES = np.array([0.35, 0.45, 0.6, 0.75])
# The Student-t scenarios condition on a 0.7 quantile, off the median, so the
# conditional location isn't 0.
_T_DENSITY_EQUAL_PROBABILITY = 0.7
_T_DENSITY_CASES = (
    ("independent", np.eye(2), (_EQUAL, _FREE)),
    ("positive", np.array([[1.0, 0.8], [0.8, 1.0]]), (_EQUAL, _FREE)),
    ("negative", np.array([[1.0, -0.6], [-0.6, 1.0]]), (_EQUAL, _FREE)),
    ("two_free", _POSITIVE_DEFINITE, (_FREE, _EQUAL, _FREE)),
    ("two_equal", _POSITIVE_DEFINITE, (_EQUAL, _FREE, _EQUAL)),
)
# The central difference of a scenario's cdf: a step of 1e-5 in probability
# (1e-5 over the marginal's density, in the variable's units) leaves a
# truncation error of h^2 / 6 times the density's relative curvature and a
# rounding error of the cdf's noise over h. Measured against the references
# on these cases: at most 1.3e-8 relative for the empirical beta family and
# 7e-10 for the Student-t, falling 9 times per 3 times smaller step as a
# truncation error does. 1e-6 is the tolerance the library's densities are
# held to against these references.
_DENSITY_STEP = 1e-5
_DENSITY_RTOL = 1e-6
# A density's integral over its support by scipy's quad, asked for 1e-13:
# measured within 2e-15 of 1, with quad's own error estimate up to 1e-13.
# 1e-11 leaves room for that estimate.
_UNIT_MASS_EPS = 1e-13
_UNIT_MASS_ATOL = 1e-11
# The logits between which a FREE variable's density is integrated: the mass
# beyond +-40 is at most n e^-40 = 1.7e-16 for 40 rows' beta distributions,
# and of order e^-40 for the t copula, whose density is bounded.
_UNIT_MASS_LOGIT = 40.0
# Two sums of the same beta or t densities in a different order: a few ulps of
# each of 40 terms.
_SAME_DENSITY_RTOL = 1e-12
# An uncorrelated t copula conditioned on a 0.7 quantile: the density at the
# query points is 1.049 to 1.088 (measured), so it differs from 1 by more than
# 0.04; under independence it would be exactly 1.
_NOT_INDEPENDENT_GAP = 0.04
# The side of a full grid of two variables' values, 6 x 6 = 36 rows, each pair
# of levels once: the columns are exactly independent, with ties.
_GRID_LEVELS = 6


_density_marginals = functools.cache(_marginals)


def _density_ranks(name, ties):
    """Average ranks of normal data with one of the test correlations.

    Args:
        name: A key of ``_DENSITY_CORRELATIONS``.
        ties: Whether to round the data so that it has ties.

    Returns:
        np.ndarray: The (40, 3) ranks.
    """
    rng = np.random.default_rng(_DENSITY_SEED)
    cholesky = np.linalg.cholesky(_DENSITY_CORRELATIONS[name])
    data = rng.standard_normal((_NUM_ROWS, _DIM)) @ cholesky.T
    if ties:
        data = np.round(data * _DENSITY_TIE_GRID) / _DENSITY_TIE_GRID
    return stats.rankdata(data, axis=0)


def _beta_scenario(ranks, modes):
    """The library's empirical beta scenario of the given ranks and modes.

    Args:
        ranks: Unpadded average ranks, (n, d).
        modes: ``ConditionMode`` values, (d,): an EQUAL variable takes its 0.4
            quantile and an INTERVAL one the interval between its 0.3 and 0.8
            quantiles.

    Returns:
        EmpiricalBetaConditionalMetalogCopula: The scenario.
    """
    dim = ranks.shape[1]
    marginals = _density_marginals()[:dim]
    model = EmpiricalBetaMetalogCopula.from_ranks(
        ranks=jnp.asarray(ranks),
        marginals=marginals,
        variable_ids=jnp.asarray(_DENSITY_IDS[:dim]),
        row_stream_id=_DENSITY_ROW_STREAM_ID,
    )
    low, high = _DENSITY_INTERVAL
    lower = [
        float(marginal.ppf(_DENSITY_EQUAL_PROBABILITY if mode == _EQUAL else low))
        for marginal, mode in zip(marginals, modes, strict=True)
    ]
    upper = [float(marginal.ppf(high)) for marginal in marginals]
    return model.condition(jnp.asarray(modes), jnp.asarray(lower), jnp.asarray(upper))


def _beta_reference_pdf(scenario, t):
    """The mixture reference at the scenario's own stored fields.

    Args:
        scenario: The library's empirical beta scenario.
        t: Copula-scale logits, (m, d).

    Returns:
        np.ndarray: The (m, d) copula-scale densities.
    """
    parent = scenario.parent
    return reference.empirical_beta_conditional_marginal_pdf(
        np.asarray(parent.ranks)[: int(parent.num_rows)],
        np.asarray(scenario.modes),
        np.asarray(scenario.lower_logit),
        np.asarray(scenario.upper_logit),
        t,
    )


def _t_scenario(correlation, modes):
    """The library's Student-t scenario, with nu = 4 and the given modes.

    Args:
        correlation: The (d, d) correlation matrix.
        modes: ``ConditionMode`` values, (d,): an EQUAL variable takes its 0.7
            quantile.

    Returns:
        StudentTConditionalMetalogCopula: The scenario.
    """
    dim = len(modes)
    marginals = _density_marginals()[:dim]
    model = StudentTMetalogCopula.from_correlation(
        correlation=jnp.asarray(correlation),
        df=_T_DF,
        df_method=DegreesOfFreedomMethod.FIXED,
        projected=False,
        marginals=marginals,
        variable_ids=_DENSITY_IDS[:dim],
    )
    lower = [
        float(marginal.ppf(_T_DENSITY_EQUAL_PROBABILITY)) for marginal in marginals
    ]
    return model.condition(
        jnp.asarray(modes), jnp.asarray(lower), jnp.zeros(dim, dtype=jnp.float64)
    )


def _value_logits(scenario, x):
    """Each column's copula-scale logit, logit(F_j(x_j)), from the marginals.

    Args:
        scenario: A library scenario.
        x: Values, (m, d).

    Returns:
        np.ndarray: The (m, d) logits.
    """
    return np.column_stack(
        [
            np.asarray(marginal._cdf_logit(jnp.asarray(x[:, column])))
            for column, marginal in enumerate(scenario.parent.marginals)
        ]
    )


def _t_reference_pdf(scenario, t):
    """The conditional t reference at the scenario's own stored fields.

    Args:
        scenario: The library's Student-t scenario.
        t: Copula-scale logits, (m, d).

    Returns:
        np.ndarray: The (m, d) copula-scale densities.
    """
    parent = scenario.parent
    lower = np.asarray(scenario.lower, dtype=np.float64)
    return reference.student_t_conditional_marginal_pdf(
        np.asarray(parent.correlation),
        float(parent.df),
        np.asarray(scenario.modes),
        _value_logits(scenario, lower[None, :])[0],
        t,
    )


def _query_values(scenario):
    """Each variable's values at the query probabilities, with their densities.

    Args:
        scenario: A library scenario.

    Returns:
        tuple[np.ndarray, np.ndarray]: The (4, d) values x and the marginals'
        densities f_j(x_j) at them, from the public ``ppf`` and ``pdf``.
    """
    p = jnp.asarray(_DENSITY_PROBABILITIES)
    marginals = scenario.parent.marginals
    values = np.column_stack([np.asarray(marginal.ppf(p)) for marginal in marginals])
    densities = np.column_stack([np.asarray(marginal.pdf(p)) for marginal in marginals])
    return values, densities


def _cdf_difference(scenario, x, marginal_density):
    """Each variable's copula-scale conditional density from the scenario's cdf.

    The central difference of ``scenario.cdf`` is the density on the
    variable's own scale, f(x) = c(F_j(x)) f_j(x); dividing by the marginal's
    density f_j(x) gives c. The step is ``_DENSITY_STEP`` in probability.

    Args:
        scenario: A library scenario.
        x: Values, (m, d).
        marginal_density: The marginals' densities at x, (m, d).

    Returns:
        np.ndarray: The (m, d) densities with respect to u.
    """

    def cdf(values):
        return np.asarray(scenario.cdf(jnp.asarray(values)))

    slopes = reference.central_difference(cdf, x, _DENSITY_STEP / marginal_density)
    return slopes / marginal_density


def _unit_mass(density, column, limits):
    """The integral over u of one column of a copula-scale density.

    Integrated over the logit t, with du = u (1 - u) dt, so both tails are
    resolved.

    Args:
        density: Maps (1, d) logits to (1, d) densities with respect to u.
        column: The variable integrated.
        limits: The logits integrated between, a pair.

    Returns:
        float: The integral.
    """
    dim = len(_DENSITY_IDS)

    def integrand(t):
        point = np.zeros((1, dim))
        point[0, column] = t
        return density(point)[0, column] * special.expit(t) * special.expit(-t)

    value, _ = integrate.quad(
        integrand, *limits, epsabs=_UNIT_MASS_EPS, epsrel=_UNIT_MASS_EPS, limit=200
    )
    return value


def _dependence_cases():
    """Named (dependence, ties) cases for the empirical beta densities.

    Returns:
        list[tuple]: One (name, dependence, ties) entry per combination.
    """
    return [
        (f"{name}_{'ties' if ties else 'no_ties'}", name, ties)
        for name in _DENSITY_CORRELATIONS
        for ties in (False, True)
    ]


class EmpiricalBetaMarginalDensityTest(parameterized.TestCase):
    """The beta mixture is each variable's conditional density."""

    @parameterized.named_parameters(*_dependence_cases())
    def test_integrates_to_one(self, dependence, ties):
        """An INTERVAL variable's density has mass 1 on its interval, a FREE one's on (0, 1)."""
        scenario = _beta_scenario(_density_ranks(dependence, ties), _DENSITY_MODES)
        interval = (float(scenario.lower_logit[1]), float(scenario.upper_logit[1]))
        whole = (-_UNIT_MASS_LOGIT, _UNIT_MASS_LOGIT)
        for column, limits in ((1, interval), (2, whole)):
            mass = _unit_mass(
                functools.partial(_beta_reference_pdf, scenario), column, limits
            )
            self.assertAlmostEqual(mass, 1.0, delta=_UNIT_MASS_ATOL)

    @parameterized.named_parameters(*_dependence_cases())
    def test_is_the_derivative_of_the_scenario_cdf(self, dependence, ties):
        """INTERVAL and FREE columns match the central difference of ``cdf``."""
        scenario = _beta_scenario(_density_ranks(dependence, ties), _DENSITY_MODES)
        x, marginal_density = _query_values(scenario)
        mixture = _beta_reference_pdf(scenario, _value_logits(scenario, x))
        difference = _cdf_difference(scenario, x, marginal_density)
        np.testing.assert_allclose(
            mixture[:, 1:], difference[:, 1:], rtol=_DENSITY_RTOL
        )

    def test_equal_has_no_density_and_an_interval_none_outside(self):
        """An EQUAL column is nan, and an INTERVAL column 0 off (lower, upper]."""
        scenario = _beta_scenario(_density_ranks("positive", True), _DENSITY_MODES)
        lower = float(scenario.lower_logit[1])
        upper = float(scenario.upper_logit[1])
        t = np.zeros((6, _DIM))
        t[:, 1] = [lower - 1.0, lower, upper, upper + 1.0, -np.inf, np.inf]
        density = _beta_reference_pdf(scenario, t)
        self.assertTrue(np.all(np.isnan(density[:, 0])))
        np.testing.assert_array_equal(density[[0, 1, 3, 4, 5], 1], 0.0)
        self.assertGreater(density[2, 1], 0.0)

    def test_is_uniform_without_conditions_or_ties(self):
        """With every mode FREE and no ties, each margin's density is 1."""
        t = _query_logits()
        density = reference.empirical_beta_conditional_marginal_pdf(
            _density_ranks("positive", False),
            np.full(_DIM, _FREE),
            np.zeros(_DIM),
            np.zeros(_DIM),
            t,
        )
        np.testing.assert_allclose(density, 1.0, rtol=_SAME_DENSITY_RTOL)

    @parameterized.named_parameters(("equal", _EQUAL), ("interval", _INTERVAL))
    def test_independent_columns_ignore_the_condition(self, mode):
        """On a full grid of two variables, conditioning on one changes nothing."""
        levels = np.arange(_GRID_LEVELS, dtype=np.float64)
        first, second = np.meshgrid(levels, levels, indexing="ij")
        ranks = stats.rankdata(np.column_stack([first.ravel(), second.ravel()]), axis=0)
        t = np.column_stack([np.zeros_like(_LOGITS), _LOGITS])
        conditioned = reference.empirical_beta_conditional_marginal_pdf(
            ranks,
            np.array([mode, _FREE]),
            np.array([-0.5, 0.0]),
            np.array([1.5, 0.0]),
            t,
        )
        unconditioned = reference.empirical_beta_conditional_marginal_pdf(
            ranks, np.array([_FREE, _FREE]), np.zeros(2), np.zeros(2), t
        )
        np.testing.assert_allclose(
            conditioned[:, 1], unconditioned[:, 1], rtol=_SAME_DENSITY_RTOL
        )


class StudentTMarginalDensityTest(parameterized.TestCase):
    """The conditional t over the t_nu density is each variable's conditional density."""

    @parameterized.named_parameters(*_T_DENSITY_CASES)
    def test_integrates_to_one(self, correlation, modes):
        """Every free variable's density has mass 1 on (0, 1)."""
        scenario = _t_scenario(correlation, modes)
        for column in np.flatnonzero(np.asarray(modes) != _EQUAL):
            mass = _unit_mass(
                functools.partial(_t_reference_pdf, scenario),
                column,
                (-_UNIT_MASS_LOGIT, _UNIT_MASS_LOGIT),
            )
            self.assertAlmostEqual(mass, 1.0, delta=_UNIT_MASS_ATOL)

    @parameterized.named_parameters(*_T_DENSITY_CASES)
    def test_is_the_derivative_of_the_scenario_cdf(self, correlation, modes):
        """Free columns match the central difference of ``cdf``; EQUAL ones are nan."""
        scenario = _t_scenario(correlation, modes)
        x, marginal_density = _query_values(scenario)
        conditional = _t_reference_pdf(scenario, _value_logits(scenario, x))
        difference = _cdf_difference(scenario, x, marginal_density)
        free = np.asarray(modes) != _EQUAL
        np.testing.assert_allclose(
            conditional[:, free], difference[:, free], rtol=_DENSITY_RTOL
        )
        self.assertTrue(np.all(np.isnan(conditional[:, ~free])))

    def test_is_uniform_without_conditions(self):
        """With every mode FREE each margin's density is 1, whatever the correlation."""
        density = reference.student_t_conditional_marginal_pdf(
            _POSITIVE_DEFINITE,
            _T_DF,
            np.full(_DIM, _FREE),
            np.zeros(_DIM),
            _query_logits(),
        )
        np.testing.assert_allclose(density, 1.0, rtol=_SAME_DENSITY_RTOL)

    def test_uncorrelated_is_not_independent(self):
        """At zero correlation and finite nu, a condition still moves the density off 1."""
        scenario = _t_scenario(np.eye(2), (_EQUAL, _FREE))
        x, _ = _query_values(scenario)
        density = _t_reference_pdf(scenario, _value_logits(scenario, x))[:, 1]
        self.assertGreater(np.min(np.abs(density - 1.0)), _NOT_INDEPENDENT_GAP)


class CentralDifferenceTest(absltest.TestCase):
    """The central difference is exact for a quadratic."""

    def test_differentiates_a_quadratic_with_one_step_or_many(self):
        """(x^2)' = 2 x for any step, with no truncation error."""
        x = np.array([[0.5, -1.25], [2.0, 3.0]])
        steps = np.array([[0.25, 0.5], [0.125, 1.0]])
        for step in (0.5, steps):
            # x, the steps and every square are exact binary fractions.
            np.testing.assert_array_equal(
                reference.central_difference(np.square, x, step), 2.0 * x
            )


if __name__ == "__main__":
    absltest.main()
