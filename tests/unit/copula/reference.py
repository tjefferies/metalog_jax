# Copyright: Travis Jefferies 2026
"""Test-only NumPy and scipy reference implementations for metalog_jax.copula.

The copula tests compare the library's JAX results against the independent
references in this module. They are written with NumPy and scipy, and exist
only for tests: nothing in ``metalog_jax/`` may import this module.

Empirical beta copula (Segers, Sibuya & Tsukahara 2017, eqs. (2.2)-(2.4)),
written directly from the paper's formulas with ``scipy.stats.beta``, one
evaluation per data row and query point:

- ``empirical_beta_cdf(ranks, u)``: the copula CDF, eq. (2.2).
- ``empirical_beta_margin_cdf(ranks, u)``: each variable's one-variable
  margin of that CDF, C_j(u) = C(1, ..., u, ..., 1), with
  ``scipy.special.betainc``.
- ``empirical_beta_pair_grid(ranks, u)``: every pair margin's cumulative and
  survival (joint exceedance) values on the product grid u x u, from each
  row's ``scipy.special.betainc`` and ``betaincc``.
- ``empirical_beta_logpdf(ranks, u)`` and ``empirical_beta_pdf(ranks, u)``:
  the copula density, eq. (2.4), and its logarithm.
- ``empirical_beta_rvs(ranks, rng, size)``: samples from the mixture
  representation, eq. (2.3).
- ``empirical_beta_rvs_from_uniforms(ranks, u_row, u_vars)``: the same mixture
  sampled by inverse transform from given uniforms.

Each takes the unpadded average ranks of the data, an (n, d) array with values
in {1, 1.5, ..., n}. Row i and variable j define the beta distribution
Beta(R_ij, n + 1 - R_ij); with ties, the half-integer average ranks define it
the same way.

Empirical beta conditionals, written from the closed-form conditional formulas
with ``scipy.special.betainc``, one evaluation per data row:

- ``EmpiricalBetaConditionalCopula(ranks, modes, lower_logit, upper_logit)``:
  the conditioned copula, with conditions and query points given as
  copula-scale logits t = logit(u). Its row weights, per-dimension conditional
  CDF, conditional copula log density, and per-dimension quantiles by
  ``scipy.optimize.brentq``.
- ``EmpiricalBetaConditionalReference(ranks, marginals, modes, lower, upper)``:
  the same conditioned model on the value scale, the scale of
  ``MetalogCopula.condition``. It converts values to logits with each
  marginal's ``_cdf_logit`` and logits back to values with ``_ppf_logit``.

A condition is a ``ConditionMode`` per variable: ``FREE`` ignores ``lower`` and
``upper``, ``EQUAL`` reads its value from ``lower``, and ``INTERVAL`` is
(lower, upper], with infinite ends allowed. Interval masses are computed on the
small side, 1 - I_u(a, b) as I_{1 - u}(b, a) from the logit, so a mass of 1e-12
in either tail keeps its relative accuracy.

Student-t copula, each written from its paper:

- ``higham_nearest_correlation(matrix, iterations=..., tolerance=...)``: the
  nearest correlation matrix in the Frobenius norm, by Higham's (2002)
  alternating projections with Dykstra's correction.
  ``floor_eigenvalues(matrix, floor)``: the repair the library runs after it,
  eigenvalues clipped to a floor and the matrix rescaled to a unit diagonal.
- ``dunnett_sobel_cdf(upper, rho, df)``: the bivariate Student-t CDF in closed
  form for an integer df (Dunnett & Sobel 1954), in the recursive form of
  Genz (2004, section 2.2).
- ``bivariate_t_copula_cdf(u, rho, df)``: the bivariate Student-t copula's
  CDF at copula-scale points, the closed form at the t quantiles of the
  points, for an integer df.
- ``bivariate_t_copula_cdf_quad(u, rho, df)``: the same CDF for any df of at
  least 1, by ``scipy.integrate.dblquad`` of the pair's density, with the
  quadrature's error estimate.
- ``StudentTConditionalReference(correlation, df, modes, values)``: the
  standard multivariate t conditioned on its ``EQUAL`` variables, from
  index-sliced matrices (Kotz & Nadarajah 2004, section 1.11), with values on
  the t scale, and per-dimension CDFs and quantiles and the joint conditional
  log density from ``scipy.stats.t`` and ``scipy.stats.multivariate_t``.

Dependence:

- ``kendall_tau_b(first, second)``: Kendall's tau-b of two columns, by
  ``scipy.stats.kendalltau``.

Each variable's conditional density on the copula scale: the density of
U_k = F_k(X_k) with respect to u in (0, 1) given a scenario's conditions, so
X_k's own conditional density is it times the marginal's density:

- ``empirical_beta_conditional_marginal_pdf(ranks, modes, lower_logit,
  upper_logit, t)``: the mixture of ``scipy.stats.beta`` densities over the
  rows, weighted by the other variables' conditions and truncated to an
  ``INTERVAL`` variable's own interval.
- ``student_t_conditional_marginal_pdf(correlation, df, modes, value_logit,
  t)``: the univariate conditional t density at the t_nu quantile of u, over
  the t_nu density there, with ``scipy.stats.t``.
- ``central_difference(function, x, step)``: the numerical derivative of any
  elementwise function, for differentiating a scenario's ``cdf``.
"""

import itertools
import math
from collections.abc import Callable

import numpy as np
from scipy import integrate, optimize, special, stats

from metalog_jax.copula.enums import ConditionMode


def _beta_parameters(ranks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the beta parameters (R_ij, n + 1 - R_ij) of every row and variable.

    Args:
        ranks: Average ranks, shape (n, d).

    Returns:
        The pair (a, b) of float64 arrays, each of shape (n, d).
    """
    a = np.asarray(ranks, dtype=np.float64)
    n = a.shape[0]
    return a, n + 1 - a


def empirical_beta_cdf(ranks: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Evaluate the empirical beta copula CDF, eq. (2.2) of Segers et al. (2017).

    C(u) = (1/n) sum_i prod_j F_{n,R_ij}(u_j), where F_{n,r} is the CDF of
    Beta(r, n + 1 - r).

    Args:
        ranks: Average ranks, shape (n, d).
        u: Query points in [0, 1]^d, shape (m, d).

    Returns:
        The copula CDF at each query point, shape (m,).
    """
    a, b = _beta_parameters(ranks)
    points = np.asarray(u, dtype=np.float64)
    return np.array(
        [np.mean(np.prod(stats.beta.cdf(point, a, b), axis=1)) for point in points]
    )


def empirical_beta_margin_cdf(ranks: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Evaluate each variable's one-variable margin of the empirical beta copula.

    C_j(u) = C(1, ..., u, ..., 1) = (1/n) sum_i I_u(R_ij, n + 1 - R_ij), the
    mean over the rows of the regularized incomplete beta function. Without
    ties, column j's ranks are a permutation of 1 to n and C_j(u) = u; with
    ties, the average ranks give a margin that isn't uniform.

    Args:
        ranks: Average ranks, shape (n, d).
        u: Points in [0, 1], shape (m,), the same for every variable.

    Returns:
        The margins' cumulative values, shape (m, d): column j is C_j at the
        points.
    """
    a, b = _beta_parameters(ranks)
    points = np.asarray(u, dtype=np.float64)
    return np.mean(special.betainc(a, b, points[:, None, None]), axis=1)


# Rows summed per matrix product in the pair grid: 4,096 rows of d * (G + 1)
# doubles are 4.3 MB at d = 4 and 33 grid lines, whatever n is.
_PAIR_GRID_ROW_CHUNK = 4096


def _beta_tail_tables(
    a: np.ndarray, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return each distinct rank's beta CDF and survival function at the points.

    A column without ties holds every rank from 1 to n once, so the columns
    share their beta distributions: each distinct rank is evaluated once, and
    the rows look their values up.

    Args:
        a: Average ranks, shape (n, d), float64.
        points: The grid lines, shape (m,).

    Returns:
        The triple (lower, upper, index). lower[r, g] = I_{u_g}(a_r, n + 1 - a_r)
        from ``betainc`` and upper[r, g] = 1 - lower[r, g] from ``betaincc``,
        each of shape (distinct ranks, m); index, of shape (n, d), holds each
        row and variable's position among the distinct ranks.
    """
    n = a.shape[0]
    distinct, index = np.unique(a, return_inverse=True)
    first = distinct[:, None]
    second = n + 1 - first
    lower = special.betainc(first, second, points)
    upper = special.betaincc(first, second, points)
    return lower, upper, index.reshape(a.shape)


def _mean_cross_products(table: np.ndarray, index: np.ndarray) -> np.ndarray:
    """Return the mean over the rows of every product of two variables' values.

    Args:
        table: Each distinct rank's values at the m grid lines, shape
            (distinct ranks, m).
        index: Each row and variable's position in the table, shape (n, d).

    Returns:
        The (d, d, m, m) array whose entry [i, j, a, b] is
        (1/n) sum_r table[index[r, i], a] * table[index[r, j], b].
    """
    n, d = index.shape
    m = table.shape[1]
    total = np.zeros((d * m, d * m))
    for start in range(0, n, _PAIR_GRID_ROW_CHUNK):
        rows = table[index[start : start + _PAIR_GRID_ROW_CHUNK]].reshape(-1, d * m)
        total += rows.T @ rows
    return (total / n).reshape(d, m, d, m).transpose(0, 2, 1, 3)


def empirical_beta_pair_grid(
    ranks: np.ndarray, u: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate every pair margin of the empirical beta copula on a product grid.

    Integrating a variable out of the copula's density replaces its beta
    factor by 1, so the margin of variables i and j is the empirical beta
    copula of their two rank columns (Segers, Sibuya & Tsukahara 2017,
    eq. (2.2)). With F_ri the CDF of Beta(R_ri, n + 1 - R_ri):

        C_ij(u_a, u_b) = (1/n) sum_r F_ri(u_a) F_rj(u_b),
        S_ij(u_a, u_b) = (1/n) sum_r (1 - F_ri(u_a)) (1 - F_rj(u_b)).

    S_ij is the probability that both variables exceed their grid lines. Each
    1 - F comes from ``scipy.special.betaincc``, not from a subtraction, so a
    small S_ij in the upper tail keeps its relative accuracy.

    Args:
        ranks: Average ranks, shape (n, d).
        u: The grid lines in [0, 1], shape (m,), the same for every variable.

    Returns:
        The pair (cumulative, survival), each of shape (d, d, m, m). Entry
        [i, j, a, b] is the value at variable i = u[a] and variable j = u[b],
        so [j, i] is the transpose of [i, j]. Entry [i, i] is the pair of a
        variable with itself, not its one-variable margin.
    """
    a, _ = _beta_parameters(ranks)
    points = np.asarray(u, dtype=np.float64)
    lower, upper, index = _beta_tail_tables(a, points)
    return _mean_cross_products(lower, index), _mean_cross_products(upper, index)


def empirical_beta_logpdf(ranks: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Evaluate the log of the empirical beta copula density, eq. (2.4).

    log c(u) = logsumexp_i(sum_j log f_{n,R_ij}(u_j)) - log n, where f_{n,r}
    is the density of Beta(r, n + 1 - r) (Segers, Sibuya & Tsukahara 2017).
    The sum stays in log space, so it is accurate deep in the tails.

    Args:
        ranks: Average ranks, shape (n, d).
        u: Query points, shape (m, d).

    Returns:
        The log copula density at each query point, shape (m,); -inf where a
        coordinate lies outside [0, 1].
    """
    a, b = _beta_parameters(ranks)
    n = a.shape[0]
    points = np.asarray(u, dtype=np.float64)
    return np.array(
        [
            special.logsumexp(np.sum(stats.beta.logpdf(point, a, b), axis=1))
            - np.log(n)
            for point in points
        ]
    )


def empirical_beta_pdf(ranks: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Evaluate the empirical beta copula density, eq. (2.4) of Segers et al. (2017).

    c(u) = (1/n) sum_i prod_j f_{n,R_ij}(u_j), computed as the exponential of
    ``empirical_beta_logpdf``.

    Args:
        ranks: Average ranks, shape (n, d).
        u: Query points, shape (m, d).

    Returns:
        The copula density at each query point, shape (m,).
    """
    return np.exp(empirical_beta_logpdf(ranks, u))


def empirical_beta_rvs(
    ranks: np.ndarray, rng: np.random.Generator, size: int
) -> np.ndarray:
    """Sample the empirical beta copula from its mixture form, eq. (2.3).

    Each sample picks a row i uniformly from the n rows, then draws each
    U_j ~ Beta(R_ij, n + 1 - R_ij) independently (Segers, Sibuya & Tsukahara
    2017).

    Args:
        ranks: Average ranks, shape (n, d).
        rng: The NumPy generator that supplies the randomness.
        size: The number of samples.

    Returns:
        The samples, shape (size, d).
    """
    a, b = _beta_parameters(ranks)
    rows = rng.integers(a.shape[0], size=size)
    return rng.beta(a[rows], b[rows])


def empirical_beta_rvs_from_uniforms(
    ranks: np.ndarray, u_row: np.ndarray, u_vars: np.ndarray
) -> np.ndarray:
    """Sample the mixture of eq. (2.3) by inverse transform from given uniforms.

    The row is i = min(floor(u_row * n), n - 1), and variable j's value is the
    Beta(R_ij, n + 1 - R_ij) quantile at u_vars[:, j] (Segers, Sibuya &
    Tsukahara 2017).

    Args:
        ranks: Average ranks, shape (n, d).
        u_row: One uniform per sample that picks its row, shape (size,).
        u_vars: One uniform per sample and variable, shape (size, d).

    Returns:
        The samples, shape (size, d).
    """
    a, b = _beta_parameters(ranks)
    n = a.shape[0]
    rows = np.minimum(
        np.floor(np.asarray(u_row, dtype=np.float64) * n).astype(np.int64), n - 1
    )
    return stats.beta.ppf(np.asarray(u_vars, dtype=np.float64), a[rows], b[rows])


# The conditional reference's own tuning, documented where it's used:
# - log(1/2): the side whose tail is at most 1/2 is the small side of an
#   interval mass, where a difference of two tails keeps relative accuracy;
# - the quantile search's logit bracket, +-800: sigmoid(-800) underflows to 0,
#   so every beta tail is exactly 0 or 1 there, and the bracket holds the root;
# - brentq's tolerances: an absolute 1e-15 on the logit plus scipy's smallest
#   relative tolerance, 4 machine epsilons, so a quantile's logit is resolved to
#   its float64 spacing, far inside the relative 1e-8 it's compared to.
_LOG_HALF = np.log(0.5)
_LOGIT_SEARCH = 800.0
_SEARCH_XTOL = 1e-15
_SEARCH_RTOL = 4.0 * np.finfo(np.float64).eps


def _log_sigmoid(t: np.ndarray) -> np.ndarray:
    """Return log(sigmoid(t)) = log u, exact in both tails.

    Args:
        t: Logits, any shape.

    Returns:
        log u, with the shape of t: -inf at t = -inf and 0 at t = +inf.
    """
    return -np.logaddexp(0.0, -np.asarray(t, dtype=np.float64))


def _log_beta_density_at_logit(
    a: np.ndarray, b: np.ndarray, t: np.ndarray
) -> np.ndarray:
    """Return the log density of Beta(a, b) at u = sigmoid(t).

    (a - 1) log u + (b - 1) log(1 - u) - log B(a, b), with log u and
    log(1 - u) taken from the logit, so the density keeps its accuracy where u
    rounds to 0 or 1. An infinite t lies outside the open support: -inf.

    Args:
        a: First beta parameters, broadcastable with t.
        b: Second beta parameters, broadcastable with t.
        t: Logits of the points.

    Returns:
        The log densities, broadcast.
    """
    t = np.asarray(t, dtype=np.float64)
    finite = np.isfinite(t)
    safe_t = np.where(finite, t, 0.0)
    log_density = (
        (a - 1) * _log_sigmoid(safe_t)
        + (b - 1) * _log_sigmoid(-safe_t)
        - special.betaln(a, b)
    )
    return np.where(finite, log_density, -np.inf)


def _log_lower_tail(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Return log I_u(a, b), the log beta CDF at u = sigmoid(t).

    Args:
        a: First beta parameters, broadcastable with t.
        b: Second beta parameters, broadcastable with t.
        t: Logits of the points.

    Returns:
        The log lower tails, broadcast: -inf at t = -inf.
    """
    with np.errstate(divide="ignore"):
        return np.log(special.betainc(a, b, special.expit(t)))


def _log_upper_tail(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Return log(1 - I_u(a, b)), the log beta survival at u = sigmoid(t).

    1 - I_u(a, b) = I_{1-u}(b, a), and 1 - u = sigmoid(-t) is exact from the
    logit. ``betaincc(a, b, u)`` is the same tail in exact arithmetic, but
    would take a u that has rounded toward 1, and lose the relative accuracy of
    a small upper tail.

    Args:
        a: First beta parameters, broadcastable with t.
        b: Second beta parameters, broadcastable with t.
        t: Logits of the points.

    Returns:
        The log upper tails, broadcast: -inf at t = +inf.
    """
    with np.errstate(divide="ignore"):
        return np.log(special.betainc(b, a, special.expit(-t)))


def _log_diff_exp(big: np.ndarray, small: np.ndarray) -> np.ndarray:
    """Return log(exp(big) - exp(small)) for big >= small, in log space.

    Args:
        big: The larger log terms.
        small: The smaller log terms, broadcastable with big.

    Returns:
        The log differences, broadcast: -inf where the terms are equal.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        difference = big + np.log(-np.expm1(small - big))
    return np.where(big == -np.inf, -np.inf, difference)


def _log_interval_mass(
    a: np.ndarray, b: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> np.ndarray:
    """Return log P(sigmoid(lower) < U <= sigmoid(upper)) for U ~ Beta(a, b).

    The mass is taken on whichever side keeps precision: the difference of two
    lower tails when the upper end's lower tail is at most 1/2, the difference
    of two upper tails when the lower end's upper tail is at most 1/2, and
    otherwise 1 minus both small tails. Each tail comes from the logit, and the
    differences stay in log space.

    Args:
        a: First beta parameters, broadcastable with the bounds.
        b: Second beta parameters, broadcastable with the bounds.
        lower: Logits of the lower ends.
        upper: Logits of the upper ends, at least the lower ends.

    Returns:
        The log masses, broadcast: -inf for an empty interval.
    """
    lower_tail_at_lower = _log_lower_tail(a, b, lower)
    lower_tail_at_upper = _log_lower_tail(a, b, upper)
    upper_tail_at_lower = _log_upper_tail(a, b, lower)
    upper_tail_at_upper = _log_upper_tail(a, b, upper)
    below = _log_diff_exp(lower_tail_at_upper, lower_tail_at_lower)
    above = _log_diff_exp(upper_tail_at_lower, upper_tail_at_upper)
    # Tail intervals give log1p(x < -1) = nan here; np.where then takes another side
    with np.errstate(divide="ignore", invalid="ignore"):
        middle = np.log1p(-(np.exp(lower_tail_at_lower) + np.exp(upper_tail_at_upper)))
    return np.where(
        lower_tail_at_upper <= _LOG_HALF,
        below,
        np.where(upper_tail_at_lower <= _LOG_HALF, above, middle),
    )


class EmpiricalBetaConditionalCopula:
    """The conditioned empirical beta copula on the logit scale.

    Row i's log weight is log(1/n), plus the log beta density of each
    ``EQUAL`` variable at its value, plus the log mass of each ``INTERVAL``
    variable's interval. A ``FREE`` variable adds nothing, and an interval from
    -inf to +inf adds log 1 = 0. Every per-dimension result for variable k
    uses the weights without k's own interval mass, so k's conditional law is
    the mixture of Beta(R_ik, n + 1 - R_ik) truncated to k's interval.

    Attributes:
        modes: The ``ConditionMode`` value of each variable, shape (d,).
        lower_logit: Each variable's lower end as a logit: the value's logit for
            ``EQUAL``, the interval's lower end for ``INTERVAL``, -inf for
            ``FREE``. Shape (d,).
        upper_logit: Each ``INTERVAL`` variable's upper end as a logit, +inf
            for the other modes. Shape (d,).
        log_weights: Each row's log weight, shape (n,), including log(1/n).
        log_normalizer: log Z, the logsumexp of ``log_weights``.
        log_interval_probability: log P of all ``INTERVAL`` conditions together,
            given the ``EQUAL`` conditions; 0 with no ``INTERVAL`` variable.
    """

    def __init__(
        self,
        ranks: np.ndarray,
        modes: np.ndarray,
        lower_logit: np.ndarray,
        upper_logit: np.ndarray,
    ) -> None:
        """Condition the copula of the given ranks.

        Args:
            ranks: Unpadded average ranks, shape (n, d).
            modes: ``ConditionMode`` values, shape (d,).
            lower_logit: Logits of the ``EQUAL`` values and of the ``INTERVAL``
                lower ends, shape (d,); ignored for ``FREE``.
            upper_logit: Logits of the ``INTERVAL`` upper ends, shape (d,);
                ignored for the other modes.
        """
        self._a, self._b = _beta_parameters(ranks)
        self.modes = np.asarray(modes, dtype=np.int64)
        self._equal = self.modes == ConditionMode.EQUAL.value
        self._interval = self.modes == ConditionMode.INTERVAL.value
        self.lower_logit = np.where(
            self._equal | self._interval,
            np.asarray(lower_logit, dtype=np.float64),
            -np.inf,
        )
        self.upper_logit = np.where(
            self._interval, np.asarray(upper_logit, dtype=np.float64), np.inf
        )
        num_rows = self._a.shape[0]
        equal_terms = _log_beta_density_at_logit(self._a, self._b, self.lower_logit)
        self._log_equal_weights = np.sum(
            np.where(self._equal, equal_terms, 0.0), axis=1
        ) - np.log(num_rows)
        masses = _log_interval_mass(
            self._a, self._b, self.lower_logit, self.upper_logit
        )
        self._log_masses = np.where(self._interval, masses, 0.0)
        self.log_weights = self._log_equal_weights + np.sum(self._log_masses, axis=1)
        self.log_normalizer = special.logsumexp(self.log_weights)
        self.log_interval_probability = self.log_normalizer - special.logsumexp(
            self._log_equal_weights
        )

    def _log_weights_without(self, column: int) -> np.ndarray:
        """Return the row log weights without one variable's interval mass.

        Args:
            column: The variable k.

        Returns:
            The (n,) log weights over every other variable's conditions.
        """
        others = np.delete(self._log_masses, column, axis=1)
        return self._log_equal_weights + np.sum(others, axis=1)

    def _log_cdf_pair(
        self, column: int, t: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return log G_k(t) and log(1 - G_k(t)) for a non-``EQUAL`` variable.

        G_k(t) = sum_i w_i mass_i(lower, t) / sum_i w_i mass_i(lower, upper),
        with t clipped to k's interval, w_i the weights without k's own mass
        and each mass on its small side. 1 - G_k uses mass_i(t, upper), so both
        tails of G_k keep their relative accuracy.

        Args:
            column: The variable k.
            t: Logits of the query points, shape (m,).

        Returns:
            The pair of (m,) log probabilities.
        """
        a = self._a[:, column]
        b = self._b[:, column]
        lower = self.lower_logit[column]
        upper = self.upper_logit[column]
        clipped = np.clip(np.asarray(t, dtype=np.float64), lower, upper)[:, None]
        log_weights = self._log_weights_without(column)
        log_total = special.logsumexp(
            log_weights + _log_interval_mass(a, b, lower, upper)
        )
        below = _log_interval_mass(a, b, lower, clipped)
        above = _log_interval_mass(a, b, clipped, upper)
        log_cdf = special.logsumexp(log_weights + below, axis=1) - log_total
        log_sf = special.logsumexp(log_weights + above, axis=1) - log_total
        return log_cdf, log_sf

    def copula_cdf(self, t: np.ndarray) -> np.ndarray:
        """Return each variable's conditional CDF at the given logits.

        A non-``EQUAL`` variable gives G_k(t); an ``EQUAL`` variable is a step,
        1 from its value's logit on and 0 below it.

        Args:
            t: Logits of the query points, shape (m, d).

        Returns:
            The (m, d) conditional CDFs, each in [0, 1].
        """
        t = np.asarray(t, dtype=np.float64)
        columns = []
        for column in range(t.shape[1]):
            if self._equal[column]:
                step = t[:, column] >= self.lower_logit[column]
                columns.append(step.astype(np.float64))
                continue
            log_cdf, log_sf = self._log_cdf_pair(column, t[:, column])
            columns.append(
                np.where(log_cdf <= _LOG_HALF, np.exp(log_cdf), -np.expm1(log_sf))
            )
        return np.column_stack(columns)

    def _solve_logit(self, column: int, probability: float) -> float:
        """Solve G_k(t) = p for t with ``scipy.optimize.brentq``.

        The search runs on the logit, inside k's interval clipped to
        +-``_LOGIT_SEARCH``. For p above 1/2 it solves 1 - G_k(t) = 1 - p, so
        the root is resolved on the small side in either tail.

        Args:
            column: The non-``EQUAL`` variable k.
            probability: p, in (0, 1).

        Returns:
            The logit t of the conditional quantile.
        """
        lower = max(self.lower_logit[column], -_LOGIT_SEARCH)
        upper = min(self.upper_logit[column], _LOGIT_SEARCH)
        if probability <= 1 / 2:

            def residual(t: float) -> float:
                log_cdf, _ = self._log_cdf_pair(column, np.array([t]))
                return float(np.exp(log_cdf[0])) - probability

        else:
            complement = 1.0 - probability

            def residual(t: float) -> float:
                _, log_sf = self._log_cdf_pair(column, np.array([t]))
                return complement - float(np.exp(log_sf[0]))

        return optimize.brentq(
            residual, lower, upper, xtol=_SEARCH_XTOL, rtol=_SEARCH_RTOL
        )

    def copula_ppf_logit(self, p: np.ndarray) -> np.ndarray:
        """Return the logit of each variable's conditional quantile.

        Args:
            p: Probabilities in (0, 1), shape (m, d).

        Returns:
            The (m, d) quantile logits: the brentq root of G_k(t) = p for a
            non-``EQUAL`` variable, and the value's logit for an ``EQUAL``
            one. Not clamped to the library's safe range.
        """
        p = np.asarray(p, dtype=np.float64)
        logits = np.empty_like(p)
        for column in range(p.shape[1]):
            for row, probability in enumerate(p[:, column]):
                logits[row, column] = (
                    self.lower_logit[column]
                    if self._equal[column]
                    else self._solve_logit(column, probability)
                )
        return logits

    def copula_logpdf(self, t: np.ndarray) -> np.ndarray:
        """Return the conditional copula log density of the non-``EQUAL`` variables.

        logsumexp_i(log w_i^EQ + sum_{non-EQ j} log f_ij(t_j)) - log Z, where
        log w_i^EQ holds the ``EQUAL`` terms and log(1/n), and f_ij is the
        density of Beta(R_ij, n + 1 - R_ij) on the copula scale. ``EQUAL``
        columns of t are ignored.

        Args:
            t: Logits of the query points, shape (m, d).

        Returns:
            The (m,) log densities: -inf where an ``INTERVAL`` variable lies
            outside (lower, upper] or any non-``EQUAL`` logit is infinite, and
            0 when every variable is ``EQUAL``.
        """
        t = np.asarray(t, dtype=np.float64)
        free = ~self._equal
        inside = np.all(
            (t > self.lower_logit) & (t <= self.upper_logit) | self._equal, axis=1
        )
        log_densities = []
        for point in t:
            terms = _log_beta_density_at_logit(self._a, self._b, point)
            row_terms = np.sum(np.where(free, terms, 0.0), axis=1)
            log_densities.append(
                special.logsumexp(self._log_equal_weights + row_terms)
                - self.log_normalizer
            )
        return np.where(inside, np.array(log_densities), -np.inf)


class EmpiricalBetaConditionalReference:
    """The conditioned empirical beta model on the value scale.

    Values become copula-scale logits through each marginal's ``_cdf_logit``,
    and quantile logits become values through its ``_ppf_logit``. Everything
    between is ``EmpiricalBetaConditionalCopula``, in NumPy and scipy.

    Attributes:
        copula: The conditioned copula on the logit scale.
        marginals: The fitted marginals, one per variable.
        modes: The ``ConditionMode`` value of each variable, shape (d,).
        lower: The ``EQUAL`` values and ``INTERVAL`` lower ends, as given.
        upper: The ``INTERVAL`` upper ends, as given.
    """

    def __init__(
        self,
        ranks: np.ndarray,
        marginals: tuple,
        modes: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
    ) -> None:
        """Condition the model of the given ranks and marginals.

        Args:
            ranks: Unpadded average ranks, shape (n, d).
            marginals: The fitted ``MetalogBase`` marginals, length d.
            modes: ``ConditionMode`` values, shape (d,).
            lower: ``EQUAL`` values and ``INTERVAL`` lower ends on the value
                scale, shape (d,); -inf allowed for an interval.
            upper: ``INTERVAL`` upper ends on the value scale, shape (d,); +inf
                allowed.
        """
        self.marginals = tuple(marginals)
        self.modes = np.asarray(modes, dtype=np.int64)
        self.lower = np.asarray(lower, dtype=np.float64)
        self.upper = np.asarray(upper, dtype=np.float64)
        self.copula = EmpiricalBetaConditionalCopula(
            ranks,
            self.modes,
            self._logits(self.lower[None, :])[0],
            self._logits(self.upper[None, :])[0],
        )

    def _logits(self, x: np.ndarray) -> np.ndarray:
        """Return each column's copula-scale logit, logit(F_j(x_j)).

        Args:
            x: Values, shape (m, d).

        Returns:
            The (m, d) logits: -inf at or below a marginal's support, +inf at or
            above it.
        """
        x = np.asarray(x, dtype=np.float64)
        return np.column_stack(
            [
                np.asarray(marginal._cdf_logit(x[:, column]))
                for column, marginal in enumerate(self.marginals)
            ]
        )

    def cdf(self, x: np.ndarray) -> np.ndarray:
        """Return each variable's conditional CDF at the given values.

        Args:
            x: Values, shape (m, d).

        Returns:
            The (m, d) conditional CDFs: 0 at or below an interval's lower end,
            1 at or above its upper end, and a step at an ``EQUAL`` value.
        """
        x = np.asarray(x, dtype=np.float64)
        cdf = self.copula.copula_cdf(self._logits(x))
        equal = self.modes == ConditionMode.EQUAL.value
        step = (x >= self.lower).astype(np.float64)
        return np.where(equal, step, cdf)

    def ppf(self, p: np.ndarray) -> np.ndarray:
        """Return each variable's conditional quantile.

        Args:
            p: Probabilities in (0, 1), shape (m, d).

        Returns:
            The (m, d) quantiles: the marginal's ``_ppf_logit`` at the brentq
            logit, and the value itself for an ``EQUAL`` variable.
        """
        logits = self.copula.copula_ppf_logit(p)
        values = np.column_stack(
            [
                np.asarray(marginal._ppf_logit(logits[:, column]))
                for column, marginal in enumerate(self.marginals)
            ]
        )
        equal = self.modes == ConditionMode.EQUAL.value
        return np.where(equal, self.lower, values)

    def logpdf(self, x: np.ndarray) -> np.ndarray:
        """Return the conditional log density of the non-``EQUAL`` variables.

        The copula's conditional log density plus each non-``EQUAL`` marginal's
        log density, from ``_logpdf_logit``. ``EQUAL`` columns of x are ignored.

        Args:
            x: Values, shape (m, d).

        Returns:
            The (m,) log densities: -inf outside the conditioned support, 0
            when every variable is ``EQUAL``.
        """
        logits = self._logits(x)
        log_density = self.copula.copula_logpdf(logits)
        free = self.modes != ConditionMode.EQUAL.value
        for column in np.flatnonzero(free):
            finite = np.isfinite(logits[:, column])
            safe = np.where(finite, logits[:, column], 0.0)
            marginal = self.marginals[column]
            marginal_term = np.asarray(marginal._logpdf_logit(safe))
            log_density = log_density + np.where(finite, marginal_term, -np.inf)
        return log_density

    def pdf(self, x: np.ndarray) -> np.ndarray:
        """Return the conditional density of the non-``EQUAL`` variables.

        Args:
            x: Values, shape (m, d).

        Returns:
            The (m,) densities, the exponential of ``logpdf``.
        """
        return np.exp(self.logpdf(x))


def _project_positive_semidefinite(matrix: np.ndarray) -> np.ndarray:
    """Return the nearest positive semidefinite matrix in the Frobenius norm.

    Higham (2002), Theorem 3.4 with W = I: the negative eigenvalues of the
    symmetric matrix are set to 0.

    Args:
        matrix: A symmetric matrix, shape (d, d).

    Returns:
        The projection, shape (d, d), symmetric.
    """
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    projected = (eigenvectors * np.maximum(eigenvalues, 0.0)) @ eigenvectors.T
    return (projected + projected.T) / 2


def higham_nearest_correlation(
    matrix: np.ndarray, *, iterations: int = 100, tolerance: float = 0.0
) -> np.ndarray:
    """Return the nearest correlation matrix by Higham's (2002) Algorithm 3.3.

    Alternating projections onto the positive semidefinite matrices S and the
    unit-diagonal matrices U, with Dykstra's correction applied to the
    projection onto S (U is affine and needs none), in the unweighted
    Frobenius norm:

        R = Y - dS;  X = P_S(R);  dS = X - R;  Y = P_U(X).

    The defaults mirror the library's fixed iteration count
    (``_Higham.ITERATIONS`` = 100): with ``tolerance`` 0 every iteration runs
    unless Y stops changing exactly.

    Args:
        matrix: A symmetric matrix with a unit diagonal, shape (d, d).
        iterations: The most iterations to run.
        tolerance: Stop once ||Y_k - Y_{k-1}||_F <= tolerance * ||Y_k||_F.

    Returns:
        Y after the last iteration, shape (d, d): symmetric with an exactly
        unit diagonal, and positive semidefinite to within the iteration's
        convergence.
    """
    target = np.asarray(matrix, dtype=np.float64)
    y = (target + target.T) / 2
    correction = np.zeros_like(y)
    for _ in range(iterations):
        residual = y - correction
        x = _project_positive_semidefinite(residual)
        correction = x - residual
        previous = y
        y = x.copy()
        np.fill_diagonal(y, 1.0)
        change = np.linalg.norm(y - previous)
        if change <= tolerance * np.linalg.norm(y):
            break
    return y


def floor_eigenvalues(matrix: np.ndarray, floor: float) -> np.ndarray:
    """Clip a symmetric matrix's eigenvalues to a floor, then restore a unit diagonal.

    The repair the library runs after the Higham projection: eigenvalues below
    ``floor`` are raised to it, and the result D M D, with D = diag(M)^(-1/2),
    has a unit diagonal again.

    Args:
        matrix: A symmetric matrix, shape (d, d).
        floor: The smallest eigenvalue to keep, positive.

    Returns:
        The repaired correlation matrix, shape (d, d), symmetric with a unit
        diagonal.
    """
    eigenvalues, eigenvectors = np.linalg.eigh(np.asarray(matrix, dtype=np.float64))
    clipped = (eigenvectors * np.maximum(eigenvalues, floor)) @ eigenvectors.T
    scale = 1.0 / np.sqrt(np.diag(clipped))
    rescaled = clipped * np.outer(scale, scale)
    rescaled = (rescaled + rescaled.T) / 2
    np.fill_diagonal(rescaled, 1.0)
    return rescaled


# The odd-df series' leading term is an angle in [0, 1) turns, but atan2 returns
# (-1/2, 1/2]: a negative result is shifted up by one turn. Genz's (2004) code
# shifts only below -1e-15, so an angle of 0 that rounds slightly negative
# stays 0 rather than becoming 1.
_ATAN_ROUNDING = 1e-15


def _dunnett_sobel_even(h: float, k: float, rho: float, df: int) -> float:
    """Dunnett & Sobel's (1954) bivariate t CDF for an even df.

    Genz (2004), section 2.2: the even-df series, with each term's beta
    functions updated by recursion.

    Args:
        h: The first upper limit, finite.
        k: The second upper limit, finite.
        rho: The correlation, in (-1, 1).
        df: The degrees of freedom, even and positive.

    Returns:
        P(X_1 <= h, X_2 <= k).
    """
    one_minus_rho2 = 1.0 - rho * rho
    x_hk, x_kh = _dunnett_sobel_ratios(h, k, rho, df)
    sign_h = np.sign(h - rho * k)
    sign_k = np.sign(k - rho * h)
    total = math.atan2(math.sqrt(one_minus_rho2), -rho) / (2 * math.pi)
    gamma_h = h / math.sqrt(16 * (df + h * h))
    gamma_k = k / math.sqrt(16 * (df + k * k))
    beta_kh = 2 * math.atan2(math.sqrt(x_kh), math.sqrt(1 - x_kh)) / math.pi
    step_kh = 2 * math.sqrt(x_kh * (1 - x_kh)) / math.pi
    beta_hk = 2 * math.atan2(math.sqrt(x_hk), math.sqrt(1 - x_hk)) / math.pi
    step_hk = 2 * math.sqrt(x_hk * (1 - x_hk)) / math.pi
    for j in range(1, df // 2 + 1):
        total += gamma_h * (1 + sign_k * beta_kh) + gamma_k * (1 + sign_h * beta_hk)
        beta_kh += step_kh
        step_kh *= 2 * j * (1 - x_kh) / (2 * j + 1)
        beta_hk += step_hk
        step_hk *= 2 * j * (1 - x_hk) / (2 * j + 1)
        gamma_h *= (2 * j - 1) / (2 * j * (1 + h * h / df))
        gamma_k *= (2 * j - 1) / (2 * j * (1 + k * k / df))
    return total


def _dunnett_sobel_odd(h: float, k: float, rho: float, df: int) -> float:
    """Dunnett & Sobel's (1954) bivariate t CDF for an odd df.

    Genz (2004), section 2.2: the odd-df series, whose leading term is the
    df = 1 (bivariate Cauchy) probability.

    Args:
        h: The first upper limit, finite.
        k: The second upper limit, finite.
        rho: The correlation, in (-1, 1).
        df: The degrees of freedom, odd and positive.

    Returns:
        P(X_1 <= h, X_2 <= k).
    """
    one_minus_rho2 = 1.0 - rho * rho
    x_hk, x_kh = _dunnett_sobel_ratios(h, k, rho, df)
    sign_h = np.sign(h - rho * k)
    sign_k = np.sign(k - rho * h)
    root_df = math.sqrt(df)
    q = math.sqrt(h * h + k * k - 2 * rho * h * k + df * one_minus_rho2)
    hk_rho = h * k + rho * df
    hk_minus = h * k - df
    h_plus_k = h + k
    total = math.atan2(
        -root_df * (hk_minus * q + h_plus_k * hk_rho),
        hk_minus * hk_rho - df * h_plus_k * q,
    ) / (2 * math.pi)
    if total < -_ATAN_ROUNDING:
        total += 1.0
    gamma_h = h / (2 * math.pi * root_df * (1 + h * h / df))
    gamma_k = k / (2 * math.pi * root_df * (1 + k * k / df))
    beta_kh = step_kh = math.sqrt(x_kh)
    beta_hk = step_hk = math.sqrt(x_hk)
    for j in range(1, (df - 1) // 2 + 1):
        total += gamma_h * (1 + sign_k * beta_kh) + gamma_k * (1 + sign_h * beta_hk)
        step_kh *= (2 * j - 1) * (1 - x_kh) / (2 * j)
        beta_kh += step_kh
        step_hk *= (2 * j - 1) * (1 - x_hk) / (2 * j)
        beta_hk += step_hk
        gamma_h *= 2 * j / ((2 * j + 1) * (1 + h * h / df))
        gamma_k *= 2 * j / ((2 * j + 1) * (1 + k * k / df))
    return total


def _dunnett_sobel_ratios(
    h: float, k: float, rho: float, df: int
) -> tuple[float, float]:
    """Return the beta-function arguments of the Dunnett-Sobel series.

    x_hk = (h - rho k)^2 / ((h - rho k)^2 + (1 - rho^2)(df + k^2)), and x_kh
    the same with h and k swapped (Genz 2004, section 2.2).

    Args:
        h: The first upper limit, finite.
        k: The second upper limit, finite.
        rho: The correlation, in (-1, 1).
        df: The degrees of freedom.

    Returns:
        The pair (x_hk, x_kh), each in [0, 1).
    """
    one_minus_rho2 = 1.0 - rho * rho
    h_rk = (h - rho * k) ** 2
    k_rh = (k - rho * h) ** 2
    return (
        h_rk / (h_rk + one_minus_rho2 * (df + k * k)),
        k_rh / (k_rh + one_minus_rho2 * (df + h * h)),
    )


def _dunnett_sobel_point(h: float, k: float, rho: float, df: int) -> float:
    """Return the bivariate t CDF at one point, with infinite limits allowed.

    Args:
        h: The first upper limit.
        k: The second upper limit.
        rho: The correlation, in (-1, 1).
        df: The degrees of freedom, a positive integer.

    Returns:
        P(X_1 <= h, X_2 <= k).
    """
    if h == -np.inf or k == -np.inf:
        return 0.0
    if h == np.inf:
        return float(stats.t.cdf(k, df))
    if k == np.inf:
        return float(stats.t.cdf(h, df))
    series = _dunnett_sobel_even if df % 2 == 0 else _dunnett_sobel_odd
    return series(h, k, rho, df)


def dunnett_sobel_cdf(upper: np.ndarray, rho: float, df: int) -> np.ndarray:
    """Evaluate the standard bivariate Student-t CDF in closed form.

    For an integer df, Dunnett & Sobel (1954) write P(X_1 <= h, X_2 <= k) of
    the standard bivariate t (zero location, unit scales, correlation rho) as
    a finite series of df // 2 terms. This follows Genz's (2004, section 2.2)
    statement of it, with the series' beta functions updated by recursion.

    Args:
        upper: The upper limits (h, k), shape (m, 2); infinities allowed.
        rho: The correlation, in (-1, 1).
        df: The degrees of freedom, a positive integer.

    Returns:
        The CDF at each point, shape (m,).

    Raises:
        ValueError: If df is not a positive integer or rho is not in (-1, 1).
    """
    if int(df) != df or df < 1:
        raise ValueError(f"df must be a positive integer, got {df}")
    if not -1.0 < rho < 1.0:
        raise ValueError(f"rho must lie in (-1, 1), got {rho}")
    points = np.asarray(upper, dtype=np.float64).reshape(-1, 2)
    return np.array(
        [_dunnett_sobel_point(h, k, float(rho), int(df)) for h, k in points]
    )


def bivariate_t_copula_cdf(u: np.ndarray, rho: float, df: int) -> np.ndarray:
    """Evaluate the bivariate Student-t copula's CDF in closed form.

    C(u, v) = P(X_1 <= t_df^-1(u), X_2 <= t_df^-1(v)) for the standard
    bivariate t with correlation rho: ``dunnett_sobel_cdf`` at the points' t
    quantiles, from ``scipy.stats.t.ppf``.

    Args:
        u: Copula-scale points (u, v) in [0, 1]^2, shape (m, 2).
        rho: The correlation, in (-1, 1).
        df: The degrees of freedom, a positive integer.

    Returns:
        The copula CDF at each point, shape (m,).
    """
    points = np.asarray(u, dtype=np.float64).reshape(-1, 2)
    return dunnett_sobel_cdf(stats.t.ppf(points, df), rho, df)


# dblquad's absolute and relative tolerances, for the inner and the outer
# integral alike: 1e-13 is 10,000 times tighter than the absolute 1e-9 the
# bivariate t CDF is compared at, and QUADPACK reaches it on the smooth
# integrand below without a warning for df from 1 to 50 and |rho| <= 0.999.
_DBLQUAD_TOLERANCE = 1e-13
_HALF_PI = math.pi / 2


def _bivariate_t_quad_point(
    h: float, k: float, rho: float, df: float
) -> tuple[float, float]:
    """Integrate the bivariate t density over (-inf, h] x (-inf, k].

    The substitution x = sqrt(df) tan(alpha),
    y = rho x + sqrt(1 - rho^2) sqrt(df) tan(theta) / cos(alpha) maps the plane
    to the square (-pi/2, pi/2)^2, where the density becomes

        df / (2 pi) * cos(alpha)^(df - 1) * cos(theta)^df:

    bounded for df >= 1, with no ridge however close |rho| is to 1 and no
    infinite range however heavy the tails. x <= h is
    alpha <= atan(h / sqrt(df)), and y <= k is

        theta <= atan((k cos(alpha) / sqrt(df) - rho sin(alpha))
                      / sqrt(1 - rho^2)),

    a smooth bound that crosses 0 at tan(alpha) = k / (rho sqrt(df)). The
    outer range is split there and at alpha = 0, where cos(alpha)^(df - 1)
    peaks, so the adaptive rule starts from the integrand's two features.

    Args:
        h: The first upper limit; +inf allowed.
        k: The second upper limit; +inf allowed.
        rho: The correlation, in (-1, 1).
        df: The degrees of freedom, at least 1.

    Returns:
        The pair (probability, error): the sum of ``dblquad``'s values over
        the pieces of the outer range, and the sum of its error estimates.
    """
    root_df = math.sqrt(df)
    root = math.sqrt(1.0 - rho * rho)
    constant = df / (2 * math.pi)

    def density(theta: float, alpha: float) -> float:
        return constant * math.cos(alpha) ** (df - 1) * math.cos(theta) ** df

    def theta_limit(alpha: float) -> float:
        return math.atan((k * math.cos(alpha) / root_df - rho * math.sin(alpha)) / root)

    alpha_limit = math.atan(h / root_df)
    breaks = {0.0, math.atan(k / (rho * root_df))} if rho else {0.0}
    edges = [
        -_HALF_PI,
        *sorted(point for point in breaks if -_HALF_PI < point < alpha_limit),
        alpha_limit,
    ]
    probability = error = 0.0
    for start, stop in itertools.pairwise(edges):
        piece, piece_error = integrate.dblquad(
            density,
            start,
            stop,
            -_HALF_PI,
            theta_limit,
            epsabs=_DBLQUAD_TOLERANCE,
            epsrel=_DBLQUAD_TOLERANCE,
        )
        probability += piece
        error += piece_error
    return probability, error


def bivariate_t_copula_cdf_quad(
    u: np.ndarray, rho: float, df: float
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the bivariate Student-t copula's CDF by ``scipy.integrate.dblquad``.

    C(u, v) is the integral of the standard bivariate t density with
    correlation rho over (-inf, t_df^-1(u)] x (-inf, t_df^-1(v)], taken in the
    coordinates of ``_bivariate_t_quad_point``. Unlike the closed form, it
    holds for a df that isn't an integer.

    The error estimate is ``dblquad``'s own: QUADPACK's estimate for the outer
    integral, summed over the pieces of its range. It doesn't include the
    inner integrals' errors, each requested to the same 1e-13, nor the
    rounding of the t quantiles.

    Args:
        u: Copula-scale points (u, v) in [0, 1]^2, shape (m, 2).
        rho: The correlation, in (-1, 1).
        df: The degrees of freedom, at least 1: below 1 the transformed
            density is unbounded.

    Returns:
        The pair (cdf, error), each of shape (m,): the copula CDF at each
        point and the quadrature's absolute error estimate for it.

    Raises:
        ValueError: If df is below 1 or rho is not in (-1, 1).
    """
    if not df >= 1:
        raise ValueError(f"df must be at least 1, got {df}")
    if not -1.0 < rho < 1.0:
        raise ValueError(f"rho must lie in (-1, 1), got {rho}")
    points = np.asarray(u, dtype=np.float64).reshape(-1, 2)
    results = np.zeros((points.shape[0], 2))
    for row, (h, k) in enumerate(stats.t.ppf(points, df)):
        if h > -np.inf and k > -np.inf:
            results[row] = _bivariate_t_quad_point(h, k, float(rho), float(df))
    return results[:, 0], results[:, 1]


class StudentTConditionalReference:
    """The standard multivariate t conditioned on its ``EQUAL`` variables.

    Kotz & Nadarajah (2004), section 1.11: if X ~ t_nu(0, P) in d dimensions
    and the k variables S take the values q_S, the free variables F follow

        t_{nu + k}(P_FS P_SS^-1 q_S,
                   (nu + q_S' P_SS^-1 q_S) / (nu + k)
                   * (P_FF - P_FS P_SS^-1 P_SF)).

    Everything is on the t scale, q = t_nu^-1(u), and computed from
    index-sliced submatrices with ``numpy.linalg.solve``, independently of the
    library's masked full-size matrices. Modes are ``ConditionMode`` values;
    anything that isn't ``EQUAL`` counts as free.

    Attributes:
        correlation: The correlation matrix P, shape (d, d).
        parent_df: The unconditional degrees of freedom nu.
        modes: The ``ConditionMode`` value of each variable, shape (d,).
        values: The ``EQUAL`` values q_S on the t scale, in place, shape (d,);
            the free entries are unused.
        equal_index: The ``EQUAL`` variables' indices, in order.
        free_index: The free variables' indices, in order.
        location: The conditional location, one entry per free variable.
        scale: The conditional scale matrix over the free variables.
        df: The conditional degrees of freedom, nu + k.
    """

    def __init__(
        self,
        correlation: np.ndarray,
        df: float,
        modes: np.ndarray,
        values: np.ndarray,
    ) -> None:
        """Condition the standard multivariate t on its ``EQUAL`` variables.

        Args:
            correlation: The correlation matrix P, shape (d, d), positive
                definite.
            df: The degrees of freedom nu, positive.
            modes: ``ConditionMode`` values, shape (d,).
            values: The ``EQUAL`` values on the t scale, shape (d,); ignored
                for the other modes.
        """
        self.correlation = np.asarray(correlation, dtype=np.float64)
        self.parent_df = float(df)
        self.modes = np.asarray(modes, dtype=np.int64)
        self.values = np.asarray(values, dtype=np.float64)
        equal = self.modes == ConditionMode.EQUAL.value
        self.equal_index = np.flatnonzero(equal)
        self.free_index = np.flatnonzero(~equal)
        s, f = self.equal_index, self.free_index
        p_ss = self.correlation[np.ix_(s, s)]
        p_fs = self.correlation[np.ix_(f, s)]
        p_ff = self.correlation[np.ix_(f, f)]
        q_s = self.values[s]
        weights = np.linalg.solve(p_ss, q_s)
        mahalanobis = float(q_s @ weights)
        self.location = p_fs @ weights
        schur = p_ff - p_fs @ np.linalg.solve(p_ss, p_fs.T)
        self.df = self.parent_df + s.size
        self.scale = (self.parent_df + mahalanobis) / self.df * schur

    def _free_scales(self) -> np.ndarray:
        """Return each free variable's univariate conditional scale.

        Returns:
            sqrt of the scale matrix's diagonal, one entry per free variable.
        """
        return np.sqrt(np.diag(self.scale))

    def cdf(self, t: np.ndarray) -> np.ndarray:
        """Return each variable's conditional CDF on the t scale.

        A free variable j follows t_{nu + k}(location_j, sqrt(scale_jj)); an
        ``EQUAL`` variable is a step, 1 from its value on and 0 below it.

        Args:
            t: Query points on the t scale, shape (m, d).

        Returns:
            The (m, d) conditional CDFs.
        """
        t = np.asarray(t, dtype=np.float64)
        result = (t >= self.values).astype(np.float64)
        result[:, self.free_index] = stats.t.cdf(
            t[:, self.free_index], self.df, self.location, self._free_scales()
        )
        return result

    def ppf(self, p: np.ndarray) -> np.ndarray:
        """Return each variable's conditional quantile on the t scale.

        Args:
            p: Probabilities in (0, 1), shape (m, d).

        Returns:
            The (m, d) quantiles: ``scipy.stats.t.ppf`` of each free
            variable's conditional law, and the value for an ``EQUAL`` one.
        """
        p = np.asarray(p, dtype=np.float64)
        result = np.broadcast_to(self.values, p.shape).copy()
        result[:, self.free_index] = stats.t.ppf(
            p[:, self.free_index], self.df, self.location, self._free_scales()
        )
        return result

    def logpdf(self, t: np.ndarray) -> np.ndarray:
        """Return the joint conditional log density of the free variables.

        ``scipy.stats.multivariate_t`` with the conditional location, scale
        and df, at the free columns of t. ``EQUAL`` columns are ignored.

        Args:
            t: Query points on the t scale, shape (m, d).

        Returns:
            The (m,) log densities; 0 when every variable is ``EQUAL``.
        """
        t = np.asarray(t, dtype=np.float64)
        if self.free_index.size == 0:
            return np.zeros(t.shape[0])
        distribution = stats.multivariate_t(
            loc=self.location, shape=self.scale, df=self.df
        )
        return np.reshape(distribution.logpdf(t[:, self.free_index]), t.shape[0])

    def copula_logpdf(self, t: np.ndarray) -> np.ndarray:
        """Return the conditional copula log density of the free variables.

        The density of the free copula uniforms u_F = t_nu(q_F) given the
        ``EQUAL`` ones: ``logpdf`` minus each free variable's unconditional
        t_nu log density, the Jacobian of q = t_nu^-1(u).

        Args:
            t: Query points on the t scale, q = t_nu^-1(u), shape (m, d).

        Returns:
            The (m,) log densities; 0 when every variable is ``EQUAL``.
        """
        t = np.asarray(t, dtype=np.float64)
        margins = stats.t.logpdf(t[:, self.free_index], self.parent_df)
        return self.logpdf(t) - np.sum(margins, axis=1)


def kendall_tau_b(first: np.ndarray, second: np.ndarray) -> float:
    """Return Kendall's tau-b of two columns, from ``scipy.stats.kendalltau``.

    tau-b = (C - D) / sqrt((n0 - n1) (n0 - n2)), with C and D the numbers of
    concordant and discordant pairs of rows, n0 = n (n - 1) / 2, and n1 and n2
    the numbers of pairs tied in the first and in the second column (Kendall
    1945). Ranking is increasing, so a column's average ranks give the same
    value as its data.

    Args:
        first: One column's values or average ranks, shape (n,).
        second: The other column's, shape (n,).

    Returns:
        tau-b, in [-1, 1]; nan when a column is constant.
    """
    result = stats.kendalltau(
        np.asarray(first, dtype=np.float64),
        np.asarray(second, dtype=np.float64),
        variant="b",
    )
    return float(result.statistic)


def _empirical_beta_marginal_column(
    copula: EmpiricalBetaConditionalCopula, column: int, t: np.ndarray
) -> np.ndarray:
    """Return one non-``EQUAL`` variable's conditional copula-scale density.

    By the definition of a conditional density, with A the other variables'
    conditions and (l, h] variable k's own interval (all of (0, 1) when k is
    ``FREE``):

        f(u | A, l < U_k <= h) = sum_i w_i beta(u; a_ik, b_ik) 1{l < u <= h}
                                 / sum_i w_i (I_h(a_ik, b_ik) - I_l(a_ik, b_ik)),

    where a_ik = R_ik, b_ik = n + 1 - R_ik, and w_i is row i's weight given A
    alone: 1/n, times its beta density at each ``EQUAL`` value, times its beta
    mass on each other ``INTERVAL`` variable's interval. The numerator is
    P(U_k in du, A) and the denominator P(l < U_k <= h, A), so the w_i need no
    normalizing: their common scale cancels.

    Args:
        copula: The conditioned copula.
        column: The non-``EQUAL`` variable k.
        t: Logits of the query points, shape (m,).

    Returns:
        The (m,) densities with respect to u: 0 outside (l, h] and at an
        infinite logit.
    """
    a = copula._a[:, column]
    b = copula._b[:, column]
    lower = copula.lower_logit[column]
    upper = copula.upper_logit[column]
    log_weights = copula._log_weights_without(column)
    log_total = special.logsumexp(log_weights + _log_interval_mass(a, b, lower, upper))
    inside = np.isfinite(t) & (t > lower) & (t <= upper)
    u = special.expit(np.where(inside, t, 0.0))[:, None]
    log_mixture = special.logsumexp(log_weights + stats.beta.logpdf(u, a, b), axis=1)
    return np.where(inside, np.exp(log_mixture - log_total), 0.0)


def empirical_beta_conditional_marginal_pdf(
    ranks: np.ndarray,
    modes: np.ndarray,
    lower_logit: np.ndarray,
    upper_logit: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    """Return each variable's conditional density on the copula scale.

    Column k is the density, with respect to u in (0, 1), of U_k = F_k(X_k)
    given every condition of the scenario: the other variables' ``EQUAL``
    values and ``INTERVAL`` intervals, and k's own interval when k is
    ``INTERVAL``. It is the mixture over the data's rows of the
    ``scipy.stats.beta`` densities Beta(R_ik, n + 1 - R_ik), weighted by the
    other variables' conditions, set to 0 outside k's interval and divided by
    the weighted mass of that interval, so it integrates to 1 over the
    interval (over (0, 1) for a ``FREE`` variable). X_k's conditional density
    at x is this value at logit(F_k(x)) times the marginal's density f_k(x).

    Each column takes its own query points: row m, column k is variable k's
    density at ``t[m, k]``, whatever the row's other columns hold.

    Args:
        ranks: Unpadded average ranks, shape (n, d).
        modes: ``ConditionMode`` values, shape (d,).
        lower_logit: Copula-scale logits of the ``EQUAL`` values and of the
            ``INTERVAL`` lower ends, shape (d,); ignored for ``FREE``.
        upper_logit: Copula-scale logits of the ``INTERVAL`` upper ends,
            shape (d,); ignored for the other modes.
        t: Copula-scale logits of the query points, t = logit(u), shape
            (m, d).

    Returns:
        The (m, d) densities with respect to u, not their logarithms: 0
        outside an ``INTERVAL`` variable's (lower, upper] and at an infinite
        logit, and nan in an ``EQUAL`` variable's column, which has no
        density.
    """
    copula = EmpiricalBetaConditionalCopula(ranks, modes, lower_logit, upper_logit)
    t = np.asarray(t, dtype=np.float64)
    densities = np.full(t.shape, np.nan)
    for column in np.flatnonzero(copula.modes != ConditionMode.EQUAL.value):
        densities[:, column] = _empirical_beta_marginal_column(
            copula, column, t[:, column]
        )
    return densities


def _t_quantile_at_logit(t: np.ndarray, df: float) -> np.ndarray:
    """Return the t_nu quantile of u = sigmoid(t), from the small tail.

    ``scipy.stats.t.ppf`` of u at or below 1/2, and ``isf`` of 1 - u =
    sigmoid(-t) above it, so a u that rounds to 1 keeps its quantile.

    Args:
        t: Copula-scale logits, any shape.
        df: The degrees of freedom nu.

    Returns:
        The quantiles, with the shape of t: -inf and +inf at infinite logits.
    """
    t = np.asarray(t, dtype=np.float64)
    below = stats.t.ppf(special.expit(np.minimum(t, 0.0)), df)
    above = stats.t.isf(special.expit(-np.maximum(t, 0.0)), df)
    return np.where(t <= 0.0, below, above)


def student_t_conditional_marginal_pdf(
    correlation: np.ndarray,
    df: float,
    modes: np.ndarray,
    value_logit: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    """Return each variable's conditional density on the copula scale.

    Column j is the density, with respect to u in (0, 1), of U_j = F_j(X_j)
    given the ``EQUAL`` variables' values. On the t scale q = t_nu^-1(u), a
    free variable given the k ``EQUAL`` ones follows a univariate t with
    nu + k degrees of freedom and the location and scale of
    ``StudentTConditionalReference`` (Kotz & Nadarajah 2004, section 1.11).
    Changing variables from q to u divides its ``scipy.stats.t`` density by
    du/dq, the t_nu density at q:

        c_j(u) = t_{nu + k}(q; location_j, scale_j) / t_nu(q).

    X_j's conditional density at x is this value at logit(F_j(x)) times the
    marginal's density f_j(x). With no ``EQUAL`` variable it is 1 everywhere.
    With an ``EQUAL`` variable it isn't 1 even at zero correlation: the
    conditional scale and degrees of freedom still depend on the condition,
    since uncorrelated t variables aren't independent.

    Each column takes its own query points: row m, column j is variable j's
    density at ``t[m, j]``, whatever the row's other columns hold.

    Args:
        correlation: The correlation matrix P, shape (d, d), positive
            definite.
        df: The copula's degrees of freedom nu, positive.
        modes: ``ConditionMode`` values, shape (d,); anything that isn't
            ``EQUAL`` counts as free.
        value_logit: Copula-scale logits of the ``EQUAL`` values,
            logit(F_j(x_j)), shape (d,); ignored for the other modes.
        t: Copula-scale logits of the query points, t = logit(u), shape
            (m, d).

    Returns:
        The (m, d) densities with respect to u, not their logarithms: nan in
        an ``EQUAL`` variable's column, which has no density, and at an
        infinite logit.
    """
    modes = np.asarray(modes, dtype=np.int64)
    equal = modes == ConditionMode.EQUAL.value
    equal_logits = np.where(equal, np.asarray(value_logit, dtype=np.float64), 0.0)
    conditional = StudentTConditionalReference(
        correlation, df, modes, _t_quantile_at_logit(equal_logits, df)
    )
    t = np.asarray(t, dtype=np.float64)
    free = conditional.free_index
    quantiles = _t_quantile_at_logit(t[:, free], df)
    log_conditional = stats.t.logpdf(
        quantiles, conditional.df, conditional.location, conditional._free_scales()
    )
    densities = np.full(t.shape, np.nan)
    with np.errstate(invalid="ignore"):
        densities[:, free] = np.exp(log_conditional - stats.t.logpdf(quantiles, df))
    return densities


def central_difference(
    function: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    step: float | np.ndarray,
) -> np.ndarray:
    """Return the central difference (f(x + h) - f(x - h)) / (2 h), elementwise.

    For a function that acts on each element (or each column) separately, as
    a scenario's ``cdf`` does, this is its derivative at every element at
    once. Applied to ``scenario.cdf`` at values x it gives each variable's
    conditional density on its own scale; dividing by the marginal's density
    at x gives the density on the copula scale. The truncation error is
    h^2 / 6 times the function's third derivative, and the rounding error
    about the function's absolute error over h.

    Args:
        function: Maps a float64 array to an array of the same shape, each
            output element depending only on the matching input element.
        x: The points, any shape the function accepts.
        step: The half-width h, in the units of x, positive: one number, or
            an array broadcastable with x that gives each element its own.

    Returns:
        The differences, float64, with the shape of x.
    """
    x = np.asarray(x, dtype=np.float64)
    above = np.asarray(function(x + step), dtype=np.float64)
    below = np.asarray(function(x - step), dtype=np.float64)
    return (above - below) / (2.0 * step)
