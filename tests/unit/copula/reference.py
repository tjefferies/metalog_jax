# Copyright: Travis Jefferies 2026
"""Test-only NumPy and scipy reference implementations for metalog_jax.copula.

The copula tests compare the library's JAX results against the independent
references in this module. They are written with NumPy and scipy, and exist
only for tests: nothing in ``metalog_jax/`` may import this module.

Empirical beta copula (Segers, Sibuya & Tsukahara 2017, eqs. (2.2)-(2.4)),
written directly from the paper's formulas with ``scipy.stats.beta``, one
evaluation per data row and query point:

- ``empirical_beta_cdf(ranks, u)``: the copula CDF, eq. (2.2).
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

Empirical beta conditionals (research.md R7), written from R7's formulas with
``scipy.special.betainc``, one evaluation per data row:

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
"""

import numpy as np
from scipy import optimize, special, stats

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
    Tsukahara 2017; research.md R6 § Sampling).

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

    The mass is taken on whichever side keeps precision (research.md R7): the
    difference of two lower tails when the upper end's lower tail is at most
    1/2, the difference of two upper tails when the lower end's upper tail is
    at most 1/2, and otherwise 1 minus both small tails. Each tail comes from
    the logit, and the differences stay in log space.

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
    with np.errstate(divide="ignore"):
        middle = np.log1p(-(np.exp(lower_tail_at_lower) + np.exp(upper_tail_at_upper)))
    return np.where(
        lower_tail_at_upper <= _LOG_HALF,
        below,
        np.where(upper_tail_at_lower <= _LOG_HALF, above, middle),
    )


class EmpiricalBetaConditionalCopula:
    """The conditioned empirical beta copula on the logit scale (R7).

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
    """The conditioned empirical beta model on the value scale (R7, R20).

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
