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
"""

import numpy as np
from scipy import special, stats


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
