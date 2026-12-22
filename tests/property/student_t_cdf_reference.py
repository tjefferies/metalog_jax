# Copyright: Travis Jefferies 2026
"""The Student-t joint cdf's derivatives by their exact formula (SC-006).

The joint cdf F(x) is the multivariate t cdf, with nu degrees of freedom, at
the limits t_j, the t quantiles of the marginal cdfs u_j = F_j(x_j). Its
derivative in x_j is marginal j's density times a conditional probability:

    dF/dx_j = f_j(x_j) T_{nu + 1, d - 1}(the other limits given t_j),

since a multivariate t law given one variable is a multivariate t law with one
more degree of freedom (Kotz & Nadarajah 2004, section 1.11). For d = 2 the
conditional probability is a univariate t cdf. The probability alone is dF/du_j,
so the derivatives in marginal j's coefficients follow by the chain rule through
u_j. The second derivatives are the derivatives of that formula.

Nothing here reads the library's cdf, or a derivative rule of the library: the
probabilities are scipy's univariate t functions under Gauss-Legendre
quadrature, and the derivatives of u_j come from differentiating the marginal's
quantile function, which has no rule (_ranks). What it takes from the library
are values: each marginal's cdf at x_j, and its quantile function.

Accuracy: at d = 2 neither order integrates anything, so both are exact to
rounding. At d = 4 the conditional probabilities are within 1e-10, and their
derivatives in the uniforms within 1e-8, of the same quadrature with 200 nodes
(nu from 2 to 100, correlations from -0.75 to 0.9, uniforms from 0.002 to
0.998). SC-006's tolerance for the library's cdf has an absolute term of 1e-4.

References:
    Kotz, S., & Nadarajah, S. (2004). Multivariate t Distributions and Their
    Applications. Cambridge University Press.
    https://doi.org/10.1017/CBO9780511550683
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats

# Quadrature nodes for each variable integrated out. The formula integrates out
# d - 2 of them, so each point at d = 4 takes this number squared.
_NUM_NODES = 64


def _unit_quadrature(num_nodes):
    """Quadrature nodes and weights on (0, 1), clustered at both ends.

    Gauss-Legendre nodes s mapped by the smoothstep s^3 (10 - 15 s + 6 s^2),
    whose first two derivatives vanish at both ends: over a probability v, the
    integrand behaves like v^(1 / nu) at the ends, where Gauss-Legendre nodes
    alone converge slowly.
    """
    nodes, weights = np.polynomial.legendre.leggauss(num_nodes)
    s = (nodes + 1) / 2
    return s**3 * (10 - 15 * s + 6 * s**2), weights / 2 * 30 * (s * (1 - s)) ** 2


_NODES, _WEIGHTS = _unit_quadrature(_NUM_NODES)


def _given(limits, correlation, df, j):
    """The other variables' limits and correlation, given variable j at its limit.

    Given variable j, the others are a multivariate t law with df + 1 degrees
    of freedom, centered and scaled here to a correlation matrix.

    Args:
        limits: The (..., d) limits; variable j is at limits[..., j].
        correlation: The (d, d) correlation matrix.
        df: The degrees of freedom of the d variables.
        j: The variable given.

    Returns:
        tuple: The (..., d - 1) limits, and the (d - 1, d - 1) correlation.
    """
    others = np.arange(correlation.shape[0]) != j
    rho = correlation[others, j]
    spread = np.sqrt(1 - rho**2)
    at = limits[..., j : j + 1]
    given = (limits[..., others] - rho * at) / spread
    partial = correlation[np.ix_(others, others)] - np.outer(rho, rho)
    return given * np.sqrt((df + 1) / (df + at**2)), partial / np.outer(spread, spread)


def _t_cdf(limits, correlation, df):
    """The multivariate t cdf at (..., d) limits, one variable at a time.

    The first variable's own cdf is integrated over, and the others' cdf given
    it is this function again, down to scipy's univariate cdf. No variable at
    all has probability 1.
    """
    dim = limits.shape[-1]
    if dim == 0:
        return np.ones(limits.shape[:-1])
    mass = stats.t.cdf(limits[..., 0], df)
    if dim == 1:
        return mass
    first = stats.t.ppf(mass[..., None] * _NODES, df)
    others = np.broadcast_to(limits[..., None, 1:], (*first.shape, dim - 1))
    given, partial = _given(
        np.concatenate([first[..., None], others], axis=-1), correlation, df, 0
    )
    return mass * (_t_cdf(given, partial, df + 1) @ _WEIGHTS)


def _slopes(limits, correlation, df):
    """The (P, d) derivatives of the t copula's cdf in each uniform u_j."""
    return np.stack(
        [
            _t_cdf(*_given(limits, correlation, df, j), df + 1)
            for j in range(limits.shape[-1])
        ],
        axis=-1,
    )


def _curvature(limits, correlation, df):
    """The (P, d, d) derivatives of _slopes: slope j's in u_i at [:, j, i].

    Slope j is a t cdf at the limits z of the others given t_j. It moves with
    each z_i by the density of z_i times the cdf of the rest given it (the
    formula of _slopes, one level down), and z_i moves with t_i and with t_j.
    """
    dim = limits.shape[-1]
    in_limits = np.zeros((*limits.shape, dim))
    for j in range(dim):
        given, partial = _given(limits, correlation, df, j)
        in_given = stats.t.pdf(given, df + 1) * _slopes(given, partial, df + 1)
        others = np.arange(dim) != j
        rho = correlation[others, j]
        at = limits[:, j : j + 1]
        scale = np.sqrt((df + 1) / (df + at**2) / (1 - rho**2))
        in_limits[:, j, others] = in_given * scale
        in_limits[:, j, j] = np.sum(
            in_given * (-rho * scale - given * at / (df + at**2)), axis=-1
        )
    return in_limits / stats.t.pdf(limits, df)[:, None, :]


def _moved(y):
    """0, with the derivatives of y."""
    return y - jax.lax.stop_gradient(y)


# Newton steps of _ranks: one gives first derivatives, and the next squares its
# error, which gives second ones
_NEWTON_STEPS = 2


def _ranks(marginal, u, x, a):
    """A marginal's cdf at x with coefficients a, as a function of both.

    Its value is u, the cdf at the point the derivatives are taken at. Its
    first and second derivatives are the implicit ones of x = Q(u; a), by
    Newton steps on that equation from u, so that only the quantile function Q
    is differentiated, and no derivative rule of the cdf is read.

    Args:
        marginal: The marginal, whose boundedness and bounds Q uses.
        u: The marginal's (P,) cdf values, constants.
        x: The (P,) values.
        a: The coefficients.

    Returns:
        jax.Array: u, with the cdf's derivatives in x and a.
    """
    quantile = marginal.replace(a=a).ppf
    for _ in range(_NEWTON_STEPS):
        reached, slope = jax.jvp(quantile, (u,), (jnp.ones_like(u),))
        u = u + (_moved(x) - _moved(reached)) / slope
    return u


@dataclasses.dataclass(frozen=True, slots=True)
class _ExactFormula:
    """The exact first derivatives near one set of points of a model.

    Attributes:
        marginals: The model's marginals.
        ranks: The (P, d) marginal cdfs u at the points.
        slopes: The (P, d) derivatives of the copula's cdf in u there.
        curvature: The (P, d, d) derivatives of the slopes in u there.
    """

    marginals: tuple
    ranks: np.ndarray
    slopes: np.ndarray
    curvature: np.ndarray

    @classmethod
    def at(cls, model, values):
        """The formula at (P, d) values of a Student-t model."""
        ranks = np.stack(
            [np.asarray(m.cdf(values[:, j])) for j, m in enumerate(model.marginals)],
            axis=-1,
        )
        df = float(model.df)
        law = (stats.t.ppf(ranks, df), np.asarray(model.correlation), df)
        return cls(model.marginals, ranks, _slopes(*law), _curvature(*law))

    def first_derivatives(self, values, coefficients):
        """The first derivatives, right in value and in their own derivatives.

        Args:
            values: The (P, d) values the formula is at.
            coefficients: Each marginal's coefficients there.

        Returns:
            tuple: (P, d) in the values, then (P, K) in each marginal's
            coefficients.
        """
        of_marginals = [
            self._marginal_derivatives(j, values[:, j], a)
            for j, a in enumerate(coefficients)
        ]
        ranks, densities, in_coefficients = zip(*of_marginals, strict=True)
        moves = _moved(jnp.stack(ranks, axis=-1))
        slopes = self.slopes + jnp.einsum("pji,pi->pj", self.curvature, moves)
        return (
            slopes * jnp.stack(densities, axis=-1),
            *(slopes[:, j, None] * d for j, d in enumerate(in_coefficients)),
        )

    def _marginal_derivatives(self, j, x, a):
        """Marginal j's cdf at x, its density, and its derivatives in a."""
        marginal, u = self.marginals[j], jnp.asarray(self.ranks[:, j])
        ranks, density = jax.jvp(
            lambda x: _ranks(marginal, u, x, a), (x,), (jnp.ones_like(x),)
        )
        return ranks, density, jax.jacfwd(lambda a: _ranks(marginal, u, x, a))(a)


def _coefficients(model):
    """Each marginal's coefficients, in column order."""
    return tuple(m.a for m in model.marginals)


def exact_first_derivatives(model, values):
    """The Student-t joint cdf's first derivatives, by the exact formula.

    Args:
        model: A StudentTMetalogCopula.
        values: The (P, d) values, strictly inside the marginals' supports.

    Returns:
        tuple: (P, d) in the values, then (P, K) in each marginal's
        coefficients.
    """
    formula = _ExactFormula.at(model, values)
    return formula.first_derivatives(values, _coefficients(model))


def exact_second_derivatives(model, values, direction):
    """The derivatives of exact_first_derivatives' formula.

    Args:
        model: A StudentTMetalogCopula.
        values: The (P, d) values, strictly inside the marginals' supports.
        direction: One move of each marginal's coefficients.

    Returns:
        tuple: Each point's (P, d, d) Hessian in the values; the (P, sum of K)
        derivatives in every coefficient, then along the direction; and the
        (P, d) derivatives in the values, then along the direction.
    """
    formula = _ExactFormula.at(model, values)
    coefficients = _coefficients(model)

    def in_values(v):
        return formula.first_derivatives(v, coefficients)[0]

    def along_column(e):
        return jax.jvp(in_values, (values,), (jnp.broadcast_to(e, values.shape),))[1]

    # The points are independent, so column i of every point moves at once
    hessian = jnp.stack([along_column(e) for e in jnp.eye(values.shape[-1])], axis=-1)
    in_values_along, *in_coefficients_along = jax.jvp(
        lambda c: formula.first_derivatives(values, c), (coefficients,), (direction,)
    )[1]
    return hessian, jnp.concatenate(in_coefficients_along, axis=-1), in_values_along
