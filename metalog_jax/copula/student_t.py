# Copyright: Travis Jefferies 2026
"""The Student-t copula joined to metalog marginals.

The Student-t copula (Demarta & McNeil 2005) is the copula of a multivariate t
distribution with correlation matrix P and nu degrees of freedom. Unlike the
Gaussian copula it has tail dependence: joint extremes are more likely the
smaller nu is. The model keeps P, its lower Cholesky factor (cached, so no
kernel factors P again), nu, how nu was chosen, and whether P had to be repaired
to be positive definite.

Every model is built through ``StudentTMetalogCopula.from_correlation``, which
computes the Cholesky factor and checks the stream IDs and nu, so a fit and a
loaded file go through the same checks (FR-026).

Classes:
    StudentTMetalogCopula: Metalog marginals joined by the Student-t copula.

Functions:
    _check_square: Check that a matrix's last two axes are (d, d) (private).
    _correlation_from_tau: rho = sin(pi tau_b / 2) (private).
    _is_valid_correlation: The positive definiteness check that fit and load
        share (private).
    _higham_projection: Higham's nearest correlation matrix (private).
    _floor_eigenvalues: Raise eigenvalues to the floor, keep a unit diagonal
        (private).
    _estimate_correlation: The tau_b matrix to the stored correlation and
        ``projected`` (private).
    _copula_log_density: The t copula log density at t quantiles (private).
    _df_profile: The profile log likelihood of every grid nu (private).
    _profile_df: nu-hat, the argmax of the profile likelihood (private).
    _sequential_t_variates: The t variates z of the sequential construction
        (private).

See Also:
    metalog_jax.copula.base: MetalogCopula, the evaluators and the samplers.
    metalog_jax.copula.empirical_beta: The non-parametric family.

References:
    Demarta, S., & McNeil, A. J. (2005). The t copula and related copulas.
    International Statistical Review, 73(1), 111-129.
    https://doi.org/10.1111/j.1751-5823.2005.tb00254.x
    Higham, N. J. (2002). Computing the nearest correlation matrix: a problem
    from finance. IMA Journal of Numerical Analysis, 22(3), 329-343.
    https://doi.org/10.1093/imanum/22.3.329
    Kotz, S., & Nadarajah, S. (2004). Multivariate t Distributions and Their
    Applications. Cambridge University Press.
    https://doi.org/10.1017/CBO9780511550683
    Lindskog, F., McNeil, A., & Schmock, U. (2003). Kendall's tau for
    elliptical distributions. In Credit Risk (pp. 149-156). Physica-Verlag.
    https://doi.org/10.1007/978-3-642-59365-9_8
"""

from collections.abc import Sequence
from typing import Final

import chex
import jax
import jax.numpy as jnp
from flax import struct
from jax import lax
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import gammaln
from jax.typing import ArrayLike

from metalog_jax.base.core import MetalogBase
from metalog_jax.base.parameters import MetalogRandomVariableParameters
from metalog_jax.copula._special import t_cdf_logit, t_ppf, t_ppf_logit
from metalog_jax.copula.base import (
    MetalogCopula,
    _stream_uniforms,
    _validate_stream_ids,
)
from metalog_jax.copula.enums import (
    CopulaFamily,
    DegreesOfFreedomMethod,
    DependenceEstimator,
    _DfGrid,
    _Floors,
    _Higham,
)
from metalog_jax.utils import assert_condition

# The number of trailing axes of a (d, d) matrix
_MATRIX_NDIM = 2

# Average ranks are multiples of 1/2, so the pseudo-observations R / (n + 1)
# lie on the lattice h / (STEPS (n + 1)) with integer h: STEPS points per rank
_LATTICE_STEPS_PER_RANK: Final = 2

# The smallest lattice index h a real cell can have: the rank 1
_FIRST_LATTICE_INDEX: Final = _LATTICE_STEPS_PER_RANK


def _check_square(name: str, shape: tuple, dim: int) -> None:
    """Check that a matrix's last two axes are (d, d).

    A shape with fewer than two axes is left alone: pytree unflattening under
    ``jax.tree.map`` can pass a leaf with no shape, such as None. A batched
    matrix has a leading batch axis, which isn't checked.

    Args:
        name: The field's name, for the message.
        shape: The matrix's shape, or () when it has none.
        dim: The model's ``dim``.

    Raises:
        ValueError: If the shape has two or more axes and its last two aren't
            ``(dim, dim)``.

    Example:
        >>> _check_square("correlation", (2, 2), 2)  # No error
        >>> _check_square("correlation", (2, 3), 2)
        Traceback (most recent call last):
            ...
        ValueError: correlation must be a (2, 2) matrix, got shape (2, 3)
    """
    if len(shape) >= _MATRIX_NDIM and tuple(shape[-_MATRIX_NDIM:]) != (dim, dim):
        raise ValueError(f"{name} must be a ({dim}, {dim}) matrix, got shape {shape}")


def _correlation_from_tau(tau: ArrayLike) -> jax.Array:
    """Return rho = sin(pi tau_b / 2), the t correlation implied by Kendall's tau.

    For every elliptical distribution, tau = (2 / pi) arcsin rho (Lindskog,
    McNeil & Schmock 2003), so inverting it pair by pair estimates P. The
    diagonal is set to exactly 1. A NaN tau (a constant column) stays NaN.

    Args:
        tau: The (..., d, d) Kendall tau-b matrix, as ``_ranks.kendall_tau_b``
            gives.

    Returns:
        jax.Array: The (..., d, d) float64 matrix sin(pi tau / 2), with a unit
        diagonal. It needn't be positive definite.

    Example:
        >>> import jax.numpy as jnp
        >>> tau = jnp.array([[1.0, 1 / 3], [1 / 3, 1.0]])
        >>> _correlation_from_tau(tau).round(12).tolist()
        [[1.0, 0.5], [0.5, 1.0]]

    References:
        Lindskog, F., McNeil, A., & Schmock, U. (2003). Kendall's tau for
        elliptical distributions. In Credit Risk (pp. 149-156).
        Physica-Verlag. https://doi.org/10.1007/978-3-642-59365-9_8
    """
    tau = jnp.asarray(tau, dtype=jnp.float64)
    rho = jnp.sin(jnp.pi * tau / 2)
    eye = jnp.eye(tau.shape[-1], dtype=jnp.bool_)
    return jnp.where(eye, 1.0, rho)


def _is_valid_correlation(correlation: ArrayLike) -> jax.Array:
    """Return whether a matrix is a correlation matrix the model may store.

    The one check both fitting and loading run (research.md R8): the matrix is
    exactly symmetric with an exactly unit diagonal, its smallest ``eigh``
    eigenvalue is at least ``_Floors.EIGENVALUE`` less the rounding slack, and
    its Cholesky factor is finite. The slack is d * eps * |lambda|_max, the
    order of the backward error of a symmetric eigensolver (Golub & Van Loan
    2013, section 8.1), so a matrix ``_floor_eigenvalues`` repaired, whose
    smallest eigenvalue is the floor up to rounding, always passes. NaN fails.

    Args:
        correlation: The (d, d) matrix.

    Returns:
        jax.Array: A bool scalar, True if the matrix passes.

    Example:
        >>> import jax.numpy as jnp
        >>> bool(_is_valid_correlation(jnp.array([[1.0, 0.6], [0.6, 1.0]])))
        True
        >>> bool(_is_valid_correlation(jnp.array([[1.0, 1.0], [1.0, 1.0]])))
        False

    References:
        Golub, G. H., & Van Loan, C. F. (2013). Matrix Computations (4th ed.).
        Johns Hopkins University Press.
    """
    correlation = jnp.asarray(correlation, dtype=jnp.float64)
    dim = correlation.shape[-1]
    eigenvalues = jnp.linalg.eigvalsh(correlation)
    slack = dim * jnp.finfo(jnp.float64).eps * jnp.max(jnp.abs(eigenvalues))
    above_floor = eigenvalues[0] >= _Floors.EIGENVALUE.value - slack
    symmetric = jnp.all(correlation == correlation.T)
    unit_diagonal = jnp.all(jnp.diagonal(correlation) == 1.0)
    factorizes = jnp.all(jnp.isfinite(jnp.linalg.cholesky(correlation)))
    return symmetric & unit_diagonal & above_floor & factorizes


def _clip_eigenvalues(matrix: jax.Array, floor: chex.Numeric) -> jax.Array:
    """Raise a symmetric matrix's eigenvalues below ``floor`` to it.

    Args:
        matrix: The (d, d) symmetric matrix.
        floor: The smallest eigenvalue to keep.

    Returns:
        jax.Array: The (d, d) matrix V max(Lambda, floor) V^T, symmetrized.
    """
    eigenvalues, eigenvectors = jnp.linalg.eigh(matrix)
    clipped = (eigenvectors * jnp.maximum(eigenvalues, floor)) @ eigenvectors.T
    return (clipped + clipped.T) / 2


def _with_unit_diagonal(matrix: jax.Array) -> jax.Array:
    """Return a copy of a square matrix with its diagonal set to exactly 1.

    Args:
        matrix: The (d, d) matrix.

    Returns:
        jax.Array: The (d, d) matrix with a unit diagonal.
    """
    eye = jnp.eye(matrix.shape[-1], dtype=jnp.bool_)
    return jnp.where(eye, 1.0, matrix)


def _higham_projection(correlation: jax.Array) -> jax.Array:
    """Return the nearest correlation matrix by Higham's (2002) Algorithm 3.3.

    Alternating projections onto the positive semidefinite matrices and the
    unit-diagonal matrices, with Dykstra's correction on the first (the second
    is affine and needs none), in the Frobenius norm. Exactly
    ``_Higham.ITERATIONS`` steps run, with no convergence test, so the shape of
    the work is fixed under ``jax.jit`` and ``jax.vmap``.

    Args:
        correlation: The (d, d) symmetric matrix with a unit diagonal.

    Returns:
        jax.Array: The (d, d) projection: exactly symmetric with a unit
        diagonal, and positive semidefinite to within the iteration's
        convergence.

    Example:
        >>> import jax.numpy as jnp
        >>> indefinite = jnp.array(
        ...     [[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]]
        ... )
        >>> bool(jnp.linalg.eigvalsh(_higham_projection(indefinite))[0] > -1e-8)
        True

    References:
        Higham, N. J. (2002). Computing the nearest correlation matrix: a
        problem from finance. IMA Journal of Numerical Analysis, 22(3),
        329-343. https://doi.org/10.1093/imanum/22.3.329
    """

    def step(_: int, state: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        estimate, correction = state
        residual = estimate - correction
        positive = _clip_eigenvalues(residual, 0.0)
        return _with_unit_diagonal(positive), positive - residual

    start = (correlation + correlation.T) / 2
    estimate, _ = lax.fori_loop(
        0, _Higham.ITERATIONS.value, step, (start, jnp.zeros_like(start))
    )
    return (estimate + estimate.T) / 2


def _floor_eigenvalues(matrix: jax.Array) -> jax.Array:
    """Raise eigenvalues to ``_Floors.EIGENVALUE`` and restore a unit diagonal.

    The repair after the Higham projection (research.md R8): eigenvalues below
    the floor are raised to it, and D M D, with D = diag(M)^(-1/2), has a unit
    diagonal again. Raising eigenvalues raises the diagonal by at most the
    projection's remaining negative eigenvalue, so the rescaling lowers the
    smallest eigenvalue below the floor only by that relative amount, which
    ``_is_valid_correlation``'s slack covers.

    Args:
        matrix: The (d, d) symmetric matrix.

    Returns:
        jax.Array: The (d, d) correlation matrix, exactly symmetric with a unit
        diagonal.

    Example:
        >>> import jax.numpy as jnp
        >>> singular = jnp.ones((2, 2))
        >>> repaired = _floor_eigenvalues(singular)
        >>> bool(_is_valid_correlation(repaired))
        True
    """
    clipped = _clip_eigenvalues(matrix, _Floors.EIGENVALUE.value)
    scale = lax.rsqrt(jnp.diagonal(clipped))
    rescaled = clipped * jnp.outer(scale, scale)
    return _with_unit_diagonal((rescaled + rescaled.T) / 2)


def _estimate_correlation(tau: ArrayLike) -> tuple[jax.Array, jax.Array]:
    """Return the stored correlation estimate and ``projected`` from tau_b.

    rho = sin(pi tau_b / 2) is kept as it is if ``_is_valid_correlation``
    passes. Otherwise it is repaired by ``_higham_projection`` and
    ``_floor_eigenvalues``, chosen by ``lax.cond``, and ``projected`` is True.
    Under ``jax.vmap`` both branches run and the right one is selected.

    Args:
        tau: The (d, d) Kendall tau-b matrix, as ``_ranks.kendall_tau_b``
            gives.

    Returns:
        tuple[jax.Array, jax.Array]: The (d, d) float64 correlation matrix and
        a bool scalar, True if it was repaired.

    Example:
        >>> import jax.numpy as jnp
        >>> tau = jnp.array([[1.0, 1 / 3], [1 / 3, 1.0]])
        >>> correlation, projected = _estimate_correlation(tau)
        >>> correlation.round(12).tolist(), bool(projected)
        ([[1.0, 0.5], [0.5, 1.0]], False)

    References:
        Higham, N. J. (2002). Computing the nearest correlation matrix: a
        problem from finance. IMA Journal of Numerical Analysis, 22(3),
        329-343. https://doi.org/10.1093/imanum/22.3.329
        Lindskog, F., McNeil, A., & Schmock, U. (2003). Kendall's tau for
        elliptical distributions. In Credit Risk (pp. 149-156).
        Physica-Verlag. https://doi.org/10.1007/978-3-642-59365-9_8
    """
    rho = _correlation_from_tau(tau)
    valid = _is_valid_correlation(rho)
    correlation = lax.cond(
        valid, lambda m: m, lambda m: _floor_eigenvalues(_higham_projection(m)), rho
    )
    return correlation, jnp.logical_not(valid)


def _copula_log_density(
    quantiles: jax.Array, cholesky: jax.Array, df: chex.Numeric
) -> jax.Array:
    """Return the t copula log density at t quantiles q = t_nu^-1(u).

    The copula density is the multivariate t density over its t marginals
    (Demarta & McNeil 2005): log t_(nu,P)(q) - sum_j log t_nu(q_j). The
    quadratic form q^T P^-1 q is |L^-1 q|^2 from a triangular solve with the
    lower Cholesky factor L of P, and log|P| = 2 sum log diag L, so P is never
    inverted.

    Args:
        quantiles: The (..., d) t quantiles q.
        cholesky: The (d, d) lower Cholesky factor L of the correlation P.
        df: The degrees of freedom nu, a scalar.

    Returns:
        jax.Array: The (...) float64 log copula densities.

    Example:
        >>> import jax.numpy as jnp
        >>> # At P = I the d = 1 copula density is uniform: log density 0.
        >>> q = jnp.array([[-1.5], [0.0], [2.0]])
        >>> _copula_log_density(q, jnp.eye(1), 4.0).round(12).tolist()
        [0.0, 0.0, 0.0]

    References:
        Demarta, S., & McNeil, A. J. (2005). The t copula and related copulas.
        International Statistical Review, 73(1), 111-129.
        https://doi.org/10.1111/j.1751-5823.2005.tb00254.x
    """
    quantiles = jnp.asarray(quantiles, dtype=jnp.float64)
    dim = quantiles.shape[-1]
    flat = quantiles.reshape(-1, dim)
    whitened = solve_triangular(cholesky, flat.T, lower=True).T
    quadratic = jnp.sum(whitened**2, axis=-1).reshape(quantiles.shape[:-1])
    log_det = 2 * jnp.sum(jnp.log(jnp.diagonal(cholesky)))
    half_df = df / 2
    joint = (
        gammaln(half_df + dim / 2)
        - gammaln(half_df)
        - dim / 2 * jnp.log(df * jnp.pi)
        - log_det / 2
        - (half_df + dim / 2) * jnp.log1p(quadratic / df)
    )
    margins = jnp.sum(jax.scipy.stats.t.logpdf(quantiles, df), axis=-1)
    return joint - margins


def _half_lattice_quantiles(
    df_grid: jax.Array, num_rows: jax.Array, num_padded_rows: int
) -> jax.Array:
    """Return each grid nu's t quantiles on the lower half of the rank lattice.

    The pseudo-observations are u = h / (2 (n + 1)) with h from 2 to 2n. The
    lattice is symmetric about 1/2 and t_nu^-1(1 - u) = -t_nu^-1(u), so only
    h = 2, ..., n + 1 (u <= 1/2) is solved for (research.md R9). The shape is
    static: n_pad points, where those past n + 1 repeat u = 1/2.

    Args:
        df_grid: The (G,) degrees of freedom.
        num_rows: The true row count n; may be traced.
        num_padded_rows: The static padded row count n_pad, at least n.

    Returns:
        jax.Array: The (G, n_pad) quantiles; entry k is at h = k + 2.
    """
    upper = num_rows + 1
    index = jnp.arange(num_padded_rows) + _FIRST_LATTICE_INDEX
    u = jnp.minimum(index, upper) / (_LATTICE_STEPS_PER_RANK * upper)
    return t_ppf(df_grid[:, None], u[None, :])


def _df_profile(
    ranks: ArrayLike, num_rows: ArrayLike, correlation: ArrayLike
) -> jax.Array:
    """Return the profile log likelihood of every nu in ``_DfGrid.VALUES``.

    For each grid nu, l(nu) = sum_i [log t_(nu,P)(q_i) - sum_j log t_nu(q_ij)]
    with q = t_nu^-1(u) at the pseudo-observations u = R / (n + 1) and P held
    at the correlation estimate (research.md R9). The t quantiles are solved
    once per lattice point, on half the lattice, and gathered to the n x d
    cells; the grid is vmapped. Padded rows contribute nothing. Working memory
    is O(G n_pad d) for G grid values.

    Args:
        ranks: The (n_pad, d) average ranks, as ``_ranks.average_ranks``
            gives: 1 to n on the real rows, which come first.
        num_rows: The true row count n; may be traced.
        correlation: The (d, d) correlation matrix P.

    Returns:
        jax.Array: The (G,) float64 log likelihoods, in grid order.

    Example:
        >>> import jax.numpy as jnp
        >>> from metalog_jax.copula.enums import _DfGrid
        >>> ranks = jnp.array([[1.0, 2.0], [2.0, 1.0], [3.0, 3.0], [0.0, 0.0]])
        >>> profile = _df_profile(ranks, 3, jnp.eye(2))
        >>> profile.shape == (len(_DfGrid.VALUES.value),)
        True

    References:
        Demarta, S., & McNeil, A. J. (2005). The t copula and related copulas.
        International Statistical Review, 73(1), 111-129.
        https://doi.org/10.1111/j.1751-5823.2005.tb00254.x
    """
    ranks = jnp.asarray(ranks, dtype=jnp.float64)
    num_rows = jnp.asarray(num_rows)
    num_padded_rows = ranks.shape[0]
    df_grid = jnp.asarray(_DfGrid.VALUES.value, dtype=jnp.float64)
    half_quantiles = _half_lattice_quantiles(df_grid, num_rows, num_padded_rows)

    lattice = jnp.round(_LATTICE_STEPS_PER_RANK * ranks).astype(jnp.int64)
    mirror = _LATTICE_STEPS_PER_RANK * (num_rows + 1)
    mirrored = lattice > num_rows + 1
    half_index = jnp.where(mirrored, mirror - lattice, lattice) - _FIRST_LATTICE_INDEX
    half_index = jnp.clip(half_index, 0, num_padded_rows - 1)
    real = (jnp.arange(num_padded_rows) < num_rows)[:, None]
    cholesky = jnp.linalg.cholesky(jnp.asarray(correlation, dtype=jnp.float64))

    def log_likelihood(df: jax.Array, quantiles: jax.Array) -> jax.Array:
        cells = quantiles[half_index]
        cells = jnp.where(real, jnp.where(mirrored, -cells, cells), 0.0)
        rows = _copula_log_density(cells, cholesky, df)
        return jnp.sum(jnp.where(real[:, 0], rows, 0.0))

    return jax.vmap(log_likelihood)(df_grid, half_quantiles)


def _profile_df(
    ranks: ArrayLike, num_rows: ArrayLike, correlation: ArrayLike
) -> tuple[jax.Array, jax.Array]:
    """Return nu-hat, the grid nu of largest profile likelihood, and the profile.

    ``_df_profile`` evaluates the grid and nu-hat is its argmax; a tie goes to
    the smaller nu (research.md R9).

    Args:
        ranks: The (n_pad, d) average ranks, real rows first, padded rows 0.
        num_rows: The true row count n; may be traced.
        correlation: The (d, d) correlation matrix P held fixed.

    Returns:
        tuple[jax.Array, jax.Array]: nu-hat, a float64 scalar from
        ``_DfGrid.VALUES``, and the (G,) profile log likelihoods.

    Example:
        >>> import jax.numpy as jnp
        >>> from metalog_jax.copula.enums import _DfGrid
        >>> ranks = jnp.array([[1.0, 2.0], [2.0, 1.0], [3.0, 3.0], [0.0, 0.0]])
        >>> df, _ = _profile_df(ranks, 3, jnp.eye(2))
        >>> float(df) in _DfGrid.VALUES.value
        True

    References:
        Demarta, S., & McNeil, A. J. (2005). The t copula and related copulas.
        International Statistical Review, 73(1), 111-129.
        https://doi.org/10.1111/j.1751-5823.2005.tb00254.x
    """
    profile = _df_profile(ranks, num_rows, correlation)
    df_grid = jnp.asarray(_DfGrid.VALUES.value, dtype=jnp.float64)
    return df_grid[jnp.argmax(profile)], profile


def _sequential_t_variates(uniforms: jax.Array, df: chex.Numeric) -> jax.Array:
    """Return the variates z of the sequential construction from d uniforms.

    Variable k (0-based) takes w_k = t_(nu+k)^-1(u_k) and is scaled by
    sqrt((nu + S_(k-1)) / (nu + k)), with S_(k-1) the sum of z_i^2 over the
    variables before it (research.md R10). Then z is a standard d-variate t
    with nu degrees of freedom: z_k given z_1, ..., z_(k-1) is a t with nu + k
    degrees of freedom scaled by sqrt((nu + S_(k-1)) / (nu + k)) (Kotz &
    Nadarajah 2004, section 1.11). The quantiles don't depend on the earlier
    variables, so all d are solved in one call. The scales follow from
    nu + S_k = (nu + S_(k-1)) (1 + w_k^2 / (nu + k)), summed as logs with
    log1p of the square computed as a logaddexp, so no square overflows.

    Args:
        uniforms: The (size, d) uniforms, column k variable k's, in (0, 1).
        df: The degrees of freedom nu, a scalar.

    Returns:
        jax.Array: The (size, d) float64 variates z.

    Example:
        >>> import jax.numpy as jnp
        >>> # The first variate is t_nu^-1(u_1); at u = 1/2 every variate is 0.
        >>> u = jnp.array([[0.75, 0.5]])
        >>> _sequential_t_variates(u, 1.0).round(12).tolist()
        [[1.0, 0.0]]

    References:
        Kotz, S., & Nadarajah, S. (2004). Multivariate t Distributions and
        Their Applications, section 1.11. Cambridge University Press.
        https://doi.org/10.1017/CBO9780511550683
    """
    dim = uniforms.shape[-1]
    column_df = df + jnp.arange(dim, dtype=jnp.float64)
    quantiles = t_ppf(column_df, uniforms)
    log_growth = jnp.logaddexp(
        0.0, 2 * jnp.log(jnp.abs(quantiles)) - jnp.log(column_df)
    )
    log_before = jnp.log(df) + jnp.cumsum(log_growth, axis=-1)
    log_before = jnp.concatenate(
        [jnp.full_like(log_before[..., :1], jnp.log(df)), log_before[..., :-1]],
        axis=-1,
    )
    return jnp.exp((log_before - jnp.log(column_df)) / 2) * quantiles


@struct.dataclass
class StudentTMetalogCopula(MetalogCopula):
    """Metalog marginals joined by the Student-t copula.

    The copula of a d-variate t distribution with correlation matrix P and nu
    degrees of freedom (Demarta & McNeil 2005): ``C(u) = t_{nu,P}(t_nu^-1(u_1),
    ..., t_nu^-1(u_d))``. P is estimated from Kendall's tau-b, so ``estimator``
    is always ``KENDALL_TAU_B``. nu is either the value the user gave
    (``df_method`` ``FIXED``) or chosen by profile likelihood
    (``PROFILE_LIKELIHOOD``). Build a model with ``fit_copula`` or ``loads``,
    which both call ``from_correlation``.

    ``rvs`` and ``copula_rvs`` draw by the sequential exact construction
    (research.md R10), one uniform per variable from its ID's stream.
    Reordering the variables (same data and IDs) keeps every variable's
    uniform stream but may change the samples, because the construction
    depends on variable order (FR-018).

    The joint CDFs aren't built yet: ``cdf``, ``copula_cdf``,
    ``cdf_with_error`` and ``copula_cdf_with_error`` raise
    ``NotImplementedError``.

    Attributes:
        correlation: The (d, d) float64 correlation matrix P: symmetric, unit
            diagonal and positive definite.
        cholesky: The (d, d) float64 lower Cholesky factor of ``correlation``,
            cached.
        df: The degrees of freedom nu, a float64 scalar, nu > 0.
        df_method: How nu was chosen. Static.
        projected: A bool scalar, True if the estimate of P wasn't positive
            definite and was repaired by Higham's projection.

    Example:
        >>> import jax.numpy as jnp
        >>> from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
        >>> from metalog_jax.base import MetalogParameters
        >>> from metalog_jax.metalog import Metalog
        >>> params = MetalogParameters(
        ...     boundedness=MetalogBoundedness.UNBOUNDED,
        ...     method=MetalogFitMethod.OLS,
        ...     num_terms=2, lower_bound=0.0, upper_bound=0.0
        ... )
        >>> logistic = Metalog(metalog_params=params, a=jnp.array([0.0, 1.0]))
        >>> model = StudentTMetalogCopula.from_correlation(
        ...     correlation=jnp.array([[1.0, 0.6], [0.6, 1.0]]),
        ...     df=4.0,
        ...     df_method=DegreesOfFreedomMethod.FIXED,
        ...     projected=False,
        ...     marginals=(logistic, logistic),
        ...     variable_ids=[101, 205],
        ... )
        >>> model.family.name, model.estimator.name, model.df_method.name
        ('STUDENT_T', 'KENDALL_TAU_B', 'FIXED')
        >>> model.cholesky.round(2).tolist()
        [[1.0, 0.0], [0.6, 0.8]]

    See Also:
        metalog_jax.copula.base.MetalogCopula: The evaluators and samplers.
        metalog_jax.copula.enums.DegreesOfFreedomMethod: How nu is chosen.

    References:
        Demarta, S., & McNeil, A. J. (2005). The t copula and related copulas.
        International Statistical Review, 73(1), 111-129.
        https://doi.org/10.1111/j.1751-5823.2005.tb00254.x
    """

    correlation: chex.Array
    cholesky: chex.Array
    df: chex.Array
    df_method: DegreesOfFreedomMethod = struct.field(pytree_node=False)
    projected: chex.Array

    def __post_init__(self) -> None:
        """Check the static invariants: family, estimator, df_method and shapes.

        Only shapes are checked, never values, so pytree transforms can rebuild
        the model with traced, placeholder or None leaves.

        Raises:
            ValueError: If ``family`` isn't ``STUDENT_T``, ``estimator`` isn't
                ``KENDALL_TAU_B``, ``df_method`` isn't a
                ``DegreesOfFreedomMethod``, ``correlation`` or ``cholesky``
                isn't (d, d), or the base class's checks fail.
        """  # noqa: DOC503 -- _check_square raises the shape errors
        super().__post_init__()
        if self.family is not CopulaFamily.STUDENT_T:
            raise ValueError(f"family must be STUDENT_T, got {self.family!r}")
        if self.estimator is not DependenceEstimator.KENDALL_TAU_B:
            raise ValueError(f"estimator must be KENDALL_TAU_B, got {self.estimator!r}")
        if not isinstance(self.df_method, DegreesOfFreedomMethod):
            raise ValueError(
                f"df_method must be a DegreesOfFreedomMethod, got {self.df_method!r}"
            )
        for name in ("correlation", "cholesky"):
            shape = getattr(getattr(self, name), "shape", ())
            _check_square(name, shape, self.dim)

    @classmethod
    def from_correlation(
        cls,
        *,
        correlation: ArrayLike,
        df: chex.Numeric,
        df_method: DegreesOfFreedomMethod,
        projected: chex.Numeric,
        marginals: Sequence[MetalogBase],
        variable_ids: chex.Array | Sequence[int],
    ) -> "StudentTMetalogCopula":
        """Build a model from a correlation matrix and nu, after checking nu.

        The Cholesky factor is computed here and cached. d comes from the
        number of marginals, so the constructor works under ``jax.jit``,
        ``jax.vmap`` and ``jax.eval_shape``. The value checks go through
        ``assert_condition``: nu must be positive (NaN fails), and the stream
        IDs must pass ``_validate_stream_ids``. ``correlation`` is taken as
        given: making it positive definite is the estimate's job.

        Args:
            correlation: The (d, d) correlation matrix P.
            df: The degrees of freedom nu, positive.
            df_method: How nu was chosen.
            projected: True if P was repaired by Higham's projection.
            marginals: The d fitted metalog marginals, in column order.
            variable_ids: The d distinct non-negative stream IDs.

        Returns:
            StudentTMetalogCopula: The model.

        Raises:
            ValueError: If ``correlation`` isn't (d, d), ``df`` isn't a scalar,
                or (on a direct call) nu isn't positive or a stream ID check
                fails.
            checkify.JaxRuntimeError: Under ``jax.vmap``, if a value check fails.

        Example:
            >>> import jax.numpy as jnp
            >>> from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
            >>> from metalog_jax.base import MetalogParameters
            >>> from metalog_jax.metalog import Metalog
            >>> params = MetalogParameters(
            ...     boundedness=MetalogBoundedness.UNBOUNDED,
            ...     method=MetalogFitMethod.OLS,
            ...     num_terms=2, lower_bound=0.0, upper_bound=0.0
            ... )
            >>> logistic = Metalog(metalog_params=params, a=jnp.array([0.0, 1.0]))
            >>> StudentTMetalogCopula.from_correlation(
            ...     correlation=jnp.eye(2),
            ...     df=0.0,
            ...     df_method=DegreesOfFreedomMethod.FIXED,
            ...     projected=False,
            ...     marginals=(logistic, logistic),
            ...     variable_ids=[101, 205],
            ... )
            Traceback (most recent call last):
                ...
            ValueError: df must be positive, got 0.0
        """  # noqa: DOC503 -- assert_condition raises the checkify error
        correlation = jnp.asarray(correlation, dtype=jnp.float64)
        df = jnp.asarray(df, dtype=jnp.float64)
        dim = len(marginals)
        if correlation.shape != (dim, dim):
            raise ValueError(
                f"correlation must be a ({dim}, {dim}) matrix, got shape "
                f"{correlation.shape}"
            )
        if df.ndim != 0:
            raise ValueError(f"df must be a scalar, got shape {df.shape}")
        assert_condition(df > 0, "df must be positive, got {}", df, error=ValueError)
        _validate_stream_ids(variable_ids)
        return cls(
            marginals=tuple(marginals),
            dim=dim,
            family=CopulaFamily.STUDENT_T,
            estimator=DependenceEstimator.KENDALL_TAU_B,
            variable_ids=jnp.asarray(variable_ids, dtype=jnp.int64),
            correlation=correlation,
            cholesky=jnp.linalg.cholesky(correlation),
            df=df,
            df_method=DegreesOfFreedomMethod(df_method),
            projected=jnp.asarray(projected, dtype=jnp.bool_),
        )

    def _copula_logpdf_logits(self, t: jax.Array) -> jax.Array:
        """Return the Student-t copula log density at sigmoid(t), one tile.

        Each logit goes to its t quantile q = t_nu^-1(sigmoid(t)) through
        ``t_ppf_logit``, which reads the smaller tail from the logit, so
        neither tail rounds to 1. The log density is then
        ``_copula_log_density``: log t_(nu,P)(q) - sum_j log t_nu(q_j), with
        the quadratic form from a triangular solve with the cached Cholesky
        factor and log|P| from its diagonal, so P is never inverted
        (Demarta & McNeil 2005). ``MetalogCopula`` runs this on one
        ``_Blocks.QUERY`` tile at a time, so working memory is O(T d + d^2),
        whatever the number of points (FR-015). Each point's result depends
        only on its own logits.

        Args:
            t: The (T, d) finite logits of the uniforms.

        Returns:
            jax.Array: The (T,) copula log densities.

        References:
            Demarta, S., & McNeil, A. J. (2005). The t copula and related
            copulas. International Statistical Review, 73(1), 111-129.
            https://doi.org/10.1111/j.1751-5823.2005.tb00254.x
        """
        quantiles = t_ppf_logit(self.df, t)
        return _copula_log_density(quantiles, self.cholesky, self.df)

    def _copula_sample_logits(
        self, rv_params: MetalogRandomVariableParameters
    ) -> jax.Array:
        """Return the logits of ``rv_params.size`` Student-t copula samples.

        The sequential exact construction (research.md R10): with u_k from
        the stream of ``variable_ids[k]``, exactly d uniforms per draw and no
        mixing variable, ``_sequential_t_variates`` gives a standard d-variate
        t vector z, X = L z with the cached Cholesky factor L of P, and
        sample j's copula uniform is t_nu(X_j), returned as its logit from
        ``t_cdf_logit`` so the upper tail doesn't round (research.md R20);
        ``rvs`` and ``copula_rvs`` clamp it (FR-019) and ``rvs`` passes it to
        the marginal's quantile at the logit.

        Reordering the variables (same data and IDs) keeps every variable's
        uniform stream, but may change the samples: z_k depends on the
        variables before it and, through its nu + k degrees of freedom, on
        its position (FR-018).

        Args:
            rv_params: The sampling parameters; ``size`` is static.

        Returns:
            jax.Array: The (size, d) logits of the copula samples.

        Raises:
            NotImplementedError: If ``rv_params.prng_params`` is
                ``HDRPRNGParameters``.
            chex.AssertionError: If ``size`` isn't positive or exceeds
                ``max_draws``.

        References:
            Demarta, S., & McNeil, A. J. (2005). The t copula and related
            copulas. International Statistical Review, 73(1), 111-129.
            https://doi.org/10.1111/j.1751-5823.2005.tb00254.x
            Kotz, S., & Nadarajah, S. (2004). Multivariate t Distributions and
            Their Applications, section 1.11. Cambridge University Press.
            https://doi.org/10.1017/CBO9780511550683
        """  # noqa: DOC502 -- _stream_uniforms raises these
        uniforms = _stream_uniforms(
            rv_params.prng_params,
            self.variable_ids,
            rv_params.size,
            max_draws=rv_params.max_draws,
        )
        variates = _sequential_t_variates(uniforms, self.df)
        return t_cdf_logit(self.df, variates @ self.cholesky.T)

    def cdf_with_error(self, x: ArrayLike) -> tuple[jax.Array, jax.Array]:
        """Return the joint CDF at values x and its integration error estimate.

        Not built yet.

        Args:
            x: The (..., d) values, each column on its variable's scale.

        Returns:
            tuple[jax.Array, jax.Array]: The (...) CDF values and the (...)
            error estimates.

        Raises:
            NotImplementedError: Always, until the Student-t CDF is built.
        """
        raise NotImplementedError(
            f"{type(self).__name__}.cdf_with_error isn't built yet"
        )

    def copula_cdf_with_error(self, u: ArrayLike) -> tuple[jax.Array, jax.Array]:
        """Return the copula CDF at uniforms u and its integration error estimate.

        Not built yet.

        Args:
            u: The (..., d) uniforms, in [0, 1].

        Returns:
            tuple[jax.Array, jax.Array]: The (...) CDF values and the (...)
            error estimates.

        Raises:
            NotImplementedError: Always, until the Student-t CDF is built.
        """
        raise NotImplementedError(
            f"{type(self).__name__}.copula_cdf_with_error isn't built yet"
        )
