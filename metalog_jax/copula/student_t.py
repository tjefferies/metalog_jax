# Copyright: Travis Jefferies 2026
"""The Student-t copula joined to metalog marginals.

The Student-t copula (Demarta & McNeil 2005) is the copula of a multivariate t
distribution with correlation matrix P and nu degrees of freedom. Unlike the
Gaussian copula it has tail dependence: joint extremes are more likely the
smaller nu is. The model keeps P, its lower Cholesky factor (cached, so no
kernel factors P again), nu, how nu was chosen, and whether P had to be repaired
to be positive definite.

``StudentTMetalogCopula.from_correlation``, a fit and a loaded file all build the
model through one private constructor, which computes the Cholesky factor and
checks the correlation, nu and the stream IDs. All three certify the marginals.

Conditioning on ``EQUAL`` values gives a multivariate t again (Kotz & Nadarajah
2004, section 1.11), cached by ``StudentTConditionalMetalogCopula`` as masked
leaves of fixed shape. The family has no ``INTERVAL`` mode: it is rejected,
pointing to the empirical beta family.

The joint CDF has no closed form. It is the multivariate t CDF at the t
quantiles of the uniforms, integrated numerically by ``mvt_cdf`` (Genz & Bretz
2009) to an absolute 1e-4 for 2 <= d <= 20, with an error estimate that
``cdf_with_error`` and ``copula_cdf_with_error`` return.

Compilation (stated in full in ``metalog_jax.copula.fit``). The fit's kernels
(tau-b, the correlation and its repair, the profile likelihood) and the
conditioning are compiled once for each set of the caller's choices and kept,
so new data, a new value of nu and new conditions compile nothing. The four CDF
methods are one compiled program, ``_cdf_with_error``, whose integration runs
in tiles of ``_Blocks.LATTICE_QUERIES`` points: a new shape of the points
compiles that program anew, tiles and lattice included, whatever the number of
tiles, and new point values, correlations or values of nu compile nothing.
``df_method`` is static, so a model fitted with ``df`` and one fitted with
``df=None`` compile their methods apart.

Classes:
    StudentTMetalogCopula: Metalog marginals joined by the Student-t copula.
    StudentTConditionalMetalogCopula: A Student-t model conditioned on ``EQUAL`` values.

Functions:
    _check_square: Check that a matrix's last two axes are (d, d) (private).
    _correlation_from_tau: rho = sin(pi tau_b / 2) (private).
    _is_valid_correlation: The positive definiteness check that fit and load share (private).
    _higham_projection: Higham's nearest correlation matrix (private).
    _floor_eigenvalues: Raise eigenvalues to the floor, keep a unit diagonal (private).
    _kept_correlation: A valid correlation matrix, unchanged (private).
    _repaired_correlation: The Higham projection, then the eigenvalue floor (private).
    _estimate_correlation: The tau_b matrix to the stored correlation and ``projected`` (private).
    _multivariate_t_log_density: A centered multivariate t log density (private).
    _copula_log_density: The t copula log density at t quantiles (private).
    _grid_log_likelihoods: The log likelihood of each grid nu from its quantiles (private).
    _df_profile: The profile log likelihood of every grid nu (private).
    _profile_df: nu-hat, the argmax of the profile likelihood (private).
    _limits_from_logits: The t-scale upper limits of a block of logits (private).
    _uniforms_to_logits: The logits of a block of uniforms (private).
    _cdf_with_error: The CDF and its error estimate at (..., d) points (private).
    _sequential_t_variates: The t variates z of the sequential construction (private).
    _conditional_t: The t law of the free variables given the EQUAL ones (private).
    _conditional_marginal_log_densities: Each variable's conditional copula log density (private).
    _reject_intervals: Reject every INTERVAL mode, at condition and at load (private).
    _check_saved_correlation: Read a saved correlation: d x d finite numbers (private).
    _check_saved_scalars: Read a saved df, df_method and projected by kind (private).
    _conditional_log_density_kernel: A scenario's conditional copula log density kernel (private).
    _conditional_cdf_kernel: A scenario's per-variable conditional CDF kernel (private).
    _replace: ``StudentTMetalogCopula.replace``, the Cholesky factor kept in step (private).

See Also:
    metalog_jax.copula.base: MetalogCopula, the evaluators and the samplers.
    metalog_jax.copula.empirical_beta: The non-parametric family.

References:
    Demarta, S., & McNeil, A. J. (2005). The t copula and related copulas.
    International Statistical Review, 73(1), 111-129.
    https://doi.org/10.1111/j.1751-5823.2005.tb00254.x
    Genz, A., & Bretz, F. (2009). Computation of Multivariate Normal and t
    Probabilities. Lecture Notes in Statistics, 195. Springer.
    https://doi.org/10.1007/978-3-642-01689-9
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

import dataclasses
import functools
from collections.abc import Callable, Sequence
from typing import Any, Final, NamedTuple

import chex
import jax
import jax.numpy as jnp
from flax import struct
from jax import lax
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import gammaln
from jax.typing import ArrayLike

from metalog_jax.base._saved_files import (
    _check_json_keys,
    _saved_bool,
    _saved_real,
    _saved_reals,
    _saved_whole,
)
from metalog_jax.base.core import MetalogBase, _LogitScale
from metalog_jax.base.parameters import MetalogRandomVariableParameters
from metalog_jax.copula._conditions import _assert_columns
from metalog_jax.copula._saved_files import _certify_marginals
from metalog_jax.copula._special import (
    mvt_cdf,
    mvt_cdf_mapped,
    t_cdf,
    t_cdf_logit,
    t_ppf,
    t_ppf_logit,
)
from metalog_jax.copula.base import (
    ConditionalMetalogCopula,
    MetalogCopula,
    _differentiable_kernel,
    _forward_only,
    _stream_uniforms,
    _uniform_logits,
    _validate_stream_ids,
)
from metalog_jax.copula.enums import (
    ConditionMode,
    CopulaFamily,
    DegreesOfFreedomMethod,
    DependenceEstimator,
    _DfGrid,
    _Floors,
    _Higham,
    _Rounding,
)
from metalog_jax.utils import assert_condition

# The number of trailing axes of a (d, d) matrix
_MATRIX_NDIM = 2

# Average ranks are multiples of 1/2, so the pseudo-observations R / (n + 1)
# lie on the lattice h / (STEPS (n + 1)) with integer h: STEPS points per rank
_LATTICE_STEPS_PER_RANK: Final = 2

# The smallest lattice index h a real cell can have: the rank 1
_FIRST_LATTICE_INDEX: Final = _LATTICE_STEPS_PER_RANK

# The uniform an inactive variable of the sequential construction takes: its
# t quantile is exactly 0 at every df
_MEDIAN: Final = 0.5

# The keys of the saved parameters block
_PARAMETER_KEYS = ("correlation", "df", "df_method", "projected")

_INVALID_CORRELATION = (
    "correlation must be exactly symmetric with a unit diagonal and positive "
    "definite, its smallest eigenvalue at least the floor {}"
)

_INTERVAL_UNSUPPORTED = (
    "variable {} has mode INTERVAL, which the Student-t family can't condition "
    "on: it conditions on EQUAL and FREE modes only. Condition on intervals "
    "with the empirical beta family (CopulaFamily.EMPIRICAL_BETA)"
)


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

    The one check both fitting and loading run: the matrix is exactly symmetric
    with an exactly unit diagonal, its smallest ``eigh`` eigenvalue is at least
    ``_Floors.EIGENVALUE`` less the rounding slack, and its Cholesky factor is
    finite. The slack is d * eps * |lambda|_max, the order of the backward
    error of a symmetric eigensolver (Golub & Van Loan 2013, section 8.1), so a
    matrix ``_floor_eigenvalues`` repaired, whose smallest eigenvalue is the
    floor up to rounding, always passes. NaN fails.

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

    The repair after the Higham projection: eigenvalues below the floor are
    raised to it, and D M D, with D = diag(M)^(-1/2), has a unit diagonal
    again. Raising eigenvalues raises the diagonal by at most the projection's
    remaining negative eigenvalue, so the rescaling lowers the smallest
    eigenvalue below the floor only by that relative amount, which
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


def _kept_correlation(matrix: jax.Array) -> jax.Array:
    """Return a valid correlation matrix as it is: one branch of the repair.

    Args:
        matrix: The (d, d) correlation matrix.

    Returns:
        jax.Array: ``matrix``, unchanged.
    """
    return matrix


def _repaired_correlation(matrix: jax.Array) -> jax.Array:
    """Return the repair of a matrix that isn't a valid correlation matrix.

    ``_higham_projection``, then ``_floor_eigenvalues``.

    Args:
        matrix: The (d, d) symmetric matrix with a unit diagonal.

    Returns:
        jax.Array: The (d, d) repaired correlation matrix.
    """
    return _floor_eigenvalues(_higham_projection(matrix))


def _estimate_correlation(tau: ArrayLike) -> tuple[jax.Array, jax.Array]:
    """Return the stored correlation estimate and ``projected`` from tau_b.

    rho = sin(pi tau_b / 2) is kept as it is if ``_is_valid_correlation``
    passes. Otherwise it is repaired by ``_repaired_correlation``, chosen by
    ``lax.cond``, and ``projected`` is True. Under ``jax.vmap`` both branches
    run and the right one is selected. The branches are module-level functions:
    ``lax.cond`` compiles the functions it is given each time it is given new
    ones, and a lambda written here would be a new one on every eager call.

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
    correlation = lax.cond(valid, _kept_correlation, _repaired_correlation, rho)
    return correlation, jnp.logical_not(valid)


def _multivariate_t_log_density(
    centered: jax.Array, cholesky: jax.Array, df: chex.Numeric, dim: chex.Numeric
) -> jax.Array:
    """Return the log density of a centered multivariate t with scale L L^T.

    log t_(nu,Sigma)(x) = log Gamma((nu + p) / 2) - log Gamma(nu / 2)
    - (p / 2) log(nu pi) - log|Sigma| / 2 - ((nu + p) / 2) log(1 + x^T
    Sigma^-1 x / nu) (Kotz & Nadarajah 2004, section 1.1). The quadratic form
    is |L^-1 x|^2 from a triangular solve and log|Sigma| = 2 sum log diag L,
    so Sigma is never inverted. A coordinate whose row and column of L are
    the unit vector's and whose entry of x is 0 adds nothing, so a masked
    conditional passes its dimension count p as ``dim`` and keeps its shapes.

    Args:
        centered: The (..., d) points minus the location.
        cholesky: The (d, d) lower Cholesky factor L of the scale matrix.
        df: The degrees of freedom nu, a scalar.
        dim: The dimension p of the distribution: d, or a masked count.

    Returns:
        jax.Array: The (...) float64 log densities.

    Example:
        >>> import jax.numpy as jnp
        >>> import jax.scipy.stats as jstats
        >>> x = jnp.array([[0.7]])
        >>> value = _multivariate_t_log_density(x, jnp.eye(1), 3.0, 1)
        >>> bool(jnp.allclose(value, jstats.t.logpdf(0.7, 3.0)))
        True

    References:
        Kotz, S., & Nadarajah, S. (2004). Multivariate t Distributions and
        Their Applications, section 1.1. Cambridge University Press.
        https://doi.org/10.1017/CBO9780511550683
    """
    flat = centered.reshape(-1, centered.shape[-1])
    whitened = solve_triangular(cholesky, flat.T, lower=True).T
    quadratic = jnp.sum(whitened**2, axis=-1).reshape(centered.shape[:-1])
    log_det = 2 * jnp.sum(jnp.log(jnp.diagonal(cholesky)))
    half_df = df / 2
    return (
        gammaln(half_df + dim / 2)
        - gammaln(half_df)
        - dim / 2 * jnp.log(df * jnp.pi)
        - log_det / 2
        - (half_df + dim / 2) * jnp.log1p(quadratic / df)
    )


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
    joint = _multivariate_t_log_density(quantiles, cholesky, df, quantiles.shape[-1])
    margins = jnp.sum(jax.scipy.stats.t.logpdf(quantiles, df), axis=-1)
    return joint - margins


def _half_lattice_quantiles(
    df_grid: jax.Array, num_rows: jax.Array, num_padded_rows: int
) -> jax.Array:
    """Return each grid nu's t quantiles on the lower half of the rank lattice.

    The pseudo-observations are u = h / (2 (n + 1)) with h from 2 to 2n. The
    lattice is symmetric about 1/2 and t_nu^-1(1 - u) = -t_nu^-1(u), so only
    h = 2, ..., n + 1 (u <= 1/2) is solved for. The shape is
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


@jax.jit
def _grid_log_likelihoods(
    grid: tuple[jax.Array, jax.Array],
    half_index: jax.Array,
    mirrored: jax.Array,
    real: jax.Array,
    cholesky: jax.Array,
) -> jax.Array:
    """Return the copula log likelihood of each grid nu from its t quantiles.

    ``lax.map`` runs one nu at a time, so the working memory is O(n_pad d).
    The function is compiled once per shape and kept, so a fit of new values
    compiles nothing: ``lax.map`` compiles the function it is given each time
    it is given a new one, and a function defined inside an eager caller is a
    new one on every call.

    Args:
        grid: The (G,) degrees of freedom, and each one's (n_pad,) t quantiles
            on the lower half lattice, as a (G, n_pad) array.
        half_index: The (n_pad, d) index of each cell's quantile on the half
            lattice.
        mirrored: The (n_pad, d) booleans, True where a cell lies in the upper
            half, whose quantile is the negative of the indexed one.
        real: The (n_pad, 1) booleans, True on the real rows.
        cholesky: The (d, d) lower Cholesky factor of the correlation.

    Returns:
        jax.Array: The (G,) float64 log likelihoods, in grid order.
    """

    def log_likelihood(pair: tuple[jax.Array, jax.Array]) -> jax.Array:
        df, quantiles = pair
        cells = quantiles[half_index]
        cells = jnp.where(real, jnp.where(mirrored, -cells, cells), 0.0)
        rows = _copula_log_density(cells, cholesky, df)
        return jnp.sum(jnp.where(real[:, 0], rows, 0.0))

    return lax.map(log_likelihood, grid)


def _df_profile(
    ranks: ArrayLike, num_rows: ArrayLike, correlation: ArrayLike
) -> jax.Array:
    """Return the profile log likelihood of every nu in ``_DfGrid.VALUES``.

    For each grid nu, l(nu) = sum_i [log t_(nu,P)(q_i) - sum_j log t_nu(q_ij)]
    with q = t_nu^-1(u) at the pseudo-observations u = R / (n + 1) and P held
    at the correlation estimate. The t quantiles are solved once per lattice
    point, on half the lattice, and gathered to the n x d cells; ``lax.map``
    runs the grid's densities one nu at a time, so their working memory is
    O(n_pad d), not O(G n_pad d) for G grid values. Padded rows contribute
    nothing.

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
    return _grid_log_likelihoods(
        (df_grid, half_quantiles), half_index, mirrored, real, cholesky
    )


def _profile_df(
    ranks: ArrayLike, num_rows: ArrayLike, correlation: ArrayLike
) -> tuple[jax.Array, jax.Array]:
    """Return nu-hat, the grid nu of largest profile likelihood, and the profile.

    ``_df_profile`` evaluates the grid and nu-hat is its argmax; a tie goes to
    the smaller nu.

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


def _sequential_t_variates(
    uniforms: jax.Array, df: chex.Numeric, *, active: jax.Array | None = None
) -> jax.Array:
    """Return the variates z of the sequential construction from d uniforms.

    Variable k (0-based) takes w_k = t_(nu+k)^-1(u_k) and is scaled by
    sqrt((nu + S_(k-1)) / (nu + k)), with S_(k-1) the sum of z_i^2 over the
    variables before it. Then z is a standard d-variate t with nu degrees of
    freedom: z_k given z_1, ..., z_(k-1) is a t with nu + k degrees of freedom
    scaled by sqrt((nu + S_(k-1)) / (nu + k)) (Kotz & Nadarajah 2004, section
    1.11). The quantiles don't depend on the earlier variables, so all d are
    solved in one call. The scales follow from nu + S_k = (nu + S_(k-1))
    (1 + w_k^2 / (nu + k)), summed as logs with log1p of the square computed as
    a logaddexp, so no square overflows.

    With ``active``, only the active variables take part, in column order: an
    inactive variable's uniform is replaced by 1/2, so its w is exactly 0, it
    adds nothing to S, and it doesn't count in the next variable's degrees of
    freedom. Its z is 0. A conditional scenario passes its free variables, so
    one traced mask serves every pattern of ``EQUAL`` variables.

    Args:
        uniforms: The (size, d) uniforms, column k variable k's, in (0, 1).
        df: The degrees of freedom nu, a scalar.
        active: The (d,) bool mask of the variables that take part; all of
            them when None.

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
    if active is None:
        active = jnp.ones(dim, dtype=jnp.bool_)
    counted = active.astype(jnp.float64)
    column_df = df + jnp.cumsum(counted) - counted
    quantiles = t_ppf(column_df, jnp.where(active, uniforms, _MEDIAN))
    log_growth = jnp.logaddexp(
        0.0, 2 * jnp.log(jnp.abs(quantiles)) - jnp.log(column_df)
    )
    log_before = jnp.log(df) + jnp.cumsum(log_growth, axis=-1)
    log_before = jnp.concatenate(
        [jnp.full_like(log_before[..., :1], jnp.log(df)), log_before[..., :-1]],
        axis=-1,
    )
    return jnp.exp((log_before - jnp.log(column_df)) / 2) * quantiles


class _ConditionalT(NamedTuple):
    """The cached leaves of a Student-t scenario.

    Attributes:
        location: The (d,) conditional location, 0 on the ``EQUAL`` entries.
        scale_cholesky: The (d, d) lower Cholesky factor of the masked
            conditional scale, a unit row and column on each ``EQUAL`` entry.
        df: The conditional degrees of freedom nu + k, a float64 scalar.
    """

    location: jax.Array
    scale_cholesky: jax.Array
    df: jax.Array


def _conditional_t(
    correlation: jax.Array, df: chex.Numeric, equal: jax.Array, values: jax.Array
) -> _ConditionalT:
    """Return the t law of the free variables given the ``EQUAL`` ones.

    If q ~ t_nu(0, P) and the k variables S take the values q_S, the free
    variables F follow t_(nu+k)(P_FS P_SS^-1 q_S, (nu + q_S^T P_SS^-1 q_S) /
    (nu + k) (P_FF - P_FS P_SS^-1 P_SF)) (Kotz & Nadarajah 2004, section 1.11).
    Masks keep every shape (d,) or (d, d) whatever S is, so one compiled
    program serves every pattern: with m the ``EQUAL`` mask, P_SS' = (m
    m^T) * P + diag(1 - m), P_SF' = (m (1 - m)^T) * P and
    P_FF' = ((1 - m)(1 - m)^T) * P. P_SS' is P_SS with the identity on F, so
    its Cholesky factor L_S gives every
    solve: a = L_S^-1 q and B = L_S^-1 P_SF', location B^T a, Mahalanobis
    term a^T a, Schur complement P_FF' - B^T B. No matrix is inverted. The
    scale is the Schur complement times (nu + a^T a) / (nu + k), plus
    diag(m), so its ``EQUAL`` rows and columns are unit vectors and its
    Cholesky factor's free block is that of the free variables' scale. With
    no ``EQUAL`` variable the factor is exactly 1 and the scale exactly P.

    Args:
        correlation: The (d, d) correlation matrix P.
        df: The degrees of freedom nu, a scalar.
        equal: The (d,) bool ``EQUAL`` mask m.
        values: The (d,) t-scale values q, read on the ``EQUAL`` entries.

    Returns:
        _ConditionalT: The location, the scale's Cholesky factor and nu + k.

    Example:
        >>> import jax.numpy as jnp
        >>> correlation = jnp.array([[1.0, 0.6], [0.6, 1.0]])
        >>> law = _conditional_t(
        ...     correlation, 4.0, jnp.array([True, False]), jnp.array([1.0, 0.0])
        ... )
        >>> law.location.round(12).tolist(), float(law.df)
        ([0.0, 0.6], 5.0)
        >>> # (4 + 1) / 5 * (1 - 0.36) on the free entry, 1 on the EQUAL one
        >>> (law.scale_cholesky @ law.scale_cholesky.T).round(12).tolist()
        [[1.0, 0.0], [0.0, 0.64]]

    References:
        Kotz, S., & Nadarajah, S. (2004). Multivariate t Distributions and
        Their Applications, section 1.11. Cambridge University Press.
        https://doi.org/10.1017/CBO9780511550683
    """
    given = equal.astype(jnp.float64)
    free = 1.0 - given
    given_block = jnp.outer(given, given) * correlation + jnp.diag(free)
    cross_block = jnp.outer(given, free) * correlation
    free_block = jnp.outer(free, free) * correlation
    given_cholesky = jnp.linalg.cholesky(given_block)
    whitened_values = solve_triangular(
        given_cholesky, jnp.where(equal, values, 0.0), lower=True
    )
    whitened_cross = solve_triangular(given_cholesky, cross_block, lower=True)
    conditional_df = df + jnp.sum(given)
    factor = (df + whitened_values @ whitened_values) / conditional_df
    schur = free_block - whitened_cross.T @ whitened_cross
    scale = factor * (schur + schur.T) / 2 + jnp.diag(given)
    return _ConditionalT(
        location=whitened_cross.T @ whitened_values,
        scale_cholesky=jnp.linalg.cholesky(scale),
        df=conditional_df,
    )


@jax.jit
def _conditional_marginal_log_densities(
    scenario: "StudentTConditionalMetalogCopula", t: jax.Array
) -> jax.Array:
    """Return each variable's conditional copula log density at (T, d) logits.

    Each logit goes to its t quantile q = t_nu^-1(sigmoid(t)) through
    ``t_ppf_logit``, on the logit scale, so neither tail rounds and q stays
    finite up to the logit cap. A free variable k given the ``EQUAL`` ones is
    the univariate t with the scenario's nu + k degrees of freedom, location
    ``location[k]`` and scale ``_scales()[k]`` (Kotz & Nadarajah 2004,
    section 1.11); its copula-scale log density is that law's at q minus the
    t_nu log density at q, the Jacobian of q = t_nu^-1(u). An infinite logit
    lies outside (0, 1), so its log density is -inf. ``EQUAL`` columns are
    exactly 0, selected, not multiplied by a mask, so an infinite logit can't
    leave a nan. Compiled, so an eager call and one under ``jax.jit`` run the
    same program.

    Args:
        scenario: The Student-t scenario.
        t: The (T, d) copula-scale logits; any may be infinite.

    Returns:
        jax.Array: The (T, d) log densities, 0 in the ``EQUAL`` columns.

    References:
        Kotz, S., & Nadarajah, S. (2004). Multivariate t Distributions and
        Their Applications, section 1.11. Cambridge University Press.
        https://doi.org/10.1017/CBO9780511550683
    """
    parent_df = scenario.parent.df
    quantiles = t_ppf_logit(parent_df, t)
    conditional = jax.scipy.stats.t.logpdf(
        quantiles, scenario.df, scenario.location, scenario._scales()
    )
    margins = jax.scipy.stats.t.logpdf(quantiles, parent_df)
    log_densities = jnp.where(jnp.isinf(t), -jnp.inf, conditional - margins)
    return jnp.where(scenario._free(), log_densities, 0.0)


def _reject_intervals(modes: jax.Array) -> None:
    """Reject every ``INTERVAL`` mode: the Student-t family has none.

    The family conditions on ``EQUAL`` and ``FREE`` modes only, so an
    ``INTERVAL`` fails whatever its bounds, the whole line included, with a
    message that points to the empirical beta family. ``condition`` and
    ``loads`` both reach it through ``_condition_single``, so a call and a
    saved file fail alike. The check goes through ``assert_condition`` and
    names the first ``INTERVAL`` variable.

    Args:
        modes: The (d,) integer ``ConditionMode`` values.

    Raises:
        ValueError: On a direct call, if any mode is ``INTERVAL``.
        checkify.JaxRuntimeError: Under ``jax.vmap``, for the same modes.

    Example:
        >>> import jax.numpy as jnp
        >>> from metalog_jax.copula.enums import ConditionMode
        >>> _reject_intervals(jnp.array([ConditionMode.EQUAL, ConditionMode.FREE]))
        >>> _reject_intervals(jnp.array([ConditionMode.FREE, ConditionMode.INTERVAL]))
        Traceback (most recent call last):
            ...
        ValueError: variable 1 has mode INTERVAL, which the Student-t family ...
    """  # noqa: DOC502 -- assert_condition raises these on the caller's behalf
    _assert_columns(modes != ConditionMode.INTERVAL.value, _INTERVAL_UNSUPPORTED)


def _check_saved_correlation(correlation: object, dim: int) -> list[list[float]]:
    """Check that a saved correlation is ``dim`` lists of ``dim`` finite numbers.

    ``loads`` runs this before ``jnp.asarray``, so a ragged, short or long
    matrix raises a clear ``ValueError`` and never becomes an array of the
    wrong shape, and each entry is a real-number field. That the matrix is
    symmetric, with a unit diagonal and positive definite, is checked later by
    ``_is_valid_correlation``.

    Args:
        correlation: The parsed ``correlation`` value of a saved file.
        dim: The number of variables d, from the file's marginals.

    Returns:
        list[list[float]]: The correlation, as floats.

    Raises:
        ValueError: If ``correlation`` isn't a list of ``dim`` lists of ``dim``
            entries each, or an entry isn't a finite number.

    Example:
        >>> _check_saved_correlation([[1, 0.5], [0.5, 1.0]], 2)
        [[1.0, 0.5], [0.5, 1.0]]
        >>> _check_saved_correlation([[1.0, 0.5], [0.5]], 2)
        Traceback (most recent call last):
            ...
        ValueError: correlation must be d = 2 lists of d = 2 numbers each
    """
    if not (
        isinstance(correlation, list)
        and len(correlation) == dim
        and all(isinstance(row, list) and len(row) == dim for row in correlation)
    ):
        raise ValueError(
            f"correlation must be d = {dim} lists of d = {dim} numbers each"
        )
    return [_saved_reals("correlation", row) for row in correlation]


def _check_saved_scalars(
    df: object, df_method: object, projected: object
) -> tuple[float, DegreesOfFreedomMethod, bool]:
    """Read a saved ``df``, ``df_method`` and ``projected`` by their kinds.

    ``df`` is a real-number field, so a finite number; that it is above 0 is
    checked when the model is built. ``df_method`` is a JSON integer and a
    ``DegreesOfFreedomMethod`` value, and ``projected`` is true or false,
    never 0 or 1.

    Args:
        df: The parsed ``df`` value of a saved file.
        df_method: The parsed ``df_method`` value.
        projected: The parsed ``projected`` value.

    Returns:
        tuple[float, DegreesOfFreedomMethod, bool]: The three values.

    Raises:
        ValueError: If a value isn't of its kind, or ``df_method`` isn't a
            ``DegreesOfFreedomMethod`` value.

    Example:
        >>> _check_saved_scalars(4, 0, False)
        (4.0, <DegreesOfFreedomMethod.FIXED: 0>, False)
        >>> _check_saved_scalars(4.0, 0, 0)
        Traceback (most recent call last):
            ...
        ValueError: projected must be true or false, got 0
    """  # noqa: DOC502 -- the helpers and from_value raise it
    return (
        _saved_real("df", df),
        DegreesOfFreedomMethod.from_value(_saved_whole("df_method", df_method)),
        _saved_bool("projected", projected),
    )


def _limits_from_logits(df: jax.Array, t: jax.Array) -> jax.Array:
    """Return the t-scale upper limits b = t_nu^-1(sigmoid(t)) of a block of logits.

    A finite logit, capped to [-_LogitScale.BOUND, _LogitScale.BOUND], goes
    through ``t_ppf_logit``, which reads the smaller tail from the logit, so
    neither tail rounds to 1. An infinite logit is its own limit: -inf (u = 0)
    makes the CDF exactly 0, and +inf (u = 1) drops the variable from the
    integral. A NaN logit stays NaN, and so do its point's results.

    Args:
        df: The degrees of freedom nu, a scalar.
        t: The (T, d) logits of the uniforms, possibly infinite or NaN.

    Returns:
        jax.Array: The (T, d) upper limits.

    Example:
        >>> import jax.numpy as jnp
        >>> t = jnp.array([[-jnp.inf, 0.0, jnp.inf]])
        >>> _limits_from_logits(jnp.array(4.0), t).tolist()
        [[-inf, 0.0, inf]]
    """
    bound = _LogitScale.BOUND.value
    is_finite = jnp.isfinite(t)
    capped = jnp.clip(jnp.where(is_finite, t, 0.0), -bound, bound)
    return jnp.where(is_finite, t_ppf_logit(df, capped), t)


def _uniforms_to_logits(model: "StudentTMetalogCopula", u: jax.Array) -> jax.Array:
    """Return the logits of a block of uniforms, whatever the model is.

    The copula-scale counterpart of ``MetalogCopula._marginal_logits``, with
    its signature, so ``_cdf_with_error`` takes either.

    Args:
        model: The Student-t model, unused.
        u: The (T, d) uniforms.

    Returns:
        jax.Array: The (T, d) logits, -inf at or below 0 and +inf at or above 1.
    """
    del model
    return _uniform_logits(u)


@functools.partial(jax.jit, static_argnames=("to_logits",))
def _cdf_with_error(
    model: "StudentTMetalogCopula",
    points: jax.Array,
    to_logits: Callable[["StudentTMetalogCopula", jax.Array], jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Return the CDF and its error estimate at (..., d) points.

    All four CDF methods run through here, compiled. The points go to
    ``mvt_cdf_mapped`` in one call, which runs them in tiles of
    ``_Blocks.LATTICE_QUERIES``: inside a tile each point goes to its logits
    (``to_logits``), then to its t quantiles, and the tile is integrated. So no
    temporary grows with the number of points, the chi quantiles of the lattice
    are shared by every point of the call, and a point goes through the same
    compiled steps, on a tile of the same shape, alone as in a batch. The
    integration runs through ``_forward_only``: its derivatives exist in
    forward mode only, and reverse mode raises JAX's ``ValueError`` for a
    loop, since a reverse pass would keep every stage of it.

    Args:
        model: The Student-t model.
        points: The (..., d) query points, in float64.
        to_logits: Maps the model and a (tile, d) block of points to the
            logits of its uniforms: ``MetalogCopula._marginal_logits`` for
            values, ``_uniforms_to_logits`` for uniforms.

    Returns:
        tuple[jax.Array, jax.Array]: The (...) CDF values, in [0, 1], and the
        (...) error estimates, at least 0; both NaN where a point has a NaN.
    """

    def integrated(
        model: "StudentTMetalogCopula", flat: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        def to_limits(block: jax.Array) -> jax.Array:
            return _limits_from_logits(model.df, to_logits(model, block))

        return mvt_cdf_mapped(model.df, model.correlation, flat, to_limits)

    flat = points.reshape(-1, points.shape[-1])
    p, error = _forward_only(integrated, model, flat)
    shape = points.shape[:-1]
    return p.reshape(shape), error.reshape(shape)


@struct.dataclass
class StudentTMetalogCopula(MetalogCopula):
    """Metalog marginals joined by the Student-t copula.

    The copula of a d-variate t distribution with correlation matrix P and nu
    degrees of freedom (Demarta & McNeil 2005): ``C(u) = t_{nu,P}(t_nu^-1(u_1),
    ..., t_nu^-1(u_d))``. P is estimated from Kendall's tau-b, so ``estimator``
    is always ``KENDALL_TAU_B``. nu is either the value the user gave
    (``df_method`` ``FIXED``) or chosen by profile likelihood
    (``PROFILE_LIKELIHOOD``). Build a model with ``fit_copula``, ``loads`` or
    ``from_correlation``, which all make the same checks.

    ``rvs`` and ``copula_rvs`` draw by the sequential exact construction, one
    uniform per variable from its ID's stream and no other randomness. They
    take either PRNG. With ``HDRPRNGParameters`` variable j draws the HDR
    stream whose ``variable`` coordinate is ``variable_ids[j]``: draw i uses
    trial ``trial + i``, the entity, time and agent are as given, and the
    ``variable`` given in the parameters is ignored. With
    ``JaxUniformDistributionParameters`` variable j draws from the key
    ``fold_in(PRNGKey(seed), variable_ids[j])``. Identical uniforms give
    identical samples with either, and under ``jax.vmap`` over the seed or the
    HDR coordinates each slice is the sample of its own parameters alone, bit
    for bit on one backend.

    Adding a variable changes no other variable's uniform stream, and neither
    does reordering the variables (same data and IDs). The samples may change
    all the same, because the construction depends on variable order.

    Bit equality across sample sizes isn't promised. A draw's uniforms don't
    depend on ``size`` (with the HDR generator, draw i is at trial
    ``trial + i`` whatever the size), but the product X = L z compiles to a
    different kernel for each ``size``, so one draw taken in samples of two
    sizes can differ in its last bits (measured: up to about 200 ulps). What is
    bit for bit is the same call repeated or reloaded, and each slice under
    ``jax.vmap`` against its call alone.

    ``condition`` takes ``EQUAL`` and ``FREE`` modes and returns a
    ``StudentTConditionalMetalogCopula``; any ``INTERVAL`` mode is rejected.

    ``cdf`` and ``copula_cdf`` are numerical: the multivariate t CDF at the t
    quantiles of the uniforms, integrated by ``mvt_cdf`` (Genz & Bretz 2009).
    They are within an absolute 1e-4 for 2 <= d <= 20 and best-effort above
    d = 20; ``cdf_with_error`` and ``copula_cdf_with_error`` return each
    probability with its integration error estimate.

    ``MetalogCopula`` says how the model can be differentiated, and ``cdf``
    what differs for the joint CDF. The densities read ``cholesky`` and the CDF
    reads ``correlation``, so ``replace`` with a new ``correlation`` computes its
    factor too, unless ``cholesky`` is given. ``replace`` checks shapes, not
    values: use ``from_correlation`` for a matrix that may be invalid.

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

        Sampling with the HDR generator. The first variable's copula sample
        is its own uniform, within rounding: the stream of its ID, 101, with
        draw i at trial ``trial + i``:

        >>> from metalog_jax.base import MetalogRandomVariableParameters
        >>> from metalog_jax.utils import HDRPRNGParameters, hdrprng
        >>> from metalog_jax.utils import JaxUniformDistributionParameters
        >>> hdr = MetalogRandomVariableParameters(
        ...     prng_params=HDRPRNGParameters(trial=1, entity=3), size=4
        ... )
        >>> model.rvs(hdr).shape
        (4, 2)
        >>> third = hdrprng(HDRPRNGParameters(trial=3, entity=3, variable=101))
        >>> u = model.copula_rvs(hdr)
        >>> bool(jnp.isclose(u[2, 0], third, rtol=1e-9, atol=0.0))
        True

        Sampling with jax.random, from the key folded with each ID:

        >>> seeded = MetalogRandomVariableParameters(
        ...     prng_params=JaxUniformDistributionParameters(seed=7), size=4
        ... )
        >>> model.copula_rvs(seeded).shape
        (4, 2)

    See Also:
        metalog_jax.copula.base.MetalogCopula: The evaluators and samplers.
        metalog_jax.copula.enums.DegreesOfFreedomMethod: How nu is chosen.

    References:
        Demarta, S., & McNeil, A. J. (2005). The t copula and related copulas.
        International Statistical Review, 73(1), 111-129.
        https://doi.org/10.1111/j.1751-5823.2005.tb00254.x
        Genz, A., & Bretz, F. (2009). Computation of Multivariate Normal and t
        Probabilities. Lecture Notes in Statistics, 195. Springer.
        https://doi.org/10.1007/978-3-642-01689-9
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
        """Build a model from a correlation matrix and nu, after checking both.

        The Cholesky factor is computed here and cached. d comes from the
        number of marginals, so the constructor works under ``jax.jit``,
        ``jax.vmap`` and ``jax.eval_shape``. The value checks go through
        ``assert_condition``: ``correlation`` must pass
        ``_is_valid_correlation``, nu must be positive and finite, and the
        stream IDs must pass ``_validate_stream_ids``. A ``correlation`` that
        misses exact symmetry or the unit diagonal only by rounding, as
        ``np.corrcoef``'s can, is made exact first. Any other invalid one is
        rejected, never repaired. Last, each marginal is certified, as
        ``fit_copula`` certifies a supplied one.

        Args:
            correlation: The (d, d) correlation matrix P: symmetric with a unit
                diagonal, to within ``_Rounding.CORRELATION`` (1e-14), and
                positive definite.
            df: The degrees of freedom nu, positive and finite.
            df_method: How nu was chosen.
            projected: True if P was repaired by Higham's projection.
            marginals: The d fitted metalog marginals, in column order.
            variable_ids: The d distinct stream IDs, from 0 to
                ``_StreamIds.MAX``.

        Returns:
            StudentTMetalogCopula: The model.

        Raises:
            ValueError: If ``correlation`` isn't (d, d), ``df`` isn't a scalar,
                or (on a direct call) ``correlation`` isn't a valid correlation
                matrix, nu isn't positive and finite, or a stream ID check
                fails.
            checkify.JaxRuntimeError: If a marginal fails its certificate (naming
                its position), or under ``jax.vmap`` if a value check fails.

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
            ValueError: df must be positive and finite, got 0.0
        """  # noqa: DOC502 -- the helpers raise these
        model = cls._from_certified_marginals(
            correlation=correlation,
            df=df,
            df_method=df_method,
            projected=projected,
            marginals=marginals,
            variable_ids=variable_ids,
        )
        _certify_marginals(model.marginals)
        return model

    @classmethod
    def _from_certified_marginals(
        cls,
        *,
        correlation: ArrayLike,
        df: chex.Numeric,
        df_method: DegreesOfFreedomMethod,
        projected: chex.Numeric,
        marginals: Sequence[MetalogBase],
        variable_ids: chex.Array | Sequence[int],
    ) -> "StudentTMetalogCopula":
        """Build a model as ``from_correlation`` does, but don't certify marginals.

        A fit has certified them already, and ``loads`` certifies them after
        every other check of the file.

        Args:
            correlation: The (d, d) correlation matrix P.
            df: The degrees of freedom nu.
            df_method: How nu was chosen.
            projected: True if P was repaired by Higham's projection.
            marginals: The d fitted metalog marginals, in column order.
            variable_ids: The d stream IDs.

        Returns:
            StudentTMetalogCopula: The model.

        Raises:
            ValueError: As ``from_correlation`` does.
            checkify.JaxRuntimeError: Under ``jax.vmap``, if a value check fails.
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
        exact = _with_unit_diagonal((correlation + correlation.T) / 2)
        moved = jnp.max(jnp.abs(exact - correlation))
        correlation = jnp.where(
            moved <= _Rounding.CORRELATION.value, exact, correlation
        )
        assert_condition(
            _is_valid_correlation(correlation),
            _INVALID_CORRELATION,
            _Floors.EIGENVALUE.value,
            error=ValueError,
        )
        assert_condition(
            (df > 0) & jnp.isfinite(df),
            "df must be positive and finite, got {}",
            df,
            error=ValueError,
        )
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

    def _parameters_json(self) -> dict:
        """Return the ``STUDENT_T`` parameters block, as JSON-ready values.

        The block holds the correlation matrix P, nu, how nu was chosen (by its
        integer value) and whether P was projected. The Cholesky factor follows
        from P, so it's recomputed at load rather than saved. No tuning
        constant is saved: nu and P are the fit's results, so a later change to
        the df grid or the Higham iterations never breaks a file.

        Returns:
            dict: ``correlation`` as d lists of d floats, ``df`` as a float,
            ``df_method`` as an int and ``projected`` as a bool.
        """
        return {
            "correlation": self.correlation.tolist(),
            "df": float(self.df),
            "df_method": int(self.df_method.value),
            "projected": bool(self.projected),
        }

    @classmethod
    def _from_parameters_json(
        cls,
        parameters: dict,
        *,
        marginals: tuple[MetalogBase, ...],
        variable_ids: jax.Array,
    ) -> "StudentTMetalogCopula":
        """Check a saved ``STUDENT_T`` parameters block and build the model.

        The block must hold exactly ``correlation``, ``df``, ``df_method`` and
        ``projected``, with ``correlation`` d lists of d numbers and
        ``df_method`` a ``DegreesOfFreedomMethod`` value. The model is built
        by the constructor a fit uses, which checks the correlation
        and nu and recomputes the Cholesky factor. The correlation must be
        symmetric with a unit diagonal, to within rounding, and its smallest
        eigenvalue at least ``_Floors.EIGENVALUE`` (1e-10), less the rounding
        slack.

        The eigenvalue floor is documented behavior that can only go down: a
        matrix that passed when it was saved passes in every later release, so
        a saved model always loads.

        Args:
            parameters: The file's ``parameters`` object, a dict whose keys are
                unchecked.
            marginals: The d marginals, rebuilt and re-certified.
            variable_ids: The (d,) int64 IDs, already checked to be distinct
                and in the stream range.

        Returns:
            StudentTMetalogCopula: The model.

        Raises:
            ValueError: If the block's keys are wrong, a value has the wrong
                JSON type or shape, the correlation fails the positive
                definiteness check, nu isn't finite and positive, or
                ``df_method`` isn't a ``DegreesOfFreedomMethod`` value.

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
            >>> loaded = MetalogCopula.loads(model.dumps())
            >>> type(loaded).__name__, float(loaded.df), loaded.df_method.name
            ('StudentTMetalogCopula', 4.0, 'FIXED')
            >>> bool(jnp.array_equal(loaded.cholesky, model.cholesky))
            True
            >>> u = jnp.array([[0.2, 0.3], [0.9, 0.7]])
            >>> bool(jnp.array_equal(loaded.copula_logpdf(u), model.copula_logpdf(u)))
            True
        """  # noqa: DOC502 -- the helpers and assert_condition raise these
        parameters = _check_json_keys("parameters", parameters, _PARAMETER_KEYS)
        correlation = _check_saved_correlation(
            parameters["correlation"], len(marginals)
        )
        df, df_method, projected = _check_saved_scalars(
            parameters["df"], parameters["df_method"], parameters["projected"]
        )
        return cls._from_certified_marginals(
            correlation=correlation,
            df=df,
            df_method=df_method,
            projected=projected,
            marginals=marginals,
            variable_ids=variable_ids,
        )

    def _copula_logpdf_logits(self, t: jax.Array) -> jax.Array:
        """Return the Student-t copula log density at sigmoid(t), one tile.

        Each logit goes to its t quantile q = t_nu^-1(sigmoid(t)) through
        ``t_ppf_logit``, which reads the smaller tail from the logit, so
        neither tail rounds to 1. The log density is then
        ``_copula_log_density``: log t_(nu,P)(q) - sum_j log t_nu(q_j), with
        the quadratic form from a triangular solve with the cached Cholesky
        factor and log|P| from its diagonal, so P is never inverted (Demarta &
        McNeil 2005). ``MetalogCopula`` runs this on one ``_Blocks.QUERY`` tile
        at a time, so working memory is O(T d + d^2), whatever the number of
        points. Each point's result depends only on its own logits.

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

    def _copula_cdf_logits(self, t: jax.Array) -> jax.Array:
        """Return the Student-t copula CDF at sigmoid(t), one tile.

        C(u) is the multivariate t CDF with correlation P and nu degrees of
        freedom at the upper limits b_j = t_nu^-1(u_j) (Demarta & McNeil 2005),
        integrated by ``mvt_cdf`` (Genz & Bretz 2009). This is the family's
        kernel for the base class's evaluators. The model's own ``cdf`` and
        ``copula_cdf`` don't run it: they return the probabilities of
        ``cdf_with_error`` and ``copula_cdf_with_error``, so the two can't
        differ.

        Args:
            t: The (T, d) logits of the uniforms, in
                [-_LogitScale.BOUND, _LogitScale.BOUND].

        Returns:
            jax.Array: The (T,) copula CDF values.

        References:
            Genz, A., & Bretz, F. (2009). Computation of Multivariate Normal
            and t Probabilities. Lecture Notes in Statistics, 195. Springer.
            https://doi.org/10.1007/978-3-642-01689-9
        """
        p, _ = mvt_cdf(self.df, self.correlation, t_ppf_logit(self.df, t))
        return p

    def _copula_sample_logits(
        self, rv_params: MetalogRandomVariableParameters
    ) -> jax.Array:
        """Return the logits of ``rv_params.size`` Student-t copula samples.

        The sequential exact construction: with u_k from the stream of
        ``variable_ids[k]``, exactly d uniforms per draw and no mixing
        variable, ``_sequential_t_variates`` gives a standard d-variate t
        vector z, X = L z with the cached Cholesky factor L of P, and sample
        j's copula uniform is t_nu(X_j), returned as its logit from
        ``t_cdf_logit`` so the upper tail doesn't round; ``rvs`` and
        ``copula_rvs`` clamp it and ``rvs`` passes it to the marginal's
        quantile at the logit.

        The d streams come from one call of ``_stream_uniforms`` with the IDs
        ``variable_ids``, the kernel's only source of randomness. With
        ``HDRPRNGParameters`` a stream is the HDR generator's at the
        ``variable`` coordinate equal to the ID, draw i at trial ``trial + i``;
        with ``JaxUniformDistributionParameters`` it is jax.random's from the
        key ``fold_in(PRNGKey(seed), ID)``. Identical uniforms give identical
        logits with either.

        Adding a variable, or reordering the variables (same data and IDs),
        keeps every other variable's uniform stream, but may change the
        samples: z_k depends on the variables before it and, through its nu + k
        degrees of freedom, on its position.

        The matrix product L z compiles to a kernel that depends on
        ``size``, so a draw's last bits can too; the class docstring says
        what is bit for bit.

        Args:
            rv_params: The sampling parameters; ``size`` is static.

        Returns:
            jax.Array: The (size, d) logits of the copula samples.

        Raises:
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

    def _check_condition_modes(self, modes: jax.Array) -> None:
        """Reject any ``INTERVAL`` mode, as ``_condition_single`` does.

        ``ConditionalMetalogCopula.loads`` calls it before the marginals are
        certified, so a saved scenario with an interval is the invalid-file
        error whatever its marginals hold.

        Args:
            modes: The (d,) integer ``ConditionMode`` values.

        Raises:
            ValueError: On a direct call, if any mode is ``INTERVAL``.
            checkify.JaxRuntimeError: Under ``jax.vmap``, for the same modes.
        """  # noqa: DOC502 -- assert_condition raises these on the caller's behalf
        _reject_intervals(modes)

    def _condition_single(
        self, modes: jax.Array, lower: jax.Array, upper: jax.Array
    ) -> "StudentTConditionalMetalogCopula":
        """Build the scenario of one condition, after rejecting any interval.

        ``condition`` and ``loads`` have checked the arrays' shapes and the
        rules every family shares. Any ``INTERVAL`` mode then fails
        (``_reject_intervals``). Each ``EQUAL`` value goes to the t scale,
        q = t_nu^-1(F(x)), through its marginal's CDF logit, capped at
        +-``_LogitScale.BOUND``, and ``t_ppf_logit``, so neither tail rounds;
        the cached leaves follow from the masked Schur complements of
        ``_conditional_t``. The modes enter only as masks, so the hook runs
        under ``jax.jit``, ``jax.vmap`` and ``jax.eval_shape`` with the modes
        traced, and one compiled function serves every pattern of ``EQUAL`` and
        ``FREE``.

        Args:
            modes: The (d,) integer ``ConditionMode`` values.
            lower: The (d,) float64 ``EQUAL`` values, as given; the other
                entries are ignored.
            upper: The (d,) float64 upper ends, as given; ignored.

        Returns:
            StudentTConditionalMetalogCopula: The scenario, with
            ``parent=self`` and the three arrays as given.

        Raises:
            ValueError: On a direct call, if any mode is ``INTERVAL``.
            checkify.JaxRuntimeError: Under ``jax.vmap``, for the same modes.

        References:
            Kotz, S., & Nadarajah, S. (2004). Multivariate t Distributions and
            Their Applications, section 1.11. Cambridge University Press.
            https://doi.org/10.1017/CBO9780511550683
        """  # noqa: DOC502 -- assert_condition raises these on the caller's behalf
        _reject_intervals(modes)
        equal = modes == ConditionMode.EQUAL.value
        bound = _LogitScale.BOUND.value
        logits = jnp.clip(self._marginal_logits(lower[None, :])[0], -bound, bound)
        values = t_ppf_logit(self.df, jnp.where(equal, logits, 0.0))
        law = _conditional_t(self.correlation, self.df, equal, values)
        return StudentTConditionalMetalogCopula(
            parent=self, modes=modes, lower=lower, upper=upper, **law._asdict()
        )

    def cdf(self, x: ArrayLike) -> jax.Array:
        """Return the joint CDF at values x, ``C(F_1(x_1), ..., F_d(x_d))``.

        The CDF has no closed form: it is integrated numerically (Genz & Bretz
        2009), as ``cdf_with_error`` describes. For 2 <= d <= 20 the result is
        within an absolute 1e-4 of the true value. Above d = 20 the accuracy is
        best-effort: use ``cdf_with_error``, which returns each probability's
        error estimate. The result is deterministic at every d, and a point
        gives the same bits alone as in a batch. This is the probability
        ``cdf_with_error`` returns, bit for bit. A new shape of x compiles
        anew.

        Its derivatives, and those of the probability ``cdf_with_error``
        returns, are the ones ``MetalogCopula`` describes, except that:

        - They have forward mode only: ``jax.jacfwd`` for the first
          derivatives, and ``jax.jacfwd`` of ``jax.jacfwd`` for the second.
          ``jax.grad``, ``jax.jacrev`` and ``jax.hessian`` raise JAX's
          ``ValueError`` for reverse-mode differentiation through a loop as
          the derivative is built.
        - They are derivatives of a numerical integral. Where the CDF is within
          its 1e-4 and each value's marginal CDF is from 0.001 to 0.999, a
          first derivative is within a relative 1e-3 plus an absolute 1e-4 of
          the exact one, and a second derivative within a relative 1e-2 plus an
          absolute 1e-4.
        - ``jax.jacfwd`` differentiates the integration once per value or
          coefficient, not once per variable.

        Args:
            x: The (..., d) values, each column on its variable's scale.

        Returns:
            jax.Array: The (...) CDF values, in [0, 1]; NaN where a value is
            NaN.

        Raises:
            ValueError: If the last axis of x isn't ``dim``.
            NotFittedError: If a marginal has no coefficients.
            checkify.JaxRuntimeError: If a marginal's fit is infeasible.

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
            ...     correlation=jnp.eye(2),
            ...     df=4.0,
            ...     df_method=DegreesOfFreedomMethod.FIXED,
            ...     projected=False,
            ...     marginals=(logistic, logistic),
            ...     variable_ids=[101, 205],
            ... )
            >>> print(round(float(model.cdf(jnp.zeros(2))), 3))
            0.25
            >>> # The first marginal's density, 1/4, times P(X_2 <= 0 | X_1 = 0)
            >>> import jax
            >>> print(jnp.round(jax.jacfwd(model.cdf)(jnp.zeros(2)), 3))
            [0.125 0.125]

        References:
            Genz, A., & Bretz, F. (2009). Computation of Multivariate Normal
            and t Probabilities. Lecture Notes in Statistics, 195. Springer.
            https://doi.org/10.1007/978-3-642-01689-9
        """  # noqa: DOC502 -- cdf_with_error's checks raise these
        return self.cdf_with_error(x)[0]

    def copula_cdf(self, u: ArrayLike) -> jax.Array:
        """Return the copula CDF at uniforms u.

        A coordinate at 1 (or above) drops out, and a coordinate at 0 (or
        below) gives 0, as the CDF's definition says. The CDF is integrated
        numerically (Genz & Bretz 2009), as ``copula_cdf_with_error``
        describes: within an absolute 1e-4 of the true value for 2 <= d <= 20,
        and best-effort above d = 20, where ``copula_cdf_with_error`` returns
        each probability's error estimate. The result is deterministic at every
        d, and a point gives the same bits alone as in a batch. This is the
        probability ``copula_cdf_with_error`` returns, bit for bit. A new shape
        of u compiles anew.

        Args:
            u: The (..., d) uniforms, in [0, 1].

        Returns:
            jax.Array: The (...) copula CDF values, in [0, 1]; NaN where a
            uniform is NaN.

        Raises:
            ValueError: If the last axis of u isn't ``dim``.

        References:
            Genz, A., & Bretz, F. (2009). Computation of Multivariate Normal
            and t Probabilities. Lecture Notes in Statistics, 195. Springer.
            https://doi.org/10.1007/978-3-642-01689-9
        """  # noqa: DOC502 -- copula_cdf_with_error's check raises it
        return self.copula_cdf_with_error(u)[0]

    def cdf_with_error(self, x: ArrayLike) -> tuple[jax.Array, jax.Array]:
        """Return the joint CDF at values x and its integration error estimate.

        Each value goes to the copula as its marginal's CDF logit, and each
        logit to its t quantile b_j = t_nu^-1(u_j). The CDF is then the
        multivariate t CDF with correlation P and nu degrees of freedom at b,
        integrated by ``mvt_cdf`` over a randomly shifted lattice with fixed
        shifts (Genz & Bretz 2009). Each point's lattice grows until its error
        estimate has stayed at or below 1e-4, up to a largest lattice, so the
        run time depends on the points.

        ``err`` is three times the standard error across the lattice's
        shifts: a statistical bound on the integration error, not a
        guaranteed one. For 2 <= d <= 20 it is at most 1e-4 except at a point
        that reached the largest lattice. Above d = 20 the accuracy is
        best-effort and ``err`` says what was reached.

        Below a marginal's support u is 0, so ``p`` and ``err`` are exactly 0;
        above it u is 1 and the variable drops out. The points run in tiles of
        ``_Blocks.LATTICE_QUERIES``, the integration's own: each tile's
        conversions and its integration happen together, so working memory
        doesn't grow with the number of points, and a point gives the same bits
        of ``p`` and ``err`` alone as in a batch. The lattice's chi quantiles
        are shared by all the points of a call, so one call with every point is
        faster than a call per point. A new shape of x compiles the whole tiled
        integration anew, once per shape, whatever the number of tiles; new
        values, a new correlation or a new nu compile nothing. ``cdf`` says how
        ``p`` can be differentiated: in forward mode only.

        Args:
            x: The (..., d) values, each column on its variable's scale.

        Returns:
            tuple[jax.Array, jax.Array]: ``(p, err)``, each of shape (...):
            the CDF values, in [0, 1] and identical to ``cdf(x)``, and their
            error estimates, at least 0. Both are NaN where a value is NaN.

        Raises:
            ValueError: If the last axis of x isn't ``dim``.
            NotFittedError: If a marginal has no coefficients.
            checkify.JaxRuntimeError: If a marginal's fit is infeasible.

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
            ...     correlation=jnp.eye(2),
            ...     df=4.0,
            ...     df_method=DegreesOfFreedomMethod.FIXED,
            ...     projected=False,
            ...     marginals=(logistic, logistic),
            ...     variable_ids=[101, 205],
            ... )
            >>> p, err = model.cdf_with_error(jnp.zeros(2))
            >>> print(round(float(p), 3), bool(err <= 1e-4))
            0.25 True

        References:
            Genz, A., & Bretz, F. (2009). Computation of Multivariate Normal
            and t Probabilities. Lecture Notes in Statistics, 195. Springer.
            https://doi.org/10.1007/978-3-642-01689-9
        """  # noqa: DOC502 -- _points and _assert_marginals_fitted raise these
        points = self._points(x)
        self._assert_marginals_fitted()
        return _cdf_with_error(self, points, MetalogCopula._marginal_logits)

    def copula_cdf_with_error(self, u: ArrayLike) -> tuple[jax.Array, jax.Array]:
        """Return the copula CDF at uniforms u and its integration error estimate.

        ``C(u) = t_{nu,P}(t_nu^-1(u_1), ..., t_nu^-1(u_d))``, integrated as
        ``cdf_with_error`` describes (Genz & Bretz 2009). u is converted to
        logits at the edge, so its tail precision is that of the u given. A
        coordinate at 1 (or above) drops out, and a coordinate at 0 (or below)
        gives ``p`` and ``err`` of exactly 0. Runs in tiles of
        ``_Blocks.LATTICE_QUERIES`` points, and a point gives the same bits of
        ``p`` and ``err`` alone as in a batch. A new shape of u compiles anew.

        Args:
            u: The (..., d) uniforms, in [0, 1].

        Returns:
            tuple[jax.Array, jax.Array]: ``(p, err)``, each of shape (...):
            the copula CDF values, in [0, 1] and identical to
            ``copula_cdf(u)``, and their error estimates, at least 0. Both
            are NaN where a uniform is NaN.

        Raises:
            ValueError: If the last axis of u isn't ``dim``.

        References:
            Genz, A., & Bretz, F. (2009). Computation of Multivariate Normal
            and t Probabilities. Lecture Notes in Statistics, 195. Springer.
            https://doi.org/10.1007/978-3-642-01689-9
        """  # noqa: DOC502 -- _points raises it
        return _cdf_with_error(self, self._points(u), _uniforms_to_logits)


def _replace(self: StudentTMetalogCopula, **updates: Any) -> StudentTMetalogCopula:
    """Return the model with fields replaced, its Cholesky factor kept in step.

    Args:
        self: The model.
        **updates: The new field values. A ``correlation`` without a
            ``cholesky`` brings its own factor.

    Returns:
        StudentTMetalogCopula: The new model. Its shapes are checked, not its
        values.
    """
    if "correlation" in updates and "cholesky" not in updates:
        updates["cholesky"] = jnp.linalg.cholesky(updates["correlation"])
    return dataclasses.replace(self, **updates)


# Set here because flax's decorator overwrites a replace in the class body
StudentTMetalogCopula.replace = _replace


# repr=False keeps the base class's repr, which names the modes
@struct.dataclass(repr=False)
class StudentTConditionalMetalogCopula(ConditionalMetalogCopula):
    """A Student-t model conditioned on some of its variables being ``EQUAL``.

    Built by ``StudentTMetalogCopula.condition``, never directly. On the t
    scale q = t_nu^-1(F(x)) the model is a standard multivariate t with
    correlation P and nu degrees of freedom, so given the ``EQUAL`` variables'
    values the free variables follow a multivariate t again, with nu + k
    degrees of freedom for k ``EQUAL`` variables (Kotz & Nadarajah 2004,
    section 1.11). Its location and scale are cached as masked (d,) and (d, d)
    leaves, so every pattern of modes has the same shapes, and a batch of
    conditions vmaps. Every result is that closed
    form: ``EQUAL`` conditioning is exact.

    Only ``EQUAL`` and ``FREE`` modes are supported. Any ``INTERVAL`` mode is
    rejected, whatever its bounds, at ``condition`` and at load, with a
    message that points to the empirical beta family, which conditions on
    intervals.

    The per-variable ``cdf`` and ``ppf`` are the univariate t laws of the free
    variables, ``logpdf`` the multivariate t density of the free variables over
    their t_nu marginal densities, plus the metalog log densities, and ``rvs``
    the sequential construction of ``_sequential_t_variates`` on the
    conditional law, with each free variable's uniform from its ID's
    stream: the HDR ``variable`` coordinate equal to the ID, draw i at trial
    ``trial + i``, or the jax.random key folded with the ID, as for the model.
    No sample depends on an ``EQUAL`` variable's stream or ID: its stream is
    computed, because the modes are traced, and then not used. Adding or
    reordering variables changes no stream; only the streams, not the samples,
    are guaranteed under a reordering. Nor is bit equality across sample sizes
    promised, as for the model: the uniforms don't depend on ``size``, but the
    product with ``scale_cholesky`` compiles to a different kernel for each
    ``size``, so one draw taken in samples of two sizes can differ in its last
    bits. The same call repeated, and each slice under ``jax.vmap`` against its
    call alone, are bit for bit. The cached leaves are never saved: loading a
    scenario computes them again.

    Attributes:
        location: The (d,) conditional location on the t scale; the free
            entries are the free variables' location, and the ``EQUAL``
            entries are 0 and unused.
        scale_cholesky: The (d, d) lower Cholesky factor of the masked
            conditional scale: its free block's L L^T is the free variables'
            scale matrix, and each ``EQUAL`` variable has a unit row and
            column.
        df: The conditional degrees of freedom, a float64 scalar: the
            parent's nu plus the number of ``EQUAL`` variables.

    Example:
        >>> import jax.numpy as jnp
        >>> from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
        >>> from metalog_jax.base import MetalogParameters
        >>> from metalog_jax.copula.enums import ConditionMode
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
        >>> # Variable 0 EQUAL to its median, whose t quantile is 0
        >>> scenario = model.condition(
        ...     [ConditionMode.EQUAL, ConditionMode.FREE], [0.0, 0.0], [0.0, 0.0]
        ... )
        >>> float(scenario.df), scenario.location.round(12).tolist()
        (5.0, [0.0, 0.0])
        >>> # 4 / 5 * (1 - 0.6^2) on the free variable
        >>> round(float(scenario.scale_cholesky[1, 1] ** 2), 12)
        0.512

        Sampling with the HDR generator: the ``EQUAL`` column repeats its
        value, and the free one draws the stream of its ID, 205:

        >>> from metalog_jax.base import MetalogRandomVariableParameters
        >>> from metalog_jax.utils import HDRPRNGParameters
        >>> hdr = MetalogRandomVariableParameters(
        ...     prng_params=HDRPRNGParameters(trial=1, entity=3), size=4
        ... )
        >>> samples = scenario.rvs(hdr)
        >>> samples.shape, samples[:, 0].tolist()
        ((4, 2), [0.0, 0.0, 0.0, 0.0])
        >>> model.condition(
        ...     [ConditionMode.INTERVAL, ConditionMode.FREE], [0.0, 0.0], [1.0, 0.0]
        ... )
        Traceback (most recent call last):
            ...
        ValueError: variable 0 has mode INTERVAL, which the Student-t family ...

    See Also:
        metalog_jax.copula.base.ConditionalMetalogCopula: The evaluators.
        metalog_jax.copula.empirical_beta.EmpiricalBetaConditionalMetalogCopula: The family that conditions on intervals.

    References:
        Kotz, S., & Nadarajah, S. (2004). Multivariate t Distributions and
        Their Applications, section 1.11. Cambridge University Press.
        https://doi.org/10.1017/CBO9780511550683
    """

    location: chex.Array
    scale_cholesky: chex.Array
    df: chex.Array

    def _free(self) -> jax.Array:
        """Return the (d,) bool mask of the variables that aren't ``EQUAL``.

        Returns:
            jax.Array: True where the mode isn't ``EQUAL``.
        """
        return self.modes != ConditionMode.EQUAL.value

    def _scales(self) -> jax.Array:
        """Return each variable's univariate conditional scale.

        The square root of the scale matrix's diagonal, the norm of each row
        of ``scale_cholesky``; 1 on an ``EQUAL`` variable.

        Returns:
            jax.Array: The (d,) scales.
        """
        return jnp.sqrt(jnp.sum(self.scale_cholesky**2, axis=-1))

    def _conditional_logpdf_logits(self, t: jax.Array) -> jax.Array:
        """Return the conditional copula log density of one tile of logits.

        Each logit goes to its t quantile q = t_nu^-1(sigmoid(t)) through
        ``t_ppf_logit``. The free variables' q follow the conditional
        multivariate t, so the log density is that law's at q_F, through the
        cached Cholesky factor (``_multivariate_t_log_density``, with the free
        count as its dimension), minus each free variable's t_nu log density,
        the Jacobian of q = t_nu^-1(u). The ``EQUAL`` entries are centered to 0
        and drop out, so every pattern of modes runs the same code; with every
        mode ``EQUAL`` the result is exactly 0, and with every mode ``FREE`` it
        is the model's copula log density. The base class runs it on one
        ``_Blocks.QUERY`` tile at a time, so working memory is O(T d + d^2),
        whatever the number of points.

        It runs through ``_differentiable_kernel``, as the empirical beta
        scenario's does: a derivative in the logits comes from d forward
        passes, and one in the copula's parameters is forward-only.

        Args:
            t: The (T, d) finite logits; the ``EQUAL`` columns are ignored.

        Returns:
            jax.Array: The (T,) conditional copula log densities.
        """
        return _differentiable_kernel(_conditional_log_density_kernel, self, t)

    def _conditional_cdf_logits(self, t: jax.Array) -> jax.Array:
        """Return each variable's conditional CDF at one tile of logits.

        A free variable j follows the univariate t with nu + k degrees of
        freedom, location ``location[j]`` and scale ``_scales()[j]``, so its
        CDF at sigmoid(t) is t_(nu+k)((q - location) / scale) with
        q = t_nu^-1(sigmoid(t)). The base class sets the ``EQUAL`` columns.
        It runs through ``_differentiable_kernel``, as
        ``_conditional_logpdf_logits`` does.

        Args:
            t: The (T, d) logits, capped to +-``_LogitScale.BOUND``; the
                ``EQUAL`` columns are ignored.

        Returns:
            jax.Array: The (T, d) conditional CDFs.
        """
        return _differentiable_kernel(_conditional_cdf_kernel, self, t)

    def _conditional_ppf_logits(self, p: jax.Array) -> jax.Array:
        """Return each variable's conditional quantile at one tile, as logits.

        A free variable's quantile on the t scale is location + scale
        t_(nu+k)^-1(p), and its copula-scale logit is logit t_nu of that,
        from ``t_cdf_logit`` so the upper tail doesn't round. The base class
        clamps it, maps it through the marginal's ``_ppf_logit`` and sets
        the ``EQUAL`` columns.

        Args:
            p: The (T, d) probabilities, in (0, 1).

        Returns:
            jax.Array: The (T, d) logits of the conditional quantiles.
        """
        quantiles = self.location + self._scales() * t_ppf(self.df, p)
        return t_cdf_logit(self.parent.df, quantiles)

    def _conditional_marginal_logpdf_logits(self, t: jax.Array) -> jax.Array:
        """Return each variable's own conditional log density, on the copula scale.

        A free variable k given the ``EQUAL`` ones is, on the t scale
        q = t_nu^-1(sigmoid(t)), the univariate t with nu + k degrees of
        freedom, location ``location[k]`` and scale ``_scales()[k]``, the norm
        of row k of ``scale_cholesky`` (Kotz & Nadarajah 2004, section 1.11).
        Column k is that law's log density at q minus the t_nu log density at
        q, the Jacobian of q = t_nu^-1(u). q comes from the logit itself, so
        every column is finite up to the logit cap; an infinite logit gives
        -inf. An ``EQUAL`` column is exactly 0 whatever its logits: an
        exact-valued variable has no conditional density, and the caller
        ignores the placeholder. Private, used by plotting, which adds the
        marginal log density. It runs compiled, through
        ``_conditional_marginal_log_densities``, so it is bit for bit the same
        eager and under ``jax.jit``.

        Args:
            t: The (T, d) copula-scale logits; any may be infinite.

        Returns:
            jax.Array: The (T, d) conditional log densities.

        Example:
            >>> import jax.numpy as jnp
            >>> from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
            >>> from metalog_jax.base import MetalogParameters
            >>> from metalog_jax.copula.enums import ConditionMode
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
            >>> scenario = model.condition(
            ...     [ConditionMode.EQUAL, ConditionMode.FREE], [0.0, 0.0], [0.0, 0.0]
            ... )
            >>> # At the median: t_5 with scale sqrt(0.512) over t_4, both at 0
            >>> log_density = scenario._conditional_marginal_logpdf_logits(
            ...     jnp.zeros((1, 2))
            ... )
            >>> log_density.round(12).tolist()
            [[0.0, 0.346924990928]]

        References:
            Kotz, S., & Nadarajah, S. (2004). Multivariate t Distributions and
            Their Applications, section 1.11. Cambridge University Press.
            https://doi.org/10.1017/CBO9780511550683
        """
        return _conditional_marginal_log_densities(self, t)

    def _conditional_sample_logits(
        self, rv_params: MetalogRandomVariableParameters
    ) -> jax.Array:
        """Return the copula-scale logits of ``rv_params.size`` samples.

        The sequential exact construction on the conditional law:
        ``_sequential_t_variates`` over the free variables only, in column
        order, with nu + k degrees of freedom, gives a standard multivariate t
        vector z with 0 on the ``EQUAL`` entries; X = location + L z with the
        cached ``scale_cholesky`` L, and the copula-scale logit is logit
        t_nu(X), from ``t_cdf_logit``. ``rvs`` clamps the logits and sets the
        ``EQUAL`` columns.

        The streams are the model's sampler's: one call of ``_stream_uniforms``
        with the IDs ``variable_ids``, HDR or jax.random by the type of
        ``rv_params.prng_params``, and nothing else is random. The modes are
        traced, so that call computes every variable's stream, an ``EQUAL``
        variable's included. ``_sequential_t_variates`` then replaces an
        ``EQUAL`` variable's uniforms by 1/2, so they reach no variate, and
        ``rvs`` replaces its column here by the value. So no sample depends on
        an ``EQUAL`` variable's stream or ID, which is the sense in which it
        draws nothing.

        Only the uniform streams, not the samples, are guaranteed under a
        reordering of the variables: the construction depends on the order of
        the free variables. The matrix product L z compiles to a kernel that
        depends on ``size``, so a draw's last bits can too; the class docstring
        says what is bit for bit.

        Args:
            rv_params: The sampling parameters; ``size`` is static.

        Returns:
            jax.Array: The (size, d) logits of the samples.

        Raises:
            chex.AssertionError: If ``size`` isn't positive or exceeds
                ``max_draws``.

        References:
            Kotz, S., & Nadarajah, S. (2004). Multivariate t Distributions and
            Their Applications, section 1.11. Cambridge University Press.
            https://doi.org/10.1017/CBO9780511550683
        """  # noqa: DOC502 -- _stream_uniforms raises these
        uniforms = _stream_uniforms(
            rv_params.prng_params,
            self.parent.variable_ids,
            rv_params.size,
            max_draws=rv_params.max_draws,
        )
        variates = _sequential_t_variates(uniforms, self.df, active=self._free())
        values = self.location + variates @ self.scale_cholesky.T
        return t_cdf_logit(self.parent.df, values)


def _conditional_log_density_kernel(
    scenario: "StudentTConditionalMetalogCopula", t: jax.Array
) -> jax.Array:
    """The kernel of ``_conditional_logpdf_logits``, which documents it.

    Args:
        scenario: The Student-t scenario.
        t: The (T, d) finite logits; the ``EQUAL`` columns are ignored.

    Returns:
        jax.Array: The (T,) conditional copula log densities.
    """
    free = scenario._free()
    parent_df = scenario.parent.df
    quantiles = t_ppf_logit(parent_df, t)
    centered = jnp.where(free, quantiles - scenario.location, 0.0)
    joint = _multivariate_t_log_density(
        centered, scenario.scale_cholesky, scenario.df, jnp.sum(free)
    )
    margins = jax.scipy.stats.t.logpdf(quantiles, parent_df)
    return joint - jnp.sum(jnp.where(free, margins, 0.0), axis=-1)


def _conditional_cdf_kernel(
    scenario: "StudentTConditionalMetalogCopula", t: jax.Array
) -> jax.Array:
    """The kernel of ``_conditional_cdf_logits``, which documents it.

    Args:
        scenario: The Student-t scenario.
        t: The (T, d) logits, capped to +-``_LogitScale.BOUND``; the
            ``EQUAL`` columns are ignored.

    Returns:
        jax.Array: The (T, d) conditional CDFs.
    """
    quantiles = t_ppf_logit(scenario.parent.df, t)
    return t_cdf(scenario.df, (quantiles - scenario.location) / scenario._scales())
