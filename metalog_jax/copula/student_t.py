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
    Lindskog, F., McNeil, A., & Schmock, U. (2003). Kendall's tau for
    elliptical distributions. In Credit Risk (pp. 149-156). Physica-Verlag.
    https://doi.org/10.1007/978-3-642-59365-9_8
"""

from collections.abc import Sequence

import chex
import jax
import jax.numpy as jnp
from flax import struct
from jax import lax
from jax.typing import ArrayLike

from metalog_jax.base.core import MetalogBase
from metalog_jax.copula.base import MetalogCopula, _validate_stream_ids
from metalog_jax.copula.enums import (
    CopulaFamily,
    DegreesOfFreedomMethod,
    DependenceEstimator,
    _Floors,
    _Higham,
)
from metalog_jax.utils import assert_condition

# The number of trailing axes of a (d, d) matrix
_MATRIX_NDIM = 2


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
