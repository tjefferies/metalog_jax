# Copyright: Travis Jefferies 2026
"""The abstract copula model that both copula families share.

By Sklar's theorem (Sklar 1959; Nelsen 2006, Theorem 2.10.9) a continuous joint
distribution is its marginal distributions joined by a copula. ``MetalogCopula``
holds the parts every family has: one fitted metalog marginal per variable, the
dimension, the family, the dependence estimator, and a stable ID per variable
that keys the variable's random stream. Each family's subclass adds its own
dependence parameters.

The stream IDs are checked by one function, ``_validate_stream_ids``, which
``fit_copula`` and ``loads`` both call, so a bad call and a hand-edited file fail
with the same ``ValueError``.

Classes:
    MetalogCopula: Abstract joint model of metalog marginals and a copula.

Functions:
    _validate_stream_ids: Check the variable IDs and the row stream ID (private).
    _check_sizes: Check a copula's static sizes against its dimension (private).

Example:
    >>> from metalog_jax.copula.base import _validate_stream_ids
    >>> _validate_stream_ids([101, 205, 330], row_stream_id=331)  # No error

See Also:
    metalog_jax.copula.enums: The family and estimator enums stored on the model.
    metalog_jax.base.core: MetalogBase, the class of each marginal.

References:
    Sklar, A. (1959). Fonctions de répartition à n dimensions et leurs marges.
    Publications de l'Institut de Statistique de l'Université de Paris, 8,
    229-231.
    Nelsen, R. B. (2006). An Introduction to Copulas (2nd ed.). Springer.
    https://doi.org/10.1007/0-387-28678-0
"""

from collections.abc import Sequence

import chex
import jax.numpy as jnp
import numpy as np
from flax import struct

from metalog_jax.base.core import MetalogBase
from metalog_jax.copula.enums import CopulaFamily, DependenceEstimator
from metalog_jax.utils import assert_condition

# The fewest variables a copula joins
_MIN_DIM = 2


def _validate_stream_ids(
    variable_ids: chex.Array | Sequence[int], row_stream_id: chex.Numeric | None = None
) -> None:
    """Check that the stream IDs are distinct and non-negative.

    The variable IDs must be distinct and non-negative, and the row stream ID,
    when given, must be non-negative and equal none of them (research.md R14).
    The Student-t family has no row stream, so it passes None. ``fit_copula`` and
    ``loads`` both call this function. The checks go through ``assert_condition``,
    so they raise ``ValueError`` on a direct call, and under ``jax.jit`` (inside
    ``checkify.checkify``) or ``jax.vmap`` they surface as checkify errors.

    Args:
        variable_ids: The (d,) integer IDs, as a list, a tuple or an array.
        row_stream_id: The integer ID of the empirical beta row stream, or None.

    Raises:
        ValueError: If an ID is negative or repeated, or ``row_stream_id`` is
            negative or equal to an ID, on a direct call.
        checkify.JaxRuntimeError: Under ``jax.vmap``, for the same values.

    Example:
        >>> _validate_stream_ids((101, 205, 330), row_stream_id=331)  # No error
        >>> _validate_stream_ids((101, 205, 101))
        Traceback (most recent call last):
            ...
        ValueError: variable_ids must be distinct, got [101 205 101]
        >>> _validate_stream_ids((101, 205, 330), row_stream_id=205)
        Traceback (most recent call last):
            ...
        ValueError: row_stream_id 205 must equal none of variable_ids [101 205 330]
    """  # noqa: DOC502 -- assert_condition raises these on the caller's behalf
    ids = jnp.asarray(variable_ids)
    assert_condition(
        jnp.all(ids >= 0),
        "variable_ids must be non-negative, got {}",
        ids,
        error=ValueError,
    )
    assert_condition(
        jnp.all(jnp.diff(jnp.sort(ids, axis=-1), axis=-1) != 0),
        "variable_ids must be distinct, got {}",
        ids,
        error=ValueError,
    )
    if row_stream_id is None:
        return
    row = jnp.asarray(row_stream_id)
    assert_condition(
        row >= 0,
        "row_stream_id must be non-negative, got {}",
        row,
        error=ValueError,
    )
    assert_condition(
        jnp.all(ids != row),
        "row_stream_id {} must equal none of variable_ids {}",
        row,
        ids,
        error=ValueError,
    )


def _check_sizes(dim: int, num_marginals: int | None, ids_shape: tuple) -> None:
    """Check a copula's static sizes: d >= 2, and the marginals and IDs match d.

    Args:
        dim: The model's ``dim``.
        num_marginals: The number of marginals, or None when pytree unflattening
            passes something other than a tuple.
        ids_shape: The shape of ``variable_ids``, or () when it has none, such as
            None from ``tree.map``.

    Raises:
        ValueError: If ``dim`` is below 2, or the number of marginals or the last
            axis of ``ids_shape`` isn't ``dim``.
    """
    if dim < _MIN_DIM:
        raise ValueError(f"A copula needs dim >= {_MIN_DIM}, got {dim}")
    if num_marginals is not None and num_marginals != dim:
        raise ValueError(f"len(marginals) must equal dim {dim}, got {num_marginals}")
    if ids_shape and ids_shape[-1] != dim:
        raise ValueError(f"variable_ids must hold dim {dim} IDs, got shape {ids_shape}")


@struct.dataclass
class MetalogCopula:
    """Abstract joint distribution of metalog marginals joined by a copula.

    By Sklar's theorem (Sklar 1959; Nelsen 2006, Theorem 2.10.9) the joint CDF
    is ``F(x) = C(F_1(x_1), ..., F_d(x_d))``, where ``F_j`` is variable j's
    metalog marginal and ``C`` is the copula. This class holds what every family
    shares, and each family's subclass adds its own dependence parameters. Build
    a model with ``fit_copula`` or ``loads``, not directly.

    The model is a pytree. ``marginals`` is an ordinary pytree node, so each
    marginal's own static fields stay static and its coefficients and bounds
    stay leaves; ``dim``, ``family`` and ``estimator`` are static, and
    ``variable_ids`` is a leaf. Models with the same static fields stack along a
    leading batch axis and run under ``jax.vmap``, and a new set of IDs doesn't
    compile anew.

    The constructor checks the static invariants: d >= 2, and
    ``len(marginals) == dim == variable_ids.shape[-1]``. The ID values (distinct
    and non-negative) are checked where they enter, by ``fit_copula`` and
    ``loads`` through ``_validate_stream_ids``, so pytree transforms can rebuild
    the model with traced, placeholder or None leaves.

    Attributes:
        marginals: The d fitted metalog marginals, one per variable, in column
            order. A list is stored as a tuple.
        dim: The number of variables d, at least 2. Static.
        family: The copula family. Static.
        estimator: How the dependence was estimated. Static.
        variable_ids: The (d,) int64 stable stream IDs, distinct and
            non-negative: variable j's random stream is keyed by
            ``variable_ids[j]``, not by its position. A list, a tuple or an
            integer array is stored as an int64 array.

    Example:
        MetalogCopula is abstract. A family subclass adds the dependence:

            >>> import jax.numpy as jnp
            >>> from flax import struct
            >>> from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
            >>> from metalog_jax.base import MetalogParameters
            >>> from metalog_jax.metalog import Metalog
            >>> @struct.dataclass
            ... class Independent(MetalogCopula):
            ...     '''A copula with no dependence, for illustration.'''
            >>> params = MetalogParameters(
            ...     boundedness=MetalogBoundedness.UNBOUNDED,
            ...     method=MetalogFitMethod.OLS,
            ...     num_terms=2, lower_bound=0.0, upper_bound=0.0
            ... )
            >>> logistic = Metalog(metalog_params=params, a=jnp.array([0.0, 1.0]))
            >>> model = Independent(
            ...     marginals=(logistic, logistic),
            ...     dim=2,
            ...     family=CopulaFamily.EMPIRICAL_BETA,
            ...     estimator=DependenceEstimator.EMPIRICAL_RANKS,
            ...     variable_ids=[101, 205],
            ... )
            >>> model.variable_ids.dtype
            dtype('int64')

    See Also:
        metalog_jax.base.core.MetalogBase: The class of each marginal.
        metalog_jax.copula.enums.CopulaFamily: The copula families.
        metalog_jax.copula.enums.DependenceEstimator: The dependence estimators.

    References:
        Sklar, A. (1959). Fonctions de répartition à n dimensions et leurs
        marges. Publications de l'Institut de Statistique de l'Université de
        Paris, 8, 229-231.
        Nelsen, R. B. (2006). An Introduction to Copulas (2nd ed.). Springer.
        https://doi.org/10.1007/0-387-28678-0
    """

    marginals: tuple[MetalogBase, ...]
    dim: int = struct.field(pytree_node=False)
    family: CopulaFamily = struct.field(pytree_node=False)
    estimator: DependenceEstimator = struct.field(pytree_node=False)
    variable_ids: chex.Array

    def __post_init__(self) -> None:
        """Coerce the marginals and IDs, and check the static invariants.

        A list of marginals becomes a tuple, and IDs given as a list, a tuple or a
        NumPy array become an int64 JAX array. Pytree unflattening under ``jit``, ``vmap``, ``eval_shape`` and
        ``tree.map`` re-runs ``__init__`` with tracers, ``ShapeDtypeStruct`` or
        ``None`` as the IDs: those pass through untouched, and their shape is
        checked when they have one. Only shapes are checked here, never values,
        so nothing branches on a traced value.

        Raises:
            TypeError: If ``MetalogCopula`` itself is instantiated.
            ValueError: If ``dim`` is below 2, or ``len(marginals)``, ``dim`` and
                the last axis of ``variable_ids`` disagree.
        """  # noqa: DOC503 -- _check_sizes raises the ValueError
        if type(self) is MetalogCopula:
            raise TypeError(
                "MetalogCopula is abstract; build a family's model with fit_copula"
            )
        if isinstance(self.marginals, list):
            object.__setattr__(self, "marginals", tuple(self.marginals))
        if isinstance(self.variable_ids, (list, tuple, np.ndarray)):
            object.__setattr__(
                self, "variable_ids", jnp.asarray(self.variable_ids, dtype=jnp.int64)
            )
        num_marginals = (
            len(self.marginals) if isinstance(self.marginals, tuple) else None
        )
        _check_sizes(self.dim, num_marginals, getattr(self.variable_ids, "shape", ()))
