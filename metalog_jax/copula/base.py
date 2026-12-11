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

The marginals and the copula exchange logits, t = logit(u), so both tails keep
their precision (research.md R20). A value reaches the copula through its
marginal's CDF on the logit scale, and a copula sample comes back through the
marginal's quantile at a logit. Each family supplies three logit-scale kernels,
and the evaluators run them, with the marginal conversions, through fixed-size
query tiles (``_map_query_tiles``), so no temporary grows with the number of
points (FR-015).

Classes:
    MetalogCopula: Abstract joint model of metalog marginals and a copula.

Functions:
    _validate_stream_ids: Check the variable IDs and the row stream ID (private).
    _check_sizes: Check a copula's static sizes against its dimension (private).
    _stream_uniforms: Clamped uniforms from the stream of each ID (private).
    _map_query_tiles: Run a kernel over fixed-size tiles of the queries (private).
    _uniform_logits: Logits of uniforms, -inf at or below 0, +inf at or above 1.
    _mask_log_density: -inf outside the support, NaN where a logit is NaN.
    _safe_logits: Replace the infinite and NaN logits by 0 (private).
    _cdf_from_logits: Run the copula CDF kernel on logits that may be infinite.
    _clamp_bound: The clamp of FR-019 on the logit scale (private).
    _evaluate: Run a tile function over the query tiles, under jax.jit (private).
    _sample_logits: A family's sample logits, clamped by FR-019 (private).
    _sample_values: Clamped sample logits through each marginal (private).
    _sample_uniforms: Clamped sample logits as uniforms (private).

Every family's sampler draws its uniforms from ``_stream_uniforms``: variable j
from the stream of its ID, never of its column, so reordering or adding
variables leaves the other variables' draws unchanged (research.md R14).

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

import functools
import math
from collections.abc import Callable, Sequence
from typing import Any

import chex
import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from jax import lax
from jax.typing import ArrayLike

from metalog_jax.base.core import MetalogBase, _jax_uniforms, _LogitScale
from metalog_jax.base.parameters import MetalogRandomVariableParameters
from metalog_jax.copula.enums import (
    CopulaFamily,
    DependenceEstimator,
    _Blocks,
    _UniformClamp,
)
from metalog_jax.utils import (
    DEFAULT_MAX_NUMBER_RV_DRAWS,
    HDRPRNGParameters,
    JaxUniformDistributionParameters,
    assert_condition,
)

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


def _stream_uniforms(
    prng_params: JaxUniformDistributionParameters | HDRPRNGParameters,
    stream_ids: chex.Array,
    size: int,
    *,
    max_draws: int = DEFAULT_MAX_NUMBER_RV_DRAWS,
) -> jax.Array:
    """Draw clamped uniforms from the random stream of each ID.

    Column k is the stream of ``stream_ids[k]``: the uniforms ``MetalogBase.rvs``
    draws, from the key ``fold_in(PRNGKey(seed), stream_ids[k])``, clamped to
    [``_UniformClamp.EPS``, 1 - EPS] (research.md R14, FR-019). A column depends
    only on its own ID, not on its position or on the other IDs. The seed is a
    leaf, so a new seed doesn't compile anew. Each family's sampling kernel calls
    this with ``variable_ids`` (and, for the empirical beta family, the row
    stream ID appended) and passes ``rv_params.max_draws``.

    Args:
        prng_params: The PRNG parameters. HDR sampling isn't built yet.
        stream_ids: The (k,) integer stream IDs, each in [0, 2**31 - 1].
        size: The number of draws per stream. Static.
        max_draws: The most draws allowed, ``rv_params.max_draws``. Static.

    Returns:
        jax.Array: The (size, k) float64 uniforms in [EPS, 1 - EPS].

    Raises:
        NotImplementedError: If ``prng_params`` is ``HDRPRNGParameters``.
        chex.AssertionError: If ``size`` isn't positive or exceeds ``max_draws``.

    Example:
        >>> import jax.numpy as jnp
        >>> from metalog_jax.utils import JaxUniformDistributionParameters
        >>> params = JaxUniformDistributionParameters(seed=7)
        >>> u = _stream_uniforms(params, jnp.asarray([101, 205]), 4)
        >>> u.shape, str(u.dtype)
        ((4, 2), 'float64')
        >>> swapped = _stream_uniforms(params, jnp.asarray([205, 101]), 4)
        >>> bool(jnp.all(swapped[:, ::-1] == u))
        True
    """  # noqa: DOC503 -- chex raises the AssertionError
    if isinstance(prng_params, HDRPRNGParameters):
        raise NotImplementedError("HDR sampling isn't built yet for copulas")
    chex.assert_scalar_positive(size)
    chex.assert_scalar_non_negative(max_draws - size)
    key = jax.random.PRNGKey(prng_params.seed)
    keys = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(key, stream_ids)
    draws = jax.vmap(functools.partial(_jax_uniforms, size=size))(keys)
    eps = _UniformClamp.EPS.value
    return jnp.clip(draws.T, eps, 1.0 - eps)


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


def _map_query_tiles(
    kernel: Callable[[jax.Array], Any], points: jax.Array, tile: int
) -> Any:
    """Run a kernel over fixed-size tiles of the query points.

    The kernel always sees a ``(tile, ...)`` block, so a point gets the same
    compiled kernel, with the same shape, whether it arrives alone or in a
    batch (research.md R22). With fewer than ``tile`` points the block is the
    points padded by repeating the last one. With more, a ``lax.fori_loop``
    slices tile i out of the points in place, and the last tile ends at the
    last point, overlapping the one before, so no padded copy of the points is
    made. Each tile's results are written into the (M, ...) results, so no
    temporary grows with the number of points M (FR-015). The kernel must work
    point by point: a point's result may not depend on the other points in its
    tile, because the overlapping tile computes some points twice.

    Args:
        kernel: Maps a ``(tile, *rest)`` block to a pytree of arrays, each with
            a leading axis of ``tile``.
        points: The ``(M, *rest)`` query points.
        tile: The number of points per tile, a positive Python int.

    Returns:
        Any: The kernel's pytree, with each leading axis M.

    Example:
        >>> import jax.numpy as jnp
        >>> points = jnp.arange(10.0).reshape(5, 2)
        >>> _map_query_tiles(lambda block: block.sum(axis=-1), points, 2).tolist()
        [1.0, 5.0, 9.0, 13.0, 17.0]
    """
    num = points.shape[0]
    if num <= tile:
        mode = "edge" if num else "constant"
        widths = ((0, tile - num),) + ((0, 0),) * (points.ndim - 1)
        padded = jnp.pad(points, widths, mode=mode)
        return jax.tree.map(lambda leaf: leaf[:num], kernel(padded))
    block_shape = jax.ShapeDtypeStruct((tile, *points.shape[1:]), points.dtype)
    results = jax.tree.map(
        lambda leaf: jnp.zeros((num, *leaf.shape[1:]), leaf.dtype),
        jax.eval_shape(kernel, block_shape),
    )

    def run_tile(index: jax.Array, results: Any) -> Any:
        start = jnp.minimum(index * tile, num - tile)
        values = kernel(lax.dynamic_slice_in_dim(points, start, tile))
        return jax.tree.map(
            lambda out, value: lax.dynamic_update_slice_in_dim(out, value, start, 0),
            results,
            values,
        )

    return lax.fori_loop(0, -(-num // tile), run_tile, results)


def _uniform_logits(u: jax.Array) -> jax.Array:
    """Return logit(u), with -inf at or below 0 and +inf at or above 1.

    Args:
        u: Uniforms of any shape, in float64.

    Returns:
        jax.Array: The logits, with the shape of u; NaN where u is NaN.

    Example:
        >>> import jax.numpy as jnp
        >>> _uniform_logits(jnp.array([-0.5, 0.0, 0.5, 1.0, 2.0])).tolist()
        [-inf, -inf, 0.0, inf, inf]
    """
    inside = (u > 0) & (u < 1)
    safe = jnp.where(inside, u, 0.5)
    logits = jnp.where(inside, jnp.log(safe) - jnp.log1p(-safe), jnp.nan)
    return jnp.where(u <= 0, -jnp.inf, jnp.where(u >= 1, jnp.inf, logits))


def _mask_log_density(log_density: jax.Array, t: jax.Array) -> jax.Array:
    """Set a log density to -inf outside the support, and to NaN at a NaN logit.

    A point lies inside the support when every one of its logits is finite: a
    marginal's CDF logit is -inf at or below its support and +inf at or above
    it, and the uniforms' logit is infinite at or off the edges of (0, 1).

    Args:
        log_density: The (T,) log densities, computed at safe logits.
        t: The (T, d) logits as converted, possibly infinite or NaN.

    Returns:
        jax.Array: The (T,) log densities, masked.

    Example:
        >>> import jax.numpy as jnp
        >>> t = jnp.array([[0.0, 1.0], [0.0, jnp.inf], [jnp.nan, -jnp.inf]])
        >>> _mask_log_density(jnp.zeros(3), t).tolist()
        [0.0, -inf, nan]
    """
    inside = jnp.all(jnp.isfinite(t), axis=-1)
    masked = jnp.where(inside, log_density, -jnp.inf)
    return jnp.where(jnp.any(jnp.isnan(t), axis=-1), jnp.nan, masked)


def _safe_logits(t: jax.Array) -> jax.Array:
    """Replace the infinite and NaN logits by 0, so a kernel never sees them.

    Args:
        t: Logits of any shape.

    Returns:
        jax.Array: The logits, with 0 where t isn't finite.
    """
    return jnp.where(jnp.isfinite(t), t, 0.0)


def _cdf_from_logits(model: "MetalogCopula", t: jax.Array) -> jax.Array:
    """Run the copula CDF kernel on logits that may be infinite.

    The kernel receives logits capped to [-_LogitScale.BOUND, _LogitScale.BOUND],
    the range a marginal's CDF logit takes when finite, so +inf (u = 1) arrives
    as BOUND, where u rounds to 1. A point with a coordinate at -inf (u = 0) has
    CDF 0, whatever the kernel gives. The result is clipped to [0, 1].

    Args:
        model: The copula model.
        t: The (T, d) logits, possibly infinite.

    Returns:
        jax.Array: The (T,) CDF values, in [0, 1].
    """
    bound = _LogitScale.BOUND.value
    values = jnp.clip(model._copula_cdf_logits(jnp.clip(t, -bound, bound)), 0.0, 1.0)
    return jnp.where(jnp.any(t == -jnp.inf, axis=-1), 0.0, values)


@functools.partial(jax.jit, static_argnames=("tile_fn", "block"))
def _evaluate(
    model: "MetalogCopula",
    points: jax.Array,
    tile_fn: Callable[["MetalogCopula", jax.Array], jax.Array],
    block: _Blocks,
) -> jax.Array:
    """Run a tile function over fixed-size tiles of (..., d) points.

    The evaluators of ``MetalogCopula`` all run through here, compiled, so an
    eager call and a call under ``jax.jit`` run the same code. The tile size is
    read from ``block`` when the call is traced.

    Args:
        model: The copula model.
        points: The (..., d) query points, in float64.
        tile_fn: Maps the model and a (tile, d) block to (tile,) results.
        block: The ``_Blocks`` member that sizes the tiles.

    Returns:
        jax.Array: The (...) results.
    """
    flat = points.reshape(-1, points.shape[-1])
    values = _map_query_tiles(functools.partial(tile_fn, model), flat, block.value)
    return values.reshape(points.shape[:-1])


def _clamp_bound() -> float:
    """The clamp of FR-019 on the logit scale, logit(1 - _UniformClamp.EPS).

    Returns:
        float: About 36.7; copula-scale logits are clamped to +- this value.
    """
    eps = _UniformClamp.EPS.value
    return math.log1p(-eps) - math.log(eps)


@jax.jit
def _sample_logits(
    model: "MetalogCopula", rv_params: MetalogRandomVariableParameters
) -> jax.Array:
    """Return a family's sample logits, clamped to +-logit(_UniformClamp.EPS).

    Args:
        model: The copula model.
        rv_params: The sampling parameters.

    Returns:
        jax.Array: The (size, d) clamped logits.
    """
    bound = _clamp_bound()
    return jnp.clip(model._copula_sample_logits(rv_params), -bound, bound)


@jax.jit
def _sample_values(
    model: "MetalogCopula", rv_params: MetalogRandomVariableParameters
) -> jax.Array:
    """Return the clamped sample logits mapped through each marginal's quantile.

    Args:
        model: The copula model.
        rv_params: The sampling parameters.

    Returns:
        jax.Array: The (size, d) joint samples.
    """
    t = _sample_logits(model, rv_params)
    return jnp.stack(
        [m._ppf_logit(t[:, j]) for j, m in enumerate(model.marginals)], axis=-1
    )


@jax.jit
def _sample_uniforms(
    model: "MetalogCopula", rv_params: MetalogRandomVariableParameters
) -> jax.Array:
    """Return the clamped sample logits as uniforms in [EPS, 1 - EPS].

    Args:
        model: The copula model.
        rv_params: The sampling parameters.

    Returns:
        jax.Array: The (size, d) copula-scale samples.
    """
    eps = _UniformClamp.EPS.value
    return jnp.clip(jax.nn.sigmoid(_sample_logits(model, rv_params)), eps, 1.0 - eps)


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

    The evaluators and samplers live here, on the logit scale (research.md
    R20). A family supplies three kernels: ``_copula_logpdf_logits`` and
    ``_copula_cdf_logits``, each mapping one (T, d) tile of logits to (T,)
    results, and ``_copula_sample_logits``, mapping the sampling parameters to
    (size, d) logits. The evaluators take (..., d) points and return (...);
    the samplers return (size, d). A new number of query points or a new
    ``size`` may compile anew, and so may a new type of ``prng_params``; new
    values, seeds and IDs don't (FR-012).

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

    # Logit-scale kernels: each family overrides these three.

    def _copula_logpdf_logits(self, t: jax.Array) -> jax.Array:
        """Return the copula log density at the uniforms sigmoid(t), one tile.

        Every family overrides this kernel. ``MetalogCopula`` calls it on one
        query tile at a time, of ``_Blocks.QUERY`` points, with finite logits
        only: a point outside the support reaches it with its infinite logits
        replaced by 0, and its result is then masked to -inf. The kernel must
        work point by point, so a point's result doesn't depend on the other
        points of its tile (research.md R22).

        Args:
            t: The (T, d) finite logits of the uniforms, T = ``_Blocks.QUERY``.

        Returns:
            jax.Array: The (T,) copula log densities.

        Raises:
            NotImplementedError: Always, in the base class.
        """
        raise NotImplementedError(f"{type(self).__name__} has no density kernel")

    def _copula_cdf_logits(self, t: jax.Array) -> jax.Array:
        """Return the copula CDF at the uniforms sigmoid(t), one tile.

        Every family overrides this kernel. ``MetalogCopula`` calls it on one
        query tile at a time, of ``_Blocks.CDF_QUERY`` points, with logits in
        [-_LogitScale.BOUND, _LogitScale.BOUND]: u = 1 arrives as BOUND, where
        sigmoid rounds to 1. A point with a coordinate at u = 0 is set to 0
        afterwards, and the results are clipped to [0, 1], so the kernel needn't
        handle either. It must work point by point (research.md R22).

        Args:
            t: The (T, d) logits of the uniforms, T = ``_Blocks.CDF_QUERY``.

        Returns:
            jax.Array: The (T,) copula CDF values.

        Raises:
            NotImplementedError: Always, in the base class.
        """
        raise NotImplementedError(f"{type(self).__name__} has no CDF kernel")

    def _copula_sample_logits(
        self, rv_params: MetalogRandomVariableParameters
    ) -> jax.Array:
        """Return the logits of ``rv_params.size`` copula samples.

        Every family overrides this kernel. It draws its uniforms from the
        streams keyed by ``variable_ids`` (and, for the empirical beta family,
        the row stream), and returns each sample's d logits. ``rvs`` and
        ``copula_rvs`` clamp them to +-logit(``_UniformClamp.EPS``) before they
        go any further (FR-019), so the kernel needn't. Variable j's logit may
        depend on another column only as the family's documentation allows
        (research.md R14).

        Args:
            rv_params: The sampling parameters; ``size`` is static.

        Returns:
            jax.Array: The (size, d) logits of the copula samples.

        Raises:
            NotImplementedError: Always, in the base class.
        """
        raise NotImplementedError(f"{type(self).__name__} has no sampling kernel")

    # The plumbing between values, logits and uniforms (research.md R20)

    def _points(self, x: ArrayLike) -> jax.Array:
        """Return x as float64 points, after checking that its last axis is d.

        Args:
            x: The (..., d) query points.

        Returns:
            jax.Array: The points as a float64 array.

        Raises:
            ValueError: If x is a scalar or its last axis isn't ``dim``, when the
                call is traced.
        """
        points = jnp.asarray(x, dtype=jnp.float64)
        if points.ndim == 0 or points.shape[-1] != self.dim:
            raise ValueError(
                f"Query points need a last axis of dim {self.dim}, "
                f"got shape {points.shape}"
            )
        return points

    def _assert_marginals_fitted(self) -> None:
        """Check each marginal's fit, as its ``_checked_cdf_logit`` does.

        The check runs once per call, outside the query tiles.

        Raises:
            NotFittedError: If a marginal has no coefficients.
            checkify.JaxRuntimeError: If a marginal's fit is infeasible.
        """  # noqa: DOC502 -- assert_fitted raises these on the caller's behalf
        for marginal in self.marginals:
            marginal.assert_fitted()

    def _marginal_logits(self, x: jax.Array) -> jax.Array:
        """Return each marginal's CDF logit of its column, for one tile.

        This is ``_checked_cdf_logit`` without its fit check, which the caller
        runs once, outside the tiles. It never raises: the logit is -inf at or
        below a marginal's support and +inf at or above it.

        Args:
            x: The (T, d) values.

        Returns:
            jax.Array: The (T, d) logits.
        """
        return jnp.stack(
            [m._cdf_logit(x[:, j]) for j, m in enumerate(self.marginals)], axis=-1
        )

    def _joint_log_density_tile(self, x: jax.Array) -> jax.Array:
        """The joint log density of one tile of values.

        Args:
            x: The (T, d) values.

        Returns:
            jax.Array: The (T,) log densities, -inf outside the support.
        """
        t = self._marginal_logits(x)
        safe = _safe_logits(t)
        log_marginals = sum(
            m._logpdf_logit(safe[:, j]) for j, m in enumerate(self.marginals)
        )
        return _mask_log_density(self._copula_logpdf_logits(safe) + log_marginals, t)

    def _joint_density_tile(self, x: jax.Array) -> jax.Array:
        """The joint density of one tile of values.

        Args:
            x: The (T, d) values.

        Returns:
            jax.Array: The (T,) densities, 0 outside the support.
        """
        return jnp.exp(self._joint_log_density_tile(x))

    def _joint_cdf_tile(self, x: jax.Array) -> jax.Array:
        """The joint CDF of one tile of values.

        Args:
            x: The (T, d) values.

        Returns:
            jax.Array: The (T,) CDF values, in [0, 1].
        """
        return _cdf_from_logits(self, self._marginal_logits(x))

    def _copula_log_density_tile(self, u: jax.Array) -> jax.Array:
        """The copula log density of one tile of uniforms.

        Args:
            u: The (T, d) uniforms.

        Returns:
            jax.Array: The (T,) log densities, -inf off the open unit cube.
        """
        t = _uniform_logits(u)
        return _mask_log_density(self._copula_logpdf_logits(_safe_logits(t)), t)

    def _copula_density_tile(self, u: jax.Array) -> jax.Array:
        """The copula density of one tile of uniforms.

        Args:
            u: The (T, d) uniforms.

        Returns:
            jax.Array: The (T,) densities, 0 off the open unit cube.
        """
        return jnp.exp(self._copula_log_density_tile(u))

    def _copula_cdf_tile(self, u: jax.Array) -> jax.Array:
        """The copula CDF of one tile of uniforms.

        Args:
            u: The (T, d) uniforms.

        Returns:
            jax.Array: The (T,) CDF values, in [0, 1].
        """
        return _cdf_from_logits(self, _uniform_logits(u))

    # Public evaluators and samplers

    def logpdf(self, x: ArrayLike) -> jax.Array:
        """Return the joint log density at values x.

        Each value goes to the copula as its marginal's CDF logit, and the
        marginal log densities are added on the logit scale (research.md R20):
        log f(x) = log c(u) + sum_j log f_j(x_j). A point with any coordinate at
        or outside its marginal's support gives -inf, without raising. The
        conversions and the kernel run through query tiles of
        ``_Blocks.QUERY`` points, so working memory doesn't grow with the
        number of points (FR-015). A new shape of x compiles anew (FR-012).

        Args:
            x: The (..., d) values, each column on its variable's scale.

        Returns:
            jax.Array: The (...) log densities: finite inside the support, -inf
            outside it, NaN where a value is NaN.

        Raises:
            ValueError: If the last axis of x isn't ``dim``.
            NotFittedError: If a marginal has no coefficients.
            checkify.JaxRuntimeError: If a marginal's fit is infeasible.
        """  # noqa: DOC502 -- _points and _assert_marginals_fitted raise these
        points = self._points(x)
        self._assert_marginals_fitted()
        return _evaluate(
            self, points, MetalogCopula._joint_log_density_tile, _Blocks.QUERY
        )

    def pdf(self, x: ArrayLike) -> jax.Array:
        """Return the joint density at values x, ``exp(logpdf(x))``.

        Computed tile by tile, as ``logpdf`` is. A new shape of x compiles anew
        (FR-012).

        Args:
            x: The (..., d) values, each column on its variable's scale.

        Returns:
            jax.Array: The (...) densities, 0 outside the support.

        Raises:
            ValueError: If the last axis of x isn't ``dim``.
            NotFittedError: If a marginal has no coefficients.
            checkify.JaxRuntimeError: If a marginal's fit is infeasible.
        """  # noqa: DOC502 -- _points and _assert_marginals_fitted raise these
        points = self._points(x)
        self._assert_marginals_fitted()
        return _evaluate(self, points, MetalogCopula._joint_density_tile, _Blocks.QUERY)

    def cdf(self, x: ArrayLike) -> jax.Array:
        """Return the joint CDF at values x, ``C(F_1(x_1), ..., F_d(x_d))``.

        Each value goes to the copula as its marginal's CDF logit. Below a
        marginal's support its u is 0, so the CDF is 0; above it, u is 1. The
        conversions and the kernel run through query tiles of
        ``_Blocks.CDF_QUERY`` points (FR-015). A new shape of x compiles anew
        (FR-012).

        Args:
            x: The (..., d) values, each column on its variable's scale.

        Returns:
            jax.Array: The (...) CDF values, in [0, 1].

        Raises:
            ValueError: If the last axis of x isn't ``dim``.
            NotFittedError: If a marginal has no coefficients.
            checkify.JaxRuntimeError: If a marginal's fit is infeasible.
        """  # noqa: DOC502 -- _points and _assert_marginals_fitted raise these
        points = self._points(x)
        self._assert_marginals_fitted()
        return _evaluate(self, points, MetalogCopula._joint_cdf_tile, _Blocks.CDF_QUERY)

    def copula_logpdf(self, u: ArrayLike) -> jax.Array:
        """Return the copula log density at uniforms u.

        u is converted to logits at the edge, so its tail precision is that of
        the u given (research.md R20). A point with a coordinate at or off the
        edges of (0, 1) gives -inf. Runs through query tiles of
        ``_Blocks.QUERY`` points (FR-015). A new shape of u compiles anew
        (FR-012).

        Args:
            u: The (..., d) uniforms, in (0, 1).

        Returns:
            jax.Array: The (...) copula log densities.

        Raises:
            ValueError: If the last axis of u isn't ``dim``.
        """  # noqa: DOC502 -- _points raises it
        return _evaluate(
            self, self._points(u), MetalogCopula._copula_log_density_tile, _Blocks.QUERY
        )

    def copula_pdf(self, u: ArrayLike) -> jax.Array:
        """Return the copula density at uniforms u, ``exp(copula_logpdf(u))``.

        Runs through query tiles of ``_Blocks.QUERY`` points (FR-015). A new
        shape of u compiles anew (FR-012).

        Args:
            u: The (..., d) uniforms, in (0, 1).

        Returns:
            jax.Array: The (...) copula densities, 0 off the open unit cube.

        Raises:
            ValueError: If the last axis of u isn't ``dim``.
        """  # noqa: DOC502 -- _points raises it
        return _evaluate(
            self, self._points(u), MetalogCopula._copula_density_tile, _Blocks.QUERY
        )

    def copula_cdf(self, u: ArrayLike) -> jax.Array:
        """Return the copula CDF at uniforms u.

        A coordinate at 1 (or above) drops out, and a coordinate at 0 (or below)
        gives 0, as the CDF's definition says. Runs through query tiles of
        ``_Blocks.CDF_QUERY`` points (FR-015). A new shape of u compiles anew
        (FR-012).

        Args:
            u: The (..., d) uniforms, in [0, 1].

        Returns:
            jax.Array: The (...) copula CDF values, in [0, 1].

        Raises:
            ValueError: If the last axis of u isn't ``dim``.
        """  # noqa: DOC502 -- _points raises it
        return _evaluate(
            self, self._points(u), MetalogCopula._copula_cdf_tile, _Blocks.CDF_QUERY
        )

    def rvs(self, rv_params: MetalogRandomVariableParameters) -> jax.Array:
        """Draw joint samples.

        The family's kernel gives the copula samples as logits, which are
        clamped to +-logit(``_UniformClamp.EPS``) (FR-019) and mapped through
        each marginal's quantile at the logit (research.md R20), so no sample
        is infinite. A new ``size`` or a new type of ``prng_params`` compiles
        anew; a new seed doesn't (FR-012).

        Args:
            rv_params: The sampling parameters; ``size`` is static.

        Returns:
            jax.Array: The (size, d) samples, column j on variable j's scale.

        Raises:
            NotFittedError: If a marginal has no coefficients.
            checkify.JaxRuntimeError: If a marginal's fit is infeasible.
        """  # noqa: DOC502 -- _assert_marginals_fitted raises these
        self._assert_marginals_fitted()
        return _sample_values(self, rv_params)

    def copula_rvs(self, rv_params: MetalogRandomVariableParameters) -> jax.Array:
        """Draw copula samples: uniforms with the fitted dependence.

        The family's kernel gives the logits, which are clamped to
        +-logit(``_UniformClamp.EPS``) and returned as uniforms in
        [EPS, 1 - EPS] (FR-019). A new ``size`` or a new type of
        ``prng_params`` compiles anew; a new seed doesn't (FR-012).

        Args:
            rv_params: The sampling parameters; ``size`` is static.

        Returns:
            jax.Array: The (size, d) uniforms.
        """
        return _sample_uniforms(self, rv_params)
