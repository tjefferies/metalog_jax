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
with the same ``ValueError``. On load the envelope checks the variable IDs, and
a family with a row stream checks its row stream ID in its parameters hook.

The marginals and the copula exchange logits, t = logit(u), so both tails keep
their precision. A value reaches the copula through its marginal's CDF on the
logit scale, and a copula sample comes back through the marginal's quantile at
a logit. Each family supplies three logit-scale kernels, and the evaluators run
them, with the marginal conversions, through fixed-size query tiles
(``_map_query_tiles``), so no temporary grows with the number of points.

What compiles anew, and what never does, is stated once, in full, in the module
docstring of ``metalog_jax.copula.fit``. Each method's note here says which of
those arguments apply to it.

The joint evaluators and ``rvs``, and every evaluator and ``rvs`` of a
scenario, check each marginal's fit first, in ``_assert_marginals_fitted``.
When the model's fits are known as the call is traced, as they are when a
caller's ``jax.jit`` or ``jax.vmap`` closes over the model or its bound
method, the check runs then: ``jax.jit(model.rvs)`` needs no
``checkify.checkify``, and an infeasible fit raises the direct call's error
as the call is traced. When the model itself is an argument of the caller's
``jax.jit``, its fits are traced, and the check is a ``checkify.check`` that
needs the caller's ``checkify.checkify``.

A model saves as JSON, with standard tokens only. The envelope here writes and
checks what every family shares: the format name and version, the family and
estimator, the variable IDs, and each marginal as its own metalog JSON with a
type tag. Each family writes and reads its own ``parameters`` block through two
hooks, ``_parameters_json`` and ``_from_parameters_json``.
``MetalogCopula.loads`` finds the family's class in ``_FAMILY_LOADERS``, which
names its module, imported only when a file of that family loads, so this
module never imports a family module.

A scenario saves as JSON too: its own format name and version, the parent
model's JSON, the modes by integer value, and the bounds as given, an infinite
bound as ``null``. No cached leaf is saved: ``ConditionalMetalogCopula.loads``
loads the parent, checks the conditions as ``condition`` does, and calls the
family's ``_condition_single`` again, so every cached leaf is recomputed.

``MetalogCopula.condition`` conditions a model on a scenario: each variable
``FREE``, ``EQUAL`` to a value, or in an ``INTERVAL``. It checks the arrays'
shapes and the rules every family shares in ``_validate_condition``, which
loading a saved scenario calls too, then calls the family's hook
``_condition_single`` on one (d,) condition, or through ``jax.vmap`` on a
(K, d) batch on a direct call; if that batch fails a check,
``_condition_each_row_alone`` conditions each row alone, so the first that
fails raises its own error. Inside a transform a (K, d) batch goes through
``_condition_fits_in_turn``, the model repeated K times by ``_repeat_model``,
since ``checkify`` can't take a ``jax.vmap`` of the Student-t quantile's
while-loop. On a batched model of B fits it conditions each fit on its row
of (B, d) arrays, or on one shared (d,) condition: side by side through the
jitted ``_condition_fits`` on a direct call, and one fit after another through
``_condition_fits_in_turn`` inside a transform, all or nothing either way.
``ConditionalMetalogCopula`` holds the scenario and its
evaluators, which run a family's four conditional kernels through the same
query tiles and marginal conversions as the model's.

``MetalogCopula.plot`` and ``ConditionalMetalogCopula.plot`` draw a model and
a scenario as Plotly figures. Each is a thin method: it imports
``metalog_jax.copula.plot`` when it is called and hands its arguments to
``plot_model`` or ``plot_scenario``, which validate them and build the figure.
So importing this module, or ``metalog_jax.copula``, doesn't load the plotting
module, and that module can import the model classes from here.

Classes:
    MetalogCopula: Abstract joint model of metalog marginals and a copula.
    ConditionalMetalogCopula: Abstract model conditioned on a scenario.

Functions:
    _validate_stream_ids: Check the variable IDs and the row stream ID (private).
    _check_sizes: Check a copula's static sizes against its dimension (private).
    _jax_stream_draws: jax.random uniforms of each ID's stream (private).
    _hdr_stream_draws: HDR uniforms of each ID's stream (private).
    _stream_uniforms: Clamped uniforms from the stream of each ID (private).
    _map_query_tiles: Run a kernel over fixed-size tiles of the queries (private).
    _uniform_logits: Logits of uniforms, -inf at or below 0, +inf at or above 1.
    _mask_log_density: -inf outside the support, NaN where a logit is NaN.
    _nan_derivative: 0, with NaN derivatives where a result reads a NaN (private).
    _read_values: The values plus the marginal coefficients' sum (private).
    _safe_logits: Replace the infinite and NaN logits by 0 (private).
    _cdf_from_logits: Run the copula CDF kernel on logits that may be infinite.
    _forward_only: A function whose derivatives JAX takes in forward mode only
    (private).
    _one_pass_jvp: jax.jvp in a one-pass lax.while_loop, which reverse mode can't
    run (private).
    _kernel_with_jacobian: A pointwise kernel with a derivative rule of d forward
    passes, which reverse mode can run (private).
    _differentiable_kernel: Run a kernel through _kernel_with_jacobian, with
    Jacobians in the logits and in a scenario's condition logits (private).
    _clamp_bound: The safe-range clamp on the logit scale (private).
    _map_members: Run a sampler on each member of a batch, one at a time (private).
    _each_member_alone: Make jax.vmap of a sampler map each batch member alone (private).
    _evaluate: Run a tile function over the query tiles, under jax.jit (private).
    _sample_logits: A family's sample logits, clamped to the safe range
    (private).
    _sample_values: Clamped sample logits through each marginal (private).
    _sample_uniforms: Clamped sample logits as uniforms (private).
    _support_ends: Each marginal's support ends on the value scale (private).
    _has_condition_shape: Whether a condition array's shape is one condition takes (private).
    _condition_shapes: The shapes condition takes, for its shape errors (private).
    _condition_arrays: Check a condition's dtype and shapes (private).
    _assert_columns: Check (..., d) booleans, naming the first failure (private).
    _validate_condition: The condition checks every family shares (private).
    _condition_one: Check one condition on one model and build its scenario (private).
    _condition_row: _condition_one on one fit's packed arguments, for lax.map (private).
    _condition_fits_in_turn: Condition each fit of a traced batched model in turn (private).
    _condition_each_fit_alone: Condition each fit alone, for its own error (private).
    _condition_each_row_alone: Condition each row alone, for its own error (private).
    _repeat_model: One model repeated as a batch of identical fits (private).
    _is_traced: Whether any leaf of the arguments is a JAX tracer (private).
    _modes_repr: A scenario's concrete modes as ConditionMode members (private).
    _conditional_clamp: A scenario's per-variable logit clamp (private).
    _quantile_range_ends: A scenario's quantile at 0 and 1, as logits (private).
    _quantile_range_rule: A scenario's quantile outside (0, 1) (private).
    _conditional_sample_values: A scenario's clamped samples (private).
    _check_format: Check a file's format name and version (private).
    _load_family: The family's model class, after the estimator check (private).
    _load_variable_ids: Parse and check a file's variable IDs (private).
    _marginal_json: One marginal's saved entry, its type tag and JSON (private).
    _load_marginal: Rebuild one saved marginal, its fields checked (private).
    _certify_marginals: Certify loaded marginals, naming one that fails (private).
    _bounds_json: A scenario's bounds as saved, infinities as null (private).
    _load_conditions: Parse a saved scenario's modes and bounds (private).
    _load_bounds: Parse one saved bound list, null as an infinity (private).

Every family's sampler draws its uniforms from ``_stream_uniforms``, and from
nowhere else: variable j from the stream of its ID, never of its column, so
reordering or adding variables leaves the other variables' draws unchanged. The
stream is the HDR generator's or jax.random's, by the type of
``rv_params.prng_params``. The three sampling entry points, ``_sample_values``,
``_sample_uniforms`` and ``_conditional_sample_values``, carry the batching
rule of ``_each_member_alone``, so ``jax.vmap`` over seeds or HDR coordinates
gives each member's own samples bit for bit.

Example:
    >>> from metalog_jax.copula.base import _validate_stream_ids
    >>> _validate_stream_ids([101, 205, 330], row_stream_id=331)  # No error

See Also:
    metalog_jax.copula.enums: The family and estimator enums stored on the model.
    metalog_jax.base.core: MetalogBase, the class of each marginal.
    metalog_jax.copula.plot: What the two ``plot`` methods call.

References:
    Sklar, A. (1959). Fonctions de répartition à n dimensions et leurs marges.
    Publications de l'Institut de Statistique de l'Université de Paris, 8,
    229-231.
    Nelsen, R. B. (2006). An Introduction to Copulas (2nd ed.). Springer.
    https://doi.org/10.1007/0-387-28678-0
"""

import dataclasses
import functools
import importlib
import json
import math
import operator
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import chex
import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from jax import lax
from jax.core import Tracer
from jax.custom_derivatives import SymbolicZero
from jax.experimental import checkify
from jax.typing import ArrayLike

from metalog_jax.base.core import (
    MetalogBase,
    _check_json_keys,
    _finite_real,
    _hdr_uniforms,
    _is_whole,
    _jax_uniforms,
    _load_text,
    _LogitScale,
    _parse_saved_json,
    _save_text,
    _saved_list,
    _saved_whole,
)
from metalog_jax.base.enums import MetalogBoundedness, MetalogPlotOptions
from metalog_jax.base.parameters import MetalogRandomVariableParameters
from metalog_jax.copula.enums import (
    ConditionMode,
    CopulaFamily,
    CopulaPlotOptions,
    CopulaPlotScale,
    DependenceEstimator,
    _Blocks,
    _StreamIds,
    _UniformClamp,
)
from metalog_jax.metalog import Metalog, SPTMetalog
from metalog_jax.utils import (
    DEFAULT_MAX_NUMBER_RV_DRAWS,
    HDRPRNGParameters,
    JaxUniformDistributionParameters,
    assert_condition,
)

if TYPE_CHECKING:
    import plotly.graph_objects as go

# The fewest variables a copula joins
_MIN_DIM = 2

# The saved-file format of a joint model
_FORMAT_NAME = "metalog_jax.copula"
# The newest format_version this release writes. It reads every version from 1
# up to this one.
_FORMAT_VERSION = 1
# The saved-file format of a conditioned scenario, and the newest version of it
# this release writes and reads
_CONDITIONAL_FORMAT_NAME = "metalog_jax.copula.conditional"
_CONDITIONAL_FORMAT_VERSION = 1

# The keys a saved joint model holds, in the order dumps writes them
_SERIALIZED_KEYS = (
    "format",
    "format_version",
    "family",
    "estimator",
    "variable_ids",
    "marginals",
    "parameters",
)
# The keys a saved scenario holds, in the order dumps writes them
_CONDITIONAL_SERIALIZED_KEYS = (
    "format",
    "format_version",
    "parent",
    "modes",
    "lower",
    "upper",
)
# The keys of each saved marginal entry
_MARGINAL_ENTRY_KEYS = ("type", "model")
# The keys MetalogBase.dumps writes, so each entry's model holds
_MARGINAL_MODEL_KEYS = ("a", "metalog_params")
# The marginal classes a file may hold, by their type tag, the class name
_MARGINAL_TYPES: dict[str, type[MetalogBase]] = {
    cls.__name__: cls for cls in (Metalog, SPTMetalog)
}


# The boundedness types whose support has a finite lower or upper end
_HAS_LOWER_END = frozenset(
    {MetalogBoundedness.STRICTLY_LOWER_BOUND, MetalogBoundedness.BOUNDED}
)
_HAS_UPPER_END = frozenset(
    {MetalogBoundedness.STRICTLY_UPPER_BOUND, MetalogBoundedness.BOUNDED}
)

# The numbers of axes condition takes: (d,), or (K, d) for a batch of K
_CONDITION_NDIMS = (1, 2)

# The messages of the shared condition checks. Each names the variable, then
# the values at fault, all scalars, so one check gives one message whatever
# the numbers; a value on a bound and one past it fail the same check.
_UNKNOWN_MODE = (
    "variable {} has mode {}, which isn't a ConditionMode value: "
    + ", ".join(f"{mode.name}={mode.value}" for mode in ConditionMode)
)
_EQUAL_AT_LOW_END = (
    "variable {} is EQUAL to {}, which must lie above its support's lower end {}"
)
_EQUAL_AT_HIGH_END = (
    "variable {} is EQUAL to {}, which must lie below its support's upper end {}"
)
_EMPTY_INTERVAL = (
    "variable {} has the INTERVAL ({}, {}], whose lower end must be below its upper end"
)
_INTERVAL_OFF_SUPPORT = (
    "variable {} has the INTERVAL ({}, {}], which must overlap its support ({}, {})"
)


class _FamilyLoader(NamedTuple):
    """Where ``MetalogCopula.loads`` finds a family's model class.

    Attributes:
        module: The module that defines the class, imported on first use.
        name: The class's name in that module.
        estimator: The one dependence estimator the family accepts.
    """

    module: str
    name: str
    estimator: DependenceEstimator


# Each family that loads, by its saved family value. A new family joins with
# one entry here, naming its module, and implements the two parameters hooks of
# MetalogCopula. The module is imported only when a file of that family loads,
# so this module imports no family module, and loads works when only this
# module was imported.
_FAMILY_LOADERS: dict[CopulaFamily, _FamilyLoader] = {
    CopulaFamily.EMPIRICAL_BETA: _FamilyLoader(
        module="metalog_jax.copula.empirical_beta",
        name="EmpiricalBetaMetalogCopula",
        estimator=DependenceEstimator.EMPIRICAL_RANKS,
    ),
    CopulaFamily.STUDENT_T: _FamilyLoader(
        module="metalog_jax.copula.student_t",
        name="StudentTMetalogCopula",
        estimator=DependenceEstimator.KENDALL_TAU_B,
    ),
}


def _validate_stream_ids(
    variable_ids: chex.Array | Sequence[int], row_stream_id: chex.Numeric | None = None
) -> None:
    """Check that the stream IDs are distinct and inside the stream range.

    The variable IDs must be distinct and from 0 to ``_StreamIds.MAX``, the
    range a stream's draws are documented for, and the row stream ID, when
    given, must be in that range too and equal none of them. A file may hold
    only IDs in the range, so a fit that passes these checks saves a file that
    loads. The Student-t family has no row stream, so it passes None. ``fit_copula`` and ``loads``
    both call this function. The checks go through ``assert_condition``, so
    they raise ``ValueError`` on a direct call, and under ``jax.jit`` (inside
    ``checkify.checkify``) or ``jax.vmap`` they surface as checkify errors.

    Args:
        variable_ids: The (d,) integer IDs, as a list, a tuple or an array.
        row_stream_id: The integer ID of the empirical beta row stream, or None.

    Raises:
        ValueError: If an ID is negative, above ``_StreamIds.MAX`` or repeated,
            or ``row_stream_id`` is negative, above ``_StreamIds.MAX`` or equal
            to an ID, on a direct call.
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
        >>> _validate_stream_ids((101, 205, 2**31 - 1), row_stream_id=2**31)
        Traceback (most recent call last):
            ...
        ValueError: row_stream_id must be at most 2147483647, got 2147483648
    """  # noqa: DOC502 -- assert_condition raises these on the caller's behalf
    largest = _StreamIds.MAX.value
    ids = jnp.asarray(variable_ids)
    assert_condition(
        jnp.all(ids >= 0),
        "variable_ids must be non-negative, got {}",
        ids,
        error=ValueError,
    )
    assert_condition(
        jnp.all(ids <= largest),
        f"variable_ids must be at most {largest}, got {{}}",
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
        row <= largest,
        f"row_stream_id must be at most {largest}, got {{}}",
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


def _jax_stream_draws(
    prng_params: JaxUniformDistributionParameters, stream_ids: chex.Array, size: int
) -> jax.Array:
    """Draw each ID's jax.random stream, one row per ID.

    Row k is what ``MetalogBase.rvs`` draws from the key
    ``fold_in(PRNGKey(seed), stream_ids[k])``.

    Args:
        prng_params: The jax.random parameters. The seed is a leaf.
        stream_ids: The (k,) integer stream IDs, each in [0, ``_StreamIds.MAX``].
        size: The number of draws per stream. Static.

    Returns:
        jax.Array: The (k, size) float64 uniforms in (0, 1).
    """
    key = jax.random.PRNGKey(prng_params.seed)
    keys = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(key, stream_ids)
    return jax.vmap(functools.partial(_jax_uniforms, size=size))(keys)


def _hdr_stream_draws(
    prng_params: HDRPRNGParameters, stream_ids: chex.Array, size: int
) -> jax.Array:
    """Draw each ID's HDR stream, one row per ID.

    Row k is what ``MetalogBase.rvs`` draws with the HDR ``variable`` coordinate
    set to ``stream_ids[k]``: draw i is ``hdrprng`` at trial ``trial + i``, with
    the entity, time and agent as given. The ``variable`` of ``prng_params`` is
    replaced, so it has no effect.

    Args:
        prng_params: The HDR parameters. Every coordinate is a leaf.
        stream_ids: The (k,) integer stream IDs.
        size: The number of draws per stream. Static.

    Returns:
        jax.Array: The (k, size) float64 uniforms in (0, 1).
    """
    return jax.vmap(
        lambda stream_id: _hdr_uniforms(prng_params.replace(variable=stream_id), size)
    )(jnp.asarray(stream_ids))


def _stream_uniforms(
    prng_params: JaxUniformDistributionParameters | HDRPRNGParameters,
    stream_ids: chex.Array,
    size: int,
    *,
    max_draws: int = DEFAULT_MAX_NUMBER_RV_DRAWS,
) -> jax.Array:
    """Draw clamped uniforms from the random stream of each ID.

    Column k is the stream of ``stream_ids[k]``, the uniforms ``MetalogBase.rvs``
    draws, clamped to [``_UniformClamp.EPS``, 1 - EPS]. The stream depends on the
    type of ``prng_params``:

    - ``JaxUniformDistributionParameters``: the key
      ``fold_in(PRNGKey(seed), stream_ids[k])``.
    - ``HDRPRNGParameters``: the HDR ``variable`` coordinate ``stream_ids[k]``,
      draw i at trial ``trial + i``, so column k is the public ``hdrprng`` stream
      of that ID. The ``variable`` given in ``prng_params`` is ignored.

    A column depends only on its own ID, not on its position or on the other
    IDs. The seed and the HDR coordinates are leaves, so new ones don't compile
    anew, and ``jax.vmap`` over them gives each one's draws alone; a new type of
    ``prng_params`` does compile anew. Each family's sampling kernel calls this
    with ``variable_ids`` (and, for the empirical beta family, the row stream ID
    appended) and passes ``rv_params.max_draws``.

    Args:
        prng_params: The PRNG parameters, jax.random or HDR.
        stream_ids: The (k,) integer stream IDs, each in [0, ``_StreamIds.MAX``].
        size: The number of draws per stream. Static.
        max_draws: The most draws allowed, ``rv_params.max_draws``. Static.

    Returns:
        jax.Array: The (size, k) float64 uniforms in [EPS, 1 - EPS].

    Raises:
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

        With HDR parameters, each column is the ``hdrprng`` stream of its ID:

        >>> from metalog_jax.utils import HDRPRNGParameters, hdrprng
        >>> hdr = HDRPRNGParameters(trial=1, entity=3)
        >>> u = _stream_uniforms(hdr, jnp.asarray([101, 205]), 4)
        >>> u.shape, str(u.dtype)
        ((4, 2), 'float64')
        >>> bool(u[2, 1] == hdrprng(hdr.replace(trial=3, variable=205)))
        True
    """  # noqa: DOC502 -- chex raises the AssertionError
    chex.assert_scalar_positive(size)
    chex.assert_scalar_non_negative(max_draws - size)
    draw = (
        _hdr_stream_draws
        if isinstance(prng_params, HDRPRNGParameters)
        else _jax_stream_draws
    )
    eps = _UniformClamp.EPS.value
    return jnp.clip(draw(prng_params, stream_ids, size).T, eps, 1.0 - eps)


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
    batch. With fewer than ``tile`` points the block is the points padded by
    repeating the last one. With more, a ``lax.fori_loop`` slices tile i out of
    the points in place, and the last tile ends at the last point, overlapping
    the one before, so no padded copy of the points is made. Each tile's
    results are written into the (M, ...) results, so no temporary grows with
    the number of points M. The kernel must work point by point: a point's
    result may not depend on the other points in its tile, because the
    overlapping tile computes some points twice.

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


@jax.custom_jvp
def _nan_derivative(nan: jax.Array, reads: jax.Array) -> jax.Array:
    """Return 0, with a derivative that is NaN where nan is true.

    FR-008b: a result that reads a NaN value has NaN derivatives in the
    values it reads and in the marginal coefficients, ahead of every zero
    outcome. A NaN result alone doesn't give them: it comes from a
    ``jnp.where`` whose branch is a constant, and the marginal logits are
    constant at a value off the support, so their derivatives are 0. Adding
    this function's 0 leaves every value as it is, bit for bit, and its rule,
    ``_nan_derivative_jvp``, gives the derivative NaN times the tangent of
    ``reads`` where nan is true and 0 elsewhere. Reverse mode transposes it,
    so the NaN reaches every value and coefficient that ``reads`` adds up.
    Forward mode multiplies the NaN by the whole tangent, so there a
    derivative in a value the result does not read is NaN too.

    Args:
        nan: Booleans, where the result reads a NaN.
        reads: What the result reads, of the shape of nan: the sum of the
            values it reads and of the marginal coefficients
            (``_read_values``).

    Returns:
        jax.Array: Zeros of the shape of reads.
    """
    # A constant 0 would have no batch axis under jax.vmap, where the rule's
    # results have one, and JAX takes the axes of both from this function
    return jnp.where(nan | jnp.isnan(reads), 0.0, 0.0)


@_nan_derivative.defjvp
def _nan_derivative_jvp(
    primals: tuple[jax.Array, jax.Array], tangents: tuple[jax.Array, jax.Array]
) -> tuple[jax.Array, jax.Array]:
    """The derivative rule of ``_nan_derivative``.

    Args:
        primals: nan and reads.
        tangents: Their tangents; nan's is ignored.

    Returns:
        tuple[jax.Array, jax.Array]: The zeros, and NaN times the tangent of
        reads where nan is true, 0 elsewhere.
    """
    nan, reads = primals
    _, reads_dot = tangents
    return jnp.zeros_like(reads), jnp.where(nan, jnp.nan, 0.0) * reads_dot


def _read_values(model: "MetalogCopula", x: jax.Array) -> jax.Array:
    """Each value plus the sum of every marginal's coefficients.

    ``_nan_derivative``'s reads: a value's entry moves with that value and
    with every coefficient, so a NaN derivative reaches all of them.

    Args:
        model: The joint model whose marginals' coefficients are read.
        x: The (T, d) values.

    Returns:
        jax.Array: The (T, d) sums.
    """
    return x + sum(jnp.sum(m.a) for m in model.marginals)


def _safe_logits(t: jax.Array) -> jax.Array:
    """Replace the infinite and NaN logits by 0, so a kernel never sees them.

    Args:
        t: Logits of any shape.

    Returns:
        jax.Array: The logits, with 0 where t isn't finite.
    """
    return jnp.where(jnp.isfinite(t), t, 0.0)


def _copula_log_density_kernel(model: "MetalogCopula", t: jax.Array) -> jax.Array:
    """The family's copula log density kernel, ``_copula_logpdf_logits``.

    Args:
        model: The copula model.
        t: The (T, d) finite logits.

    Returns:
        jax.Array: The (T,) copula log densities.
    """
    return model._copula_logpdf_logits(t)


def _copula_cdf_kernel(model: "MetalogCopula", t: jax.Array) -> jax.Array:
    """The family's copula CDF kernel, ``_copula_cdf_logits``.

    Args:
        model: The copula model.
        t: The (T, d) logits, capped to +-``_LogitScale.BOUND``.

    Returns:
        jax.Array: The (T,) copula CDF values.
    """
    return model._copula_cdf_logits(t)


@functools.partial(jax.custom_jvp, nondiff_argnums=(0,))
def _forward_only(function: Callable[..., Any], *args: Any) -> Any:
    """Return function(*args), with derivatives in forward mode only.

    For a function whose reverse pass would keep more than it can afford:
    the Student-t joint cdf's would keep every stage of its integration,
    for which XLA plans 15 GiB of temporaries for one point at d = 2 and
    44 GiB at d = 4. The derivative rule, ``_forward_only_jvp``, runs JAX's
    own forward derivative of the function inside a ``lax.while_loop`` of
    one pass. Forward mode, to any order, gets the derivative it would get
    without the rule, and reverse mode raises JAX's ``ValueError`` for a
    loop when the derivative is built. Callers read this function from the
    module each time they are traced, and ``_forward_only.fun`` runs the
    function without the rule, so a test can remove the rule.

    Args:
        function: The function. Static.
        *args: Its arguments, any pytrees.

    Returns:
        Any: function(*args).
    """
    return function(*args)


def _forward_only_jvp(
    function: Callable[..., Any],
    primals: tuple[Any, ...],
    tangents: tuple[Any, ...],
) -> tuple[Any, Any]:
    """The derivative rule of ``_forward_only``: one forward pass in a loop.

    Only the leaves that move are differentiated: a leaf held still, such
    as the copula's correlation in a derivative in the values, stays out of
    the pass, as it would without the rule. Differentiated with a zero
    tangent, the integration's terms at an infinite limit would give
    infinity times 0, which is NaN.

    Args:
        function: The function.
        primals: Its arguments.
        tangents: Their tangents, a ``SymbolicZero`` for a leaf that does not
            move.

    Returns:
        tuple[Any, Any]: function(*primals) and its forward derivative along
        the tangents.
    """
    leaves, structure = jax.tree.flatten(primals)
    dots = jax.tree.leaves(tangents, is_leaf=lambda v: isinstance(v, SymbolicZero))
    moving = [i for i, dot in enumerate(dots) if not isinstance(dot, SymbolicZero)]

    def in_moving(*moved: Any) -> Any:
        own = list(leaves)
        for i, leaf in zip(moving, moved, strict=True):
            own[i] = leaf
        return function(*jax.tree.unflatten(structure, own))

    return _one_pass_jvp(
        in_moving,
        tuple(leaves[i] for i in moving),
        tuple(dots[i] for i in moving),
    )


def _one_pass_jvp(
    function: Callable[..., Any],
    primals: tuple[Any, ...],
    tangents: tuple[Any, ...],
) -> tuple[Any, Any]:
    """Return ``jax.jvp(function, primals, tangents)``, in a one-pass loop.

    JAX can transpose neither a ``lax.while_loop`` nor what runs inside it,
    so the loop is what makes reverse mode raise. Its predicate is not
    traced, so it runs the pass once under ``jax.vmap`` too.

    Args:
        function: The function.
        primals: Its arguments.
        tangents: Their tangents.

    Returns:
        tuple[Any, Any]: function(*primals) and its forward derivative along
        the tangents.
    """

    def one_pass(state: tuple[jax.Array, Any, Any]) -> tuple[jax.Array, Any, Any]:
        del state
        value, tangent = jax.jvp(function, primals, tangents)
        return jnp.asarray(True), value, tangent

    shapes = jax.eval_shape(function, *primals)
    zeros = jax.tree.map(lambda s: jnp.zeros(s.shape, s.dtype), shapes)
    _, value, tangent = lax.while_loop(
        lambda state: jnp.logical_not(state[0]),
        one_pass,
        (jnp.asarray(False), zeros, zeros),
    )
    return value, tangent


_forward_only.defjvp(_forward_only_jvp, symbolic_zeros=True)


@functools.partial(jax.custom_jvp, nondiff_argnums=(0, 1, 2))
def _kernel_with_jacobian(
    kernel: Callable[[Any, jax.Array], jax.Array],
    structure: jax.tree_util.PyTreeDef,
    fields: tuple[str, ...],
    t: jax.Array,
    *arrays: jax.Array,
) -> jax.Array:
    """Run a pointwise kernel, with a derivative rule JAX can reverse.

    A kernel maps a (T, d) tile of logits to (T,) or (T, d) results, each
    row from its own row of logits alone. Its loops (the empirical beta
    copula's row tiles, the special functions' series and inversions) can be
    differentiated in forward mode only, so this function has a derivative
    rule of its own, ``_kernel_with_jacobian_jvp``. Callers read this function
    from the module each time they are traced, and ``_kernel_with_jacobian.fun``
    runs the kernel without the rule, so a test can remove the rule.

    Args:
        kernel: The kernel, called as kernel(model, t). Static.
        structure: The model's tree structure, from ``jax.tree.flatten``.
            Static.
        fields: The names of the model's fields passed as the first arrays,
            which the rule differentiates through Jacobians too. Static.
        t: The (T, d) logits.
        *arrays: The fields' values, then the model's leaves.

    Returns:
        jax.Array: kernel(model, t).
    """
    return kernel(_rebuilt_model(structure, fields, arrays), t)


def _rebuilt_model(
    structure: jax.tree_util.PyTreeDef,
    fields: tuple[str, ...],
    arrays: Sequence[jax.Array],
) -> Any:
    """Return the model of ``_kernel_with_jacobian``'s arrays.

    Args:
        structure: The model's tree structure.
        fields: The names of the fields the first arrays replace.
        arrays: The fields' values, then the model's leaves.

    Returns:
        The model, with each field set to its value.
    """
    model = jax.tree.unflatten(structure, arrays[len(fields) :])
    if not fields:
        return model
    return model.replace(**dict(zip(fields, arrays[: len(fields)], strict=True)))


def _logit_jacobian(
    kernel: Callable[[Any, jax.Array], jax.Array], model: Any, t: jax.Array
) -> jax.Array:
    """Return a pointwise kernel's derivatives in each column of its logits.

    Moving column j of every row at once gives each row's derivative in its
    own logit j, since a row's result reads its own logits only. The d
    columns are d forward passes of the kernel, one after another through
    ``lax.map``, so they need the working memory of one.

    Args:
        kernel: The kernel, called as kernel(model, t).
        model: The model.
        t: The (T, d) logits.

    Returns:
        jax.Array: (d, T, ...): entry j is the derivative of every result in
        its row's logit j.
    """
    dim = t.shape[-1]

    def column(direction: jax.Array) -> jax.Array:
        moved = jnp.broadcast_to(direction, t.shape)
        return jax.jvp(lambda logits: kernel(model, logits), (t,), (moved,))[1]

    return lax.map(column, jnp.eye(dim, dtype=t.dtype))


def _field_jacobian(
    kernel: Callable[[Any, jax.Array], jax.Array],
    model: Any,
    field: str,
    t: jax.Array,
) -> jax.Array:
    """Return a kernel's derivatives in each entry of one of the model's fields.

    One forward pass per entry of the field, one after another through
    ``lax.map``, as in ``_logit_jacobian``.

    Args:
        kernel: The kernel, called as kernel(model, t).
        model: The model.
        field: The name of the field, a small array every row reads.
        t: The (T, d) logits.

    Returns:
        jax.Array: (size, T, ...): entry e is the derivative of every result in
        the field's flattened entry e.
    """
    value = getattr(model, field)

    def entry(direction: jax.Array) -> jax.Array:
        return jax.jvp(
            lambda moved: kernel(model.replace(**{field: moved}), t),
            (value,),
            (direction.reshape(value.shape),),
        )[1]

    return lax.map(entry, jnp.eye(value.size, dtype=value.dtype))


def _contracted(jacobian: jax.Array, factors: jax.Array) -> jax.Array:
    """Contract a Jacobian's leading axis with the tangent's entries.

    Args:
        jacobian: (k, T, ...) derivatives, entry e in the tangent's entry e.
        factors: The tangent's entries along the leading axis: (k, T) for
            the logits' tangent, whose row i moves row i of the results, or
            (k,) for a field's, which moves every row.

    Returns:
        jax.Array: (T, ...), the sum over e of entry e times its factor.
    """
    padding = (1,) * (jacobian.ndim - factors.ndim)
    return jnp.sum(jacobian * factors.reshape(factors.shape + padding), axis=0)


def _leaf_term(
    kernel: Callable[[Any, jax.Array], jax.Array],
    model: Any,
    t: jax.Array,
    leaf_dots: Sequence[jax.Array | SymbolicZero],
) -> jax.Array | None:
    """Return the forward-mode term of the model's moving leaves, if any.

    Where a copula parameter moves (``_copula_leaves``), the term runs
    through ``_one_pass_jvp``: forward mode gets its derivative, and
    reverse mode raises JAX's ``ValueError`` for a loop instead of giving a
    derivative the library does not promise (FR-010a). Otherwise it is a
    plain ``jax.jvp``, which reverse mode can transpose.

    Args:
        kernel: The kernel, called as kernel(model, t).
        model: The model, its fields set to the rule's values.
        t: The (T, d) logits.
        leaf_dots: The tangents of the model's leaves, in ``jax.tree.flatten``
            order, a ``SymbolicZero`` for one not differentiated.

    Returns:
        jax.Array | None: JAX's forward derivative of the kernel along the
        leaves' tangents, or None where no leaf moves.
    """
    leaves, structure = jax.tree.flatten(model)
    moving = [i for i, dot in enumerate(leaf_dots) if not isinstance(dot, SymbolicZero)]
    if not moving:
        return None

    def in_moving(*moved: jax.Array) -> jax.Array:
        own = list(leaves)
        for i, leaf in zip(moving, moved, strict=True):
            own[i] = leaf
        return kernel(jax.tree.unflatten(structure, own), t)

    copula = _copula_leaves(model)
    forward = _one_pass_jvp if any(copula[i] for i in moving) else jax.jvp
    _, term = forward(
        in_moving,
        tuple(leaves[i] for i in moving),
        tuple(leaf_dots[i] for i in moving),
    )
    return term


def _copula_leaves(model: Any) -> list[bool]:
    """Mark which of the model's leaves are the copula's own parameters.

    They are the joint model's leaves, or a scenario's parent's: the ranks,
    the correlation, the degrees of freedom and what is cached from them.
    The marginals are among them, but ``_with_marginals_held`` keeps their
    tangents from reaching the rule. A scenario's own leaves are not: they
    move with the marginal coefficients, whose derivatives reverse mode
    must give.

    Args:
        model: The joint model or scenario.

    Returns:
        list[bool]: For each leaf, in ``jax.tree.flatten`` order, whether it
        is a copula parameter.
    """
    paths = [path for path, _ in jax.tree_util.tree_flatten_with_path(model)[0]]
    if not isinstance(model, ConditionalMetalogCopula):
        return [True] * len(paths)
    return [getattr(path[0], "name", None) == "parent" for path in paths]


def _kernel_with_jacobian_jvp(
    kernel: Callable[[Any, jax.Array], jax.Array],
    structure: jax.tree_util.PyTreeDef,
    fields: tuple[str, ...],
    primals: tuple[jax.Array, ...],
    tangents: tuple[jax.Array | SymbolicZero, ...],
) -> tuple[jax.Array, jax.Array]:
    """Differentiate ``_kernel_with_jacobian`` by Jacobians of forward passes.

    The derivative in the logits is the kernel's Jacobian in them
    (``_logit_jacobian``, d forward passes), contracted with their tangent;
    the derivative in each field the caller names is the Jacobian in that
    field's entries (``_field_jacobian``, one pass per entry), contracted the
    same way. A Jacobian is a function of the primal values only, and the
    contraction is linear in the tangent, so reverse mode transposes the
    contraction and runs the kernel's loops forward only. The kernel is
    evaluated again inside the rule for the Jacobians, so a second derivative
    differentiates the rule's forward passes, again in forward mode.

    The tangents of the model's other leaves make one more term, in forward
    mode (``_leaf_term``), which is right for every leaf. Reverse mode depends
    on which leaves move. If any is a copula parameter (the ranks, the
    correlation, the degrees of freedom or what is cached from them, in a
    joint model or in a scenario's parent), the whole term is forward-only:
    reverse mode raises JAX's ``ValueError`` for a loop. If only a scenario's
    own cached leaves move, as they do with the marginal coefficients and the
    conditions, the term is a plain ``jax.jvp``, which reverse mode transposes,
    unless the kernel reads a moving leaf through a loop, where JAX raises the
    same error. A tangent that is symbolically 0 adds no term.

    Args:
        kernel: The kernel, called as kernel(model, t).
        structure: The model's tree structure.
        fields: The names of the fields given as the first arrays.
        primals: The logits, the fields' values, then the model's leaves.
        tangents: Their tangents, a ``SymbolicZero`` for one not differentiated.

    Returns:
        tuple[jax.Array, jax.Array]: The kernel's results and their tangents.
    """
    t, *arrays = primals
    t_dot, *dots = tangents
    results = _kernel_with_jacobian(kernel, structure, fields, t, *arrays)
    model = _rebuilt_model(structure, fields, arrays)
    terms = []
    if not isinstance(t_dot, SymbolicZero):
        factors = jnp.moveaxis(t_dot, -1, 0)
        terms.append(_contracted(_logit_jacobian(kernel, model, t), factors))
    for field, dot in zip(fields, dots, strict=False):
        if not isinstance(dot, SymbolicZero):
            jacobian = _field_jacobian(kernel, model, field, t)
            terms.append(_contracted(jacobian, dot.reshape(-1)))
    leaf_term = _leaf_term(kernel, model, t, dots[len(fields) :])
    if leaf_term is not None:
        terms.append(leaf_term)
    tangent = sum(terms[1:], terms[0]) if terms else jnp.zeros_like(results)
    return results, tangent


_kernel_with_jacobian.defjvp(_kernel_with_jacobian_jvp, symbolic_zeros=True)


def _with_marginals_held(model: Any) -> Any:
    """Return model with its marginals' leaves held out of differentiation.

    The kernels read the copula's leaves and never a marginal's, so holding
    the marginals with ``lax.stop_gradient`` changes no derivative, and it
    keeps their tangents from reaching ``_kernel_with_jacobian``'s rule as
    terms to compute.

    Args:
        model: A joint model, or a scenario, whose parent is held instead.

    Returns:
        The model with the same values.
    """
    if isinstance(model, ConditionalMetalogCopula):
        return model.replace(parent=_with_marginals_held(model.parent))
    return model.replace(marginals=lax.stop_gradient(model.marginals))


def _differentiable_kernel(
    kernel: Callable[[Any, jax.Array], jax.Array],
    model: Any,
    t: jax.Array,
    *,
    fields: tuple[str, ...] = (),
) -> jax.Array:
    """Run kernel(model, t) through ``_kernel_with_jacobian``'s derivative rule.

    Args:
        kernel: A pointwise kernel, called as kernel(model, t).
        model: The joint model or scenario.
        t: The (T, d) logits.
        fields: The names of small fields of the model, read by every row,
            whose derivatives the rule takes through Jacobians, as it does the
            logits', so that reverse mode can run them: a scenario's cached
            condition logits, which move with the marginals' coefficients.

    Returns:
        jax.Array: kernel(model, t), bit for bit.
    """
    held = _with_marginals_held(model)
    values = tuple(getattr(held, field) for field in fields)
    if fields:
        # Each field's tangent reaches the rule once, as its own argument
        held = held.replace(
            **{field: lax.stop_gradient(getattr(held, field)) for field in fields}
        )
    leaves, structure = jax.tree.flatten(held)
    return _kernel_with_jacobian(kernel, structure, fields, t, *values, *leaves)


def _differentiable_copula_cdf(model: "MetalogCopula", t: jax.Array) -> jax.Array:
    """Run the family's copula CDF kernel with ``_kernel_with_jacobian``'s rule.

    Args:
        model: The copula model.
        t: The (T, d) logits, capped to +-``_LogitScale.BOUND``.

    Returns:
        jax.Array: The (T,) copula CDF values.
    """
    return _differentiable_kernel(_copula_cdf_kernel, model, t)


def _cdf_from_logits(
    model: "MetalogCopula",
    t: jax.Array,
    copula_cdf: Callable[["MetalogCopula", jax.Array], jax.Array],
) -> jax.Array:
    """Run the copula CDF kernel on logits that may be infinite.

    The kernel receives logits capped to [-_LogitScale.BOUND, _LogitScale.BOUND],
    the range a marginal's CDF logit takes when finite, so +inf (u = 1) arrives
    as BOUND, where u rounds to 1. A point with a coordinate at -inf (u = 0) has
    CDF 0, whatever the kernel gives. The result is clipped to [0, 1]. A point
    with a NaN coordinate has CDF NaN, even with another coordinate at -inf,
    since the result reads every coordinate (FR-040).

    Args:
        model: The copula model.
        t: The (T, d) logits, possibly infinite or NaN.
        copula_cdf: Runs the kernel, as copula_cdf(model, capped logits):
            ``_copula_cdf_kernel``, or ``_differentiable_copula_cdf`` with its
            derivative rule.

    Returns:
        jax.Array: The (T,) CDF values, in [0, 1]; NaN where a logit is NaN.
    """
    bound = _LogitScale.BOUND.value
    values = jnp.clip(copula_cdf(model, jnp.clip(t, -bound, bound)), 0.0, 1.0)
    values = jnp.where(jnp.any(t == -jnp.inf, axis=-1), 0.0, values)
    return jnp.where(jnp.any(jnp.isnan(t), axis=-1), jnp.nan, values)


@functools.partial(jax.jit, static_argnames=("tile_fn", "block"))
def _evaluate(
    model: "MetalogCopula | ConditionalMetalogCopula",
    points: jax.Array,
    tile_fn: Callable[[Any, jax.Array], jax.Array],
    block: _Blocks,
) -> jax.Array:
    """Run a tile function over fixed-size tiles of (..., d) points.

    The evaluators of ``MetalogCopula`` and ``ConditionalMetalogCopula`` all run
    through here, compiled, so an eager call and a call under ``jax.jit`` run
    the same code. The tile size is read from ``block`` when the call is traced.

    Args:
        model: The copula model or conditioned scenario.
        points: The (..., d) query points, in float64.
        tile_fn: Maps the model and a (tile, d) block to (tile,) results, or to
            (tile, d) results for the per-variable evaluators.
        block: The ``_Blocks`` member that sizes the tiles.

    Returns:
        jax.Array: The (...) results, or (..., d) for per-variable results.
    """
    flat = points.reshape(-1, points.shape[-1])
    values = _map_query_tiles(functools.partial(tile_fn, model), flat, block.value)
    return values.reshape(points.shape[:-1] + values.shape[1:])


def _clamp_bound() -> float:
    """The safe-range clamp on the logit scale, logit(1 - _UniformClamp.EPS).

    Returns:
        float: About 36.7; copula-scale logits are clamped to +- this value, so
        no sample is infinite.
    """
    eps = _UniformClamp.EPS.value
    return math.log1p(-eps) - math.log(eps)


@functools.partial(jax.jit, static_argnames=("sample", "tree", "in_batched"))
def _map_members(
    sample: Callable[..., jax.Array],
    tree: Any,
    in_batched: tuple[bool, ...],
    leaves: tuple[Any, ...],
) -> jax.Array:
    """Run a sampler on each member of a batch of its arguments, one at a time.

    The batching rule of ``_each_member_alone``. ``lax.map`` gives each member
    its own slice of the batched leaves, and the other leaves whole, so the
    sampler sees the shapes of a call outside ``jax.vmap`` and its
    ``lax.cond`` branches stay branches, not selects. It is compiled
    once per sampler, argument structure and pattern of batched leaves.

    Args:
        sample: The sampler to call on each member. Static.
        tree: The structure of the sampler's arguments. Static.
        in_batched: Whether each leaf carries the leading batch axis. Static.
        leaves: The leaves of the sampler's arguments.

    Returns:
        jax.Array: The (B, ...) samples, one slice per member.

    Example:
        >>> import jax.numpy as jnp
        >>> leaves = (jnp.array([1.0, 2.0]), jnp.array([1.0, 10.0]))
        >>> tree = jax.tree.structure(leaves)
        >>> _map_members(jnp.multiply, tree, (False, True), leaves).tolist()
        [[1.0, 2.0], [10.0, 20.0]]
    """

    def member(moving: list[jax.Array]) -> jax.Array:
        remaining = iter(moving)
        merged = [
            next(remaining) if is_batched else leaf
            for leaf, is_batched in zip(leaves, in_batched, strict=True)
        ]
        return sample(*jax.tree.unflatten(tree, merged))

    mapped = [
        leaf for leaf, is_batched in zip(leaves, in_batched, strict=True) if is_batched
    ]
    return lax.map(member, mapped)


def _each_member_alone(sampler: Callable[..., jax.Array]) -> Callable[..., jax.Array]:
    """Make ``jax.vmap`` of a sampler run each batch member through it alone.

    The rule is there for speed. Under a plain ``jax.vmap`` a ``lax.cond``
    whose predicate depends on the batch becomes a select, which runs both
    branches on every tile. The inverse beta and the t quantile each take two
    branches only where some point needs them: BGRAT, where one shape
    parameter is large and the other small, and the bisection fallback, where
    the Halley steps leave a point unconverged. Measured at B = 8, 10,000
    draws and d = 20, a plain ``jax.vmap`` of ``copula_rvs`` took about 16
    times as long as the mapped one for the empirical beta family and about 27
    times as long for the Student-t, and compiled about 10 times slower.

    The bits don't need the rule: plain ``jax.vmap`` gives each member exactly
    the samples it gets alone, for every sampler and both families. The rule
    still guards them: XLA compiles a kernel for the static shapes it is
    given, and plain ``jax.vmap`` turns the inverse beta's tile of
    ``_Blocks.SPECIAL_FUNCTION`` points into a (B, SPECIAL_FUNCTION) block, so
    if XLA's code for that block ever rounded last bits differently, the
    mapped members would still match.

    The returned sampler has its own batching rule (``jax.custom_batching``),
    ``_map_members``: ``lax.map`` over the batch, each member going through the
    sampler with the shapes it has alone, so every ``lax.cond`` stays a branch
    and a batched result is bit for bit the member's own on one backend, at
    the cost of the members running one after another. The rule maps the
    returned sampler, not the bare one, so a nested ``jax.vmap`` is treated
    the same way at every level. Whatever is batched is mapped: the seed, the
    HDR coordinates, or the leaves of a batch of models or scenarios. A call
    outside ``jax.vmap`` runs the sampler as it is.

    Derivatives are the bare sampler's: ``custom_vmap`` has no reverse mode, so
    a ``jax.custom_jvp`` rule differentiates the sampler without the batching
    rule. Samples drawn inside a derivative are equal to the plain call's
    within rounding only, not bit for bit, batched or not: the derivative
    compiles its own program, and a batch inside it is a plain ``jax.vmap``.
    Measured with ``jax.jvp`` through a marginal's coefficients (d = 3, 2,000
    draws), a single unbatched call moved about half the empirical beta
    samples and a third of the Student-t ones, each within 12 ulps of its
    column's largest magnitude.

    The rules are given the arguments' leaves, not the arguments:
    ``custom_vmap`` rebuilds what it is given with booleans for leaves, which a
    marginal's parameter checks would reject.

    Args:
        sampler: A function of pytrees that returns the samples as one array.

    Returns:
        Callable[..., jax.Array]: The sampler, with the batching rule.

    Example:
        >>> import jax.numpy as jnp
        >>> @_each_member_alone
        ... def scaled(values, factor):
        ...     return values * factor
        >>> jax.vmap(scaled, in_axes=(None, 0))(
        ...     jnp.array([1.0, 2.0]), jnp.array([1.0, 10.0])
        ... ).tolist()
        [[1.0, 2.0], [10.0, 20.0]]
        >>> jax.grad(lambda factor: scaled(jnp.array([1.0, 2.0]), factor).sum())(3.0)
        Array(3., dtype=float64, weak_type=True)
    """

    @functools.wraps(sampler)
    def sample(*args: Any) -> jax.Array:
        leaves, tree = jax.tree.flatten(args)

        def bare(*own: Any) -> jax.Array:
            return sampler(*jax.tree.unflatten(tree, own))

        @jax.custom_batching.custom_vmap
        def alone(*own: Any) -> jax.Array:
            return bare(*own)

        @alone.def_vmap
        def each_member(
            axis_size: int, in_batched: Sequence[bool], *own: Any
        ) -> tuple[jax.Array, bool]:
            del axis_size
            return _map_members(sample, tree, tuple(in_batched), own), True

        @jax.custom_jvp
        def differentiable(*own: Any) -> jax.Array:
            return alone(*own)

        differentiable.defjvp(
            lambda primals, tangents: jax.jvp(bare, primals, tangents)
        )
        return differentiable(*leaves)

    return sample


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


@_each_member_alone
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
    return model._marginal_values(_sample_logits(model, rv_params))


@_each_member_alone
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


def _support_ends(marginals: Sequence[MetalogBase]) -> tuple[jax.Array, jax.Array]:
    """Return the ends of each marginal's support on the value scale.

    Args:
        marginals: The d marginals.

    Returns:
        tuple[jax.Array, jax.Array]: The (d,) float64 lower and upper ends, -inf
        and +inf where the support has no end on that side.

    Example:
        >>> import jax.numpy as jnp
        >>> from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
        >>> from metalog_jax.base import MetalogParameters
        >>> from metalog_jax.metalog import Metalog
        >>> params = MetalogParameters(
        ...     boundedness=MetalogBoundedness.STRICTLY_LOWER_BOUND,
        ...     method=MetalogFitMethod.OLS,
        ...     num_terms=2, lower_bound=0.0, upper_bound=0.0
        ... )
        >>> positive = Metalog(metalog_params=params, a=jnp.array([0.0, 1.0]))
        >>> [end.tolist() for end in _support_ends([positive])]
        [[0.0], [inf]]
    """
    lower = [
        m.lower_bound if m.boundedness in _HAS_LOWER_END else -jnp.inf
        for m in marginals
    ]
    upper = [
        m.upper_bound if m.boundedness in _HAS_UPPER_END else jnp.inf for m in marginals
    ]
    return (
        jnp.asarray(lower, dtype=jnp.float64),
        jnp.asarray(upper, dtype=jnp.float64),
    )


def _has_condition_shape(
    shape: tuple[int, ...], dim: int, num_fits: int | None
) -> bool:
    """Return whether a condition array's shape is one ``condition`` takes.

    Args:
        shape: The array's shape.
        dim: The model's ``dim``, d.
        num_fits: The number of fits B of a batched model, or None for one
            model.

    Returns:
        bool: True for (d,), and for (K, d) on one model or (B, d) on a
        batched model.

    Example:
        >>> _has_condition_shape((4, 2), 2, None), _has_condition_shape((4, 2), 2, 3)
        (True, False)
    """
    if len(shape) not in _CONDITION_NDIMS or shape[-1] != dim:
        return False
    return num_fits is None or len(shape) == 1 or shape[0] == num_fits


def _condition_shapes(dim: int, num_fits: int | None) -> str:
    """Return the shapes ``condition`` takes, as its shape errors name them.

    Args:
        dim: The model's ``dim``, d.
        num_fits: The number of fits B of a batched model, or None for one
            model.

    Returns:
        str: "(d,) or (K, d)" for one model; for a batched model, (d,) shared
        by every fit or (B, d), one row per fit.

    Example:
        >>> _condition_shapes(2, None)
        '(2,) or (K, 2)'
        >>> _condition_shapes(2, 3)
        '(2,), one condition for every fit, or (3, 2), one per fit of the batched model'
    """
    if num_fits is None:
        return f"({dim},) or (K, {dim})"
    return (
        f"({dim},), one condition for every fit, or ({num_fits}, {dim}), one per "
        "fit of the batched model"
    )


def _condition_arrays(
    dim: int,
    modes: ArrayLike,
    lower: ArrayLike,
    upper: ArrayLike,
    *,
    num_fits: int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return a condition's arrays, after checking their dtype and shapes.

    The checks are static, so they raise ``ValueError`` on a direct call and
    while the call is traced alike.

    Args:
        dim: The model's ``dim``, d.
        modes: The ``ConditionMode`` values, as a list, a NumPy or a JAX array.
        lower: The ``EQUAL`` values and ``INTERVAL`` lower ends.
        upper: The ``INTERVAL`` upper ends.
        num_fits: The number of fits B of a batched model, whose arrays are
            (d,) or (B, d); None, the default, for one model, whose arrays are
            (d,) or (K, d).

    Returns:
        tuple[jax.Array, jax.Array, jax.Array]: ``modes`` as an integer array,
        and ``lower`` and ``upper`` as float64 arrays, each of shape (d,), or
        (K, d) or (B, d).

    Raises:
        ValueError: If ``modes`` isn't integer, an array's shape isn't one of
            those, or the three shapes differ.

    Example:
        >>> modes, lower, upper = _condition_arrays(2, [0, 1], [0.0, 1.5], [0, 0])
        >>> modes.tolist(), lower.dtype, upper.shape
        ([0, 1], dtype('float64'), (2,))
    """
    modes = jnp.asarray(modes)
    if not jnp.issubdtype(modes.dtype, jnp.integer):
        raise ValueError(f"modes must hold ConditionMode integers, got {modes.dtype}")
    arrays = {
        "modes": modes,
        "lower": jnp.asarray(lower, dtype=jnp.float64),
        "upper": jnp.asarray(upper, dtype=jnp.float64),
    }
    for name, array in arrays.items():
        if not _has_condition_shape(array.shape, dim, num_fits):
            raise ValueError(
                f"{name} must have shape {_condition_shapes(dim, num_fits)}, "
                f"got {array.shape}"
            )
    shapes = {array.shape for array in arrays.values()}
    if len(shapes) != 1:
        raise ValueError(f"modes, lower and upper must share one shape, got {shapes}")
    return arrays["modes"], arrays["lower"], arrays["upper"]


def _assert_columns(ok: jax.Array, message: str, *columns: jax.Array) -> None:
    """Check that ``ok`` holds everywhere, naming the first variable that fails.

    The message gets the failing variable's index, then each of ``columns`` at
    that entry, so it holds scalars only, never an array: two failures of one
    check give the same message apart from those numbers.

    Args:
        ok: The (..., d) booleans that must all be true.
        message: The message, with a ``{}`` for the variable index and one for
            each column.
        *columns: Arrays that broadcast to the shape of ``ok``.

    Raises:
        ValueError: On a direct call, if any entry of ``ok`` is false.
        checkify.JaxRuntimeError: Under ``jax.vmap``, for the same values.

    Example:
        >>> import jax.numpy as jnp
        >>> values = jnp.array([1.0, -2.0, 3.0])
        >>> _assert_columns(values > 0, "variable {} is {}", values)
        Traceback (most recent call last):
            ...
        ValueError: variable 1 is -2.0
    """  # noqa: DOC502 -- assert_condition raises these on the caller's behalf
    flat = ok.reshape(-1)
    first = jnp.argmin(flat)
    values = [jnp.broadcast_to(c, ok.shape).reshape(-1)[first] for c in columns]
    assert_condition(
        jnp.all(flat), message, first % ok.shape[-1], *values, error=ValueError
    )


def _validate_condition(
    marginals: Sequence[MetalogBase],
    modes: jax.Array,
    lower: jax.Array,
    upper: jax.Array,
) -> None:
    """Check a condition against the rules every family shares.

    These are the condition checks that don't depend on the family;
    ``condition`` and ``loads`` both call this function, so a bad call and a
    hand-edited file fail alike. Every mode must be ``FREE``, ``EQUAL`` or
    ``INTERVAL``. An ``EQUAL`` value must lie strictly inside its marginal's
    support, compared with the marginal's bounds on the value scale: a value on
    a bound fails the same check, with the same message, as a value past it on
    that side. An ``INTERVAL`` (lower, upper] needs lower < upper and must
    overlap the support, so a bound of the support is a valid end, and an
    interval ending on the lower bound, or starting on the upper one, is
    rejected. NaN fails every check it enters. Entries a mode ignores aren't
    checked. The checks go through ``assert_condition``.

    Args:
        marginals: The model's d marginals.
        modes: The (d,) or (K, d) integer modes.
        lower: The (d,) or (K, d) float64 values and lower ends.
        upper: The (d,) or (K, d) float64 upper ends.

    Raises:
        ValueError: On a direct call, if a check fails, naming the variable.
        checkify.JaxRuntimeError: Under ``jax.vmap``, for the same values.

    Example:
        >>> import jax.numpy as jnp
        >>> from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
        >>> from metalog_jax.base import MetalogParameters
        >>> from metalog_jax.metalog import Metalog
        >>> params = MetalogParameters(
        ...     boundedness=MetalogBoundedness.STRICTLY_LOWER_BOUND,
        ...     method=MetalogFitMethod.OLS,
        ...     num_terms=2, lower_bound=0.0, upper_bound=0.0
        ... )
        >>> positive = Metalog(metalog_params=params, a=jnp.array([0.0, 1.0]))
        >>> modes = jnp.array([ConditionMode.EQUAL])
        >>> upper = jnp.zeros(1)
        >>> _validate_condition([positive], modes, jnp.array([0.5]), upper)
        >>> _validate_condition([positive], modes, jnp.array([0.0]), upper)
        Traceback (most recent call last):
            ...
        ValueError: variable 0 is EQUAL to 0.0, which must lie above its ...
    """  # noqa: DOC502 -- assert_condition raises these on the caller's behalf
    low_end, high_end = _support_ends(marginals)
    known = functools.reduce(jnp.logical_or, [modes == mode for mode in ConditionMode])
    _assert_columns(known, _UNKNOWN_MODE, modes)
    equal = modes == ConditionMode.EQUAL
    _assert_columns(~equal | (lower > low_end), _EQUAL_AT_LOW_END, lower, low_end)
    _assert_columns(~equal | (lower < high_end), _EQUAL_AT_HIGH_END, lower, high_end)
    interval = modes == ConditionMode.INTERVAL
    _assert_columns(~interval | (lower < upper), _EMPTY_INTERVAL, lower, upper)
    overlaps = (lower < high_end) & (upper > low_end)
    _assert_columns(
        ~interval | overlaps, _INTERVAL_OFF_SUPPORT, lower, upper, low_end, high_end
    )


def _condition_one(
    model: "MetalogCopula", modes: jax.Array, lower: jax.Array, upper: jax.Array
) -> "ConditionalMetalogCopula":
    """Check one (d,) condition on one model, then build its scenario.

    These are the steps of ``condition`` on one model, in its order: the
    marginals' fits, the rules every family shares, then the family's hook.
    ``_condition_fits`` runs them on each fit of a batched model.

    Args:
        model: One model, every leaf unbatched.
        modes: The (d,) integer ``ConditionMode`` values.
        lower: The (d,) float64 ``EQUAL`` values and ``INTERVAL`` lower ends.
        upper: The (d,) float64 ``INTERVAL`` upper ends.

    Returns:
        ConditionalMetalogCopula: The family's scenario.

    Raises:
        ValueError: On a direct call, if a check fails.
        checkify.JaxRuntimeError: Under a transform, for the same values, or
            if a marginal's fit is infeasible.
        NotFittedError: If a marginal has no coefficients.
    """  # noqa: DOC502 -- the checks and the family's hook raise these
    model._assert_marginals_fitted()
    _validate_condition(model.marginals, modes, lower, upper)
    return model._condition_single(modes, lower, upper)


# condition on a batched model of B fits, on a direct call: _condition_one on
# each fit side by side, with (B, d) arrays, each fit's checks functionalized
# where they run. It is jitted here, once, so new condition values never
# compile anew; a failed check comes back as an error that condition turns into
# the failing fit's own error.
_condition_fits = jax.jit(jax.vmap(checkify.checkify(_condition_one)))


def _condition_row(
    arguments: tuple["MetalogCopula", jax.Array, jax.Array, jax.Array],
) -> "ConditionalMetalogCopula":
    """Run ``_condition_one`` on one fit's arguments, packed for ``lax.map``.

    Args:
        arguments: One fit, and its (d,) modes, lower and upper.

    Returns:
        ConditionalMetalogCopula: The fit's scenario.
    """
    return _condition_one(*arguments)


_checked_condition_row = checkify.checkify(_condition_row)


def _condition_fits_in_turn(
    model: "MetalogCopula", modes: jax.Array, lower: jax.Array, upper: jax.Array
) -> "ConditionalMetalogCopula":
    """Condition each fit of a batched model inside a transform, in turn.

    ``checkify`` can't functionalize a ``jax.vmap`` of a ``lax.while_loop``,
    and the Student-t quantile is such a loop, so a traced batch isn't
    vmapped: ``lax.map`` conditions one fit after another. A traced (K, d)
    batch of conditions on one model comes here too, the model repeated K times
    by ``_repeat_model``. Each fit's checks are functionalized where they run,
    and one check after the map fails if any fit's did, so the caller's
    ``checkify.checkify`` gets one error for the batch and no scenario is used
    without it.

    Args:
        model: The batched model, every leaf with a leading B axis.
        modes: The (B, d) integer modes, row b for fit b.
        lower: The (B, d) float64 values and lower ends.
        upper: The (B, d) float64 upper ends.

    Returns:
        ConditionalMetalogCopula: The scenario, every leaf with a leading B
        axis.

    Raises:
        checkify.JaxRuntimeError: Through the caller's ``checkify.checkify``,
            if any fit's condition fails a check.
    """  # noqa: DOC502 -- check_error raises it once the caller functionalizes it
    error, scenario = lax.map(_checked_condition_row, (model, modes, lower, upper))
    checkify.check_error(error)
    return scenario


def _condition_each_fit_alone(
    model: "MetalogCopula", modes: jax.Array, lower: jax.Array, upper: jax.Array
) -> None:
    """Condition each fit of a batched model alone, in order, for its error.

    ``condition`` calls this once ``_condition_fits`` has failed, so the first
    fit whose (d,) row fails raises the error that fit's ``condition`` gives
    alone, of the same type and with the same message.

    Args:
        model: The batched model, every leaf with a leading B axis.
        modes: The (B, d) integer modes, row b for fit b.
        lower: The (B, d) float64 values and lower ends.
        upper: The (B, d) float64 upper ends.

    Raises:
        ValueError: If a fit's condition fails a check, as that fit alone.
        checkify.JaxRuntimeError: If a fit's marginal is infeasible, as that
            fit alone.
        NotFittedError: If a marginal has no coefficients.
    """  # noqa: DOC502 -- each fit's condition raises these
    for b in range(modes.shape[0]):
        fit = jax.tree.map(operator.itemgetter(b), model)
        fit.condition(modes[b], lower[b], upper[b])


def _condition_each_row_alone(
    model: "MetalogCopula", modes: jax.Array, lower: jax.Array, upper: jax.Array
) -> None:
    """Condition one model on each row of a (K, d) batch alone, in order.

    ``condition`` calls this once a direct (K, d) batch has failed a check, so
    the first row that fails raises the error that row's ``condition`` gives
    alone, of the same type and with the same message.

    Args:
        model: One model, every leaf unbatched.
        modes: The (K, d) integer modes.
        lower: The (K, d) float64 values and lower ends.
        upper: The (K, d) float64 upper ends.

    Raises:
        ValueError: If a row fails a check, as that row alone.
    """  # noqa: DOC502 -- each row's condition raises it
    for k in range(modes.shape[0]):
        model.condition(modes[k], lower[k], upper[k])


def _repeat_model(model: "MetalogCopula", count: int) -> "MetalogCopula":
    """Return one model repeated as a batch of ``count`` identical fits.

    A traced (K, d) batch of conditions on one model goes through
    ``_condition_fits_in_turn`` with the model repeated K times, so the
    scenario's every leaf, the parent's included, carries the K axis, as the
    direct call's ``jax.vmap`` gives it.

    Args:
        model: One model, every leaf unbatched.
        count: The batch size.

    Returns:
        MetalogCopula: The model, every leaf with a leading axis of ``count``.
    """
    return jax.tree.map(
        lambda leaf: jnp.broadcast_to(leaf, (count, *jnp.shape(leaf))), model
    )


def _is_traced(*trees: object) -> bool:
    """Return whether any leaf of the pytrees is a JAX tracer.

    Args:
        *trees: The pytrees to look through.

    Returns:
        bool: True inside ``jax.jit``, ``jax.vmap`` or another transform of a
        function that was given one of the leaves.

    Example:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> seen = []
        >>> _ = jax.jit(lambda x: seen.append(_is_traced(x)) or x)(0.0)
        >>> _is_traced(jnp.zeros(2)), seen
        (False, [True])
    """
    return any(isinstance(leaf, Tracer) for leaf in jax.tree.leaves(trees))


def _modes_repr(modes: object) -> str:
    """Return a scenario's modes as ``ConditionMode`` members, for its repr.

    Display only: the stored modes stay integers. A concrete integer array of
    valid modes shows as a list of members, nested for a batch of conditions.
    Anything else, such as a tracer inside ``jax.jit``, a ``ShapeDtypeStruct``
    or an invalid mode, shows as its own repr.

    Args:
        modes: The scenario's ``modes`` leaf.

    Returns:
        str: The members' list, or the leaf's own repr.

    Example:
        >>> import jax.numpy as jnp
        >>> _modes_repr(jnp.array([1, 0]))
        '[<ConditionMode.EQUAL: 1>, <ConditionMode.FREE: 0>]'
        >>> _modes_repr(jnp.array([7]))
        'Array([7], dtype=int64)'
    """
    if isinstance(modes, Tracer) or not isinstance(modes, (jax.Array, np.ndarray)):
        return repr(modes)
    values = np.asarray(modes)
    valid = [mode.value for mode in ConditionMode]
    if not np.issubdtype(values.dtype, np.integer) or not np.isin(values, valid).all():
        return repr(modes)
    return repr(np.vectorize(ConditionMode, otypes=[object])(values).tolist())


def _conditional_clamp(
    modes: jax.Array, lower_logit: jax.Array, upper_logit: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Return each variable's clamp on the copula-scale logit of a scenario.

    A ``FREE`` (or ``EQUAL``) variable keeps the safe-range clamp, +-L with
    L = logit(1 - ``_UniformClamp.EPS``). An ``INTERVAL`` variable's clamp
    widens to reach its interval, [min(-L, lower_logit), max(L, upper_logit)],
    capped at +-``_LogitScale.BOUND``, so a sample or quantile inside a tail
    interval beyond L isn't pulled out of it.

    Args:
        modes: The (d,) integer modes.
        lower_logit: The (d,) copula-scale logits of the interval lower ends.
        upper_logit: The (d,) copula-scale logits of the interval upper ends.

    Returns:
        tuple[jax.Array, jax.Array]: The (d,) lower and upper clamp bounds.

    Example:
        >>> import jax.numpy as jnp
        >>> modes = jnp.array([ConditionMode.FREE, ConditionMode.INTERVAL])
        >>> low, high = _conditional_clamp(
        ...     modes, jnp.array([0.0, 50.0]), jnp.array([0.0, jnp.inf])
        ... )
        >>> [round(v, 1) for v in low.tolist()], [round(v, 1) for v in high.tolist()]
        ([-36.7, -36.7], [36.7, 700.0])
    """
    clamp = _clamp_bound()
    cap = _LogitScale.BOUND.value
    interval = modes == ConditionMode.INTERVAL
    low = jnp.maximum(jnp.minimum(-clamp, lower_logit), -cap)
    high = jnp.minimum(jnp.maximum(clamp, upper_logit), cap)
    return jnp.where(interval, low, -clamp), jnp.where(interval, high, clamp)


def _quantile_range_ends(
    modes: jax.Array, lower_logit: jax.Array, upper_logit: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Return each variable's range ends on the copula-scale logit of a scenario.

    The ends are a free variable's quantile at probabilities 0 and 1 (FR-016):
    its clamp from ``_conditional_clamp``, narrowed to an ``INTERVAL``
    variable's interval, which is the bracket its quantile is solved in. A
    ``FREE`` variable's ends are +-logit(1 - ``_UniformClamp.EPS``), the values
    a Student-t scenario returned before the rule; an ``INTERVAL`` variable's
    are its interval's logits, capped at +-``_LogitScale.BOUND``.

    Args:
        modes: The (d,) integer modes.
        lower_logit: The (d,) copula-scale logits of the interval lower ends.
        upper_logit: The (d,) copula-scale logits of the interval upper ends.

    Returns:
        tuple[jax.Array, jax.Array]: The (d,) lower and upper range ends.

    Example:
        >>> import jax.numpy as jnp
        >>> modes = jnp.array([ConditionMode.FREE, ConditionMode.INTERVAL])
        >>> low, high = _quantile_range_ends(
        ...     modes, jnp.array([0.0, -2.0]), jnp.array([0.0, jnp.inf])
        ... )
        >>> [round(v, 1) for v in low.tolist()], [round(v, 1) for v in high.tolist()]
        ([-36.7, -2.0], [36.7, 700.0])
    """
    low, high = _conditional_clamp(modes, lower_logit, upper_logit)
    interval = modes == ConditionMode.INTERVAL
    return (
        jnp.maximum(jnp.where(interval, lower_logit, -jnp.inf), low),
        jnp.minimum(jnp.where(interval, upper_logit, jnp.inf), high),
    )


def _quantile_range_rule(
    p: jax.Array, t: jax.Array, ends: tuple[jax.Array, jax.Array]
) -> jax.Array:
    """Give quantile logits FR-016's values at probabilities outside (0, 1).

    Args:
        p: The (T, d) probabilities, any float.
        t: The (T, d) quantile logits at p clipped into [0, 1].
        ends: The (d,) lower and upper range ends, from
            ``_quantile_range_ends``.

    Returns:
        jax.Array: t inside (0, 1); the lower end where p is 0 and the upper
        end where p is 1; NaN where p is below 0, above 1 or NaN.

    Example:
        >>> import jax.numpy as jnp
        >>> p = jnp.array([[-0.5], [0.0], [0.5], [1.0], [2.0], [jnp.nan]])
        >>> ends = (jnp.array([-3.0]), jnp.array([3.0]))
        >>> _quantile_range_rule(p, jnp.full((6, 1), 0.25), ends).ravel().tolist()
        [nan, -3.0, 0.25, 3.0, nan, nan]
    """
    low, high = ends
    t = jnp.where(p == 0.0, low, jnp.where(p == 1.0, high, t))
    return jnp.where((p >= 0.0) & (p <= 1.0), t, jnp.nan)


@_each_member_alone
@jax.jit
def _conditional_sample_values(
    scenario: "ConditionalMetalogCopula", rv_params: MetalogRandomVariableParameters
) -> jax.Array:
    """Return a scenario's clamped sample logits mapped through each marginal.

    Args:
        scenario: The conditioned scenario.
        rv_params: The sampling parameters.

    Returns:
        jax.Array: The (size, d) samples, ``EQUAL`` columns repeating the value.
    """
    low, high = scenario._clamp_bounds()
    t = jnp.clip(scenario._conditional_sample_logits(rv_params), low, high)
    return scenario._with_equal_values(scenario.parent._marginal_values(t))


def _check_format(
    name: object,
    version: object,
    *,
    expected_name: str = _FORMAT_NAME,
    newest_version: int = _FORMAT_VERSION,
) -> None:
    """Check a saved file's format name and version.

    Args:
        name: The file's ``format``.
        version: The file's ``format_version``.
        expected_name: The format the reader expects: a joint model's
            ``_FORMAT_NAME`` by default, or ``_CONDITIONAL_FORMAT_NAME``.
        newest_version: The newest version of that format the reader supports.

    Raises:
        ValueError: If the name isn't ``expected_name``, or the version isn't
            an integer from 1 to ``newest_version``.

    Example:
        >>> _check_format("metalog_jax.copula", 1)
        >>> _check_format("metalog_jax.copula", 1, expected_name="other")
        Traceback (most recent call last):
            ...
        ValueError: format must be 'other', got 'metalog_jax.copula'
    """
    if name != expected_name:
        raise ValueError(f"format must be {expected_name!r}, got {name!r}")
    if not (_is_whole(version) and 1 <= version <= newest_version):
        raise ValueError(
            f"format_version must be an integer from 1 to {newest_version}, "
            f"got {version!r}; a newer version needs a newer metalog_jax"
        )


def _load_family(
    family_value: object, estimator_value: object, base: type["MetalogCopula"]
) -> type["MetalogCopula"]:
    """Return the saved family's model class, after checking its estimator.

    The class is found in ``_FAMILY_LOADERS``, and its module is imported here,
    on first use, so ``metalog_jax.copula.base`` imports no family module.

    Args:
        family_value: The file's ``family``, a ``CopulaFamily`` value.
        estimator_value: The file's ``estimator``, a ``DependenceEstimator``
            value.
        base: The class ``loads`` was called on; the family's class must be it
            or a subclass of it.

    Returns:
        type[MetalogCopula]: The family's model class.

    Raises:
        ValueError: If either value isn't a JSON integer, or isn't one of its
            enum's values, the estimator isn't the family's, or the family's
            class isn't a subclass of ``base``.
        NotImplementedError: If the family has no loader yet.
    """
    family = CopulaFamily.from_value(_saved_whole("family", family_value))
    estimator = DependenceEstimator.from_value(
        _saved_whole("estimator", estimator_value)
    )
    loader = _FAMILY_LOADERS.get(family)
    if loader is None:
        raise NotImplementedError(f"loads doesn't read {family.name} models yet")
    if estimator != loader.estimator:
        raise ValueError(
            f"A {family.name} model needs the estimator {loader.estimator.name}, "
            f"got {estimator.name}"
        )
    model_class = getattr(importlib.import_module(loader.module), loader.name)
    if not issubclass(model_class, base):
        raise ValueError(
            f"The file holds a {model_class.__name__}, which {base.__name__}.loads "
            "can't return; load it with MetalogCopula.loads"
        )
    return model_class


def _load_variable_ids(saved: object) -> jax.Array:
    """Parse a file's variable IDs and check them as ``fit_copula`` does.

    The IDs are whole numbers, at least ``_MIN_DIM`` of them, one per marginal
    (the caller compares the marginals with their count), distinct and from 0
    to ``_StreamIds.MAX``, the stream range (FR-012b, FR-013).

    Args:
        saved: The file's ``variable_ids``.

    Returns:
        jax.Array: The (d,) int64 IDs.

    Raises:
        ValueError: If ``saved`` isn't a list of integers, holds fewer than
            ``_MIN_DIM``, or the IDs fail ``_validate_stream_ids``, with the
            fit's message.
    """
    if not isinstance(saved, list) or not all(_is_whole(i) for i in saved):
        raise ValueError(f"variable_ids must be a list of integers, got {saved!r}")
    if len(saved) < _MIN_DIM:
        raise ValueError(
            f"variable_ids must hold at least {_MIN_DIM} IDs, one per marginal, "
            f"got {saved!r}"
        )
    ids = jnp.asarray(saved, dtype=jnp.int64)
    _validate_stream_ids(ids)
    return ids


def _marginal_json(marginal: MetalogBase) -> dict:
    """Return one marginal's saved entry: its type tag and its own JSON.

    Args:
        marginal: A fitted ``Metalog`` or ``SPTMetalog``.

    Returns:
        dict: ``{"type": class name, "model": json.loads(marginal.dumps())}``.

    Raises:
        ValueError: If the marginal's class isn't one ``loads`` can rebuild.
    """
    name = type(marginal).__name__
    if _MARGINAL_TYPES.get(name) is not type(marginal):
        raise ValueError(
            f"dumps saves only {list(_MARGINAL_TYPES)} marginals, got {name}"
        )
    return {"type": name, "model": json.loads(marginal.dumps())}


def _load_marginal(index: int, entry: object) -> MetalogBase:
    """Rebuild one saved marginal, every field checked but not yet certified.

    The model is rebuilt as ``Metalog.loads`` or ``SPTMetalog.loads`` rebuilds
    one, as its type tag says, with every check of that ``loads`` but the
    certificate: the loaders certify the marginals in ``_certify_marginals``,
    once every other check of the file has passed (FR-012a). A ``ValueError``
    of the model's fields passes through as it is.

    Args:
        index: The marginal's position, for the messages.
        entry: The saved ``{"type", "model"}`` entry.

    Returns:
        MetalogBase: The marginal, not certified.

    Raises:
        ValueError: If the entry's keys, its type tag or its model's keys are
            wrong, or a field of the model fails its check.
    """
    where = f"marginals[{index}]"
    entry = _check_json_keys(where, entry, _MARGINAL_ENTRY_KEYS)
    type_name = entry["type"]
    if not isinstance(type_name, str) or type_name not in _MARGINAL_TYPES:
        raise ValueError(
            f"{where} type must be one of {list(_MARGINAL_TYPES)}, got {type_name!r}"
        )
    model = _check_json_keys(f"{where} model", entry["model"], _MARGINAL_MODEL_KEYS)
    return _MARGINAL_TYPES[type_name]._from_saved(model)


def _certify_marginals(marginals: Sequence[MetalogBase]) -> None:
    """Certify each loaded marginal, as ``fit_copula`` certifies a supplied one.

    The loaders call this last, after every other check of the file, so the
    infeasibility error is raised only for a file that passes them all
    (FR-012a). The first marginal the certificate rejects raises, its
    position in the message.

    Args:
        marginals: The model's marginals, in column order.

    Raises:
        checkify.JaxRuntimeError: If a marginal fails its certificate, with
            ``marginal {i}:`` before CERTIFICATE_FAILED_MESSAGE.
    """
    for index, marginal in enumerate(marginals):
        try:
            marginal.assert_certified()
        except checkify.JaxRuntimeError as exc:
            raise checkify.JaxRuntimeError(f"marginal {index}: {exc}") from exc


def _bounds_json(
    where: str, values: jax.Array, ignored: jax.Array, infinity: float
) -> list[float | None]:
    """Return a scenario's bounds as ``dumps`` writes them.

    A finite bound is written as given, never clipped. The bound's own
    infinity (-inf for ``lower``, +inf for ``upper``) is written as ``null``,
    and so is any other non-finite entry a mode ignores, NaN included: JSON
    has no token for it, and the scenario never reads it, so the reloaded
    scenario, whose entry is that infinity, gives the same outputs.

    Args:
        where: ``"lower"`` or ``"upper"``, for the message.
        values: The (d,) bounds.
        ignored: The (d,) booleans: True where the mode ignores the entry.
        infinity: The infinity ``null`` stands for: -inf or +inf.

    Returns:
        list[float | None]: The d entries, ``None`` for ``null``.

    Raises:
        ValueError: If an entry a mode reads is NaN or the other infinity,
            which ``condition`` never accepts.

    Example:
        >>> import jax.numpy as jnp
        >>> values = jnp.array([1.5, jnp.inf, jnp.nan])
        >>> _bounds_json("upper", values, jnp.array([False, False, True]), jnp.inf)
        [1.5, None, None]
    """
    saved: list[float | None] = []
    for index, (value, skip) in enumerate(
        zip(np.asarray(values).tolist(), np.asarray(ignored).tolist(), strict=True)
    ):
        if math.isfinite(value):
            saved.append(value)
        elif value == infinity or skip:
            saved.append(None)
        else:
            raise ValueError(
                f"{where}[{index}] is {value}, which a file can't hold for a "
                "mode that reads it"
            )
    return saved


def _load_conditions(
    payload: dict,
) -> tuple[list[int], list[float], list[float]]:
    """Parse a saved scenario's modes and bounds, ``null`` as an infinity.

    Only the JSON types are checked here; the shapes and the values go through
    the checks ``condition`` runs.

    Args:
        payload: The parsed scenario, its keys already checked.

    Returns:
        tuple[list[int], list[float], list[float]]: The modes, and the lower
        and upper bounds, ``null`` read as -inf in ``lower`` and +inf in
        ``upper``.

    Raises:
        ValueError: If ``modes`` isn't a list of integers, or a bound list
            isn't a list of numbers and nulls.

    Example:
        >>> saved = {"modes": [2, 0], "lower": [1, None], "upper": [None, None]}
        >>> _load_conditions(saved)
        ([2, 0], [1.0, -inf], [inf, inf])
    """
    modes = payload["modes"]
    if not isinstance(modes, list) or not all(_is_whole(m) for m in modes):
        raise ValueError(f"modes must be a list of integers, got {modes!r}")
    lower = _load_bounds("lower", payload["lower"], -math.inf)
    upper = _load_bounds("upper", payload["upper"], math.inf)
    return modes, lower, upper


def _load_bounds(where: str, saved: object, infinity: float) -> list[float]:
    """Parse one saved bound list, ``null`` as the given infinity.

    A scenario's bounds are the one place a saved file may hold ``null`` for a
    number: an open end, or an entry its mode doesn't read, as ``dumps``
    writes them (FR-013a). Every number is finite, as in every other field: a
    NaN or infinity token is refused, and so is an integer too large for a
    float.

    Args:
        where: ``"lower"`` or ``"upper"``, for the message.
        saved: The file's list.
        infinity: The infinity ``null`` stands for: -inf or +inf.

    Returns:
        list[float]: The bounds.

    Raises:
        ValueError: If ``saved`` isn't a list of finite numbers and nulls.

    Example:
        >>> _load_bounds("upper", [1, None], float("inf"))
        [1.0, inf]
        >>> _load_bounds("upper", [float("nan"), None], float("inf"))
        Traceback (most recent call last):
            ...
        ValueError: upper must be a list of numbers and nulls, each number finite, ...
    """
    if isinstance(saved, list):
        bounds = [infinity if value is None else _finite_real(value) for value in saved]
        finite = [bound for bound in bounds if bound is not None]
        if len(finite) == len(saved):
            return finite
    raise ValueError(
        f"{where} must be a list of numbers and nulls, each number finite, "
        f"got {saved!r}"
    )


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
    and in the stream range) are checked where they enter, by ``fit_copula`` and
    ``loads`` through ``_validate_stream_ids``, so pytree transforms can rebuild
    the model with traced, placeholder or None leaves.

    The evaluators and samplers live here, on the logit scale. A family
    supplies three kernels: ``_copula_logpdf_logits`` and
    ``_copula_cdf_logits``, each mapping one (T, d) tile of logits to (T,)
    results, and ``_copula_sample_logits``, mapping the sampling parameters to
    (size, d) logits. The evaluators take (..., d) points and return (...); the
    samplers return (size, d). A new shape of the points or a new ``size`` may
    compile anew, and so may a new type of ``prng_params`` or a new number of
    seeds under ``jax.vmap``. New values, seeds, HDR coordinates and IDs
    compile nothing, and neither does a model fitted at a new row count in a
    power-of-two band already seen (stated in full in
    ``metalog_jax.copula.fit``).

    Sampling streams. ``rvs`` and ``copula_rvs`` take
    ``JaxUniformDistributionParameters`` or ``HDRPRNGParameters``:

    - HDR: variable j draws the stream whose ``variable`` coordinate is
      ``variable_ids[j]``, and draw i uses trial ``trial + i``; the entity,
      time and agent are as given, and the ``variable`` given is ignored.
    - jax.random: variable j draws from the key
      ``fold_in(PRNGKey(seed), variable_ids[j])``.
    - Identical uniforms give identical samples with either PRNG.
    - Adding a variable, or reordering the variables, changes no other
      variable's stream. Whether the samples change is the family's to say.
    - ``jax.vmap`` over the seed or the HDR coordinates, with ``size``
      static, gives each slice the samples of its own parameters alone. The
      slices are drawn one after another, not side by side.

    "Identical" is bit for bit, on one backend, platform and set of library
    versions.

    Derivatives. ``logpdf``, ``pdf`` and ``cdf`` can be differentiated in the
    values and in each marginal's coefficients ``a``, with ``jax.grad``,
    ``jax.jacfwd``, ``jax.jacrev`` and ``jax.hessian``:

    - Orders: first and second, the mixed second derivatives included, in the
      compositions of modes that ``MetalogBase.cdf`` lists. Higher orders
      aren't promised.
    - Modes: forward and reverse, with one exception: the Student-t joint
      ``cdf`` has forward mode only (see ``StudentTMetalogCopula.cdf``).
    - Where: at every coefficient vector ``MetalogBase.cdf`` allows for each
      marginal, fitted or not; under ``jax.jit``; for a batch of points; and
      for a batch of models under ``jax.vmap``. Under ``jax.jit`` a derivative
      in the coefficients needs ``checkify.checkify``, as every call on a
      traced model does (see the module docstring).
    - Where a value is outside its marginal's support, exactly on a bound or
      infinite, ``cdf`` is constant in it, and its derivatives in that value
      and in that marginal's coefficients are 0. On a bound this is the
      derivative from outside the support. The derivative of ``logpdf`` or
      ``pdf`` at such a point isn't promised, but asking for it doesn't raise.
    - At a point with a NaN value every derivative is NaN, those in the other
      values and marginals included, even where another value is outside its
      support.
    - Cost: a derivative runs d forward passes of the copula's kernel, one per
      variable, besides the value. A gradient in every marginal's coefficients
      runs the same d passes. The Student-t joint ``cdf`` differs here too.
    - Not promised: a derivative in a marginal's bound, and any derivative of
      the copula-scale functions (``copula_logpdf``, ``copula_pdf``,
      ``copula_cdf``).
    - Not promised either, but never silently wrong: a derivative in the
      copula's own parameters (the ranks, the correlation or the degrees of
      freedom). Forward mode gives the right value. Reverse mode raises JAX's
      ``ValueError`` for reverse-mode differentiation through a loop. A model
      caches constants computed from its parameters, so a function that moves
      a parameter must replace those too: each family's class says which.

    Attributes:
        marginals: The d fitted metalog marginals, one per variable, in column
            order. A list is stored as a tuple.
        dim: The number of variables d, at least 2. Static.
        family: The copula family. Static.
        estimator: How the dependence was estimated. Static.
        variable_ids: The (d,) int64 stable stream IDs, distinct and from 0
            to ``_StreamIds.MAX``: variable j's random stream is keyed by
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
        points of its tile.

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
        handle either. It must work point by point.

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
        the row stream), through ``_stream_uniforms`` and with no other source
        of randomness, so it serves jax.random and HDR parameters alike. It
        returns each sample's d logits. ``rvs`` and ``copula_rvs`` clamp them
        to +-logit(``_UniformClamp.EPS``) before they go any further, so the
        kernel needn't. Variable j's logit may depend on another column only as
        the family's documentation allows.

        Args:
            rv_params: The sampling parameters; ``size`` is static.

        Returns:
            jax.Array: The (size, d) logits of the copula samples.

        Raises:
            NotImplementedError: Always, in the base class.
        """
        raise NotImplementedError(f"{type(self).__name__} has no sampling kernel")

    def _check_condition_modes(self, modes: jax.Array) -> None:
        """Check a condition's modes against the family's own rule on them.

        A family that can't condition on some mode overrides this, and its
        ``_condition_single`` checks the same rule. ``ConditionalMetalogCopula
        .loads`` calls it with the other checks of a saved scenario, before
        the marginals are certified, since the rule reads the modes alone.
        The base class allows every mode.

        Args:
            modes: The (d,) integer ``ConditionMode`` values, each already
                known.
        """
        del modes  # The base class allows every mode

    def _condition_single(
        self, modes: jax.Array, lower: jax.Array, upper: jax.Array
    ) -> "ConditionalMetalogCopula":
        """Build the family's scenario for one condition.

        Every family overrides this hook. ``condition`` calls it, and
        ``ConditionalMetalogCopula.loads`` does too, once
        ``_validate_condition`` has passed, so the arrays have shape (d,) and
        meet the shared rules: known modes, ``EQUAL`` values strictly inside the
        support, and ``INTERVAL`` ends ordered and overlapping the support. The
        hook computes the family's cached leaves, runs the family's own checks
        through ``assert_condition`` with ``ValueError``, and returns its
        ``ConditionalMetalogCopula`` subclass with ``parent=self`` and the three
        arrays as given. It must be traceable: ``condition`` runs it under
        ``jax.vmap`` for a batch on a direct call, under ``lax.map`` of
        ``checkify.checkify`` for a batch inside a transform, and on each fit
        of a batched model under ``jax.jit`` of ``jax.vmap``, or ``lax.map``,
        of ``checkify.checkify``;
        callers run it under ``jax.jit`` and ``jax.eval_shape``, with ``modes``
        a traced leaf.

        Args:
            modes: The (d,) integer ``ConditionMode`` values.
            lower: The (d,) float64 ``EQUAL`` values and ``INTERVAL`` lower
                ends, as given.
            upper: The (d,) float64 ``INTERVAL`` upper ends, as given.

        Returns:
            ConditionalMetalogCopula: The family's scenario.

        Raises:
            NotImplementedError: Always, in the base class.
        """
        raise NotImplementedError(f"{type(self).__name__} can't be conditioned")

    # The parameters block of the saved file: each family overrides these two.

    def _parameters_json(self) -> dict:
        """Return the family's ``parameters`` block, as JSON-ready values.

        Every family overrides this hook, and ``dumps`` writes what it returns
        as the file's ``parameters``. It holds only Python ints, floats, bools,
        lists and dicts, with no NaN or infinity, and no tuning constant.
        ``dumps`` has already rejected a batched model, so the leaves are one
        model's.

        Returns:
            dict: The family's parameters block.

        Raises:
            NotImplementedError: Always, in the base class.
        """
        raise NotImplementedError(f"{type(self).__name__} has no parameters block")

    @classmethod
    def _from_parameters_json(
        cls,
        parameters: dict,
        *,
        marginals: tuple[MetalogBase, ...],
        variable_ids: jax.Array,
    ) -> "MetalogCopula":
        """Check a saved ``parameters`` block and build the family's model.

        Every family overrides this hook, and ``loads`` calls it on the family's
        class last, after it has checked the envelope. The hook checks the
        block's keys with ``_check_json_keys``, so a missing or unknown key
        raises ``ValueError``, then the block's values and shapes, and builds
        the model through the constructor the fit uses, so a hand-edited file
        fails as a bad fit would. A family with a row stream checks its
        ``row_stream_id`` with ``_validate_stream_ids(variable_ids,
        row_stream_id)``, which gives ``fit_copula``'s exact messages.

        Args:
            parameters: The file's ``parameters`` object, a dict whose keys are
                unchecked.
            marginals: The d marginals, rebuilt and re-certified.
            variable_ids: The (d,) int64 IDs, already checked to be distinct
                and in the stream range.

        Returns:
            MetalogCopula: The family's model.

        Raises:
            NotImplementedError: Always, in the base class.
        """
        raise NotImplementedError(f"{cls.__name__} has no parameters block")

    # The plumbing between values, logits and uniforms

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

        The check runs once per call, outside the query tiles. It is decided
        when the call is traced whenever it can be: a marginal whose leaves are
        concrete, as they are when a caller's ``jax.jit`` or ``jax.vmap``
        closes over the model, is checked there and then, so the call compiles
        with no check inside it and an infeasible fit raises the error of a
        direct call. A marginal whose leaves are traced, as they are when the
        model is an argument of the transform, is checked by its
        ``checkify.check``, which under ``jax.jit`` needs the caller's
        ``checkify.checkify``.

        Raises:
            NotFittedError: If a marginal has no coefficients.
            checkify.JaxRuntimeError: If a marginal's fit is infeasible.
        """  # noqa: DOC502 -- assert_fitted raises these on the caller's behalf
        with jax.ensure_compile_time_eval():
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

    def _marginal_values(self, t: jax.Array) -> jax.Array:
        """Return each marginal's quantile at its column's copula-scale logit.

        The way back from the copula to the values, the inverse of
        ``_marginal_logits``. The samplers and the conditional quantile clamp
        the logits before they get here.

        Args:
            t: The (T, d) logits.

        Returns:
            jax.Array: The (T, d) values, column j on variable j's scale.
        """
        return jnp.stack(
            [m._ppf_logit(t[:, j]) for j, m in enumerate(self.marginals)], axis=-1
        )

    def _joint_log_density_tile(self, x: jax.Array) -> jax.Array:
        """The joint log density of one tile of values.

        Args:
            x: The (T, d) values.

        Returns:
            jax.Array: The (T,) log densities, -inf outside the support;
            NaN, with NaN derivatives (``_nan_derivative``), where a value is NaN.
        """
        t = self._marginal_logits(x)
        safe = _safe_logits(t)
        log_marginals = sum(
            m._logpdf_logit(safe[:, j]) for j, m in enumerate(self.marginals)
        )
        log_copula = _differentiable_kernel(_copula_log_density_kernel, self, safe)
        reads = jnp.sum(_read_values(self, x), axis=-1)
        nan = _nan_derivative(jnp.any(jnp.isnan(x), axis=-1), reads)
        return _mask_log_density(log_copula + log_marginals, t) + nan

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
            jax.Array: The (T,) CDF values, in [0, 1]. Where a value is NaN,
            the derivatives are NaN (``_nan_derivative``).
        """
        cdf = _cdf_from_logits(
            self, self._marginal_logits(x), _differentiable_copula_cdf
        )
        reads = jnp.sum(_read_values(self, x), axis=-1)
        return cdf + _nan_derivative(jnp.any(jnp.isnan(x), axis=-1), reads)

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
        return _cdf_from_logits(self, _uniform_logits(u), _copula_cdf_kernel)

    # Public evaluators and samplers

    def logpdf(self, x: ArrayLike) -> jax.Array:
        """Return the joint log density at values x.

        Each value goes to the copula as its marginal's CDF logit, and the
        marginal log densities are added on the logit scale: log f(x) = log
        c(u) + sum_j log f_j(x_j). A point with any coordinate at or outside
        its marginal's support gives -inf, without raising. The result reads
        every coordinate, so a NaN coordinate makes it NaN, even where another
        coordinate alone would give -inf. No float query raises. The
        conversions and the kernel run through query tiles of ``_Blocks.QUERY``
        points, so working memory doesn't grow with the number of points. A new
        shape of x compiles anew. The class docstring says how it can be
        differentiated.

        Args:
            x: The (..., d) values, each column on its variable's scale.

        Returns:
            jax.Array: The (...) log densities: finite inside the support, -inf
            outside it, NaN exactly where a coordinate is NaN.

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

        Computed tile by tile, as ``logpdf`` is, so a NaN coordinate makes it
        NaN, even where another coordinate alone would give 0. A new shape of x
        compiles anew. The class docstring says how it can be differentiated.

        Args:
            x: The (..., d) values, each column on its variable's scale.

        Returns:
            jax.Array: The (...) densities, 0 outside the support, NaN exactly
            where a coordinate is NaN.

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
        CDF reads every coordinate, so a NaN coordinate makes it NaN, for every
        family, even where another coordinate is below its support and alone
        would make it 0. No float query raises. The conversions and the kernel
        run through query tiles of ``_Blocks.CDF_QUERY`` points. A new shape of
        x compiles anew. The class docstring says how it can be differentiated.

        Args:
            x: The (..., d) values, each column on its variable's scale.

        Returns:
            jax.Array: The (...) CDF values, in [0, 1]; NaN exactly where a
            coordinate is NaN.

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
        the u given. A point with a coordinate at or off the edges of (0, 1)
        gives -inf, and one with a NaN coordinate NaN, which comes first. Runs
        through query tiles of ``_Blocks.QUERY`` points. A new shape of u
        compiles anew.

        Args:
            u: The (..., d) uniforms, in (0, 1).

        Returns:
            jax.Array: The (...) copula log densities; NaN exactly where a
            uniform is NaN.

        Raises:
            ValueError: If the last axis of u isn't ``dim``.
        """  # noqa: DOC502 -- _points raises it
        return _evaluate(
            self, self._points(u), MetalogCopula._copula_log_density_tile, _Blocks.QUERY
        )

    def copula_pdf(self, u: ArrayLike) -> jax.Array:
        """Return the copula density at uniforms u, ``exp(copula_logpdf(u))``.

        Runs through query tiles of ``_Blocks.QUERY`` points. A new shape of u
        compiles anew.

        Args:
            u: The (..., d) uniforms, in (0, 1).

        Returns:
            jax.Array: The (...) copula densities, 0 off the open unit cube;
            NaN exactly where a uniform is NaN.

        Raises:
            ValueError: If the last axis of u isn't ``dim``.
        """  # noqa: DOC502 -- _points raises it
        return _evaluate(
            self, self._points(u), MetalogCopula._copula_density_tile, _Blocks.QUERY
        )

    def copula_cdf(self, u: ArrayLike) -> jax.Array:
        """Return the copula CDF at uniforms u.

        A coordinate at 1 (or above) drops out, and a coordinate at 0 (or below)
        gives 0, as the CDF's definition says. A NaN coordinate makes the CDF
        NaN, for every family, even with another coordinate at 0 or below. Runs
        through query tiles of ``_Blocks.CDF_QUERY`` points. A new shape of u
        compiles anew.

        Args:
            u: The (..., d) uniforms, in [0, 1].

        Returns:
            jax.Array: The (...) copula CDF values, in [0, 1]; NaN exactly
            where a uniform is NaN.

        Raises:
            ValueError: If the last axis of u isn't ``dim``.
        """  # noqa: DOC502 -- _points raises it
        return _evaluate(
            self, self._points(u), MetalogCopula._copula_cdf_tile, _Blocks.CDF_QUERY
        )

    def rvs(self, rv_params: MetalogRandomVariableParameters) -> jax.Array:
        """Draw joint samples.

        The family's kernel gives the copula samples as logits, which are
        clamped to +-logit(``_UniformClamp.EPS``) and mapped through each
        marginal's quantile at the logit, so no sample is infinite. A new
        ``size`` or a new type of ``prng_params`` compiles anew; a new seed or
        HDR coordinate doesn't.

        Streams: with ``HDRPRNGParameters`` variable j draws the HDR stream
        whose ``variable`` coordinate is ``variable_ids[j]``, draw i at trial
        ``trial + i``; with ``JaxUniformDistributionParameters`` it draws from
        the key ``fold_in(PRNGKey(seed), variable_ids[j])``. Identical uniforms
        give identical samples with either. Adding or reordering variables
        changes no other variable's stream; the family's class says what that
        means for the samples. In short, reordering the variables (same data,
        IDs and row stream ID) leaves the empirical beta samples identical,
        with the columns reordered, but may change the Student-t samples,
        because their construction depends on variable order. Under
        ``jax.vmap`` over the seed or the HDR coordinates, each slice is the
        sample of its own parameters alone, bit for bit on one backend.

        ``jax.jit(model.rvs)`` and ``jax.jit(jax.vmap(model.rvs))`` check the
        marginals' fits as they trace, so they need no ``checkify.checkify``;
        with the model an argument of the caller's ``jax.jit``, they do (see
        the module docstring).

        Args:
            rv_params: The sampling parameters, jax.random or HDR; ``size`` is
                static.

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
        +-logit(``_UniformClamp.EPS``) and returned as uniforms in [EPS,
        1 - EPS]. A new ``size`` or a new type of ``prng_params`` compiles
        anew; a new seed or HDR coordinate doesn't. The streams, and a batch
        under ``jax.vmap``, are as ``rvs``
        says: these are the copula-scale values ``rvs`` maps through the
        marginals.

        Args:
            rv_params: The sampling parameters, jax.random or HDR; ``size`` is
                static.

        Returns:
            jax.Array: The (size, d) uniforms.
        """
        return _sample_uniforms(self, rv_params)

    def condition(
        self, modes: ArrayLike, lower: ArrayLike, upper: ArrayLike
    ) -> "ConditionalMetalogCopula":
        """Condition the model on a scenario, or each fit of a batched model.

        Variable j is ``FREE`` (unconditioned), ``EQUAL`` to ``lower[j]``, or
        in the ``INTERVAL`` (``lower[j]``, ``upper[j]``], whose ends may be
        infinite. Values and ends are on each variable's own scale. An entry a
        mode ignores (both ends of a ``FREE`` variable, the upper end of an
        ``EQUAL`` one) may hold anything, and the scenario stores all three
        arrays as given, never clipped. An interval that partly overlaps the
        support is clipped to it silently.

        The model decides what the arrays' shapes mean, never the arrays:

        - One model takes (d,) arrays, one condition, or (K, d) arrays, a batch
          of K conditions of this one model.
        - A batched model of B fits, such as one from ``fit_copula`` on
          (B, n, d) data or ``jax.vmap`` of a fit, takes (d,) arrays, one
          condition shared by every fit, or (B, d) arrays, row b for fit b.
          A batched model is told apart by ``variable_ids`` of shape (B, d),
          as ``dumps`` tells it apart.

        A batched result has a leading batch axis, K or B, on every leaf, the
        parent's and the stored ``modes``, ``lower`` and ``upper`` included (a
        shared (d,) condition is stored as its row repeated B times), so slice
        k or b matches conditioning that one model on that one condition alone.
        Its methods are called through ``jax.vmap`` over the scenario, and it
        can't be saved. Its memory is K or B times one scenario's, the parent's
        leaves included: for the empirical beta family each scenario caches d x
        (2 n_pad + 1) lattice weights, about 42 MB at n_pad = 131,072 and
        d = 20.

        A batched model is conditioned all or nothing: if any fit's condition
        fails a check, the call raises the error that fit's condition gives
        alone, of the same type and with the same message, and returns no
        scenario. That path is compiled once per B, d, family, dtype of the
        arrays and set of the marginals' static fields, and a shared (d,)
        condition takes the same compiled path as (B, d) arrays; new values,
        bounds and patterns of modes don't compile anew. Under
        ``checkify.checkify(jax.jit(...))`` a failed fit comes back as one
        checkify error for the batch. A (K, d) batch of conditions on one model
        is all or nothing too: on a direct call, if any row fails a check, a
        rule every family shares or the family's own, the call raises the error
        the first such row gives alone, of the same type and with the same
        message, and returns no scenario. Inside a transform the batch is
        conditioned one condition after another, as a batched model's fits are,
        and a failed condition is one checkify error for the batch, with that
        condition's message.

        ``modes`` is a traced leaf, so a new pattern of modes doesn't compile
        anew. On one model, one condition or a (K, d) batch with new values,
        bounds and patterns of modes compiles nothing either, while a new K
        compiles anew. Inside a caller's ``jax.jit`` the condition compiles
        with the caller's function (stated in full in
        ``metalog_jax.copula.fit``).

        Args:
            modes: The ``ConditionMode`` values, as a list (of integers or
                members), a NumPy or a JAX integer array: (d,) or (K, d) on one
                model, (d,) or (B, d) on a batched model of B fits.
            lower: The ``EQUAL`` values and ``INTERVAL`` lower ends, of the same
                shape.
            upper: The ``INTERVAL`` upper ends, of the same shape.

        Returns:
            ConditionalMetalogCopula: The family's scenario, batched when the
            input or the model is.

        Raises:
            ValueError: If ``modes`` isn't integer, or the arrays' shapes aren't
                one of those above, even when the call is traced; or, on a
                direct call, if a mode isn't a ``ConditionMode`` value, an
                ``EQUAL`` value isn't strictly inside its marginal's support
                (a bound is outside), an ``INTERVAL`` has lower >= upper or
                misses the support, or the family's own check fails; on a
                batch, as the first row or fit that fails alone.
            checkify.JaxRuntimeError: Under ``jax.vmap``, for the same values.
                Under ``jax.jit`` the call needs ``checkify.checkify``.
            NotImplementedError: If the model has more than one batch axis;
                condition such a batch through ``jax.vmap`` over its outer axes.
            NotFittedError: If a marginal has no coefficients.
        """  # noqa: DOC502, DOC503 -- the helpers and the family's hook raise these
        batch_shape = self._fit_batch_shape()
        if len(batch_shape) > 1:
            raise NotImplementedError(
                f"condition takes one model or a batch of fits, but variable_ids "
                f"has shape {jnp.shape(self.variable_ids)}; condition a nested "
                "batch through jax.vmap over its outer axes"
            )
        if batch_shape:
            return self._condition_batch(modes, lower, upper)
        modes, lower, upper = _condition_arrays(self.dim, modes, lower, upper)
        if modes.ndim > 1:
            return self._condition_rows(modes, lower, upper)
        self._assert_marginals_fitted()
        _validate_condition(self.marginals, modes, lower, upper)
        return self._condition_single(modes, lower, upper)

    def _condition_rows(
        self, modes: jax.Array, lower: jax.Array, upper: jax.Array
    ) -> "ConditionalMetalogCopula":
        """Condition the model on each row of a (K, d) batch, all or nothing.

        On a direct call the rules every family shares are checked on the
        whole batch, then the family's hook runs through an eager ``jax.vmap``,
        so each slice is bit for bit that row conditioned alone. If either
        fails a check, each row is conditioned alone, in order, so the first
        that fails raises its own error; if none fails alone, the batch's own
        error is raised. Inside a transform ``_condition_fits_in_turn``
        conditions the rows one after another on the model repeated K times,
        and the batch's error goes to the caller's ``checkify.checkify``.

        Args:
            modes: The (K, d) integer modes, already checked for shape.
            lower: The (K, d) float64 values and lower ends.
            upper: The (K, d) float64 upper ends.

        Returns:
            ConditionalMetalogCopula: The scenario, every leaf with a leading K
            axis.

        Raises:
            ValueError: If a row's condition fails a check, as that row alone;
                or the batch's own error, if no row fails alone.
            checkify.JaxRuntimeError: If a marginal's fit is infeasible; the
                batch's own error, if no row fails alone; or, under a
                transform, the batch's error.
            NotFittedError: If a marginal has no coefficients.
        """  # noqa: DOC502, DOC503 -- the helpers and the family's hook raise these
        if _is_traced(self, modes, lower, upper):
            repeated = _repeat_model(self, modes.shape[0])
            return _condition_fits_in_turn(repeated, modes, lower, upper)
        self._assert_marginals_fitted()
        try:
            _validate_condition(self.marginals, modes, lower, upper)
            scenario = jax.vmap(type(self)._condition_single, in_axes=(None, 0, 0, 0))(
                self, modes, lower, upper
            )
        except ValueError as error:
            # A check under the vmap raises checkify.JaxRuntimeError, a ValueError
            batch_error = error
        else:
            return scenario
        _condition_each_row_alone(self, modes, lower, upper)
        # Every row passed alone: still no partial batch
        raise batch_error

    def _fit_batch_shape(self) -> tuple[int, ...]:
        """Return the model's batch axes: (B,) for a batch of B fits, () for one.

        A batched model, from ``fit_copula`` on (B, n, d) data or ``jax.vmap``
        of a fit, has a leading batch axis on every leaf, ``variable_ids``
        included, so its IDs have a shape other than (d,).

        Returns:
            tuple[int, ...]: The axes of ``variable_ids`` before its last.
        """
        return tuple(jnp.shape(self.variable_ids)[:-1])

    def _condition_batch(
        self, modes: ArrayLike, lower: ArrayLike, upper: ArrayLike
    ) -> "ConditionalMetalogCopula":
        """Condition each fit of a batched model, all or nothing.

        The arrays become (B, d), a (d,) condition repeated for every fit. On a
        direct call ``_condition_fits`` conditions every fit at once, and a
        failed check sends each fit through ``condition`` alone, so the first
        that fails raises its own error. Inside a transform
        ``_condition_fits_in_turn`` conditions the fits one after another, and
        the batch's error goes to the caller's ``checkify.checkify``.

        Args:
            modes: The (d,) or (B, d) modes.
            lower: The values and lower ends, of the same shape.
            upper: The upper ends, of the same shape.

        Returns:
            ConditionalMetalogCopula: The scenario, every leaf with a leading B
            axis.

        Raises:
            ValueError: If the shapes are wrong; or if a fit's condition fails
                a check, as that fit alone.
            checkify.JaxRuntimeError: If a fit's marginal is infeasible, as
                that fit alone; the batch's own error, if no fit fails alone;
                or, under a transform, the batch's error.
            NotFittedError: If a marginal has no coefficients.
        """  # noqa: DOC502, DOC503 -- the helpers raise these on its behalf
        (num_fits,) = self._fit_batch_shape()
        arrays = _condition_arrays(self.dim, modes, lower, upper, num_fits=num_fits)
        rows = [jnp.broadcast_to(array, (num_fits, self.dim)) for array in arrays]
        if _is_traced(self, rows):
            return _condition_fits_in_turn(self, *rows)
        error, scenario = _condition_fits(self, *rows)
        if error.get() is not None:
            _condition_each_fit_alone(self, *rows)
            # Compiled for the batch, a check on its edge can round differently
            # from the fit alone: still no partial batch
            error.throw()
        return scenario

    # Plotting

    def plot(
        self,
        plot_option: CopulaPlotOptions | MetalogPlotOptions,
        *,
        scale: CopulaPlotScale = CopulaPlotScale.DATA,
        variables: Sequence[int] | None = None,
        labels: Sequence[str] | None = None,
        rv_params: MetalogRandomVariableParameters | None = None,
        resolution: int | None = None,
        data: ArrayLike | None = None,
    ) -> "go.Figure":
        """Plot the joint model as an interactive Plotly figure.

        The call is ``Metalog.plot``'s: the plot type comes first and is
        positional, the figure is displayed with ``fig.show()``, through
        Plotly's configured renderer, and then returned, and a model with an
        unfitted marginal raises ``NotFittedError``. ``PDF``, ``CDF`` and
        ``SF`` have the same names and integer values in ``CopulaPlotOptions``
        and ``MetalogPlotOptions``, and a member of either enum is accepted,
        so ``model.plot(MetalogPlotOptions.CDF)`` works as it does on a
        ``Metalog``. No file is written.

        Three things differ from ``Metalog.plot``:

        - a value that isn't a plot type raises ``ValueError``, where
          ``Metalog.plot`` returns an empty figure;
        - each variable's window ends at its 0.999 quantile, where
          ``Metalog.plot``'s curve ends at 0.9999;
        - there are further arguments, each optional and keyword-only.

        ``SAMPLES``, ``PDF``, ``CDF`` and ``SF`` give a grid of the plotted
        variables, a panel per pair below the diagonal and a panel per
        variable on it. ``DEPENDENCE`` gives one matrix of Kendall's tau for
        every pair.

        ``SAMPLES`` draws the model's own samples, restricted to the plotted
        variables: ``rvs(rv_params)`` on the ``DATA`` scale and
        ``copula_rvs(rv_params)`` on the ``COPULA`` scale. Without
        ``rv_params`` it draws 2,000 samples (``_PlotSampling.SAMPLE_SIZE``)
        from the JAX random source with seed 0 (``_PlotSampling.SEED``). Both
        are fixed, so two calls give the same figure; pass ``rv_params`` for
        another seed, sample size or random source. Every sample is plotted
        and none is thinned: the figure holds them all, so a large sample
        makes a heavy figure that is slow to display.

        ``data`` overlays an (n, d) table, one column per variable of the
        model, on ``SAMPLES``. Every pair panel shows the samples and then
        every data row, as a second series with its own color and marker
        symbol, and each diagonal panel shows the data's histogram, scaled as
        a density, in place of the samples', under the same curve. On the
        ``DATA`` scale the data is drawn as given, values outside a marginal's
        support included. On the ``COPULA`` scale each value is drawn as its
        average rank within its column (tied values share the mean of the
        ranks they span) divided by n + 1, so a single row sits at 0.5. The
        data's row count needn't match the model's, and one row is enough.

        A figure drawn with ``data`` contains that data: its values on the
        ``DATA`` scale and its ranks on the ``COPULA`` scale, in the figure's
        arrays and its hover text. Don't share such a figure where the data
        must stay private. A figure drawn without ``data`` holds no data
        value, and nothing of the model's stored ranks or its marginals'
        coefficients.

        Every data row is drawn, as every sample is, and none is thinned. When
        the pair panels hold more than 20,000 points together
        (``_PlotPairGrid.WEBGL_POINTS``), counted as the sample size plus the
        data's row count, times the k(k - 1)/2 pair panels, every scatter is
        drawn with WebGL (``go.Scattergl``) so that the figure stays
        responsive to pan and zoom. The figure still grows with every row: 8
        variables with 2,000 samples and 5,000 data rows make 196,000 points
        and about 6 MB of figure JSON, which builds in well under a second
        once compiled and stays usable. For much larger data, plot fewer
        variables or a subset of the rows.

        ``PDF``, ``CDF`` and ``SF`` draw each pair's own joint distribution,
        with every other variable unrestricted, on a grid. Each plotted
        variable runs from its 0.001 quantile to its 0.999 quantile
        (``_PlotCurve.WINDOW``), with ``resolution`` cells along each axis: 32
        by default (``_PlotResolution.RESOLUTION``), and any integer from 8 to
        128 (``MIN_RESOLUTION`` and ``MAX_RESOLUTION``) when given. The grid
        lines are equally spaced in probability: on the ``COPULA`` scale they
        are the probabilities 0.001 + g * 0.998 / resolution, and on the
        ``DATA`` scale each marginal's quantiles of those. ``CDF`` shows, as
        contours, the probability that both variables are at or below the grid
        lines, and ``SF`` the probability that both exceed them. ``PDF`` shows
        each cell's average density: the cell's probability divided by its area
        on the scale drawn. The panel in row r and column c has plotted
        variable c on its horizontal axis and plotted variable r on its
        vertical axis. A diagonal panel holds the variable's own density,
        cumulative or survival curve: its marginal's on the ``DATA`` scale, and
        the copula's one-variable margin on the ``COPULA`` scale.

        One color bar serves every pair panel of a figure. On the ``COPULA``
        scale equal colors are equal values in every panel. In a ``PDF`` figure
        on the ``DATA`` scale a density is per unit of one variable times per
        unit of the other, so equal colors in two panels compare numbers whose
        units differ by pair. A cell's probability is a difference of
        cumulative values and is set to 0 when that difference comes out below
        0, so a density cell shown as 0 has a probability below the view's
        accuracy, not no probability.

        For the empirical beta family the plotted probabilities are within an
        absolute 1e-10 of the pair's exact values. Its panels are built from
        the fitted data's ranks, so its density panels follow the sample,
        clusters and gaps included, and look grainier at small row counts. For
        the Student-t family the plotted probabilities are within an absolute
        1e-9 for degrees of freedom from 1 to 50 and pair correlations from
        -0.999 to 0.999. Outside that range they are best-effort: every plotted
        value stays valid (a density is finite and not negative, and a
        probability lies in [0, 1] and doesn't fall, or for ``SF`` rise, along
        either axis), with no stated accuracy. An error of about 1e-8 was
        measured at 0.5 degrees of freedom.

        ``DEPENDENCE`` shows Kendall's tau of every pair of plotted variables,
        at least 2 and with no upper limit, with 1 on the diagonal. For the
        Student-t family a value is the Kendall's tau the model implies: (2 /
        pi) arcsin of the pair's stored correlation. For the empirical beta
        family it is the tau-b of the two columns of the fitted data's ranks: a
        statistic of the sample, which the model's own Kendall's tau approaches
        as the row count grows. Kendall's tau doesn't depend on the scale, so
        the figure is the same for either ``scale`` and its title names none.

        The first figure of a kind compiles its computations, and a later one
        reuses them. A new seed, new variable IDs, new labels, another model's
        values (its ranks, correlations or degrees of freedom), another
        selection of as many variables, or a model whose row count falls in the
        same power-of-two band as one already drawn compiles nothing anew. A
        new plot type, scale, number of plotted variables, resolution, sample
        size or type of ``prng_params`` may, and so may a model with another
        number of variables, another family, marginals with other settings
        (also when a new selection brings them in), or a row count in another
        band.

        Overlaid data follows the same rule as the model's own rows. On the
        ``COPULA`` scale the first figure drawn with ``data`` may compile its
        rank step, and so may data whose row count falls in a new power-of-two
        band. New data values, or a new row count in a band already drawn,
        compile nothing. On the ``DATA`` scale the data is drawn as given and
        compiles nothing.

        Plotting is a host-side operation on one concrete model: it can't run
        inside ``jax.jit``, ``jax.vmap`` or ``jax.grad``, and it takes one
        model of a batch of fits, not the batch. Every argument is checked
        before anything is computed for the figure, and a rejected call
        displays nothing and returns no figure. When a call breaks several
        rules, which one the error names isn't promised. The plotting module,
        ``metalog_jax.copula.plot``, is imported by the first call, not with
        the package.

        Args:
            plot_option: The plot type, a member of ``CopulaPlotOptions`` or
                of ``MetalogPlotOptions``. A bare value equal to a member's
                isn't one.
            scale: The scale the figure is drawn on: ``DATA``, the variables'
                own scales, or ``COPULA``, the copula's uniforms.
            variables: The column positions to plot, distinct and from 0 to
                d - 1; None for every column, in column order.
            labels: One label per plotted variable; None for
                ``column {position} (ID {variable_id})``.
            rv_params: The sampling settings, for ``SAMPLES`` only; None for
                the seed ``_PlotSampling.SEED`` (0) of the JAX random source
                and ``_PlotSampling.SAMPLE_SIZE`` (2,000) samples.
            resolution: The cells along each axis of a pair panel, for
                ``PDF``, ``CDF`` and ``SF`` only: an integer from 8 to 128;
                None for ``_PlotResolution.RESOLUTION`` (32).
            data: (n, d) finite data on the variables' own scales to overlay,
                for ``SAMPLES`` only: at least one row, and any number of them;
                None for no overlay.

        Returns:
            go.Figure: The figure, after ``fig.show()``.

        Raises:
            NotFittedError: If a marginal isn't fitted.
            ValueError: If a leaf of the model, or ``data``, is a JAX tracer;
                ``plot_option`` isn't a member of either plot-type enum, or
                ``scale`` of ``CopulaPlotScale``; the model is a batch of
                fits (the error says to plot one model of the batch);
                ``variables`` is empty, repeats a position, or holds anything
                but integers from 0 to d - 1; a pair grid would show fewer
                than 2 or more than ``_PlotPairGrid.MAX_PAIR_VARIABLES``
                variables, by default or by selection (the error states the
                limit, how to choose variables, and that ``DEPENDENCE`` shows
                every variable); ``DEPENDENCE`` has fewer than 2 variables;
                ``labels`` isn't one string per plotted variable;
                ``resolution`` isn't an integer from
                ``_PlotResolution.MIN_RESOLUTION`` to ``MAX_RESOLUTION``, or
                is given with ``SAMPLES`` or ``DEPENDENCE``; ``rv_params``
                isn't a ``MetalogRandomVariableParameters``, is given with a
                plot type other than ``SAMPLES``, or holds settings the
                model's own sampling operation rejects (the error carries
                that operation's message); ``data`` isn't (n, d) with at
                least one row, holds a NaN or an infinity, or is given with a
                plot type other than ``SAMPLES``.
            checkify.JaxRuntimeError: If a marginal's fit is infeasible.

        Example:
            >>> import numpy as np
            >>> from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
            >>> from metalog_jax.base import MetalogParameters
            >>> from metalog_jax.copula import CopulaPlotOptions
            >>> from metalog_jax.copula.fit import fit_copula
            >>> rng = np.random.default_rng(0)
            >>> params = MetalogParameters(
            ...     boundedness=MetalogBoundedness.UNBOUNDED,
            ...     method=MetalogFitMethod.Feasible,
            ...     lower_bound=0.0, upper_bound=0.0, num_terms=5
            ... )
            >>> model = fit_copula(rng.standard_normal((200, 2)), params, (101, 205))
            >>> fig = model.plot(CopulaPlotOptions.SAMPLES)
            >>> type(fig).__name__, len(fig.data)
            ('Figure', 5)
            >>> fig.data[2].x.shape
            (2000,)
            >>> fig = model.plot(CopulaPlotOptions.SAMPLES, data=[[0.3, -1.2]])
            >>> [trace.name for trace in fig.data]
            ['data', 'density', 'model', 'data', 'data', 'density']
            >>> fig = model.plot(CopulaPlotOptions.PDF)
            >>> type(fig.data[1]).__name__, fig.data[1].z.shape
            ('Heatmap', (32, 32))
            >>> fig = model.plot(CopulaPlotOptions.DEPENDENCE)
            >>> fig.data[0].z.shape
            (2, 2)
            >>> model.plot(CopulaPlotOptions.CDF.value)
            Traceback (most recent call last):
                ...
            ValueError: plot_option must be a member of CopulaPlotOptions or \
MetalogPlotOptions, got 2

        See Also:
            metalog_jax.copula.plot.plot_model: The function this calls.
            metalog_jax.base.core.MetalogBase.plot: One variable's plot.
        """  # noqa: DOC502 -- plot_model raises these
        # Imported here so that importing the copula doesn't load its plotting
        from metalog_jax.copula import plot as copula_plot

        return copula_plot.plot_model(
            self,
            plot_option,
            scale=scale,
            variables=variables,
            labels=labels,
            rv_params=rv_params,
            resolution=resolution,
            data=data,
        )

    # Saving and loading

    def dumps(self) -> str:
        """Serialize the model to JSON.

        The file holds the format name and version, the family and estimator by
        integer value, the variable IDs, each marginal as ``{"type": class
        name, "model": json.loads(marginal.dumps())}``, and the family's
        ``parameters`` block. It holds no raw data and no tuning constant, and
        only standard JSON tokens.

        A batched model, such as one from ``jax.vmap(fit_copula)``, has a
        leading batch axis on every leaf; it is detected by ``variable_ids``
        having a shape other than (d,), and rejected.

        Returns:
            str: The JSON.

        Raises:
            ValueError: If the model is batched, a marginal isn't a ``Metalog``
                or ``SPTMetalog``, or a saved value is NaN or infinite.
        """
        shape = jnp.shape(self.variable_ids)
        if self._fit_batch_shape():
            raise ValueError(
                f"dumps saves one model, but variable_ids has shape {shape}, not "
                f"({self.dim},): a batched model can't be serialized; save each "
                "model of the batch on its own"
            )
        payload = {
            "format": _FORMAT_NAME,
            "format_version": _FORMAT_VERSION,
            "family": int(self.family),
            "estimator": int(self.estimator),
            "variable_ids": [int(i) for i in np.asarray(self.variable_ids)],
            "marginals": [_marginal_json(m) for m in self.marginals],
            "parameters": self._parameters_json(),
        }
        return json.dumps(payload, allow_nan=False)

    @classmethod
    def loads(cls, json_string: str) -> "MetalogCopula":
        """Load a model from the JSON that ``dumps`` writes.

        Call it on ``MetalogCopula``: it reads the saved ``family`` and returns
        that family's model. Called on a family's class, it also checks that the
        file holds that family. Loading checks, in this order, though the order
        isn't part of the contract, nor which error a file with several faults
        gets:

        1. The text must be JSON in which no object repeats a field, its
           top-level keys exactly those ``dumps`` writes, the format
           ``"metalog_jax.copula"``, and the version 1 to 1.
        2. The family and estimator must be enum values, and the estimator the
           family's.
        3. The variable IDs, at least two, are checked by
           ``_validate_stream_ids``, which ``fit_copula`` calls, so a bad ID
           gives the fit's ``ValueError``: they are distinct integers from 0
           to 2**31 - 1, the stream range. There is one marginal per ID.
        4. Each marginal is rebuilt as ``Metalog.loads`` or
           ``SPTMetalog.loads`` rebuilds one, as its type tag says, with every
           check of that ``loads`` but the certificate.
        5. The family checks its ``parameters`` block, with every check its
           fit makes, and builds the model. An empirical beta model's
           ``num_rows`` is a positive integer equal to the number of rank
           rows, compared before the rows are read; each row holds one rank
           per variable, a multiple of 1/2 from 1 to ``num_rows``; and its
           ``row_stream_id`` is an integer from 0 to 2**31 - 1, the stream
           range, equal to no variable ID. A Student-t model's
           ``correlation`` is a d x d matrix of finite numbers, symmetric,
           with a unit diagonal and positive definite; its ``df`` is a finite
           number above 0, its ``df_method`` a known value and its
           ``projected`` true or false.
        6. Each marginal is certified with ``assert_certified``, as
           ``fit_copula`` certifies a supplied marginal. Only a file that
           passes every other check gets here, so the infeasibility error is
           never raised for a file that is malformed too.

        A field's kind is read as ``Metalog.loads`` reads it: a number is a
        finite JSON number; a field that holds an integer holds a JSON integer
        that a 64-bit integer holds; a true-or-false field holds ``true`` or
        ``false``; a list has the required length. ``NaN``, ``Infinity`` and
        ``null`` are refused in every field. Unlike ``Metalog.loads``, a
        missing field is the invalid-file error at every level, never
        ``KeyError``, and so is a non-numeric value, never ``TypeError``.

        "Identical" outputs after a reload means bit-for-bit, on the same
        backend, platform and library versions. A file loaded by a later
        release, whose tuning constants may differ, gives outputs within the
        documented tolerances instead.

        Args:
            json_string: The JSON that ``dumps`` wrote, or its UTF-8 bytes.

        Returns:
            MetalogCopula: The model, an instance of the saved family's class.

        Raises:
            ValueError: The invalid-file error, for a malformed file: the text
                isn't JSON or the bytes aren't UTF-8; a field is missing,
                unknown or repeated, at any level; a value is of the wrong
                kind, an unknown enum value, or not finite; a count disagrees
                with its list; the format or version is unsupported; or a
                check of step 3 or 5 fails.
            TypeError: If ``json_string`` is neither text nor bytes.
            NotImplementedError: If the saved family is one the library names
                but can't load yet. Both families load in this release.
            checkify.JaxRuntimeError: The infeasibility error, if a marginal
                fails its certificate, with ``marginal {i}:`` and its
                zero-based position in the message.

        Example:
            >>> import numpy as np
            >>> from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
            >>> from metalog_jax.base import MetalogParameters
            >>> from metalog_jax.copula.fit import fit_copula
            >>> data = np.random.default_rng(0).standard_normal((200, 2))
            >>> params = MetalogParameters(
            ...     boundedness=MetalogBoundedness.UNBOUNDED,
            ...     method=MetalogFitMethod.Feasible,
            ...     lower_bound=0.0, upper_bound=0.0, num_terms=3
            ... )
            >>> model = fit_copula(data, params, [101, 205])
            >>> loaded = MetalogCopula.loads(model.dumps())
            >>> type(loaded).__name__, loaded.variable_ids.tolist()
            ('EmpiricalBetaMetalogCopula', [101, 205])
            >>> bool(np.array_equal(loaded.cdf(data[:5]), model.cdf(data[:5])))
            True
        """  # noqa: DOC502, DOC503 -- the helpers and the family's hook raise these
        model = cls._from_json_object(_parse_saved_json(json_string))
        _certify_marginals(model.marginals)
        return model

    @classmethod
    def _from_json_object(cls, saved: object) -> "MetalogCopula":
        """Load a model from its parsed JSON, as ``loads`` describes, uncertified.

        ``loads`` calls it on the parsed file, and
        ``ConditionalMetalogCopula.loads`` on a scenario's ``parent``. It runs
        steps 1 to 5 of ``loads``; each caller certifies the marginals itself
        once the rest of its file has passed its checks.

        Args:
            saved: The parsed joint model object.

        Returns:
            MetalogCopula: The model, an instance of the saved family's class,
            its marginals not yet certified.

        Raises:
            ValueError: As ``loads`` does.
            NotImplementedError: As ``loads`` does.
        """  # noqa: DOC502, DOC503 -- the helpers and the family's hook raise these
        payload = _check_json_keys("A saved copula model", saved, _SERIALIZED_KEYS)
        _check_format(payload["format"], payload["format_version"])
        model_class = _load_family(payload["family"], payload["estimator"], cls)
        variable_ids = _load_variable_ids(payload["variable_ids"])
        # One marginal per variable ID, compared before any marginal is read
        saved_marginals = _saved_list(
            "marginals", payload["marginals"], len(variable_ids)
        )
        marginals = tuple(
            _load_marginal(index, entry) for index, entry in enumerate(saved_marginals)
        )
        parameters = payload["parameters"]
        if not isinstance(parameters, dict):
            raise ValueError(f"parameters must be a JSON object, got {parameters!r}")
        return model_class._from_parameters_json(
            parameters, marginals=marginals, variable_ids=variable_ids
        )

    def save(self, path: Path) -> None:
        """Save the model to a JSON file: exactly the text ``dumps`` returns.

        A save replaces the file instead of writing into it, as
        ``MetalogBase.save`` does: the text goes to a temporary file with a
        random name in the file's own folder, which then replaces the file in
        one step. A save that raises leaves the file at the path
        byte-for-byte as it was, and no temporary file; if the process is
        stopped mid-save, the file is the complete earlier one or the
        complete new one, and a temporary file ``.metalog_jax-*.tmp`` may be
        left behind. The new file keeps the earlier file's permission bits, a
        file this process may not write is refused, and a new file gets the
        bits an ordinary write gives it. A symbolic link stays, and its
        target is replaced. Ownership, extended attributes and other hard
        links to the earlier file are not preserved.

        Args:
            path: The file to write, UTF-8.

        Raises:
            ValueError: As ``dumps`` does, before the path is touched: for a
                batched one, for example.
            FileNotFoundError: If the folder doesn't exist; nothing is created.
            PermissionError: If this process may not write the folder, or the
                file already at the path.
            OSError: If the write fails otherwise, such as on a full disk: the
                operating system's error, unchanged.
        """  # noqa: DOC502 -- dumps and _save_text raise them
        # dumps runs first, so a model it refuses never touches the path
        _save_text(path, self.dumps())

    @classmethod
    def load(cls, path: Path) -> "MetalogCopula":
        """Load a model from a file that ``save`` wrote, as ``loads`` does.

        The file is read as UTF-8, whatever the platform's default encoding.
        The operating system's errors are raised unchanged.

        Args:
            path: The file to read, UTF-8.

        Returns:
            MetalogCopula: The model, an instance of the saved family's class.

        Raises:
            ValueError: As ``loads`` does, and for bytes that aren't valid
                UTF-8 (``UnicodeDecodeError``): the invalid-file error.
            NotImplementedError: As ``loads`` does.
            checkify.JaxRuntimeError: As ``loads`` does.
            FileNotFoundError: If nothing is at the path.
            IsADirectoryError: If the path is a folder.
            PermissionError: If this process may not read the file.
        """  # noqa: DOC502 -- loads and _load_text raise these
        return cls.loads(_load_text(path))


@struct.dataclass
class ConditionalMetalogCopula:
    """Abstract scenario: a copula model conditioned on some of its variables.

    Built by ``MetalogCopula.condition``, never directly. Each variable is
    ``FREE``, ``EQUAL`` to ``lower[j]``, or in the ``INTERVAL`` (``lower[j]``,
    ``upper[j]``], with infinite ends allowed. The scenario is a pytree:
    ``parent`` is an ordinary pytree node, and ``modes``, ``lower`` and
    ``upper`` are leaves, so the scenario is a ``jax.jit`` argument, and a new
    pattern of modes doesn't compile anew. Nor do new values or bounds: the
    evaluators and ``rvs`` of a new scenario compile nothing, while a new shape
    of the points, a new ``size`` or a new type of ``prng_params`` may (stated
    in full in ``metalog_jax.copula.fit``). A batch of K conditions has a
    leading K axis on every leaf, the parent's included, and is used through
    ``jax.vmap``; so is the scenario of a batched model of B fits, with a
    leading B axis. Each family's subclass adds its cached leaves, computed by
    ``condition``.

    The evaluators live here, on the logit scale, and run through the model's
    query tiles. A family supplies four kernels:

    - ``_conditional_logpdf_logits``: a (T, d) tile of logits to the (T,)
      conditional copula log density of the non-``EQUAL`` variables;
    - ``_conditional_cdf_logits``: a (T, d) tile of logits to the (T, d)
      per-variable conditional CDFs, on the copula scale;
    - ``_conditional_ppf_logits``: a (T, d) tile of probabilities to the
      (T, d) copula-scale logits of the per-variable conditional quantiles;
    - ``_conditional_sample_logits``: the sampling parameters to (size, d)
      copula-scale logits.

    A fifth, ``_conditional_marginal_logpdf_logits``, gives each variable's own
    conditional log density for plotting; no evaluator calls it.

    Around them the base class converts values to logits and back, masks the
    conditioned support, sets the ``EQUAL`` columns (a step at the value in
    ``cdf``, the value itself in ``ppf`` and ``rvs``, ignored in ``logpdf``),
    clamps each logit as ``_conditional_clamp`` says, and gives ``ppf`` its
    one rule at probabilities outside (0, 1), so the families can't differ
    there.

    ``rvs`` uses the model's streams, with jax.random or HDR parameters: each
    non-``EQUAL`` variable draws the stream of its ID, and no sample depends on
    an ``EQUAL`` variable's stream or ID. Only the uniform streams are
    guaranteed under a reordering of the variables, not the samples.

    Derivatives. ``logpdf``, ``pdf`` and the per-variable ``cdf`` can be
    differentiated in the values and in the marginals' coefficients, as
    ``MetalogCopula`` describes for the model: the same orders, places, cost
    and copula parameters. Every scenario function has both modes, those of a
    Student-t scenario included. What differs:

    - Where only one variable isn't ``EQUAL``, the derivative of its ``cdf`` in
      its value, inside its support, is the scenario's density, ``pdf``.
    - A scenario caches what ``condition`` computed from the coefficients. So
      a function of the coefficients must call ``condition`` itself, on the
      model with the coefficients replaced. Replacing them in ``parent``
      alone leaves out how the conditions move with them.
    - The support of a variable is the part of its marginal's support that its
      ``INTERVAL`` allows. Outside it, on one of its ends and at an infinite
      value, that variable's ``cdf`` is constant, and its derivatives in the
      value and in every marginal's coefficients are 0.
    - A variable's ``cdf`` reads its own value only, so its derivative in
      another variable's value is 0. So is every derivative in the value given
      for an ``EQUAL`` variable, a NaN there included.
    - At a NaN value of a variable that isn't ``EQUAL``, the derivatives of
      what reads it, its own ``cdf`` or the density, are NaN in that value and
      in the coefficients. JAX multiplies that NaN by 0 elsewhere, so a
      derivative between that variable and another may be NaN instead of 0.
    - Not promised: a derivative in a condition (``lower`` or ``upper``), and
      any derivative of ``ppf``.

    Attributes:
        parent: The conditioned model, of the family's ``MetalogCopula``
            subclass.
        modes: The (d,) integer ``ConditionMode`` values, one per variable.
            The repr shows them as members.
        lower: The (d,) float64 ``EQUAL`` values and ``INTERVAL`` lower ends,
            as given (-inf allowed); ignored for ``FREE``.
        upper: The (d,) float64 ``INTERVAL`` upper ends, as given (+inf
            allowed); ignored otherwise.

    Example:
        ConditionalMetalogCopula is abstract; a family's ``condition`` builds
        its subclass:

            >>> ConditionalMetalogCopula(parent=None, modes=0, lower=0, upper=0)
            Traceback (most recent call last):
                ...
            TypeError: ConditionalMetalogCopula is abstract; build a scenario ...
    """

    parent: MetalogCopula
    modes: chex.Array
    lower: chex.Array
    upper: chex.Array

    def __post_init__(self) -> None:
        """Refuse to build the abstract class itself.

        Raises:
            TypeError: If ``ConditionalMetalogCopula`` itself is instantiated.
        """
        if type(self) is ConditionalMetalogCopula:
            raise TypeError(
                "ConditionalMetalogCopula is abstract; build a scenario with "
                "MetalogCopula.condition"
            )

    def __repr__(self) -> str:
        """Return the dataclass repr, with the modes as ``ConditionMode`` members.

        Every field shows as the generated dataclass repr shows it, except
        ``modes``, which ``_modes_repr`` names. Family subclasses keep this
        repr by passing ``repr=False`` to ``struct.dataclass``.

        Returns:
            str: ``ClassName(field=value, ...)``.
        """
        shown = {
            field.name: repr(getattr(self, field.name))
            for field in dataclasses.fields(self)
            if field.repr
        }
        shown["modes"] = _modes_repr(self.modes)
        fields = ", ".join(f"{name}={value}" for name, value in shown.items())
        return f"{type(self).__qualname__}({fields})"

    # Logit-scale kernels: each family overrides these four.

    def _conditional_logpdf_logits(self, t: jax.Array) -> jax.Array:
        """Return the conditional copula log density of one tile of logits.

        Every family overrides this kernel. ``logpdf`` calls it on one query
        tile of ``_Blocks.QUERY`` points at a time, with finite logits only:
        the ``EQUAL`` columns, and any infinite or NaN logit, arrive as 0, and
        such points are masked afterwards, as are the points outside an
        ``INTERVAL``. The kernel returns the log density, given the conditions,
        of the non-``EQUAL`` variables' uniforms: 0 when every variable is
        ``EQUAL``, and the model's copula log density when every one is
        ``FREE``. The marginal log densities are added by the caller. It must
        work point by point.

        Args:
            t: The (T, d) finite logits of the uniforms.

        Returns:
            jax.Array: The (T,) conditional copula log densities.

        Raises:
            NotImplementedError: Always, in the base class.
        """
        raise NotImplementedError(f"{type(self).__name__} has no density kernel")

    def _conditional_cdf_logits(self, t: jax.Array) -> jax.Array:
        """Return each variable's conditional CDF at the uniforms sigmoid(t).

        Every family overrides this kernel. ``cdf`` calls it on one query tile
        of ``_Blocks.CDF_QUERY`` points at a time, with logits in
        [-_LogitScale.BOUND, _LogitScale.BOUND], and the ``EQUAL`` columns and
        NaN logits at 0. Its results are clipped to [0, 1] afterwards; a
        coordinate below its support, or at or below its interval, is set to 0,
        and one above its support, or at or above its interval's upper end, to
        1, and the ``EQUAL`` columns are replaced, so the kernel needn't handle
        any of these. It must work point by point.

        Args:
            t: The (T, d) logits of the uniforms.

        Returns:
            jax.Array: The (T, d) per-variable conditional CDFs.

        Raises:
            NotImplementedError: Always, in the base class.
        """
        raise NotImplementedError(f"{type(self).__name__} has no CDF kernel")

    def _conditional_ppf_logits(self, p: jax.Array) -> jax.Array:
        """Return each variable's conditional quantile, as a copula-scale logit.

        Every family overrides this kernel. ``ppf`` calls it on one query tile
        of ``_Blocks.CDF_QUERY`` points at a time, with the probabilities
        clipped into [0, 1], then clamps each column as ``_conditional_clamp``
        says, gives every column at a probability outside (0, 1) its value
        from ``_quantile_range_rule``, maps it through the marginal's
        ``_ppf_logit``, and replaces the ``EQUAL`` columns by their values, so
        the kernel's results at 0 and 1 and its ``EQUAL`` columns are ignored.
        It must work point by point.

        Args:
            p: The (T, d) probabilities, in [0, 1].

        Returns:
            jax.Array: The (T, d) logits of the conditional quantiles.

        Raises:
            NotImplementedError: Always, in the base class.
        """
        raise NotImplementedError(f"{type(self).__name__} has no quantile kernel")

    def _conditional_sample_logits(
        self, rv_params: MetalogRandomVariableParameters
    ) -> jax.Array:
        """Return the copula-scale logits of ``rv_params.size`` samples.

        Every family overrides this kernel. Each non-``EQUAL`` variable draws
        from its ID's stream through ``_stream_uniforms``, the kernel's only
        source of randomness, with jax.random or HDR parameters. The modes are
        traced, so the kernel computes every variable's stream; it must let an
        ``EQUAL`` variable's uniforms reach no other column, which is how that
        variable draws nothing. ``rvs`` clamps each column as
        ``_conditional_clamp`` says, maps it through the marginal's
        ``_ppf_logit``, and replaces the ``EQUAL`` columns by their values, so
        the kernel's ``EQUAL`` columns are ignored.

        Args:
            rv_params: The sampling parameters; ``size`` is static.

        Returns:
            jax.Array: The (size, d) logits of the samples.

        Raises:
            NotImplementedError: Always, in the base class.
        """
        raise NotImplementedError(f"{type(self).__name__} has no sampling kernel")

    def _conditional_marginal_logpdf_logits(self, t: jax.Array) -> jax.Array:
        """Return each variable's own conditional log density, on the copula scale.

        Every family overrides this kernel. It is private and used by plotting,
        which draws each variable's density given the conditions; it is not one
        of the evaluators, and no query tiling or masking surrounds it. Column
        k is the log density of the uniform U_k given every condition, with
        respect to u, at sigmoid(t[:, k]); it reads no other column of ``t``.
        An ``INTERVAL`` variable's density is 0 outside its interval, so its log
        density is -inf there, as it is at an infinite logit. An ``EQUAL``
        variable has no conditional density, since its value is known exactly,
        so its column is exactly 0, whatever its logits: a finite placeholder
        the caller ignores, as the other kernels' ``EQUAL`` columns are. The
        marginal log density is added by the caller for the variables' own
        scales.

        Args:
            t: The (T, d) copula-scale logits; any may be infinite.

        Returns:
            jax.Array: The (T, d) conditional log densities.

        Raises:
            NotImplementedError: Always, in the base class.
        """
        raise NotImplementedError(
            f"{type(self).__name__} has no conditional marginal density kernel"
        )

    def _interval_logits(self) -> tuple[jax.Array, jax.Array]:
        """Return the ends of the conditions as copula-scale logits.

        Each end goes through its marginal's CDF logit, so it is -inf at or
        below the support and +inf at or above it: a partly overlapping
        interval gets the logits of its clipped version. Only the ``INTERVAL``
        entries are read. A family that caches these logits overrides this
        method to return its leaves.

        Returns:
            tuple[jax.Array, jax.Array]: The (d,) lower and upper logits.
        """
        ends = jnp.stack([self.lower, self.upper])
        t = self.parent._marginal_logits(ends)
        return t[0], t[1]

    # The plumbing shared by the conditional evaluators

    def _clamp_bounds(self) -> tuple[jax.Array, jax.Array]:
        """Return each variable's clamp, from ``_conditional_clamp``.

        Returns:
            tuple[jax.Array, jax.Array]: The (d,) lower and upper clamp bounds.
        """
        return _conditional_clamp(self.modes, *self._interval_logits())

    def _with_equal_values(self, values: jax.Array) -> jax.Array:
        """Replace the ``EQUAL`` columns of (T, d) values by their values.

        Args:
            values: The (T, d) values.

        Returns:
            jax.Array: The values, column j ``lower[j]`` where j is ``EQUAL``.
        """
        return jnp.where(self.modes == ConditionMode.EQUAL, self.lower, values)

    def _log_density_tile(self, x: jax.Array) -> jax.Array:
        """The conditional log density of one tile of values.

        Args:
            x: The (T, d) values; the ``EQUAL`` columns are ignored.

        Returns:
            jax.Array: The (T,) log densities, -inf outside the conditioned
            support; NaN, with NaN derivatives (``_nan_derivative``), where a
            free value is NaN.
        """
        free = self.modes != ConditionMode.EQUAL
        # An EQUAL column's value isn't read, so not even its NaN reaches a
        # derivative (FR-008b)
        t = jnp.where(free, self.parent._marginal_logits(jnp.where(free, x, 0.0)), 0.0)
        safe = _safe_logits(t)
        log_marginals = sum(
            jnp.where(free[j], m._logpdf_logit(safe[:, j]), 0.0)
            for j, m in enumerate(self.parent.marginals)
        )
        interval = self.modes == ConditionMode.INTERVAL
        inside = ~interval | ((x > self.lower) & (x <= self.upper))
        log_density = jnp.where(
            jnp.all(inside, axis=-1),
            self._conditional_logpdf_logits(safe) + log_marginals,
            -jnp.inf,
        )
        reads = jnp.sum(jnp.where(free, _read_values(self.parent, x), 0.0), axis=-1)
        nan = _nan_derivative(jnp.any(jnp.isnan(x) & free, axis=-1), reads)
        return _mask_log_density(log_density, t) + nan

    def _density_tile(self, x: jax.Array) -> jax.Array:
        """The conditional density of one tile of values.

        Args:
            x: The (T, d) values; the ``EQUAL`` columns are ignored.

        Returns:
            jax.Array: The (T,) densities, 0 outside the conditioned support.
        """
        return jnp.exp(self._log_density_tile(x))

    def _cdf_tile(self, x: jax.Array) -> jax.Array:
        """Each variable's conditional CDF at one tile of values.

        Args:
            x: The (T, d) values.

        Returns:
            jax.Array: The (T, d) CDFs, in [0, 1]; NaN where x is NaN, and
            with NaN derivatives (``_nan_derivative``) where a free value is.
        """
        free = self.modes != ConditionMode.EQUAL
        # An EQUAL column's value isn't read, so not even its NaN reaches a
        # derivative (FR-008b)
        t = self.parent._marginal_logits(jnp.where(free, x, 0.0))
        bound = _LogitScale.BOUND.value
        kernel_t = jnp.where(free, _safe_logits(jnp.clip(t, -bound, bound)), 0.0)
        cdf = jnp.clip(self._conditional_cdf_logits(kernel_t), 0.0, 1.0)
        interval = self.modes == ConditionMode.INTERVAL
        below = (t == -jnp.inf) | (interval & (x <= self.lower))
        above = (t == jnp.inf) | (interval & (x >= self.upper))
        cdf = jnp.where(below, 0.0, jnp.where(above, 1.0, cdf))
        step = jnp.where(x >= self.lower, 1.0, 0.0)
        cdf = jnp.where(jnp.isnan(x), jnp.nan, jnp.where(free, cdf, step))
        nan = jnp.isnan(x) & free
        return cdf + _nan_derivative(nan, _read_values(self.parent, x))

    def _ppf_tile(self, p: jax.Array) -> jax.Array:
        """Each variable's conditional quantile at one tile of probabilities.

        The kernel sees p clipped into [0, 1]; ``_quantile_range_rule`` then
        sets the free columns at probabilities outside (0, 1), so the rule of
        FR-016 is the same for every family.

        Args:
            p: The (T, d) probabilities, any float.

        Returns:
            jax.Array: The (T, d) values, ``EQUAL`` columns at their values.
        """
        low, high = self._clamp_bounds()
        t = jnp.clip(self._conditional_ppf_logits(jnp.clip(p, 0.0, 1.0)), low, high)
        ends = _quantile_range_ends(self.modes, *self._interval_logits())
        t = _quantile_range_rule(p, t, ends)
        return self._with_equal_values(self.parent._marginal_values(t))

    # Public evaluators and sampler

    def logpdf(self, x: ArrayLike) -> jax.Array:
        """Return the conditional log density of the non-``EQUAL`` variables.

        The ``EQUAL`` columns of x are ignored, so a NaN there changes
        nothing. The result is finite inside the conditioned support (each
        non-``EQUAL`` variable inside its marginal's support, and inside its
        interval when it has one, the upper end included) and -inf outside it,
        without raising for any float query. It is NaN exactly where a
        non-``EQUAL`` value is NaN, even where another value alone would give
        -inf. It is 0 when every variable is ``EQUAL``, and the model's
        ``logpdf`` when every one is ``FREE``. Runs through query tiles of
        ``_Blocks.QUERY`` points. A new shape of x compiles anew. The class
        docstring says how it can be differentiated.

        Args:
            x: The (..., d) values, each column on its variable's scale.

        Returns:
            jax.Array: The (...) conditional log densities; NaN exactly where
            a non-``EQUAL`` value is NaN.

        Raises:
            ValueError: If the last axis of x isn't ``dim``.
            NotFittedError: If a marginal has no coefficients.
            checkify.JaxRuntimeError: If a marginal's fit is infeasible.
        """  # noqa: DOC502 -- the parent's helpers raise these
        points = self.parent._points(x)
        self.parent._assert_marginals_fitted()
        return _evaluate(
            self, points, ConditionalMetalogCopula._log_density_tile, _Blocks.QUERY
        )

    def pdf(self, x: ArrayLike) -> jax.Array:
        """Return the conditional density, ``exp(logpdf(x))``.

        The class docstring says how it can be differentiated.

        Args:
            x: The (..., d) values; the ``EQUAL`` columns are ignored.

        Returns:
            jax.Array: The (...) densities, 0 outside the conditioned support;
            NaN exactly where a non-``EQUAL`` value is NaN.

        Raises:
            ValueError: If the last axis of x isn't ``dim``.
            NotFittedError: If a marginal has no coefficients.
            checkify.JaxRuntimeError: If a marginal's fit is infeasible.
        """  # noqa: DOC502 -- the parent's helpers raise these
        points = self.parent._points(x)
        self.parent._assert_marginals_fitted()
        return _evaluate(
            self, points, ConditionalMetalogCopula._density_tile, _Blocks.QUERY
        )

    def cdf(self, x: ArrayLike) -> jax.Array:
        """Return each variable's conditional CDF, per dimension.

        Column j is variable j's CDF given the conditions: 0 at or below its
        interval or support, 1 at or above it, and a step at the value for an
        ``EQUAL`` variable (1 from the value up). Column j reads ``x[..., j]``
        alone, so it is NaN exactly where that value is NaN, and no float query
        raises. Runs through query tiles of ``_Blocks.CDF_QUERY`` points. A new
        shape of x compiles anew. The class docstring says how it can be
        differentiated.

        Args:
            x: The (..., d) values, each column on its variable's scale.

        Returns:
            jax.Array: The (..., d) CDFs, in [0, 1]; NaN exactly where x is
            NaN.

        Raises:
            ValueError: If the last axis of x isn't ``dim``.
            NotFittedError: If a marginal has no coefficients.
            checkify.JaxRuntimeError: If a marginal's fit is infeasible.
        """  # noqa: DOC502 -- the parent's helpers raise these
        points = self.parent._points(x)
        self.parent._assert_marginals_fitted()
        return _evaluate(
            self, points, ConditionalMetalogCopula._cdf_tile, _Blocks.CDF_QUERY
        )

    def ppf(self, p: ArrayLike) -> jax.Array:
        """Return each variable's conditional quantile, per dimension.

        Column j is variable j's quantile at ``p[..., j]`` given the
        conditions. One rule holds for every family:

        - an ``EQUAL`` variable returns its value, at any probability, NaN
          included;
        - a free variable's quantile at p in (0, 1) has its copula-scale logit
          clamped as ``_conditional_clamp`` says before the marginal's
          quantile, so it is finite;
        - at exactly 0 or 1 it is the lower or upper end of the variable's
          range under the conditions: for a ``FREE`` variable, the marginal at
          the copula-scale logit -+logit(1 - ``_UniformClamp.EPS``), its
          quantile at about 2**-53 or 1 - 2**-53; for an ``INTERVAL`` one, the
          bound of its interval, through its marginal's CDF logit and back, or
          where that end is infinite or beyond the support the marginal at the
          logit -+``_LogitScale.BOUND``;
        - below 0, above 1 or NaN it is NaN, never an ordinary-looking number.

        XLA reads a subnormal number as 0, so a subnormal probability, negative
        or not, counts as exactly 0. A single metalog's ``ppf`` is stricter, and raises ``ValueError``
        outside (0, 1). Runs through query tiles of ``_Blocks.CDF_QUERY``
        points. A new shape of p compiles anew.

        Args:
            p: The (..., d) probabilities, any float; the rule above gives the
                result outside (0, 1).

        Returns:
            jax.Array: The (..., d) quantiles, column j on variable j's scale;
            NaN in a free column where p is below 0, above 1 or NaN.

        Raises:
            ValueError: If the last axis of p isn't ``dim``.
            NotFittedError: If a marginal has no coefficients.
            checkify.JaxRuntimeError: If a marginal's fit is infeasible.
        """  # noqa: DOC502 -- the parent's helpers raise these
        points = self.parent._points(p)
        self.parent._assert_marginals_fitted()
        return _evaluate(
            self, points, ConditionalMetalogCopula._ppf_tile, _Blocks.CDF_QUERY
        )

    def rvs(self, rv_params: MetalogRandomVariableParameters) -> jax.Array:
        """Draw samples given the conditions.

        Each non-``EQUAL`` variable draws from its ID's stream, as the model's
        ``rvs`` does: the HDR ``variable`` coordinate equal to the ID with draw
        i at trial ``trial + i``, or the jax.random key folded with the ID. An
        ``EQUAL`` variable repeats its value and draws nothing, in this sense:
        the modes are traced, so its stream is computed with the others, but no
        sample depends on it or on its ID. The copula-scale logits are clamped
        as ``_conditional_clamp`` says before each marginal's quantile, so no
        sample is infinite.

        Adding or reordering variables changes no stream. Only the uniform
        streams, not the samples, are guaranteed under a reordering. Under
        ``jax.vmap`` over the seed or the HDR coordinates, each slice is the
        sample of its own parameters alone, bit for bit on one backend. A new
        ``size`` or a new type of ``prng_params`` compiles anew; a new seed or
        HDR coordinate doesn't.

        Args:
            rv_params: The sampling parameters, jax.random or HDR; ``size`` is
                static.

        Returns:
            jax.Array: The (size, d) samples, column j on variable j's scale.

        Raises:
            NotFittedError: If a marginal has no coefficients.
            checkify.JaxRuntimeError: If a marginal's fit is infeasible.
        """  # noqa: DOC502 -- the parent's helper raises these
        self.parent._assert_marginals_fitted()
        return _conditional_sample_values(self, rv_params)

    # Plotting

    def plot(
        self,
        plot_option: CopulaPlotOptions | MetalogPlotOptions,
        *,
        variables: Sequence[int] | None = None,
        labels: Sequence[str] | None = None,
        scenario_labels: Sequence[str] | None = None,
        rv_params: MetalogRandomVariableParameters | None = None,
        scale: CopulaPlotScale = CopulaPlotScale.DATA,
        data: None = None,
        resolution: None = None,
    ) -> "go.Figure":
        """Plot the scenario as an interactive Plotly figure.

        The call is ``Metalog.plot``'s: the plot type comes first and is
        positional, the figure is displayed with ``fig.show()``, through
        Plotly's configured renderer, and then returned, and a scenario whose
        parent has an unfitted marginal raises ``NotFittedError``. ``PDF``,
        ``CDF`` and ``SF`` have the same names and integer values in
        ``CopulaPlotOptions`` and ``MetalogPlotOptions``, and a member of
        either enum is accepted, so ``scenario.plot(MetalogPlotOptions.CDF)``
        works as it does on a ``Metalog``. No file is written.

        Three things differ from ``Metalog.plot``:

        - a value that isn't a plot type raises ``ValueError``, where
          ``Metalog.plot`` returns an empty figure;
        - each variable's window ends at its 0.999 quantile, where
          ``Metalog.plot``'s curve ends at 0.9999;
        - there are further arguments, each optional and keyword-only.

        ``PDF``, ``CDF`` and ``SF`` give one panel per plotted variable, in
        the order of ``variables``, with no limit on their number. Each panel
        holds the marginal's curve, solid gray, from its 0.001 quantile to
        its 0.999 quantile, and then the scenario's content, by the
        variable's mode:

        - ``FREE``: the conditional curve.
        - ``INTERVAL``: the conditional curve, and a vertical mark at each
          finite end of the interval.
        - ``EQUAL``: a vertical mark at the value and no curve; the panel's
          range includes the value.

        A conditional curve is drawn at the scenario's quantiles of 201
        probabilities from 0.001 to 0.999, the values of ``ppf``. ``CDF``
        draws those probabilities, ``SF`` one minus them, and ``PDF`` the
        variable's own density given every condition. The plotted cumulative
        probabilities are within an absolute 1e-10 of ``cdf`` at the plotted
        values, and the densities within a relative 1e-6 of the exact
        conditional density. For an interval whose probability is below
        1e-12, where conditioning itself is best-effort, the curves are still
        drawn and stay valid, but those accuracies aren't promised.

        A batch of scenarios of one model (from ``condition`` with (K, d)
        arrays) is drawn in one figure for ``PDF``, ``CDF`` and ``SF``, at
        most 8 scenarios (``_PlotScenarios.MAX_SCENARIOS``). Each scenario is
        drawn exactly as it is alone, with its own color, dash style and
        legend entry, named by ``scenario_labels`` or ``scenario 0`` onwards;
        a single scenario is named ``conditional``.

        ``SAMPLES`` gives a pair grid of the plotted variables that aren't
        ``EQUAL``, from the scenario's own ``rvs(rv_params)``, with each
        variable's conditional density over its histogram. At most 8 such
        variables are drawn, and one gives a single panel. The title states
        every ``EQUAL`` variable of the scenario, plotted or not, in column
        order, as ``label = value`` with the value to 6 significant digits,
        for example ``column 0 (ID 101) = 14``.

        A scenario has no ``DEPENDENCE`` view, and is drawn on the
        variables' own scales only. The first figure of a kind compiles its
        computations: a batch of another number of scenarios, new condition
        values or another pattern of modes then compiles nothing anew (for
        ``SAMPLES``, another pattern with as many plotted variables that
        aren't ``EQUAL``).

        ``scale``, ``data`` and ``resolution`` are accepted so that giving
        them raises the ``ValueError`` below and not Python's
        unknown-argument error.

        Plotting is a host-side operation on a concrete scenario: it can't
        run inside ``jax.jit``, ``jax.vmap`` or ``jax.grad``, and it takes a
        scenario of one model, not of a batch of fits. Every argument is
        checked before anything is computed for the figure, and a rejected
        call displays nothing and returns no figure. When a call breaks
        several rules, which one the error names isn't promised. The plotting
        module, ``metalog_jax.copula.plot``, is imported by the first call,
        not with the package.

        Args:
            plot_option: The plot type, a member of ``CopulaPlotOptions`` or
                of ``MetalogPlotOptions``. A bare value equal to a member's
                isn't one.
            variables: The column positions to plot, one or more, distinct
                and from 0 to d - 1; None for every column, in column order.
            labels: One label per plotted variable; None for
                ``column {position} (ID {variable_id})``.
            scenario_labels: One name per scenario of a batch; None for
                ``scenario {position}``, counted from 0.
            rv_params: The sampling settings, for ``SAMPLES`` only; None for
                the seed ``_PlotSampling.SEED`` and
                ``_PlotSampling.SAMPLE_SIZE`` samples.
            scale: ``CopulaPlotScale.DATA``, the only scale a scenario has.
            data: Not supported: anything but None is rejected.
            resolution: Not supported: anything but None is rejected.

        Returns:
            go.Figure: The figure, after ``fig.show()``.

        Raises:
            NotFittedError: If a marginal of the parent model isn't fitted.
            ValueError: If a leaf of the scenario, or ``data``, is a JAX
                tracer; ``plot_option`` isn't a member of either plot-type
                enum, or ``scale`` of ``CopulaPlotScale``; it is a scenario
                of a batch of fits (the error says to plot one model of the
                batch); a batch has more than
                ``_PlotScenarios.MAX_SCENARIOS`` scenarios, or is given with
                ``SAMPLES``; ``variables`` is empty, repeats a position, or
                holds anything but integers from 0 to d - 1; with
                ``SAMPLES``, every plotted variable is ``EQUAL``, or more
                than ``_PlotPairGrid.MAX_PAIR_VARIABLES`` aren't; ``labels``
                isn't one string per plotted variable; ``scenario_labels``
                isn't one string per scenario of a batch, or is given for a
                single scenario; ``resolution`` or ``data`` is given;
                ``rv_params`` isn't a ``MetalogRandomVariableParameters``, is
                given with a plot type other than ``SAMPLES``, or holds
                settings the scenario's own sampling operation rejects (the
                error carries that operation's message); ``scale`` is
                ``COPULA``; or the plot type is ``DEPENDENCE``.
            checkify.JaxRuntimeError: If a marginal's fit is infeasible.

        Example:
            >>> import numpy as np
            >>> from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
            >>> from metalog_jax.base import MetalogParameters
            >>> from metalog_jax.copula.fit import fit_copula
            >>> rng = np.random.default_rng(0)
            >>> params = MetalogParameters(
            ...     boundedness=MetalogBoundedness.UNBOUNDED,
            ...     method=MetalogFitMethod.Feasible,
            ...     lower_bound=0.0, upper_bound=0.0, num_terms=5
            ... )
            >>> model = fit_copula(rng.standard_normal((200, 2)), params, (101, 205))
            >>> modes = (ConditionMode.EQUAL.value, ConditionMode.FREE.value)
            >>> scenario = model.condition(modes, (0.3, 0.0), (0.0, 0.0))
            >>> figure = scenario.plot(CopulaPlotOptions.PDF)
            >>> [trace.name for trace in figure.data]
            ['marginal', 'conditional', 'marginal', 'conditional']
            >>> scenario.plot(CopulaPlotOptions.DEPENDENCE)
            Traceback (most recent call last):
                ...
            ValueError: A scenario has no CopulaPlotOptions.DEPENDENCE view: plot \
the dependence of its parent model

        See Also:
            metalog_jax.copula.plot.plot_scenario: The function this calls.
            metalog_jax.base.core.MetalogBase.plot: One variable's plot.
        """  # noqa: DOC502 -- plot_scenario raises these
        # Imported here so that importing the copula doesn't load its plotting
        from metalog_jax.copula import plot as copula_plot

        return copula_plot.plot_scenario(
            self,
            plot_option,
            variables=variables,
            labels=labels,
            scenario_labels=scenario_labels,
            rv_params=rv_params,
            scale=scale,
            data=data,
            resolution=resolution,
        )

    # Saving and loading

    def dumps(self) -> str:
        """Serialize the scenario to JSON.

        The file holds the format name ``"metalog_jax.copula.conditional"``
        and its version, the parent as the object its own ``dumps`` writes,
        the modes by integer value, and ``lower`` and ``upper`` as given, not
        clipped to the support. A ``null`` stands for -inf in ``lower`` and
        +inf in ``upper``. An entry a mode ignores (both ends of a ``FREE``
        variable, the upper end of an ``EQUAL`` one) is written as given when
        it is finite, and as ``null`` otherwise, NaN included, since JSON has
        no token for NaN; the reloaded entry is then the infinity, which no
        output reads. No cached leaf is written: ``loads`` recomputes them. The
        file holds only standard JSON tokens.

        A batched scenario, from (K, d) conditions or a batched model of B
        fits, has a leading batch axis on every leaf; it is detected by
        ``modes`` having a shape other than (d,), and rejected.

        Returns:
            str: The JSON.

        Raises:
            ValueError: If the scenario is batched, an entry a mode reads is
                NaN or the wrong infinity, or the parent's ``dumps`` raises.
        """  # noqa: DOC502 -- the parent's dumps raises it too
        dim = self.parent.dim
        shape = jnp.shape(self.modes)
        if shape != (dim,):
            raise ValueError(
                f"dumps saves one scenario, but modes has shape {shape}, not "
                f"({dim},): a batched scenario can't be serialized; save each "
                "scenario of the batch on its own"
            )
        free = self.modes == ConditionMode.FREE
        payload = {
            "format": _CONDITIONAL_FORMAT_NAME,
            "format_version": _CONDITIONAL_FORMAT_VERSION,
            "parent": json.loads(self.parent.dumps()),
            "modes": [int(mode) for mode in np.asarray(self.modes)],
            "lower": _bounds_json("lower", self.lower, free, -math.inf),
            "upper": _bounds_json(
                "upper", self.upper, self.modes != ConditionMode.INTERVAL, math.inf
            ),
        }
        return json.dumps(payload, allow_nan=False)

    @classmethod
    def loads(cls, json_string: str) -> "ConditionalMetalogCopula":
        """Load a scenario from the JSON that ``dumps`` writes.

        Call it on ``ConditionalMetalogCopula``: it reads the parent's
        ``family`` and returns that family's scenario. Called on a family's
        scenario class, it also checks that the file holds that family. Loading
        checks, in this order, though the order isn't part of the contract,
        nor which error a file with several faults gets:

        1. The text must be JSON in which no object repeats a field, its
           top-level keys exactly those ``dumps`` writes, the format
           ``"metalog_jax.copula.conditional"``, and the version 1 to 1.
        2. The parent loads as ``MetalogCopula.loads`` loads a model, with
           every check it makes but the certificate.
        3. The modes must be a list of integers, and each bound list a list
           of finite numbers and nulls, ``null`` being the one value a saved
           file may hold for a number (FR-013a).
        4. The conditions go through the checks ``condition`` runs, with its
           messages: their shapes, the rules every family shares, and the
           family's own rule on the modes.
        5. Each of the parent's marginals is certified, so the infeasibility
           error is raised only for a file that passes every check above.
        6. The family's ``_condition_single`` computes every cached leaf
           again, with any check that needs them.

        "Identical" outputs after a reload means bit-for-bit, on the same
        backend, platform and library versions. A file loaded by a later
        release, whose tuning constants may differ, gives outputs within the
        documented tolerances instead.

        Fields are read as ``MetalogCopula.loads`` reads them, so a missing
        field is the invalid-file error at every level, and ``NaN``,
        ``Infinity`` and ``null`` are refused in every field but ``lower``
        and ``upper``.

        Args:
            json_string: The JSON that ``dumps`` wrote, or its UTF-8 bytes.

        Returns:
            ConditionalMetalogCopula: The scenario, an instance of the parent
            family's scenario class.

        Raises:
            ValueError: The invalid-file error, for a malformed file: the text
                isn't JSON or the bytes aren't UTF-8; a field is missing,
                unknown or repeated, at any level; a value is of the wrong
                kind, an unknown enum value, or not finite; a count disagrees
                with its list; the format or version is unsupported; the
                parent fails a check of ``MetalogCopula.loads``; a condition
                fails a check of ``condition``; or the family's scenario isn't
                an instance of the class ``loads`` was called on.
            TypeError: If ``json_string`` is neither text nor bytes.
            NotImplementedError: If the parent's family is one the library
                names but can't load yet. Both families load in this release.
            checkify.JaxRuntimeError: The infeasibility error, if a marginal
                fails its certificate, with ``marginal {i}:`` and its
                zero-based position in the message.

        Example:
            >>> import jax.numpy as jnp
            >>> import numpy as np
            >>> from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
            >>> from metalog_jax.base import MetalogParameters
            >>> from metalog_jax.copula.enums import ConditionMode
            >>> from metalog_jax.copula.fit import fit_copula
            >>> data = np.random.default_rng(0).standard_normal((200, 2))
            >>> params = MetalogParameters(
            ...     boundedness=MetalogBoundedness.UNBOUNDED,
            ...     method=MetalogFitMethod.Feasible,
            ...     lower_bound=0.0, upper_bound=0.0, num_terms=3
            ... )
            >>> model = fit_copula(data, params, [101, 205])
            >>> scenario = model.condition(
            ...     [ConditionMode.INTERVAL, ConditionMode.FREE],
            ...     [0.5, -jnp.inf],
            ...     [jnp.inf, jnp.inf],
            ... )
            >>> text = scenario.dumps()
            >>> loaded = ConditionalMetalogCopula.loads(text)
            >>> type(loaded).__name__, loaded.dumps() == text
            ('EmpiricalBetaConditionalMetalogCopula', True)
            >>> bool(np.array_equal(loaded.log_weights, scenario.log_weights))
            True
        """  # noqa: DOC502, DOC503 -- the helpers and the family's hook raise these
        payload = _check_json_keys(
            "A saved copula scenario",
            _parse_saved_json(json_string),
            _CONDITIONAL_SERIALIZED_KEYS,
        )
        _check_format(
            payload["format"],
            payload["format_version"],
            expected_name=_CONDITIONAL_FORMAT_NAME,
            newest_version=_CONDITIONAL_FORMAT_VERSION,
        )
        parent = MetalogCopula._from_json_object(payload["parent"])
        modes, lower, upper = _condition_arrays(parent.dim, *_load_conditions(payload))
        _validate_condition(parent.marginals, modes, lower, upper)
        parent._check_condition_modes(modes)
        _certify_marginals(parent.marginals)
        scenario = parent._condition_single(modes, lower, upper)
        if not isinstance(scenario, cls):
            raise ValueError(
                f"The file holds a {type(scenario).__name__}, which "
                f"{cls.__name__}.loads can't return; load it with "
                "ConditionalMetalogCopula.loads"
            )
        return scenario

    def save(self, path: Path) -> None:
        """Save the scenario to a JSON file: exactly the text ``dumps`` returns.

        A save replaces the file instead of writing into it, as
        ``MetalogBase.save`` does: the text goes to a temporary file with a
        random name in the file's own folder, which then replaces the file in
        one step. A save that raises leaves the file at the path
        byte-for-byte as it was, and no temporary file; if the process is
        stopped mid-save, the file is the complete earlier one or the
        complete new one, and a temporary file ``.metalog_jax-*.tmp`` may be
        left behind. The new file keeps the earlier file's permission bits, a
        file this process may not write is refused, and a new file gets the
        bits an ordinary write gives it. A symbolic link stays, and its
        target is replaced. Ownership, extended attributes and other hard
        links to the earlier file are not preserved.

        Args:
            path: The file to write, UTF-8.

        Raises:
            ValueError: As ``dumps`` does, before the path is touched: for a
                batched one, for example.
            FileNotFoundError: If the folder doesn't exist; nothing is created.
            PermissionError: If this process may not write the folder, or the
                file already at the path.
            OSError: If the write fails otherwise, such as on a full disk: the
                operating system's error, unchanged.
        """  # noqa: DOC502 -- dumps and _save_text raise them
        # dumps runs first, so a model it refuses never touches the path
        _save_text(path, self.dumps())

    @classmethod
    def load(cls, path: Path) -> "ConditionalMetalogCopula":
        """Load a scenario from a file that ``save`` wrote, as ``loads`` does.

        The file is read as UTF-8, whatever the platform's default encoding.
        The operating system's errors are raised unchanged.

        Args:
            path: The file to read, UTF-8.

        Returns:
            ConditionalMetalogCopula: The scenario, an instance of the parent
            family's scenario class.

        Raises:
            ValueError: As ``loads`` does, and for bytes that aren't valid
                UTF-8 (``UnicodeDecodeError``): the invalid-file error.
            NotImplementedError: As ``loads`` does.
            checkify.JaxRuntimeError: As ``loads`` does.
            FileNotFoundError: If nothing is at the path.
            IsADirectoryError: If the path is a folder.
            PermissionError: If this process may not read the file.
        """  # noqa: DOC502 -- loads and _load_text raise these
        return cls.loads(_load_text(path))
