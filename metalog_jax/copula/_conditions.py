# Copyright: Travis Jefferies 2026
"""The checks every family makes on the conditions of a scenario.

``MetalogCopula.condition`` and the loader of a saved scenario both take a mode
and two bounds for each variable. ``_condition_arrays`` checks their dtype and
shapes, and ``_validate_condition`` checks their values against the marginals'
supports, so a bad call and a hand-edited file fail with the same error.

Functions:
    _support_ends: Each marginal's support ends on the value scale (private).
    _has_condition_shape: Whether a condition array's shape is one condition takes
    (private).
    _condition_shapes: The shapes condition takes, for its shape errors (private).
    _condition_arrays: Check a condition's dtype and shapes (private).
    _assert_columns: Check (..., d) booleans, naming the first failure (private).
    _validate_condition: The condition checks every family shares (private).

See Also:
    metalog_jax.copula.base: ``MetalogCopula.condition``, which calls these.
    metalog_jax.copula.enums: ``ConditionMode``, the modes.
"""

import functools
from collections.abc import Sequence

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from metalog_jax.base.core import MetalogBase
from metalog_jax.base.enums import MetalogBoundedness
from metalog_jax.copula.enums import ConditionMode
from metalog_jax.utils import assert_condition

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
