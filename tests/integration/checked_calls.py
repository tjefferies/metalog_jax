# Copyright: Travis Jefferies 2026
"""Checked, compiled calls of a fit, and the rules that compare two results of it.

A direct call and a checked, compiled call of the same fit are compiled separately,
so they round differently, and the Feasible solver amplifies rounding. The rules here
say how far apart two results of one fit may be. They judge residuals and quantiles
that this module computes in NumPy from the coefficients, so that a fit doesn't
judge itself.

Every fit of a batch is compared on its own, on the scale the solver fits: x, ln(x - L),
-ln(U - x) or ln((x - L) / (U - x)), by its boundedness type. The limits hold from 2 to
16 terms.

Functions:
    checked, checked_inside_jit, checked_per_member: The three orders of the transforms.
    member: One member of a batched result or error object.
    message_of: An error object's message, as a direct call words it.
    comparison_data: Datasets of the project benchmark for a boundedness type.
    assert_equivalent: Two results of the same fits are equivalent.
    assert_close_as_a_group: Almost all fits of a large group meet the tight limits.
    assert_same_choice: Two calls chose equally good configurations of a grid.
    chosen_entry: Which entry of a grid extract_best_from_grid returned.
    assert_same_report: Two calls report the same problem, or none.
"""

import dataclasses
from collections.abc import Callable, Iterable
from typing import Any

import jax
import numpy as np
from jax.experimental import checkify
from numpy.typing import ArrayLike

from benchmarks.gpu.data import quantiles
from metalog_jax.base import MetalogBoundedness, MetalogFitMethod, MetalogParameters
from metalog_jax.feasibility import FeasibleFitResult, FeasibleModel, TermOrder
from metalog_jax.feasibility.a_star import BatchFitResult
from metalog_jax.feasibility.engine import term_basis
from metalog_jax.metalog import GridResult, Metalog
from metalog_jax.regression.lasso import LassoModel

# The seed of the project benchmark's plans, benchmarks/cpu/plan.json and
# benchmarks/gpu/plan.json
BENCHMARK_SEED = 59
# The lower and upper bound of comparison_data for each type. A type ignores a bound it
# doesn't have.
BOUNDS = {
    MetalogBoundedness.UNBOUNDED: (0.0, 0.0),
    MetalogBoundedness.STRICTLY_LOWER_BOUND: (0.0, 0.0),
    MetalogBoundedness.STRICTLY_UPPER_BOUND: (0.0, 0.0),
    MetalogBoundedness.BOUNDED: (0.0, 1.0),
}

# OLS and Lasso: over 1,024 fits of each, two ways of compiling a fit moved the residual
# sum of squares by at most 2.9e-12 of itself and a quantile by at most 3.1e-11 of the
# data's range. The limits leave room for other CPUs.
_RESIDUAL_OF_LARGER = 1e-8
_QUANTILE_OF_RANGE = 1e-5
# Below this share of the centered data's sum of squares, a residual sum of squares is
# the rounding error of an exact fit, which has no digits to compare
_EXACT_FIT_OF_CENTERED = 1e-20
# Feasible: over 8,192 fits, two ways of running today's solver on the same data moved
# the residuals by at most 5.0e-8 of the centered data's sum of squares, and a quantile
# by at most 6.3e-4 of the range. The limits are 20 and 8 times that.
_FEASIBLE_RESIDUAL_OF_CENTERED = 1e-6
_FEASIBLE_QUANTILE_OF_RANGE = 5e-3
# The same runs gave 3 of 6,144 Feasible fits one iteration more or fewer
_FEASIBLE_COUNT = 1
# A dataset whose values are all equal has no range to compare with. Its coefficients are
# the value and zeros, up to rounding: they moved by at most 1e-13 of the value at 9
# terms.
_ALL_EQUAL_COEFFICIENT = 1e-10
# KS distances are whole multiples of 1/m, and may differ by one of them. This share of
# 1/m allows for the rounding of the subtraction, and is far below a second multiple.
_KS_ROUNDING = 1e-9
# In a group of at least 256 fits, at most 2 Feasible fits missed the tight limits when
# 43,008 fits were compared. 98% allows 5.
_GROUP_SIZE = 256
_GROUP_SHARE = 0.98
# How many of the fits out of limits a failure message lists
_FITS_SHOWN = 5

# What checkify adds to the message of a failed check
_CHECK_SUFFIX = " (`check` failed)"


def checked(function: Callable) -> Callable:
    """The documented order, ``checkify(jit(f))``. Returns (error, result).

    Build it once per function and call it with new data: a call with the same shapes
    reuses the compiled program.
    """
    return checkify.checkify(jax.jit(function))


def checked_inside_jit(function: Callable) -> Callable:
    """The order ``jit(checkify(f))``. Returns (error, result)."""
    return jax.jit(checkify.checkify(function))


def checked_per_member(function: Callable, in_axes: Any = 0) -> Callable:
    """The order ``jit(vmap(checkify(f)))``, with one error object per member.

    Args:
        function: The call for one member, not vectorized.
        in_axes: The arguments' batch axes, as for ``jax.vmap``.

    Returns:
        The vectorized function. Its error object is batched, as its result is:
        ``member(error, i)`` is member i's own.
    """
    return jax.jit(jax.vmap(checkify.checkify(function), in_axes=in_axes))


def member(batched: Any, index: int | tuple[int, ...]) -> Any:
    """One member of a batched result, or of checked_per_member's error object."""
    return jax.tree.map(lambda leaf: leaf[index], batched)


def message_of(error: checkify.Error) -> str | None:
    """The error object's message without checkify's suffix, or None if it is empty."""
    message = error.get()
    return None if message is None else _without_suffix(message)


def _without_suffix(message: str) -> str:
    """The message as the check words it."""
    return message.replace(_CHECK_SUFFIX, "")


def comparison_data(boundedness: MetalogBoundedness, count: int) -> jax.Array:
    """The first datasets of the project benchmark, inside the type's BOUNDS.

    Args:
        boundedness: The boundedness type to make the data for.
        count: The number of datasets.

    Returns:
        Quantiles at DEFAULT_Y, shape (count, 105). Negating a dataset reverses it, and
        the levels are symmetric about 1/2, so its quantiles are negated and reversed.
    """
    x = quantiles(BENCHMARK_SEED, 0, count)
    if boundedness == MetalogBoundedness.STRICTLY_UPPER_BOUND:
        return -x[:, ::-1]
    if boundedness == MetalogBoundedness.BOUNDED:
        return x / (1.0 + x)
    return x


@dataclasses.dataclass(frozen=True, slots=True)
class _Column:
    """One column of the table of limits: how far apart two results of a fit may be.

    Attributes:
        count: The limit on the difference of the step or iteration counts.
        residual: The limit on the difference of the residual sums of squares, from
            both of them and the centered data's sum of squares.
        quantile: The limit on the difference of a fitted quantile, over the range.
    """

    count: int
    residual: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
    quantile: float


def _tight_residual_limit(direct, checked, centered):
    """A share of the larger one, or no limit where both fits are exact."""
    larger = np.maximum(direct, checked)
    exact = larger < _EXACT_FIT_OF_CENTERED * centered
    return np.where(exact, np.inf, _RESIDUAL_OF_LARGER * larger)


_OLS_AND_LASSO = _Column(
    count=0, residual=_tight_residual_limit, quantile=_QUANTILE_OF_RANGE
)
_FEASIBLE = _Column(
    count=_FEASIBLE_COUNT,
    residual=lambda _direct, _checked, centered: (
        _FEASIBLE_RESIDUAL_OF_CENTERED * centered
    ),
    quantile=_FEASIBLE_QUANTILE_OF_RANGE,
)


@dataclasses.dataclass(frozen=True, slots=True)
class _Row:
    """One quantity of every fit, compared with its limit.

    Attributes:
        quantity: What is compared, for the failure message.
        value: The difference, one entry per fit.
        limit: The most it may be, one entry per fit or one for all.
        applies: The fits the comparison applies to, one entry per fit or one for all.
    """

    quantity: str
    value: np.ndarray
    limit: ArrayLike
    applies: ArrayLike = True

    def failed(self) -> np.ndarray:
        """Whether each fit is out of its limit. A NaN is."""
        return self.applies & ~(self.value <= self.limit)


@dataclasses.dataclass(frozen=True, slots=True)
class _Data:
    """What the fits were fitted to, on the scale the solver fits.

    Attributes:
        design: The basis functions at the levels, shape (..., m, k).
        z: Each fit's quantiles at the levels, shape (*batch, m).
        all_equal: Whether all values of each fit's dataset are equal.
    """

    design: np.ndarray
    z: np.ndarray
    all_equal: np.ndarray


def _coefficients(result: Any) -> np.ndarray:
    """The coefficients of any result, shape (*batch, k)."""
    if isinstance(result, GridResult):
        return np.asarray(result.metalog.a)
    if isinstance(result, Metalog):
        return np.asarray(result.a)
    if isinstance(result, FeasibleFitResult | BatchFitResult):
        return np.asarray(result.a_star)
    if isinstance(result, FeasibleModel | LassoModel):
        return np.asarray(result.weights)
    raise TypeError(f"no rule compares results of type {type(result).__name__}")


def _parameters(result: Any) -> MetalogParameters | None:
    """A metalog's or a grid's parameters, or None for a solver's result."""
    metalog = result.metalog if isinstance(result, GridResult) else result
    return metalog.metalog_params if isinstance(metalog, Metalog) else None


def _is_feasible_method(result: Any) -> bool:
    """Whether the Feasible solver fitted the result."""
    params = _parameters(result)
    if params is not None:
        return params.method == MetalogFitMethod.Feasible
    return isinstance(result, FeasibleFitResult | FeasibleModel | BatchFitResult)


def _per_fit(values: ArrayLike, batch: tuple[int, ...], what: str) -> np.ndarray:
    """Values with axes of length 1 for the batch axes they don't have.

    Args:
        values: One vector per fit along the batch's first axes, or one for all fits.
        batch: The shape of the batch of fits.
        what: What the values are, for the error.

    Returns:
        The values, which broadcast to (*batch, their last axis).

    Raises:
        ValueError: If the values' leading axes aren't the batch's first ones.
    """
    values = np.asarray(values)
    leading = values.shape[:-1]
    if leading != batch[: len(leading)]:
        raise ValueError(
            f"{what} of shape {values.shape} doesn't start with the first axes of the "
            f"fits, whose shape is {batch}"
        )
    missing = (1,) * (len(batch) - len(leading))
    return values.reshape(*leading, *missing, values.shape[-1])


def _solver_scale(
    x: np.ndarray, params: MetalogParameters, batch: tuple[int, ...]
) -> np.ndarray:
    """Quantiles on the scale on which the metalog is unbounded."""
    lower, upper = (
        np.broadcast_to(bound, batch)[..., None]
        for bound in (params.lower_bound, params.upper_bound)
    )
    if params.boundedness == MetalogBoundedness.STRICTLY_LOWER_BOUND:
        return np.log(x - lower)
    if params.boundedness == MetalogBoundedness.STRICTLY_UPPER_BOUND:
        return -np.log(upper - x)
    if params.boundedness == MetalogBoundedness.BOUNDED:
        return np.log((x - lower) / (upper - x))
    return x


def _design(y: np.ndarray, num_terms: int, term_order: TermOrder) -> np.ndarray:
    """The basis functions at levels of shape (..., m), shape (..., m, num_terms)."""
    logit = np.log(y / (1 - y))
    columns = [
        (y - 0.5) ** power * (logit if has_logit else 1.0)
        for power, has_logit in term_basis(num_terms, term_order)
    ]
    return np.stack(columns, axis=-1)


def _fitted_data(
    result: Any,
    x: ArrayLike,
    y: ArrayLike,
    term_order: TermOrder | None,
    precomputed_quantiles: bool,
) -> _Data:
    """What a result's fits were fitted to. The arguments are assert_equivalent's."""
    *batch, num_terms = _coefficients(result).shape
    batch = tuple(batch)
    params = _parameters(result)
    if params is not None:
        term_order = params.term_order
    if term_order is None:
        raise ValueError(f"a {type(result).__name__} doesn't say its term_order")
    x, y = _per_fit(x, batch, "x"), _per_fit(y, batch, "y")
    # Before the quantiles are taken, because interpolating equal samples rounds
    all_equal = np.broadcast_to(np.all(x == x[..., :1], axis=-1), batch)
    if not precomputed_quantiles:
        take = np.vectorize(np.quantile, otypes=[float], signature="(n),(m)->(m)")
        x = take(x, y)
    z = x if params is None else _solver_scale(x, params, batch)
    return _Data(
        design=_design(y, num_terms, term_order),
        z=np.broadcast_to(z, (*batch, y.shape[-1])),
        all_equal=all_equal,
    )


def _assert_same_fields(direct: Any, checked: Any) -> None:
    """Assert the same type, static fields, array shapes and bounds."""
    structures = jax.tree.structure(direct), jax.tree.structure(checked)
    if structures[0] != structures[1]:
        raise AssertionError(
            f"different fields\ndirect\n{structures[0]}\nchecked\n{structures[1]}"
        )
    for (path, a), b in zip(
        jax.tree.leaves_with_path(direct), jax.tree.leaves(checked), strict=True
    ):
        if np.shape(a) != np.shape(b):
            raise AssertionError(
                f"{jax.tree_util.keystr(path)}: shape {np.shape(a)} directly and "
                f"{np.shape(b)} checked"
            )
    params, others = _parameters(direct), _parameters(checked)
    if params is None:
        return
    for name in ("lower_bound", "upper_bound"):
        a, b = getattr(params, name), getattr(others, name)
        if not np.array_equal(a, b):
            raise AssertionError(f"{name}: {a} directly and {b} checked")


def _verdict_rows(direct: Any, checked: Any, all_equal: np.ndarray) -> list[_Row]:
    """The rows of the marks and flags that both results have."""
    # Rounding alone decides whether an OLS or Lasso fit of equal values is certified
    comparable = {"feasible": _is_feasible_method(direct) | ~all_equal}
    rows = []
    for name in ("feasible", "converged", "full_rank"):
        mark = getattr(direct, name, None)
        if mark is not None:
            differs = np.asarray(mark) != np.asarray(getattr(checked, name))
            applies = comparable.get(name, True)
            rows.append(_Row(f"difference of {name}", differs.astype(int), 0, applies))
    return rows


def _fit_rows(
    direct: Any, checked: Any, data: _Data, column: _Column, finite: np.ndarray
) -> list[_Row]:
    """The rows that apply where the coefficients are finite in both results."""
    a, b = _coefficients(direct), _coefficients(checked)
    # Where all values are equal, the coefficients replace the other rows: the solvers
    # then fit rounding errors, which decide the counts and the KS distances
    varied = finite & ~data.all_equal
    rows = [
        _Row(
            "largest difference of a coefficient",
            np.max(np.abs(a - b), axis=-1),
            _ALL_EQUAL_COEFFICIENT * np.max(np.abs(data.z), axis=-1),
            finite & data.all_equal,
        )
    ]
    if getattr(direct, "iterations", None) is not None:
        counts = np.asarray(direct.iterations), np.asarray(checked.iterations)
        gap = np.abs(counts[0] - counts[1])
        rows.append(_Row("difference of the counts", gap, column.count, varied))

    fitted = [np.matmul(data.design, w[..., None])[..., 0] for w in (a, b)]
    residual = [np.sum((f - data.z) ** 2, axis=-1) for f in fitted]
    centered = np.sum((data.z - np.mean(data.z, axis=-1, keepdims=True)) ** 2, axis=-1)
    spread = np.max(data.z, axis=-1) - np.min(data.z, axis=-1)
    rows += [
        _Row(
            "difference of the residual sums of squares",
            np.abs(residual[0] - residual[1]),
            column.residual(*residual, centered),
            varied,
        ),
        _Row(
            "largest difference of a fitted quantile",
            np.max(np.abs(fitted[0] - fitted[1]), axis=-1),
            column.quantile * spread,
            varied,
        ),
    ]
    if isinstance(direct, GridResult):
        rows.append(
            _Row(
                "difference of the KS distances",
                np.abs(np.asarray(direct.ks_dist) - np.asarray(checked.ks_dist)),
                _ks_limit(data.z.shape[-1]),
                varied,
            )
        )
    return rows


def _ks_limit(num_levels: int) -> float:
    """The most two KS distances may differ by: 1/m, for m levels."""
    return (1 + _KS_ROUNDING) / num_levels


def _compared(direct: Any, checked: Any, data: _Data, column: _Column) -> list[_Row]:
    """Every row of a column of limits that applies to two results of the same fits."""
    in_direct, in_checked = (
        np.all(np.isfinite(_coefficients(result)), axis=-1)
        for result in (direct, checked)
    )
    return [
        *_verdict_rows(direct, checked, data.all_equal),
        _Row(
            "difference of whether the coefficients are finite",
            (in_direct != in_checked).astype(int),
            0,
        ),
        *_fit_rows(direct, checked, data, column, in_direct & in_checked),
    ]


def _failures(rows: list[_Row]) -> str:
    """The first fits out of each row's limit, one line per fit, or an empty string."""
    lines = []
    for row in rows:
        failed = [tuple(index.tolist()) for index in np.argwhere(row.failed())]
        limits = np.broadcast_to(row.limit, row.value.shape)
        lines += [
            f"fit {fit}: {row.quantity}: {row.value[fit]}, over the limit {limits[fit]}"
            for fit in failed[:_FITS_SHOWN]
        ]
        if len(failed) > _FITS_SHOWN:
            lines.append(f"{row.quantity}: {len(failed)} fits in all")
    return "\n".join(lines)


def assert_equivalent(
    direct: Any,
    checked: Any,
    x: ArrayLike,
    y: ArrayLike,
    *,
    term_order: TermOrder | None = None,
    precomputed_quantiles: bool = True,
) -> None:
    """Assert that two results of the same fits are equivalent, fit by fit.

    The leading axes of x and y must be the first axes of the results, and a dataset or
    levels shared by every fit have none. Broadcast x yourself if an axis before the
    datasets isn't in it, such as one over bounds: an axis of the same length by chance
    can't be told apart.

    Args:
        direct: The direct call's result: a GridResult, a Metalog, or what
            best_feasible_fit, fit_feasible, solve_batch or fit_lasso returns.
        checked: The checked call's result, without its error object.
        x: The data. For a metalog or a grid, on its own scale; for a solver, the
            quantiles it was given, which are on the unbounded scale already.
        y: The probability levels.
        term_order: The order of a solver's coefficients, which its result doesn't
            say. A metalog's or a grid's own order is used.
        precomputed_quantiles: Whether x holds quantiles at y, not raw samples.

    Raises:
        AssertionError: If the fields or shapes differ, or a fit is out of a limit.
            It lists the fits, what is compared, the value and the limit.
    """
    _assert_same_fields(direct, checked)
    column = _FEASIBLE if _is_feasible_method(direct) else _OLS_AND_LASSO
    # Data that isn't finite gives NaN here, which fails any limit it reaches
    with np.errstate(all="ignore"):
        data = _fitted_data(direct, x, y, term_order, precomputed_quantiles)
        failures = _failures(_compared(direct, checked, data, column))
    if failures:
        raise AssertionError(f"not equivalent\n{failures}")


def assert_close_as_a_group(
    direct: Any,
    checked: Any,
    x: ArrayLike,
    y: ArrayLike,
    *,
    term_order: TermOrder | None = None,
    precomputed_quantiles: bool = True,
) -> None:
    """Assert that at least 98% of each group meet the limits of OLS and Lasso.

    The wide limits of Feasible are for the rare fit, and this shows a general loss of
    precision that they would hide. A group is the datasets along the first axis, for
    one entry of the other axes, so term counts aren't pooled.

    Args:
        direct: The direct call's result, as for assert_equivalent.
        checked: The checked call's result.
        x: The data, as for assert_equivalent.
        y: The probability levels, as for assert_equivalent.
        term_order: The order of a solver's coefficients, as for assert_equivalent.
        precomputed_quantiles: Whether x holds quantiles at y, not raw samples.

    Raises:
        ValueError: If there are fewer than 256 datasets, too few for the rule.
        AssertionError: If the fields or shapes differ, or a group has too few such
            fits.
    """
    _assert_same_fields(direct, checked)
    size = (*_coefficients(direct).shape[:-1], 1)[0]
    if size < _GROUP_SIZE:
        raise ValueError(f"a group has at least {_GROUP_SIZE} fits, not {size}")
    with np.errstate(all="ignore"):
        data = _fitted_data(direct, x, y, term_order, precomputed_quantiles)
        rows = _compared(direct, checked, data, _OLS_AND_LASSO)
    met = ~np.any([row.failed() for row in rows], axis=0)
    share = np.mean(met, axis=0)
    if np.any(share < _GROUP_SHARE):
        raise AssertionError(
            f"the share of each group within the limits of OLS and Lasso is {share}, "
            f"and must be at least {_GROUP_SHARE}\n{_failures(rows)}"
        )


def _entry(choice: ArrayLike) -> tuple[int, ...]:
    """A configuration's index in its grid, from find_best_config's indices."""
    return tuple(np.atleast_1d(np.asarray(choice)).astype(int).tolist())


def assert_same_choice(
    grid: GridResult,
    direct_choice: ArrayLike,
    checked_choice: ArrayLike,
    num_levels: int,
) -> None:
    """Assert that two calls chose the same configuration, or one as good.

    The KS distances of two entries can tie, and a tiny movement of a fit changes one
    by 1/m, so the checked call may choose another feasible fit whose KS distance in the
    direct grid is at most 1/m above the best.

    Args:
        grid: The direct call's grid that the choice was made in. For one dataset's
            choice, that dataset's part of it: ``member(grid, i)``.
        direct_choice: The direct call's indices, as find_best_config returns them.
        checked_choice: The checked call's indices.
        num_levels: The number of probability levels, m.

    Raises:
        AssertionError: If the checked call's choice is another, worse one.
    """
    direct_entry, checked_entry = _entry(direct_choice), _entry(checked_choice)
    if direct_entry == checked_entry:
        return
    feasible, ks_dist = np.asarray(grid.feasible), np.asarray(grid.ks_dist)
    limit = np.min(ks_dist, where=feasible, initial=np.inf) + _ks_limit(num_levels)
    if not (feasible[checked_entry] and ks_dist[checked_entry] <= limit):
        raise AssertionError(
            f"the direct call chose fit {direct_entry} and the checked call fit "
            f"{checked_entry}, which is marked feasible={feasible[checked_entry]} in "
            f"the direct grid; its KS distance there is {ks_dist[checked_entry]}, and "
            f"the limit is {limit}"
        )


def chosen_entry(grid: GridResult, best: GridResult) -> tuple[int, ...]:
    """Which entry of a grid extract_best_from_grid returned, for assert_same_choice.

    Args:
        grid: One dataset's part of the grid that the fit was extracted from. Return
            both from one call: another call's grid doesn't have the same bits.
        best: The fit extract_best_from_grid returned.

    Returns:
        The index of the first entry with the same coefficients and KS distance.

    Raises:
        AssertionError: If the grid has no such entry.
    """
    same = np.all(np.asarray(grid.metalog.a) == np.asarray(best.metalog.a), axis=-1)
    entries = np.argwhere(same & (np.asarray(grid.ks_dist) == np.asarray(best.ks_dist)))
    if not len(entries):
        raise AssertionError(f"the grid doesn't hold the fit {best}")
    return tuple(entries[0].tolist())


def _direct_outcome(function: Callable, args: tuple) -> tuple[Any, str | None]:
    """A direct call's result and None, or None and the message it raises."""
    try:
        return function(*args), None
    # The types that the library's checks on values raise outside transforms
    except (AssertionError, ValueError) as error:
        return None, _without_suffix(str(error))


def assert_same_report(
    function: Callable,
    checked_function: Callable,
    *args: Any,
    alone: Iterable[tuple] = (),
) -> tuple[Any, Any]:
    """Run a direct and a checked call, and assert that both report the same problem.

    The messages must be the same text, with the fits and values they show, or both
    calls must report nothing. If several checks fail in one call, either call may
    report any of them, so ``alone`` gives each problem on its own. Leave it out where
    the rank message must win over the others.

    An OLS or Lasso ``fit`` of a dataset whose values are all equal has no rule here:
    rounding alone decides whether it raises.

    Args:
        function: The direct call.
        checked_function: The checked call, which returns (error, result), such as
            ``checked(function)``. Passed in so that cases can share one compilation.
        *args: The arguments of both.
        alone: The arguments of further direct calls, each with one of the failing
            problems, whose messages are accepted too.

    Returns:
        The direct result, or None if the direct call raised, and the checked result.

    Raises:
        AssertionError: If the reports differ.
    """
    result, expected = _direct_outcome(function, args)
    error, checked_result = checked_function(*args)
    reported = message_of(error)
    if reported != expected:
        accepted = [_direct_outcome(function, problem)[1] for problem in alone]
        if None in (expected, reported) or reported not in accepted:
            raise AssertionError(
                f"the direct call reports\n{expected}\nthe checked call reports\n"
                f"{reported}\nalso accepted\n{accepted}"
            )
    if expected is not None:
        _assert_throws(error)
    return result, checked_result


def _assert_throws(error: checkify.Error) -> None:
    """Assert that throw() raises checkify.JaxRuntimeError, whatever the direct type."""
    try:
        error.throw()
    except checkify.JaxRuntimeError:
        return
    raise AssertionError(f"throw() raises nothing for {error}")
