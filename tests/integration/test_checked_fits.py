# Copyright: Travis Jefferies 2026
"""Fits and grids in a checked, compiled call, against the same direct call.

A checked, compiled call is ``checkify.checkify(jax.jit(f))``, the pattern that the
README documents. tests/integration/checked_calls.py defines when its result is
equivalent to the direct call's, and the first class here tests those rules on results
built by hand, which need no fit.
"""

import dataclasses
import functools
import itertools
import re
import subprocess
import sys
import types
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from jax.experimental import checkify
from numpy.typing import ArrayLike

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogInputData,
    MetalogParameters,
)
from metalog_jax.feasibility import (
    DEFAULT_TERM_ORDER,
    FeasibleFitResult,
    TermOrder,
    best_feasible_fit,
    design_matrix,
    get_engine,
)
from metalog_jax.feasibility.a_star import BatchFitResult, solve_batch
from metalog_jax.grid_search import (
    extract_best_from_grid,
    find_best_config,
    fit_grid,
)
from metalog_jax.metalog import GridResult, Metalog, fit
from metalog_jax.regression.lasso import LassoModel, LassoParameters, fit_lasso
from metalog_jax.utils import DEFAULT_Y
from tests.integration import checked_calls
from tests.integration.test_grid_feasibility import (
    BAD_VALUES,
    NUM_DATASETS,
    good_datasets,
    with_bad_value,
)

NUM_LEVELS = len(DEFAULT_Y)
# Few terms, because compiling a grid takes about twice as long at 9 terms as at 5
TERM_COUNTS = (3, 5)
# Datasets of the comparison data for a grid. With these term counts, some of their
# Feasible fits need no pass and some need one or more, for every boundedness type.
# The first is the dataset of a grid of one, and needs a pass at 5 terms.
DATASETS = (4, 8)
L1_PENALTIES = (0.001, 0.01)
# A penalty above 0 gives the Lasso solver zero coefficients to choose
LASSO = LassoParameters(lam=0.001)


def parameters(
    method: MetalogFitMethod,
    boundedness: MetalogBoundedness = MetalogBoundedness.UNBOUNDED,
    num_terms: int = max(TERM_COUNTS),
    term_order: TermOrder = DEFAULT_TERM_ORDER,
) -> MetalogParameters:
    """Parameters with the bounds of the comparison data."""
    lower, upper = checked_calls.BOUNDS[boundedness]
    return MetalogParameters(
        boundedness=boundedness,
        method=method,
        lower_bound=lower,
        upper_bound=upper,
        num_terms=num_terms,
        term_order=term_order,
    )


# Results built by hand, for the comparison rules

# The two datasets of a built result. Its fits have residuals, so no fit is exact.
_WAVE = np.cos(np.arange(NUM_LEVELS))
_LOGIT = np.log(np.asarray(DEFAULT_Y) / (1 - np.asarray(DEFAULT_Y)))
_Z = np.stack([1 + 2 * _LOGIT + 0.5 * _WAVE, 3 + _LOGIT - 0.2 * _WAVE])
# The fit that the tests move. The other one stays, so a rule must look at each fit.
_MOVED = 1


def _least_squares(z: np.ndarray) -> np.ndarray:
    """The coefficients of the 2-term least-squares fits, shape (len(z), 2)."""
    design = np.stack([np.ones(NUM_LEVELS), _LOGIT], axis=-1)
    return np.linalg.lstsq(design, z.T, rcond=None)[0].T


def _built_grid(params: MetalogParameters, a: np.ndarray) -> GridResult:
    """A grid with these coefficients, whose fits are all marked feasible."""
    batch = a.shape[:-1]
    # fit_grid gives every fit its own bounds
    params = params.replace(
        lower_bound=np.full(batch, params.lower_bound),
        upper_bound=np.full(batch, params.upper_bound),
    )
    is_feasible_method = params.method == MetalogFitMethod.Feasible
    return GridResult(
        metalog=Metalog(metalog_params=params, a=a),
        ks_dist=np.full(batch, 0.1),
        feasible=np.ones(batch, dtype=bool),
        iterations=np.zeros(batch, dtype=int) if is_feasible_method else None,
    )


def _least_squares_grid(method: MetalogFitMethod) -> GridResult:
    """The built grid of the 2-term least-squares fits to _Z."""
    return _built_grid(parameters(method, num_terms=2), _least_squares(_Z))


def _with_entry(result: Any, field: str, index: Any, value: Any) -> Any:
    """The result with one entry of a field replaced."""
    values = np.array(getattr(result, field))
    values[index] = value
    return result.replace(**{field: values})


def _with_coefficient(grid: GridResult, index: tuple, value: float) -> GridResult:
    """The grid with one coefficient replaced."""
    return grid.replace(metalog=_with_entry(grid.metalog, "a", index, value))


def _shifted(grid: GridResult, shift: float) -> GridResult:
    """The grid with the moved fit's quantiles all shifted, on the solver's scale."""
    index = (_MOVED, 0)
    return _with_coefficient(grid, index, grid.metalog.a[index] + shift)


def _from_solver_scale(z: np.ndarray, params: MetalogParameters) -> np.ndarray:
    """The data whose values on the solver's scale are z."""
    lower, upper = params.lower_bound, params.upper_bound
    match params.boundedness:
        case MetalogBoundedness.STRICTLY_LOWER_BOUND:
            return lower + np.exp(z)
        case MetalogBoundedness.STRICTLY_UPPER_BOUND:
            return upper - np.exp(-z)
        case MetalogBoundedness.BOUNDED:
            return (lower + upper * np.exp(z)) / (1 + np.exp(z))
        case _:
            return z


def _solver_results() -> dict[str, Any]:
    """The least-squares fits as a Lasso and as a Feasible solver returns them."""
    a = _least_squares(_Z)
    true, zero = np.ones(len(a), dtype=bool), np.zeros(len(a), dtype=int)
    return {
        "lasso": LassoModel(weights=a, converged=true, iterations=zero),
        "feasible": FeasibleFitResult(
            a_star=a,
            a_ols=a,
            rss_star=zero,
            rss_ols=zero,
            iterations=zero,
            converged=true,
            feasible=true,
            full_rank=true,
            cut_points=a,
        ),
    }


def _positive(value: jax.Array) -> jax.Array:
    """Twice the value, with a check whose message shows it."""
    checkify.check(value > 0, "{value} isn't positive", value=value)
    return 2 * value


_METHODS = [(method.name, method) for method in MetalogFitMethod]
_BOUNDEDNESS = [(boundedness.name, boundedness) for boundedness in MetalogBoundedness]


class ComparisonRulesTest(parameterized.TestCase):
    """Each rule accepts a result just inside its limit and rejects one just outside."""

    def assert_rejected(self, quantity, compare, direct, checked, *args, **kwargs):
        """Check that a rule rejects the pair, whichever is direct, for this reason."""
        for pair in ((direct, checked), (checked, direct)):
            with self.assertRaisesRegex(AssertionError, quantity):
                compare(*pair, *args, **kwargs)

    def assert_accepted(self, compare, direct, checked, *args, **kwargs):
        """Check that a rule accepts the pair, whichever is direct."""
        compare(direct, checked, *args, **kwargs)
        compare(checked, direct, *args, **kwargs)

    @parameterized.named_parameters(_METHODS)
    def test_residual_limit(self, method):
        """The residual limit is 1e-8 of the larger one, and Feasible's is wider."""
        grid = _least_squares_grid(method)
        z = _Z[_MOVED]
        if method == MetalogFitMethod.Feasible:
            limit = 1e-6 * np.sum((z - z.mean()) ** 2)
        else:
            fitted = grid.metalog.a[_MOVED] @ [np.ones(NUM_LEVELS), _LOGIT]
            limit = 1e-8 * np.sum((fitted - z) ** 2)
        # Shifting a least-squares fit by d adds m * d**2 to its residual
        inside, outside = (
            _shifted(grid, np.sqrt(share * limit / NUM_LEVELS))
            for share in (0.99, 1.01)
        )
        compare = checked_calls.assert_equivalent
        self.assert_accepted(compare, grid, inside, _Z, DEFAULT_Y)
        reason = rf"fit \({_MOVED},\): difference of the residual"
        self.assert_rejected(reason, compare, grid, outside, _Z, DEFAULT_Y)

    @parameterized.named_parameters(
        (f"{name}_{bounds_name}", method, boundedness)
        for (name, method), (bounds_name, boundedness) in itertools.product(
            _METHODS, _BOUNDEDNESS
        )
    )
    def test_quantile_limit(self, method, boundedness):
        """A quantile may move by a share of the range, on the scale the solver fits."""
        params = parameters(method, boundedness, num_terms=2)
        # Not the comparison data's bounds, because 0 would hide a bound left out
        params = params.replace(lower_bound=-2.0, upper_bound=3.0)
        grid = _built_grid(params, _least_squares(_Z))
        x = _from_solver_scale(_Z, params)
        share = 5e-3 if method == MetalogFitMethod.Feasible else 1e-5
        limit = share * np.ptp(_Z[_MOVED])
        # Opposite shifts of a least-squares fit have the same residual
        inside, outside = (
            (_shifted(grid, -shift / 2), _shifted(grid, shift / 2))
            for shift in (0.99 * limit, 1.01 * limit)
        )
        compare = checked_calls.assert_equivalent
        self.assert_accepted(compare, *inside, x, DEFAULT_Y)
        self.assert_rejected("fitted quantile", compare, *outside, x, DEFAULT_Y)

    @parameterized.named_parameters(
        (order.name, order) for order in (TermOrder.METALOG_2, TermOrder.KEELIN_2016)
    )
    def test_exact_fit_exception(self, term_order):
        """Residuals below 1e-20 of the centered data aren't compared, in any order."""
        params = parameters(MetalogFitMethod.OLS, num_terms=9, term_order=term_order)
        design = np.asarray(design_matrix(get_engine(9, term_order), DEFAULT_Y))
        a = np.stack([np.arange(1.0, 10.0), np.arange(9.0, 0.0, -1.0)])
        z = a @ design.T
        grid = _built_grid(params, a)
        floor = 1e-20 * np.sum((z[_MOVED] - z[_MOVED].mean()) ** 2)
        inside, outside = (
            _shifted(grid, np.sqrt(share * floor / NUM_LEVELS)) for share in (0.9, 1.1)
        )
        compare = checked_calls.assert_equivalent
        self.assert_accepted(compare, grid, inside, z, DEFAULT_Y)
        self.assert_rejected("residual", compare, grid, outside, z, DEFAULT_Y)

    @parameterized.named_parameters(_METHODS)
    def test_grid_marks_and_ks_distances(self, method):
        """A mark must be the same, and a KS distance may differ by one multiple."""
        grid = _least_squares_grid(method)
        ks_dist = grid.ks_dist[_MOVED]
        one, two = (
            _with_entry(grid, "ks_dist", _MOVED, ks_dist + multiple / NUM_LEVELS)
            for multiple in (1, 2)
        )
        marked = _with_entry(grid, "feasible", _MOVED, False)
        compare = checked_calls.assert_equivalent
        self.assert_accepted(compare, grid, one, _Z, DEFAULT_Y)
        self.assert_rejected("KS distances", compare, grid, two, _Z, DEFAULT_Y)
        self.assert_rejected("of feasible", compare, grid, marked, _Z, DEFAULT_Y)

    def test_count_limits(self):
        """A Feasible count may differ by 1, and a Lasso count may not differ."""
        compare = checked_calls.assert_equivalent
        order = {"term_order": DEFAULT_TERM_ORDER}
        results = _solver_results()
        for name, accepted in (("lasso", 0), ("feasible", 1)):
            direct = results[name]
            inside, outside = (
                _with_entry(direct, "iterations", _MOVED, count)
                for count in (accepted, accepted + 1)
            )
            with self.subTest(name):
                self.assert_accepted(compare, direct, inside, _Z, DEFAULT_Y, **order)
                self.assert_rejected(
                    "counts", compare, direct, outside, _Z, DEFAULT_Y, **order
                )

    @parameterized.named_parameters(
        ("lasso_converged", "lasso", "converged"),
        ("feasible_converged", "feasible", "converged"),
        ("feasible_full_rank", "feasible", "full_rank"),
        ("feasible_mark", "feasible", "feasible"),
    )
    def test_solver_flags(self, name, flag):
        """A solver's flags must be the same."""
        direct = _solver_results()[name]
        self.assert_rejected(
            f"of {flag}",
            checked_calls.assert_equivalent,
            direct,
            _with_entry(direct, flag, _MOVED, False),
            _Z,
            DEFAULT_Y,
            term_order=DEFAULT_TERM_ORDER,
        )

    @parameterized.named_parameters(("nan", np.nan), ("infinite", np.inf))
    def test_coefficients_that_are_not_finite(self, value):
        """They must be so in both results, and then only the marks are compared."""
        grid = _least_squares_grid(MetalogFitMethod.Feasible)
        broken = _with_coefficient(grid, (_MOVED, 1), value)
        other = _with_coefficient(broken, (_MOVED, 0), 100.0)
        other = _with_entry(other, "iterations", _MOVED, 60)
        other = _with_entry(other, "ks_dist", _MOVED, 0.9)
        marked = _with_entry(broken, "feasible", _MOVED, False)
        compare = checked_calls.assert_equivalent
        self.assert_accepted(compare, broken, other, _Z, DEFAULT_Y)
        self.assert_rejected("are finite", compare, grid, broken, _Z, DEFAULT_Y)
        self.assert_rejected("of feasible", compare, broken, marked, _Z, DEFAULT_Y)

    @parameterized.named_parameters(_METHODS)
    def test_all_values_equal(self, method):
        """Only the coefficients are compared, and for Feasible the mark."""
        value = -2.3
        samples = np.full((2, 50), value)
        params = parameters(method, num_terms=2)
        grid = _built_grid(params, np.array([[value, 0.0]] * 2))
        # Far outside the limits of the rows that the coefficients replace
        other = _with_entry(grid, "ks_dist", _MOVED, 0.9)
        if method == MetalogFitMethod.Feasible:
            other = _with_entry(other, "iterations", _MOVED, 5)
        inside, outside = (
            _with_coefficient(other, (_MOVED, 1), share * 1e-10 * abs(value))
            for share in (0.99, 1.01)
        )
        marked = _with_entry(grid, "feasible", _MOVED, False)
        compare = checked_calls.assert_equivalent
        raw = {"precomputed_quantiles": False}
        self.assert_accepted(compare, grid, inside, samples, DEFAULT_Y, **raw)
        self.assert_rejected(
            "a coefficient", compare, grid, outside, samples, DEFAULT_Y, **raw
        )
        if method == MetalogFitMethod.Feasible:
            self.assert_rejected(
                "of feasible", compare, grid, marked, samples, DEFAULT_Y, **raw
            )
        else:
            self.assert_accepted(compare, grid, marked, samples, DEFAULT_Y, **raw)

    def test_fields_must_be_the_same(self):
        """Another method, shape or bound is rejected."""
        grid = _least_squares_grid(MetalogFitMethod.OLS)
        params = grid.metalog.metalog_params
        bounded = Metalog(
            metalog_params=params.replace(lower_bound=params.lower_bound + 1.0),
            a=grid.metalog.a,
        )
        compare = checked_calls.assert_equivalent
        for reason, other in (
            ("different fields", _least_squares_grid(MetalogFitMethod.Lasso)),
            ("shape", checked_calls.member(grid, slice(1))),
            ("lower_bound", grid.replace(metalog=bounded)),
        ):
            with self.subTest(reason):
                self.assert_rejected(reason, compare, grid, other, _Z, DEFAULT_Y)

    def test_arguments_that_can_not_be_compared(self):
        """Data of other fits, or a solver's result without its term order, raises."""
        compare = checked_calls.assert_equivalent
        grid = _least_squares_grid(MetalogFitMethod.OLS)
        with self.assertRaisesRegex(ValueError, "first axes"):
            compare(grid, grid, np.concatenate([_Z, _Z]), DEFAULT_Y)
        lasso = _solver_results()["lasso"]
        with self.assertRaisesRegex(ValueError, "term_order"):
            compare(lasso, lasso, _Z, DEFAULT_Y)

    def test_group_share(self):
        """5 of 256 fits may miss the tight limits, and 6 may not, in each group."""
        z = np.tile(_Z, (128, 1))
        # Two term counts, whose groups aren't pooled
        a = np.repeat(_least_squares(z)[:, None], 2, axis=1)
        params = parameters(MetalogFitMethod.Feasible, num_terms=2)
        grid = _built_grid(params, a)
        five, six = (
            _with_entry(grid, "iterations", (slice(missed), 1), 1) for missed in (5, 6)
        )
        five_in_each = _with_entry(five, "iterations", (slice(5), 0), 1)
        compare = checked_calls.assert_close_as_a_group
        self.assert_accepted(compare, grid, five_in_each, z, DEFAULT_Y)
        self.assert_rejected("share of each group", compare, grid, six, z, DEFAULT_Y)
        # The wide limits accept every one of these fits
        self.assert_accepted(checked_calls.assert_equivalent, grid, six, z, DEFAULT_Y)

    def test_group_size(self):
        """Fewer than 256 fits are too few for the group rule."""
        z = np.tile(_Z, (128, 1))[:255]
        params = parameters(MetalogFitMethod.Feasible, num_terms=2)
        grid = _built_grid(params, _least_squares(z))
        with self.assertRaisesRegex(ValueError, "at least 256 fits, not 255"):
            checked_calls.assert_close_as_a_group(grid, grid, z, DEFAULT_Y)

    def test_same_choice(self):
        """Another choice must be feasible, with a KS distance within 1/m of the best."""
        step = 1 / NUM_LEVELS
        params = parameters(MetalogFitMethod.OLS, num_terms=2)
        grid = _built_grid(params, np.zeros((5, 2))).replace(
            # The first entry is the smallest, but it is infeasible
            ks_dist=np.array([0.0, 0.1, 0.1 + step, 0.1 + 2 * step, 0.1]),
            feasible=np.array([False, True, True, True, False]),
        )
        best = 1
        for choice in (best, 2):
            checked_calls.assert_same_choice(grid, best, choice, NUM_LEVELS)
        # The same entry is the same choice, whatever its mark
        checked_calls.assert_same_choice(grid, 4, 4, NUM_LEVELS)
        for reason, choice in (("the limit is", 3), ("feasible=False", 4)):
            with self.subTest(reason), self.assertRaisesRegex(AssertionError, reason):
                checked_calls.assert_same_choice(grid, best, choice, NUM_LEVELS)

    def test_chosen_entry(self):
        """The entry has the fit's coefficients and KS distance, or none does."""
        params = parameters(MetalogFitMethod.OLS, num_terms=2)
        a = np.array([[[1.0, 2.0], [3.0, 4.0]], [[3.0, 4.0], [3.0, 4.0]]])
        grid = _built_grid(params, a).replace(
            ks_dist=np.array([[0.2, 0.3], [0.2, 0.2]])
        )
        # Entry (0, 1) has the same coefficients, (0, 0) the same KS distance, and
        # (1, 1) comes later
        best = checked_calls.member(grid, (1, 0))
        self.assertEqual(checked_calls.chosen_entry(grid, best), (1, 0))
        with self.assertRaisesRegex(AssertionError, "doesn't hold the fit"):
            checked_calls.chosen_entry(grid, best.replace(ks_dist=np.array(0.4)))

    def test_same_report(self):
        """Two calls that report the same message, or nothing, are accepted."""
        call = checked_calls.checked(_positive)
        good, bad = jnp.array(1.0), jnp.array(-1.0)
        results = checked_calls.assert_same_report(_positive, call, good)
        self.assertEqual([float(result) for result in results], [2.0, 2.0])
        direct, _ = checked_calls.assert_same_report(_positive, call, bad)
        self.assertIsNone(direct)

    def test_different_reports(self):
        """A missing, false or different message is rejected, unless it is alone's."""
        call = checked_calls.checked(_positive)
        good, bad, worse = jnp.array(1.0), jnp.array(-1.0), jnp.array(-2.0)
        for name, direct_value, checked_value in (
            ("missing", bad, good),
            ("false", good, bad),
            ("another_value", bad, worse),
        ):
            with (
                self.subTest(name),
                self.assertRaisesRegex(AssertionError, "the direct call reports"),
            ):
                # The checked call reports on another value than it is given
                checked_calls.assert_same_report(
                    _positive, lambda _, value=checked_value: call(value), direct_value
                )
        checked_calls.assert_same_report(
            _positive, lambda _: call(worse), bad, alone=[(worse,)]
        )
        # A problem on its own doesn't excuse a call that reports nothing
        with self.assertRaisesRegex(AssertionError, "the direct call reports"):
            checked_calls.assert_same_report(
                _positive, lambda _: call(good), bad, alone=[(good,)]
            )

    def test_report_must_throw(self):
        """An error object that holds the message but doesn't raise it is rejected."""
        error, result = checked_calls.checked(_positive)(jnp.array(-1.0))
        silent = types.SimpleNamespace(get=error.get, throw=lambda: None)
        with self.assertRaisesRegex(AssertionError, "raises nothing"):
            checked_calls.assert_same_report(
                _positive, lambda _: (silent, result), jnp.array(-1.0)
            )


# Grids in a checked call


@dataclasses.dataclass(frozen=True, slots=True)
class _Axes:
    """Which axes a grid searches over, two entries on each."""

    datasets: bool
    l1_penalties: bool
    term_counts: bool

    @property
    def name(self) -> str:
        """The axes' names, for a case."""
        used = [name for name, on in dataclasses.asdict(self).items() if on]
        return "_and_".join(used) or "no_axes"

    @property
    def shape(self) -> tuple[int, ...]:
        """The shape of the grid."""
        return (2,) * sum(dataclasses.astuple(self))


def _valid_axes(method: MetalogFitMethod) -> list[_Axes]:
    """Every combination of axes the method accepts: only Lasso has L1 penalties."""
    penalties = (False, True) if method == MetalogFitMethod.Lasso else (False,)
    combinations = itertools.product((False, True), penalties, (False, True))
    return [_Axes(*combination) for combination in combinations]


# Two batches of DATASETS' size, for a vectorized grid
BATCHES = (DATASETS, (9, 0))


@functools.cache
def _comparison_data(boundedness: MetalogBoundedness) -> jax.Array:
    """The datasets that DATASETS and BATCHES choose from, made once."""
    return checked_calls.comparison_data(boundedness, 1 + np.max(BATCHES))


def grid_data(
    boundedness: MetalogBoundedness, datasets: ArrayLike = DATASETS
) -> jax.Array:
    """These datasets of the comparison data, by default the two of every grid."""
    return _comparison_data(boundedness)[np.asarray(datasets)]


def grid_calls(
    method: MetalogFitMethod, boundedness: MetalogBoundedness, axes: _Axes
) -> tuple[Callable, Callable]:
    """The direct and the checked grid over these axes, as functions of the datasets."""
    params = parameters(method, boundedness)
    options = {
        "num_terms": TERM_COUNTS if axes.term_counts else None,
        "l1_penalties": jnp.array(L1_PENALTIES) if axes.l1_penalties else None,
        "lasso_params": LASSO if method == MetalogFitMethod.Lasso else None,
    }

    def grid(x: jax.Array) -> GridResult:
        return fit_grid(x, DEFAULT_Y, params, **options)

    return grid, checked_calls.checked(grid)


@functools.cache
def every_axis_calls(
    method: MetalogFitMethod, boundedness: MetalogBoundedness
) -> tuple[Callable, Callable]:
    """grid_calls with every axis the method has.

    Cached, so that tests which only change the data's values compile nothing. The
    grids with fewer axes aren't, because no other test needs the memory they take.
    """
    return grid_calls(method, boundedness, _valid_axes(method)[-1])


def _grid_cases() -> Iterator[tuple[str, MetalogFitMethod, _Axes, MetalogBoundedness]]:
    """The 16 combinations of method and axes, for each of the 4 boundedness types."""
    for method in MetalogFitMethod:
        for axes, boundedness in itertools.product(
            _valid_axes(method), MetalogBoundedness
        ):
            name = f"{method.name}_{axes.name}_{boundedness.name}"
            yield name, method, axes, boundedness


class CheckedGridTest(parameterized.TestCase):
    """Every combination of method, axes and boundedness type works when checked."""

    @parameterized.named_parameters(_grid_cases())
    def test_grid(self, method, axes, boundedness):
        """The checked grid reports nothing and is equivalent to the direct one."""
        x = grid_data(boundedness)
        if not axes.datasets:
            x = x[0]
        if axes == _valid_axes(method)[-1]:
            grid, checked_grid = every_axis_calls(method, boundedness)
        else:
            grid, checked_grid = grid_calls(method, boundedness, axes)
        direct = grid(x)
        self.assertEqual(direct.ks_dist.shape, axes.shape)
        if method == MetalogFitMethod.Feasible:
            # Otherwise the solver's loop would have nothing to do
            self.assertGreater(np.max(direct.iterations), 0)
        error, result = checked_grid(x)
        self.assertIsNone(checked_calls.message_of(error))
        checked_calls.assert_equivalent(direct, result, x, DEFAULT_Y)


# Grids with every axis their method has, called in other ways


def full_grid(
    x: jax.Array,
    y: jax.Array,
    params: MetalogParameters,
    l1_penalties: jax.Array | None,
    lasso_params: LassoParameters | None,
    **options: Any,
) -> GridResult:
    """The grid over every axis, as a function of all that may be traced."""
    options = {"num_terms": TERM_COUNTS} | options
    return fit_grid(
        x, y, params, l1_penalties=l1_penalties, lasso_params=lasso_params, **options
    )


def lasso_arguments(
    method: MetalogFitMethod,
) -> tuple[jax.Array | None, LassoParameters | None]:
    """full_grid's last two arguments, which are None unless the method is Lasso."""
    if method != MetalogFitMethod.Lasso:
        return None, None
    return jnp.array(L1_PENALTIES), LASSO


def _over(argument: int) -> tuple[int | None, ...]:
    """The in_axes that map one of full_grid's arguments, given by its position."""
    return tuple(0 if i == argument else None for i in range(5))


def _variation_terms(method: MetalogFitMethod) -> tuple[int, ...]:
    """The term counts of a variation that doesn't depend on them.

    A Feasible grid compiles a solver per count, so it gets the one with passes to do.
    """
    return (5,) if method == MetalogFitMethod.Feasible else TERM_COUNTS


# Two sets of probability levels, the second one with more weight on the low values
LEVELS = jnp.stack([jnp.asarray(DEFAULT_Y), jnp.asarray(DEFAULT_Y) ** 1.1])


@functools.cache
def separate_levels_calls(method: MetalogFitMethod) -> tuple[Callable, Callable]:
    """The direct and the checked grid in the 2016 order, as functions of x and y.

    y has a row per dataset. The two orders differ from 7 terms on.
    """
    order = TermOrder.KEELIN_2016
    params = parameters(
        method, MetalogBoundedness.STRICTLY_LOWER_BOUND, term_order=order
    )

    def grid(x: jax.Array, y: jax.Array) -> GridResult:
        return full_grid(x, y, params, *lasso_arguments(method), num_terms=(7,))

    return grid, checked_calls.checked(grid)


@functools.cache
def per_member_calls(method: MetalogFitMethod) -> tuple[Callable, Callable]:
    """The direct unbounded grid of one batch, and the checked one of many batches.

    The checked one has an error object per batch.
    """
    params = parameters(method)

    def grid(x: jax.Array) -> GridResult:
        terms = _variation_terms(method)
        return full_grid(
            x, DEFAULT_Y, params, *lasso_arguments(method), num_terms=terms
        )

    return grid, checked_calls.checked_per_member(grid)


@functools.cache
def _choosing_call() -> Callable:
    """The checked grid with the best configurations chosen inside the call.

    One function for every method, because the method is part of the parameters.
    """

    def choose(*args: Any) -> tuple[GridResult, tuple, list[GridResult]]:
        grid = full_grid(*args)
        best = [extract_best_from_grid(grid, i) for i in range(len(DATASETS))]
        return grid, find_best_config(grid.ks_dist, grid.feasible), best

    return checked_calls.checked(choose)


class _CheckedCallTestCase(parameterized.TestCase):
    """The assertions that the classes below share."""

    def assert_matches(self, direct, outcome, x, y, **options):
        """Check that a checked call reports nothing and gives the direct result."""
        error, result = outcome
        self.assertIsNone(checked_calls.message_of(error))
        checked_calls.assert_equivalent(direct, result, x, y, **options)

    def assert_same_bits(self, expected, actual):
        """Check every field of two fits. Unlike ==, this tells 0.0 from -0.0."""
        for (path, a), b in zip(
            jax.tree.leaves_with_path(jax.device_get(expected)),
            jax.tree.leaves(jax.device_get(actual)),
            strict=True,
        ):
            self.assertEqual(a.dtype, b.dtype)
            self.assertTrue(
                a.tobytes() == b.tobytes(), f"{jax.tree_util.keystr(path)}: {a}, {b}"
            )


class CheckedVariationsTest(_CheckedCallTestCase):
    """The variations of data, arguments and transforms, each once per method."""

    # Compiling takes nearly all the time, so a test combines what doesn't interact:
    # - data: the 2016 order with separate levels; raw samples with a batch per member
    # - traced arguments: all of them in one call, which also chooses the best
    #   configurations
    # - one more vmap: a level for each argument in one call, with one dataset per
    #   member; and a batch per member
    # - the order of the transforms: checkify(jit(f)), unless the test's docstring
    #   gives another

    @parameterized.named_parameters(_METHODS)
    def test_2016_order_and_separate_levels(self, method):
        """The other term order, with a row of probability levels per dataset."""
        x = grid_data(MetalogBoundedness.STRICTLY_LOWER_BOUND)
        grid, checked_grid = separate_levels_calls(method)
        self.assert_matches(grid(x, LEVELS), checked_grid(x, LEVELS), x, LEVELS)

    @parameterized.named_parameters(_METHODS)
    def test_traced_arguments_and_choice(self, method):
        """All that may be traced is, and the choice is the direct grid's."""
        # The levels, the penalties, and whole parameter objects, which hold the bounds
        # and Lasso's settings
        boundedness = MetalogBoundedness.BOUNDED
        x = grid_data(boundedness)
        args = (x, DEFAULT_Y, parameters(method, boundedness), *lasso_arguments(method))
        direct = full_grid(*args)
        error, (result, (choice, _), best) = _choosing_call()(*args)
        self.assert_matches(direct, (error, result), x, DEFAULT_Y)
        direct_choice, _ = find_best_config(direct.ks_dist, direct.feasible)
        checked_calls.assert_same_choice(direct, direct_choice, choice, NUM_LEVELS)
        for i, checked_best in enumerate(best):
            part = checked_calls.member(direct, i)
            checked_calls.assert_same_choice(
                part,
                checked_calls.chosen_entry(part, extract_best_from_grid(direct, i)),
                checked_calls.chosen_entry(
                    checked_calls.member(result, i), checked_best
                ),
                NUM_LEVELS,
            )

    @parameterized.named_parameters(
        (method.name, method)
        for method in (MetalogFitMethod.OLS, MetalogFitMethod.Lasso)
    )
    def test_choice_without_a_feasible_fit(self, method):
        """The best KS distance is infinite if the marks leave no fit to choose."""
        boundedness = MetalogBoundedness.BOUNDED
        x = jnp.full_like(grid_data(boundedness), jnp.nan)
        error, (result, (_, best_ks), best) = _choosing_call()(
            x, DEFAULT_Y, parameters(method, boundedness), *lasso_arguments(method)
        )
        self.assertIsNone(checked_calls.message_of(error))
        self.assertFalse(np.any(result.feasible))
        self.assertEqual([best_ks, *(fit.ks_dist for fit in best)], [np.inf] * 3)

    @parameterized.named_parameters(_METHODS)
    def test_vectorized_over_each_argument(self, method):
        """One level of vmap each over levels, bounds, penalties and datasets."""
        boundedness = MetalogBoundedness.BOUNDED
        x = grid_data(boundedness)
        # The first pair holds the data tightly, and the second one loosely
        bounds = parameters(method, boundedness).replace(
            lower_bound=jnp.array([0.0, -0.1]), upper_bound=jnp.array([1.0, 1.2])
        )
        penalties, lasso_params = lasso_arguments(method)
        # Each level maps one argument and shares the others. The innermost grid has one
        # dataset per member.
        grid = functools.partial(full_grid, num_terms=_variation_terms(method))
        function = jax.vmap(grid, in_axes=_over(0))
        shape = (2, 2)
        if method == MetalogFitMethod.Lasso:
            penalties = jnp.stack([penalties, 10 * penalties])
            function = jax.vmap(function, in_axes=_over(3))
            shape = (2, 2, 2)
        function = jax.vmap(jax.vmap(function, in_axes=_over(2)), in_axes=_over(1))
        error, result = checked_calls.checked(function)(
            x, LEVELS, bounds, penalties, lasso_params
        )
        self.assertIsNone(checked_calls.message_of(error))
        for index in np.ndindex(shape):
            level, bound, *penalty = index
            with self.subTest(index):
                y = LEVELS[level]
                # A batch gives the shape that vectorizing over its datasets gives
                direct = grid(
                    x,
                    y,
                    checked_calls.member(bounds, bound),
                    penalties[penalty[0]] if penalty else None,
                    lasso_params,
                )
                checked_calls.assert_equivalent(
                    direct, checked_calls.member(result, index), x, y
                )

    @parameterized.named_parameters(_METHODS)
    def test_vectorized_batches_of_raw_samples(self, method):
        """A batch per member, with raw samples, in the order jit(checkify(f))."""
        boundedness = MetalogBoundedness.STRICTLY_UPPER_BOUND
        # Samples aren't sorted, and there needn't be one per level
        samples = grid_data(boundedness, BATCHES)[..., 100::-1]
        params = parameters(method, boundedness)

        def grid(x: jax.Array) -> GridResult:
            return full_grid(
                x,
                DEFAULT_Y,
                params,
                *lasso_arguments(method),
                num_terms=_variation_terms(method),
                precomputed_quantiles=False,
            )

        error, result = checked_calls.checked_inside_jit(jax.vmap(grid))(samples)
        for i, batch in enumerate(samples):
            self.assert_matches(
                grid(batch),
                (error, checked_calls.member(result, i)),
                batch,
                DEFAULT_Y,
                precomputed_quantiles=False,
            )

    @parameterized.named_parameters(_METHODS)
    def test_error_object_per_member(self, method):
        """A batch per member, in the order jit(vmap(checkify(f)))."""
        batches = grid_data(MetalogBoundedness.UNBOUNDED, BATCHES)
        grid, checked_grids = per_member_calls(method)
        outcomes = checked_grids(batches)
        for i, batch in enumerate(batches):
            self.assert_matches(
                grid(batch), checked_calls.member(outcomes, i), batch, DEFAULT_Y
            )


class TracedArgumentsTest(_CheckedCallTestCase):
    """Calls whose datasets are fixed, with something else traced, or nothing."""

    # The fewest terms with which the solver has a pass to do for every boundedness type
    NUM_TERMS = 5

    @parameterized.named_parameters(
        *(
            (f"Feasible_{name}", MetalogFitMethod.Feasible, boundedness)
            for name, boundedness in _BOUNDEDNESS
        ),
        *(
            (method.name, method, MetalogBoundedness.UNBOUNDED)
            for method in (MetalogFitMethod.OLS, MetalogFitMethod.Lasso)
        ),
    )
    def test_grid_of_fixed_datasets(self, method, boundedness):
        """The levels are traced, in a direct and in a checked call, or nothing is."""
        x = grid_data(boundedness)
        params = parameters(method, boundedness, num_terms=self.NUM_TERMS)
        _, lasso_params = lasso_arguments(method)

        def grid(y: jax.Array) -> GridResult:
            return fit_grid(x, y, params, lasso_params=lasso_params)

        direct = [grid(y) for y in LEVELS]
        over_levels = jax.vmap(grid)
        with self.subTest("levels_traced_directly"):
            result = over_levels(LEVELS)
            for i, y in enumerate(LEVELS):
                checked_calls.assert_equivalent(
                    direct[i], checked_calls.member(result, i), x, y
                )
        with self.subTest("levels_traced_in_a_checked_call"):
            error, result = checked_calls.checked(over_levels)(LEVELS)
            for i, y in enumerate(LEVELS):
                outcome = error, checked_calls.member(result, i)
                self.assert_matches(direct[i], outcome, x, y)
        with self.subTest("nothing_traced_in_a_checked_call"):
            # The compiled function has an argument, which the grid doesn't use
            y = LEVELS[0]
            outcome = checked_calls.checked(lambda _: grid(y))(0.0)
            self.assert_matches(direct[0], outcome, x, y)

    def test_solve_batch(self):
        """The quantiles, the design matrix, or both are fixed in a checked call."""
        engine = get_engine(self.NUM_TERMS, DEFAULT_TERM_ORDER)
        x = grid_data(MetalogBoundedness.UNBOUNDED)
        design = design_matrix(engine, DEFAULT_Y)

        def solve(design: jax.Array, x: jax.Array) -> BatchFitResult:
            return solve_batch(engine, design, x, shared=True)

        direct = solve(design, x)
        self.assertGreater(np.max(direct.iterations), 0)
        for name, function, argument in (
            ("quantiles_fixed", lambda traced: solve(traced, x), design),
            ("design_fixed", lambda traced: solve(design, traced), x),
            ("both_fixed", lambda _: solve(design, x), 0.0),
        ):
            with self.subTest(name):
                outcome = checked_calls.checked(function)(argument)
                self.assert_matches(
                    direct, outcome, x, DEFAULT_Y, term_order=DEFAULT_TERM_ORDER
                )


def _equivalence_cases() -> Iterator[
    tuple[str, MetalogFitMethod, MetalogBoundedness, TermOrder]
]:
    """Every method and boundedness type, and the 2016 order for unbounded fits."""
    for method in MetalogFitMethod:
        for name, boundedness in _BOUNDEDNESS:
            yield f"{method.name}_{name}", method, boundedness, DEFAULT_TERM_ORDER
        unbounded = MetalogBoundedness.UNBOUNDED
        yield f"{method.name}_2016_order", method, unbounded, TermOrder.KEELIN_2016


class CheckedEquivalenceTest(_CheckedCallTestCase):
    """Many datasets, whose fits need different numbers of passes, in one batch."""

    # The smallest group whose rare differences the group rule can judge
    NUM_DATASETS = 256
    # Rounding matters more at 9 terms, which the classes above leave to this one
    TERM_COUNTS = (5, 9)

    @parameterized.named_parameters(_equivalence_cases())
    def test_every_fit(self, method, boundedness, term_order):
        """Each fit, each group of fits and each best configuration is equivalent."""
        x = checked_calls.comparison_data(boundedness, self.NUM_DATASETS)
        params = parameters(method, boundedness, term_order=term_order)
        _, lasso_params = lasso_arguments(method)

        def grid(x: jax.Array) -> GridResult:
            return fit_grid(
                x,
                DEFAULT_Y,
                params,
                num_terms=self.TERM_COUNTS,
                lasso_params=lasso_params,
                # So that a direct Feasible batch compiles one size, not several
                chunk_size=64,
            )

        direct = grid(x)
        if method == MetalogFitMethod.Feasible:
            # Members that finish at once wait for others that need several passes
            self.assertEqual(np.min(direct.iterations), 0)
            self.assertGreater(np.max(direct.iterations), 2)
        error, result = checked_calls.checked(grid)(x)
        self.assert_matches(direct, (error, result), x, DEFAULT_Y)
        checked_calls.assert_close_as_a_group(direct, result, x, DEFAULT_Y)
        self._assert_same_choices(direct, result)

    def _assert_same_choices(self, direct, result):
        """Check the best configuration of each dataset, and of the whole grid."""
        # NumPy arrays, because taking 256 members of JAX arrays is slow
        direct = jax.device_get(direct)
        # Vectorized, a dataset without a feasible fit doesn't raise
        choose = jax.vmap(find_best_config)
        choices, checked_choices = (
            choose(grid.ks_dist, grid.feasible)[0] for grid in (direct, result)
        )
        for i in range(self.NUM_DATASETS):
            checked_calls.assert_same_choice(
                checked_calls.member(direct, i),
                choices[i],
                checked_choices[i],
                NUM_LEVELS,
            )
        choice, checked_choice = (
            find_best_config(grid.ks_dist, grid.feasible)[0]
            for grid in (direct, result)
        )
        checked_calls.assert_same_choice(direct, choice, checked_choice, NUM_LEVELS)


# What a checked call reports when a dataset breaks a rule


# With a bound of any type and TERM_COUNTS: two datasets that every method fits without
# a problem, and one whose OLS and Lasso fits of 5 terms are infeasible
GOOD_DATASETS = (0, 1)
INFEASIBLE_DATASET = 4

# The methods whose fits can be infeasible with ordinary data
_OLS_AND_LASSO = [case for case in _METHODS if case[1] != MetalogFitMethod.Feasible]

# Words that tell the messages apart
RANK = "basis matrix is rank deficient"
ASCENDING = "must be strictly ascending"
CERTIFICATE = "failed the feasibility certificate"
DENSITY = "PDF returned a non-positive value"
# What fit reports for a value that isn't finite on the scale the solver fits
NOT_FINITE = {
    MetalogFitMethod.OLS: CERTIFICATE,
    MetalogFitMethod.Lasso: "coefficients aren't finite",
    MetalogFitMethod.Feasible: "could not certify its fit as feasible",
}


def few_levels(count: int) -> np.ndarray:
    """As many levels as DEFAULT_Y has, but with only this many distinct values."""
    distinct = np.linspace(0.25, 0.75, count)
    return distinct[np.arange(NUM_LEVELS) * count // NUM_LEVELS]


def _changed(values: ArrayLike, entries: Any, new: ArrayLike) -> np.ndarray:
    """A copy of the values with some entries replaced."""
    values = np.array(values)
    values[entries] = new
    return values


def _out_of_order(values: ArrayLike) -> np.ndarray:
    """A copy of the values with two neighbors swapped."""
    return _changed(values, [50, 51], np.asarray(values)[[51, 50]])


# Levels that MetalogInputData.from_values refuses, with its message
BAD_LEVELS = {
    "levels out of order": (_out_of_order(DEFAULT_Y), ASCENDING),
    "a level of 0": (_changed(DEFAULT_Y, 0, 0.0), "minimum 0.0 must be strictly"),
    "a level above 1": (_changed(DEFAULT_Y, -1, 1.5), "maximum 1.5 must be strictly"),
}
# from_values refuses equal levels. These are far enough apart for it, and too close for
# a fit of 5 terms.
CLOSE_LEVELS = few_levels(2) + 2e-12 * np.arange(NUM_LEVELS)


@functools.cache
def raising_grid_calls(method: MetalogFitMethod) -> tuple[Callable, Callable]:
    """The direct and the checked bounded grid that is asked to raise.

    Both are functions of x and y, and y has a row per dataset.
    """
    params = parameters(method, MetalogBoundedness.BOUNDED)

    def grid(x: jax.Array, y: jax.Array) -> GridResult:
        return full_grid(x, y, params, *lasso_arguments(method), on_infeasible="raise")

    return grid, checked_calls.checked(grid)


def _fit_function(
    method: MetalogFitMethod, boundedness: MetalogBoundedness, *, raw: bool
) -> Callable:
    """The fit of one dataset, as a function of x, y and Lasso's settings or None."""
    params = parameters(method, boundedness)

    def fit_one(x: jax.Array, y: jax.Array, lasso: LassoParameters | None) -> Metalog:
        return fit(MetalogInputData.from_values(x, y, not raw), params, lasso)

    return fit_one


@functools.cache
def fit_batch_calls(method: MetalogFitMethod) -> tuple[Callable, Callable]:
    """The direct and the checked vectorized fit of quantiles with a lower bound."""
    boundedness = MetalogBoundedness.STRICTLY_LOWER_BOUND
    function = jax.vmap(_fit_function(method, boundedness, raw=False))
    return function, checked_calls.checked(function)


@functools.cache
def fit_samples_calls(method: MetalogFitMethod) -> tuple[Callable, Callable]:
    """The direct and the checked fit of one set of raw samples with an upper bound."""
    boundedness = MetalogBoundedness.STRICTLY_UPPER_BOUND
    function = _fit_function(method, boundedness, raw=True)
    return function, checked_calls.checked(function)


def _lasso_settings(
    method: MetalogFitMethod, num_iters: ArrayLike
) -> LassoParameters | None:
    """LASSO with these step limits, one per fit, or None for another method."""
    if method != MetalogFitMethod.Lasso:
        return None
    limits = jnp.asarray(num_iters)
    # Arrays, so that every limit uses the same compiled call
    settings = jax.tree.map(lambda leaf: jnp.full(limits.shape, leaf), LASSO)
    return settings.replace(num_iters=limits)


class CheckedReportTest(_CheckedCallTestCase):
    """One dataset with a problem: both calls give the same report, or none."""

    # Enough steps for every Lasso fit here, and too few for any
    ENOUGH_STEPS, ONE_STEP = LASSO.num_iters, 1
    POSITIONS = range(len(GOOD_DATASETS))

    def assert_report(self, calls, args, expected):
        """Check both calls' report: a message with these words, or None for none.

        Returns the direct result, or None if it raised, and the checked one.
        """
        direct, checked_function = calls
        raised = []

        def recorded(*args):
            try:
                return direct(*args)
            except Exception as error:
                raised.append(str(error))
                raise

        results = checked_calls.assert_same_report(recorded, checked_function, *args)
        if expected is None:
            self.assertEmpty(raised)
        else:
            self.assertLen(raised, 1)
            self.assertIn(expected, raised[0])
        return results

    def batch(self, boundedness, position, *, x=None, y=None):
        """Two good datasets and their levels, with one dataset's x or y replaced."""
        xs = np.array(grid_data(boundedness, GOOD_DATASETS))
        ys = np.stack([DEFAULT_Y] * len(xs))
        if x is not None:
            xs[position] = x
        if y is not None:
            ys[position] = y
        return xs, ys

    def bad_datasets(self, boundedness):
        """A dataset for each of BAD_VALUES, by name."""
        good = grid_data(boundedness, GOOD_DATASETS[0])
        return {
            name: _changed(good, level, value)
            for name, (level, value) in BAD_VALUES[boundedness].items()
        }

    @parameterized.named_parameters(_METHODS)
    def test_flagged_grid(self, method):
        """A grid reports rank, but not for Lasso, and marks what else is invalid."""
        calls = separate_levels_calls(method)
        for position in self.POSITIONS:
            with self.subTest("rank deficient", position=position):
                self.check_rank_deficient_dataset(method, calls, position)
            # Whether a Feasible grid marks a fit is FeasibleGridFlagTest's subject
            if method != MetalogFitMethod.Feasible:
                self.check_marks(method, calls, position)

    def check_rank_deficient_dataset(self, method, calls, position):
        """Check the report on a dataset with fewer distinct levels than terms."""
        boundedness = MetalogBoundedness.STRICTLY_LOWER_BOUND
        args = self.batch(boundedness, position, y=few_levels(2))
        if method == MetalogFitMethod.Lasso:
            results = self.assert_report(calls, args, None)
            checked_calls.assert_equivalent(*results, *args)
            return
        # The grid has one term count
        full_rank = np.arange(len(GOOD_DATASETS))[:, None] != position
        self.assert_report(calls, args, f"full_rank = {full_rank}")

    def check_marks(self, method, calls, position):
        """Check that an invalid fit is marked, and that the data has no other check."""
        boundedness = MetalogBoundedness.STRICTLY_LOWER_BOUND
        # name: (what is replaced, the message, whether every fit is marked)
        problems = {
            name: ({"x": x}, None, True)
            for name, x in self.bad_datasets(boundedness).items()
        }
        if method == MetalogFitMethod.OLS:
            # Lasso's fits of 7 terms to ordinary data are all feasible
            infeasible = grid_data(boundedness, INFEASIBLE_DATASET)
            problems["infeasible"] = {"x": infeasible}, None, True
        good = grid_data(boundedness, GOOD_DATASETS[0])
        problems["quantiles out of order"] = {"x": _out_of_order(good)}, None, False
        for name, (y, _) in BAD_LEVELS.items():
            # The basis isn't finite at a level outside (0, 1)
            infinite = y.min() <= 0 or y.max() >= 1
            has_rank = method == MetalogFitMethod.Lasso or not infinite
            problems[name] = {"y": y}, None if has_rank else RANK, infinite
        for name, (changes, message, marked) in problems.items():
            args = self.batch(boundedness, position, **changes)
            with self.subTest(name, position=position):
                direct, result = self.assert_report(calls, args, message)
                if message is None:
                    checked_calls.assert_equivalent(direct, result, *args)
                    if marked:
                        self.assertFalse(np.any(result.feasible[position]))

    @parameterized.named_parameters(_OLS_AND_LASSO)
    def test_grid_asked_to_raise(self, method):
        """The message shows the marks, which the checked grid has next to it."""
        boundedness = MetalogBoundedness.BOUNDED
        calls = raising_grid_calls(method)
        params = parameters(method, boundedness)
        datasets = self.bad_datasets(boundedness)
        datasets["infeasible"] = grid_data(boundedness, INFEASIBLE_DATASET)
        for (name, x), position in itertools.product(datasets.items(), self.POSITIONS):
            args = self.batch(boundedness, position, x=x)
            with self.subTest(name, position=position):
                flagged = full_grid(*args, params, *lasso_arguments(method))
                self.assertFalse(np.all(flagged.feasible[position]))
                self.assertTrue(np.all(flagged.feasible[1 - position]))
                message = f"feasible = {np.asarray(flagged.feasible)}"
                _, result = self.assert_report(calls, args, message)
                checked_calls.assert_equivalent(flagged, result, *args)

    def test_rank_message_of_a_grid_asked_to_raise(self):
        """It comes before the marks' message, and shows which term count fails."""
        calls = raising_grid_calls(MetalogFitMethod.OLS)
        for position in self.POSITIONS:
            # Enough distinct levels for the first term count only
            x, y = self.batch(MetalogBoundedness.BOUNDED, position, y=few_levels(4))
            # The other dataset can't be fitted, so its marks would raise too
            args = _changed(x, (1 - position, 3), np.nan), y
            full_rank = np.full((len(GOOD_DATASETS), len(TERM_COUNTS)), True)
            full_rank[position, 1] = False
            with self.subTest(position=position):
                self.assert_report(calls, args, f"full_rank = {full_rank}")

    def test_fewer_levels_than_terms(self):
        """A Feasible grid reports rank, and no such fit is certified."""
        y = np.array([0.25, 0.5, 0.75])
        x = np.array([[1.0, 2.0, 4.0], [2.0, 3.0, 5.0]])
        enough, too_many = len(y), len(y) + 1
        params = parameters(MetalogFitMethod.Feasible, num_terms=too_many)
        # name: (the datasets, the grid's options, which fits have full rank)
        grids = {
            "one dataset": (x[0], {}, False),
            "batch": (x, {"on_infeasible": "raise"}, [False, False]),
            "term counts": (x, {"num_terms": (enough, too_many)}, [[True, False]] * 2),
        }
        for name, (data, options, full_rank) in grids.items():
            grid = functools.partial(fit_grid, y=y, params=params, **options)
            calls = grid, checked_calls.checked(grid)
            with self.subTest(name):
                message = f"full_rank = {np.array(full_rank)}"
                _, result = self.assert_report(calls, (data,), message)
                np.testing.assert_array_equal(result.feasible, full_rank)

        def fit_one(x: jax.Array) -> Metalog:
            return fit(MetalogInputData.from_values(x, y, True), params)

        with self.subTest("fit"):
            # The shapes alone show it, so both calls raise and there is no error object
            messages = []
            for call in fit_one, checked_calls.checked(fit_one):
                with self.assertRaises(AssertionError) as raised:
                    call(x[0])
                messages.append(str(raised.exception))
            self.assertIn(f"greater than or equal to '{too_many}'", messages[0])
            self.assertEqual(*messages)

        with self.subTest("best_feasible_fit"):
            result = best_feasible_fit(x[0], y, too_many)
            self.assertFalse(result.full_rank)
            self.assertFalse(result.feasible)

    def test_lasso_grid_of_ordinary_data(self):
        """An infeasible fit is only marked, and stopping early isn't reported."""
        method, boundedness = MetalogFitMethod.Lasso, MetalogBoundedness.BOUNDED
        calls = full_grid, _choosing_call()
        penalties, lasso_params = lasso_arguments(method)
        stopping = lasso_params.replace(num_iters=self.ONE_STEP)
        infeasible = grid_data(boundedness, INFEASIBLE_DATASET)
        for position in self.POSITIONS:
            x, _ = self.batch(boundedness, position, x=infeasible)
            args = x, DEFAULT_Y, parameters(method, boundedness), penalties
            # Otherwise the second case wouldn't stop early
            solved, stopped = (
                full_grid(*args, settings).metalog.a
                for settings in (lasso_params, stopping)
            )
            self.assertFalse(np.allclose(solved, stopped))
            for name, settings in (("solved", lasso_params), ("stopped", stopping)):
                with self.subTest(name, position=position):
                    direct, (result, *_) = self.assert_report(
                        calls, (*args, settings), None
                    )
                    checked_calls.assert_equivalent(direct, result, x, DEFAULT_Y)
                    if name == "solved":
                        self.assertFalse(np.all(result.feasible[position]))

    def fit_problems(self, method):
        """What is replaced and the message, for each problem of a fit of quantiles."""
        boundedness = MetalogBoundedness.STRICTLY_LOWER_BOUND
        good = grid_data(boundedness, GOOD_DATASETS[0])
        datasets = self.bad_datasets(boundedness)
        problems = {
            "no problem": ({}, None),
            "not a number": ({"x": datasets.pop("not a number")}, ASCENDING),
            "quantiles out of order": ({"x": _out_of_order(good)}, ASCENDING),
        }
        problems |= {
            name: ({"x": x}, NOT_FINITE[method]) for name, x in datasets.items()
        }
        problems |= {
            name: ({"y": y}, message) for name, (y, message) in BAD_LEVELS.items()
        }
        is_lasso = method == MetalogFitMethod.Lasso
        problems["rank deficient"] = {"y": CLOSE_LEVELS}, None if is_lasso else RANK
        is_feasible = method == MetalogFitMethod.Feasible
        problems["infeasible"] = (
            {"x": grid_data(boundedness, INFEASIBLE_DATASET)},
            None if is_feasible else CERTIFICATE,
        )
        # A valid fit, whose largest quantiles are so far apart that the density
        # there is less than the smallest number above 0. exp(705) is about 1e306.
        logit = np.log(DEFAULT_Y / (1 - DEFAULT_Y))
        problems["density"] = {"x": np.exp(636 + 10 * logit)}, DENSITY
        return problems

    # One test for all that uses fit_batch_calls. In another test, after hundreds of
    # other calls, JAX no longer has them and compiles them again.
    @parameterized.named_parameters(_METHODS)
    def test_fit_of_quantiles(self, method):
        """A vectorized fit reports the problem of any member, or one of several."""
        calls = fit_batch_calls(method)
        self.check_each_problem(method, calls)
        self.check_several_problems(method, calls)
        if method == MetalogFitMethod.Lasso:
            self.check_step_limit(calls)

    def check_each_problem(self, method, calls):
        """Check the report on each problem, in each position."""
        boundedness = MetalogBoundedness.STRICTLY_LOWER_BOUND
        settings = _lasso_settings(method, [self.ENOUGH_STEPS] * len(GOOD_DATASETS))
        for (name, problem), position in itertools.product(
            self.fit_problems(method).items(), self.POSITIONS
        ):
            changes, message = problem
            x, y = self.batch(boundedness, position, **changes)
            with self.subTest(name, position=position):
                results = self.assert_report(calls, (x, y, settings), message)
                if message is None:
                    checked_calls.assert_equivalent(*results, x, y)

    def check_several_problems(self, method, calls):
        """Check that the message is one of the failing members' own."""
        boundedness = MetalogBoundedness.STRICTLY_LOWER_BOUND
        settings = _lasso_settings(method, [self.ENOUGH_STEPS] * len(GOOD_DATASETS))
        zero, _ = BAD_LEVELS["a level of 0"]
        negative = _changed(DEFAULT_Y, 0, -0.25)
        infinite = self.bad_datasets(boundedness)["infinite"]
        for name, problems in (
            ("one check, two values", ({"y": zero}, {"y": negative})),
            ("two checks", ({"x": infinite}, {"y": negative})),
            ("two checks, reversed", ({"y": negative}, {"x": infinite})),
        ):
            alone = [
                self.batch(boundedness, position, **changes)
                for position, changes in enumerate(problems)
            ]
            # Each dataset from the batch in which it has its problem
            x, y = (
                np.stack([arrays[i][i] for i in self.POSITIONS])
                for arrays in zip(*alone, strict=True)
            )
            with self.subTest(name):
                direct, _ = checked_calls.assert_same_report(
                    *calls, x, y, settings, alone=[(*args, settings) for args in alone]
                )
                self.assertIsNone(direct)

    def check_step_limit(self, calls):
        """Check that the message shows the steps of the member that stopped."""
        x, y = self.batch(MetalogBoundedness.STRICTLY_LOWER_BOUND, 0)
        for position in self.POSITIONS:
            limits = _changed([self.ENOUGH_STEPS] * len(x), position, self.ONE_STEP)
            args = (x, y, _lasso_settings(MetalogFitMethod.Lasso, limits))
            with self.subTest("step limit", position=position):
                self.assert_report(calls, args, "stopped after 1 steps")

    @parameterized.named_parameters(_METHODS)
    def test_fit_of_raw_samples(self, method):
        """A bad sample matters only through the quantiles that the fit uses."""
        boundedness = MetalogBoundedness.STRICTLY_UPPER_BOUND
        calls = fit_samples_calls(method)
        # Not sorted, and fewer than the levels, so that quantiles are interpolated
        samples = np.asarray(grid_data(boundedness, GOOD_DATASETS[0]))[100::-1]
        # The bound is 0. A quantile between two samples is on it only if both are.
        problems = {
            "not a number": (_changed(samples, 50, np.nan), NOT_FINITE[method]),
            "infinite": (_changed(samples, -1, -np.inf), NOT_FINITE[method]),
            "on the bound": (_changed(samples, [0, 1], 0.0), NOT_FINITE[method]),
            "outside the bound": (_changed(samples, [0, 1], 1.0), NOT_FINITE[method]),
            "no quantile on the bound": (_changed(samples, 0, 0.0), None),
        }
        y = np.asarray(DEFAULT_Y)
        cases = [(name, x, y, message) for name, (x, message) in problems.items()]
        cases += [
            (name, samples, levels, message)
            for name, (levels, message) in BAD_LEVELS.items()
        ]
        settings = _lasso_settings(method, self.ENOUGH_STEPS)
        for name, x, levels, message in cases:
            with self.subTest(name):
                results = self.assert_report(calls, (x, levels, settings), message)
                if message is None:
                    checked_calls.assert_equivalent(
                        *results, x, levels, precomputed_quantiles=False
                    )

    @parameterized.named_parameters(_METHODS)
    def test_problems_that_need_no_values(self, method):
        """They raise while the call is traced, with the direct type and message."""
        params = parameters(method)
        _, lasso_params = lasso_arguments(method)

        def grid(x, y=DEFAULT_Y, **options):
            return fit_grid(x, y, params, **({"lasso_params": lasso_params} | options))

        def fit_terms(x, num_terms):
            data = MetalogInputData.from_values(x[0], DEFAULT_Y, True)
            return fit(data, parameters(method, num_terms=num_terms), lasso_params)

        three_rows = jnp.stack([DEFAULT_Y] * 3)
        cases = {
            "one level too many": lambda x: grid(x[:, 1:]),
            "levels of three datasets": lambda x: grid(x, three_rows),
            "1 term": lambda x: grid(x, num_terms=(1,)),
            "31 terms": lambda x: grid(x, num_terms=(31,)),
            "on_infeasible": lambda x: grid(x, on_infeasible="warn"),
            "fit with 1 term": lambda x: fit_terms(x, 1),
            "fit with 31 terms": lambda x: fit_terms(x, 31),
        }
        if method == MetalogFitMethod.Feasible:
            cases["chunk_size"] = lambda x: grid(x, chunk_size=3)
            penalties = jnp.array(L1_PENALTIES)
            cases["l1_penalties"] = lambda x: grid(x, l1_penalties=penalties)
        if method == MetalogFitMethod.OLS:
            cases["lasso_params"] = lambda x: grid(x, lasso_params=LASSO)
            fit_one = _fit_function(method, MetalogBoundedness.UNBOUNDED, raw=False)
            cases["fit with lasso_params"] = lambda x: fit_one(x[0], DEFAULT_Y, LASSO)
        x = grid_data(MetalogBoundedness.UNBOUNDED, GOOD_DATASETS)
        for name, call in cases.items():
            with self.subTest(name):
                with self.assertRaises((TypeError, ValueError)) as direct:
                    call(x)
                self.assertNotIsInstance(direct.exception, checkify.JaxRuntimeError)
                with self.assertRaises(type(direct.exception)) as traced:
                    checked_calls.checked(call)(x)
                self.assertIs(type(traced.exception), type(direct.exception))
                self.assertEqual(str(traced.exception), str(direct.exception))


class CheckedNeighborTest(_CheckedCallTestCase):
    """A fit doesn't depend on the other datasets of its batch."""

    BOUNDEDNESS = MetalogBoundedness.STRICTLY_LOWER_BOUND
    # The dataset compared in each position of a batch of two. The Feasible fit of the
    # first needs no pass, and that of the second needs one.
    MEMBERS = (1, 0)
    ORDINARY, OTHER_ORDINARY = 2, 3
    # Needs 4 Feasible passes, and more Lasso steps than the members
    SLOW = 4

    def neighbors(self):
        """The quantiles and the levels of each neighbor, by name."""
        ordinary = grid_data(self.BOUNDEDNESS, self.ORDINARY)
        quantiles = {
            "ordinary": grid_data(self.BOUNDEDNESS, self.OTHER_ORDINARY),
            "all equal": np.full(NUM_LEVELS, 2.0),
            "slowly converging": grid_data(self.BOUNDEDNESS, self.SLOW),
        }
        for name in ("not a number", "infinite"):
            level, value = BAD_VALUES[self.BOUNDEDNESS][name]
            quantiles[name] = _changed(ordinary, level, value)
        neighbors = {name: (x, DEFAULT_Y) for name, x in quantiles.items()}
        neighbors["rank deficient"] = ordinary, few_levels(2)
        return neighbors

    # One test for all that uses separate_levels_calls, so that JAX can't drop the
    # compiled call in between
    @parameterized.named_parameters(_METHODS)
    def test_other_datasets(self, method):
        """The same bits next to any neighbor, and equivalent in a batch of any size."""
        _, checked_grid = separate_levels_calls(method)
        if method == MetalogFitMethod.Lasso:
            self.check_lasso_steps()
        datasets = (*self.MEMBERS, self.SLOW)
        x = grid_data(self.BOUNDEDNESS, datasets)
        larger = checked_grid(x, jnp.stack([DEFAULT_Y] * len(datasets)))
        # One position each, because a dataset and its position don't interact
        for position in range(len(self.MEMBERS)):
            member_x = x[position]
            alone = checked_grid(member_x, DEFAULT_Y)
            in_larger = larger[0], checked_calls.member(larger[1], position)
            with self.subTest(position=position):
                fitted = self.check_neighbors(method, member_x, position)
                self.assert_matches(fitted, alone, member_x, DEFAULT_Y)
                self.assert_matches(fitted, in_larger, member_x, DEFAULT_Y)
                if position == 0:
                    # Next to a rank message, only a fit that is marked may be used
                    self.assertTrue(np.all(fitted.feasible))

    def check_neighbors(self, method, x, position):
        """Check a dataset's fit next to each neighbor, and return the fit."""
        _, checked_grid = separate_levels_calls(method)

        def fit_next_to(neighbor_x, neighbor_y):
            rows = [(neighbor_x, neighbor_y)] * 2
            rows[position] = x, DEFAULT_Y
            error, result = checked_grid(
                *(jnp.stack(arrays) for arrays in zip(*rows, strict=True))
            )
            return error, result, checked_calls.member(result, position)

        ordinary = grid_data(self.BOUNDEDNESS, self.ORDINARY)
        *_, expected = fit_next_to(ordinary, DEFAULT_Y)
        for name, neighbor in self.neighbors().items():
            with self.subTest(name, position=position):
                error, result, fitted = fit_next_to(*neighbor)
                self.assert_same_bits(expected, fitted)
                if name == "rank deficient" and method != MetalogFitMethod.Lasso:
                    self.assertIn(RANK, checked_calls.message_of(error))
                if name == "slowly converging" and method == MetalogFitMethod.Feasible:
                    self.assertGreater(
                        np.max(result.iterations[1 - position]),
                        np.max(fitted.iterations),
                    )
        return expected

    def check_lasso_steps(self):
        """Check that the slow neighbor needs the most steps, which grids don't say."""
        design = design_matrix(get_engine(7, TermOrder.KEELIN_2016), DEFAULT_Y)
        z = jnp.log(grid_data(self.BOUNDEDNESS, (*self.MEMBERS, self.SLOW)))
        # The grid's loop goes on until the slowest of its penalties is done, and these
        # datasets need the most steps for the smallest one
        settings = LASSO.replace(lam=min(L1_PENALTIES))
        solve = jax.vmap(lambda z: fit_lasso(design, z, settings, intercept=True))
        steps = solve(z).iterations
        self.assertGreater(steps[-1], np.max(steps[:-1]))


class CheckedSingleFitTest(_CheckedCallTestCase):
    """Checked calls of fit and fit_lasso, alone and vectorized."""

    # Compiling takes nearly all the time, so each test of fit has its own boundedness
    # type and order of the transforms. test_fit_of_quantiles of CheckedReportTest has
    # the rest: a fit with a lower bound, vectorized in the order checkify(jit(f)), and
    # the certificate's message for an infeasible member of an OLS or Lasso batch.

    def assert_members_match(self, function, outcome, members, **options):
        """Check each member against its own direct call.

        members maps a member's index to its arguments, which start with x and y.
        """
        error, result = outcome
        for index, args in members.items():
            with self.subTest(index=index):
                fitted = checked_calls.member(result, index)
                self.assert_matches(
                    function(*args), (error, fitted), *args[:2], **options
                )

    def fit_function(self, method):
        """The fit of one dataset, as a function of x, y and the parameters."""
        _, lasso_params = lasso_arguments(method)

        def fit_one(x: jax.Array, y: jax.Array, params: MetalogParameters) -> Metalog:
            return fit(MetalogInputData.from_values(x, y, True), params, lasso_params)

        return fit_one

    def datasets(self, method, boundedness):
        """Two datasets with valid fits. Feasible has a pass to do for the first."""
        is_feasible = method == MetalogFitMethod.Feasible
        first = INFEASIBLE_DATASET if is_feasible else GOOD_DATASETS[1]
        return grid_data(boundedness, (first, GOOD_DATASETS[0]))

    @parameterized.named_parameters(_METHODS)
    def test_fit_alone_and_vectorized(self, method):
        """One dataset and a batch, in the documented order checkify(jit(f))."""
        boundedness = MetalogBoundedness.UNBOUNDED
        fit_one = self.fit_function(method)
        x = self.datasets(method, boundedness)
        shared = DEFAULT_Y, parameters(method, boundedness)
        fit_batch = jax.vmap(fit_one, in_axes=(0, None, None))
        for name, function, data in (
            ("alone", fit_one, x[0]),
            ("vectorized", fit_batch, x),
        ):
            with self.subTest(name):
                outcome = checked_calls.checked(function)(data, *shared)
                members = {i: (data[i], *shared) for i in np.ndindex(data.shape[:-1])}
                self.assert_members_match(fit_one, outcome, members)

    @parameterized.named_parameters(_METHODS)
    def test_fit_vectorized_three_times(self, method):
        """Over bounds, levels and datasets, in the order jit(checkify(f))."""
        boundedness = MetalogBoundedness.BOUNDED
        fit_one = self.fit_function(method)
        x = self.datasets(method, boundedness)
        # The first pair holds the data tightly, and the second one loosely
        bounds = parameters(method, boundedness).replace(
            lower_bound=jnp.array([0.0, -0.1]), upper_bound=jnp.array([1.0, 1.2])
        )
        function = fit_one
        for in_axes in ((0, None, None), (None, 0, None), (None, None, 0)):
            function = jax.vmap(function, in_axes=in_axes)
        outcome = checked_calls.checked_inside_jit(function)(x, LEVELS, bounds)
        members = {
            (i, j, k): (x[k], LEVELS[j], checked_calls.member(bounds, i))
            for i, j, k in np.ndindex(2, 2, 2)
        }
        self.assert_members_match(fit_one, outcome, members)

    @parameterized.named_parameters(_METHODS)
    def test_fit_with_an_error_object_per_batch(self, method):
        """Vectorized over datasets, in the order jit(vmap(checkify(f)))."""
        boundedness = MetalogBoundedness.STRICTLY_UPPER_BOUND
        fit_one = self.fit_function(method)
        x = self.datasets(method, boundedness)
        batches = jnp.stack([x, x[::-1]])
        shared = DEFAULT_Y, parameters(method, boundedness)
        in_axes = (0, None, None)
        fit_batch = jax.vmap(fit_one, in_axes=in_axes)
        outcome = checked_calls.checked_per_member(fit_batch, in_axes)(batches, *shared)
        members = {index: (batches[index], *shared) for index in np.ndindex(2, 2)}
        self.assert_members_match(fit_one, outcome, members)

    def test_fit_lasso(self):
        """Alone and vectorized, in each order, with the direct flag and step count."""
        engine = get_engine(max(TERM_COUNTS), DEFAULT_TERM_ORDER)

        def solve(x: jax.Array, y: jax.Array) -> LassoModel:
            return fit_lasso(design_matrix(engine, y), x, LASSO, intercept=True)

        x, y = grid_data(MetalogBoundedness.UNBOUNDED, GOOD_DATASETS), DEFAULT_Y
        batches = jnp.stack([x, x[::-1]])
        # A member that finishes first must keep its own count
        steps = [solve(dataset, y).iterations for dataset in x]
        self.assertNotEqual(*steps)
        in_axes = (0, None)
        solve_all = jax.vmap(solve, in_axes=in_axes)
        documented, inside_jit = checked_calls.checked, checked_calls.checked_inside_jit
        per_member = functools.partial(
            checked_calls.checked_per_member, in_axes=in_axes
        )
        for name, transform, function, data in (
            ("alone, checkify(jit(f))", documented, solve, x[0]),
            ("alone, jit(checkify(f))", inside_jit, solve, x[0]),
            ("alone, jit(vmap(checkify(f)))", per_member, solve, x),
            ("vectorized, checkify(jit(f))", documented, solve_all, x),
            ("vectorized, jit(checkify(f))", inside_jit, solve_all, x),
            ("vectorized, jit(vmap(checkify(f)))", per_member, solve_all, batches),
        ):
            with self.subTest(name):
                members = {i: (data[i], y) for i in np.ndindex(data.shape[:-1])}
                self.assert_members_match(
                    solve,
                    transform(function)(data, y),
                    members,
                    term_order=DEFAULT_TERM_ORDER,
                )


class EdgeCaseTest(_CheckedCallTestCase):
    """Batches, term counts and options at the ends of their ranges."""

    BOUNDEDNESS = MetalogBoundedness.UNBOUNDED
    # A metalog's fewest terms, which also compile fastest
    FEWEST_TERMS = 2

    def grid_function(self, method, num_terms=FEWEST_TERMS, **options):
        """The unbounded grid of one term count, as a function of x."""
        params = parameters(method, num_terms=num_terms)
        _, lasso_params = lasso_arguments(method)

        def grid(x: jax.Array) -> GridResult:
            return fit_grid(x, DEFAULT_Y, params, lasso_params=lasso_params, **options)

        return grid

    @parameterized.named_parameters(_METHODS)
    def test_two_terms_and_equal_samples(self, method):
        """Two terms need no pass, and equal raw samples are compared by their rule."""
        ordinary = grid_data(self.BOUNDEDNESS, GOOD_DATASETS[0])
        samples = jnp.stack([ordinary, jnp.full_like(ordinary, -2.3)])
        grid = self.grid_function(method, precomputed_quantiles=False)
        direct = grid(samples)
        if method == MetalogFitMethod.Feasible:
            np.testing.assert_array_equal(direct.iterations, 0)
        outcome = checked_calls.checked(grid)(samples)
        self.assert_matches(
            direct, outcome, samples, DEFAULT_Y, precomputed_quantiles=False
        )

    @parameterized.named_parameters(_METHODS)
    def test_batch_of_one(self, method):
        """The result keeps its batch axis."""
        x = grid_data(self.BOUNDEDNESS, GOOD_DATASETS[:1])
        grid = self.grid_function(method)
        outcome = checked_calls.checked(grid)(x)
        self.assertEqual(outcome[1].ks_dist.shape, (1,))
        self.assert_matches(grid(x), outcome, x, DEFAULT_Y)

    @parameterized.named_parameters(_METHODS)
    def test_batch_of_none(self, method):
        """Feasible gives an empty grid, and OLS and Lasso raise in both calls."""
        x = grid_data(self.BOUNDEDNESS, GOOD_DATASETS)[:0]
        grid = self.grid_function(method)
        checked_grid = checked_calls.checked(grid)
        if method == MetalogFitMethod.Feasible:
            outcome = checked_grid(x)
            self.assertEqual(outcome[1].metalog.a.shape, (0, self.FEWEST_TERMS))
            self.assert_matches(grid(x), outcome, x, DEFAULT_Y)
            return
        with self.assertRaises(ValueError) as direct:
            grid(x)
        with self.assertRaises(ValueError) as traced:
            checked_grid(x)
        self.assertEqual(str(traced.exception), str(direct.exception))

    def test_chunk_size(self):
        """Every valid value gives the same bits, whether or not a fit needs a pass."""
        # With 3 terms, the fit of dataset 3 needs a pass and those of 0 and 1 don't
        batches = grid_data(self.BOUNDEDNESS, ((0, 3), (0, 1)))
        method, num_terms = MetalogFitMethod.Feasible, 3
        direct = [self.grid_function(method, num_terms)(x) for x in batches]
        self.assertEqual([np.max(grid.iterations) for grid in direct], [1, 0])
        expected = None
        for chunk_size in (1, 64, 4096):
            with self.subTest(chunk_size=chunk_size):
                checked_grid = checked_calls.checked(
                    self.grid_function(method, num_terms, chunk_size=chunk_size)
                )
                outcomes = [checked_grid(x) for x in batches]
                if expected is None:
                    expected = outcomes
                    for i, x in enumerate(batches):
                        self.assert_matches(direct[i], outcomes[i], x, DEFAULT_Y)
                for one, other in zip(expected, outcomes, strict=True):
                    self.assert_same_bits(one[1], other[1])

    def test_full_buffer_of_constraints(self):
        """A fit that needs more constraints runs to the limit and isn't certified."""
        num_terms, max_cuts = 4, 1
        engine = get_engine(num_terms, DEFAULT_TERM_ORDER)
        # The first fit needs no constraint, and the second one more than the buffer has
        x = grid_data(self.BOUNDEDNESS, (0, 8))

        def solve_all(x: jax.Array) -> BatchFitResult:
            design = design_matrix(engine, DEFAULT_Y)
            return solve_batch(engine, design, x, shared=True, max_cuts=max_cuts)

        def fit_one(x: jax.Array) -> FeasibleFitResult:
            return best_feasible_fit(x, DEFAULT_Y, num_terms, max_cuts=max_cuts)

        for name, function in (
            ("solve_batch", solve_all),
            ("best_feasible_fit", jax.vmap(fit_one)),
        ):
            with self.subTest(name):
                direct = function(x)
                np.testing.assert_array_equal(direct.feasible, [True, False])
                # 60 is the solver's limit on its passes
                np.testing.assert_array_equal(direct.iterations, [0, 60])
                outcome = checked_calls.checked(function)(x)
                self.assert_matches(
                    direct, outcome, x, DEFAULT_Y, term_order=DEFAULT_TERM_ORDER
                )

    def test_compiled_without_checkify(self):
        """JAX still says that a check has to be functionalized."""
        x = grid_data(self.BOUNDEDNESS, GOOD_DATASETS)
        grid = self.grid_function(MetalogFitMethod.OLS)
        with self.assertRaisesRegex(ValueError, "not functionalized"):
            jax.jit(grid)(x)


# The checks of a fit collected for each dataset, before any vectorizing. The solvers'
# loops never needed a change for these. Each returns (error, result), for one dataset or
# for a batch.
_CHECKED_TRANSFORMS = {
    "jit_of_checkify": checked_calls.checked_inside_jit,
    "jit_of_vmap_of_checkify": checked_calls.checked_per_member,
    "jit_of_map_of_checkify": lambda function: jax.jit(
        functools.partial(jax.lax.map, checkify.checkify(function))
    ),
}


def _transform_cases() -> Iterator[
    tuple[str, str, MetalogFitMethod, MetalogBoundedness]
]:
    """Every transform with every method, with a lower bound and both bounds in turn.

    There are three methods, so each transform gets both boundedness types.
    """
    bounds = itertools.cycle(
        (MetalogBoundedness.STRICTLY_LOWER_BOUND, MetalogBoundedness.BOUNDED)
    )
    for transform, method in itertools.product(_CHECKED_TRANSFORMS, MetalogFitMethod):
        boundedness = next(bounds)
        name = f"{transform}_{method.name}_{boundedness.name}"
        yield name, transform, method, boundedness


class OtherTransformsTest(_CheckedCallTestCase):
    """The other ways to compile, vectorize or map a fit give the direct fits."""

    # Compiling a Feasible fit takes about twice as long at 5 terms
    NUM_TERMS = 3
    # From unbounded data to data inside checked_calls.BOUNDS. A fit undoes these, so its
    # solver gets the unbounded data. The first ten datasets of the comparison data with
    # bounds need no pass of the Feasible solver at 3 terms.
    INTO_BOUNDS = types.MappingProxyType(
        {
            MetalogBoundedness.STRICTLY_LOWER_BOUND: jnp.exp,
            MetalogBoundedness.BOUNDED: jax.nn.sigmoid,
        }
    )

    def fit_function(self, method, boundedness):
        """The fit of one dataset, as a function of x."""
        params = parameters(method, boundedness, self.NUM_TERMS)
        _, lasso_params = lasso_arguments(method)

        def fit_one(x: jax.Array) -> Metalog:
            data = MetalogInputData.from_values(x, DEFAULT_Y, True)
            return fit(data, params, lasso_params)

        return fit_one

    def datasets(self, method, boundedness):
        """Two datasets with valid fits. Feasible has a pass to do for the first."""
        # As in test_chunk_size, the fit of dataset 3 needs a pass and that of 0 doesn't
        first = 3 if method == MetalogFitMethod.Feasible else GOOD_DATASETS[1]
        unbounded = grid_data(MetalogBoundedness.UNBOUNDED, (first, GOOD_DATASETS[0]))
        return self.INTO_BOUNDS[boundedness](unbounded)

    @parameterized.named_parameters(_transform_cases())
    def test_checked(self, transform, method, boundedness):
        """Each dataset's own error object is empty, and its fit is the direct one."""
        fit_one = self.fit_function(method, boundedness)
        x = self.datasets(method, boundedness)
        if transform == "jit_of_checkify":
            x = x[0]
        outcome = _CHECKED_TRANSFORMS[transform](fit_one)(x)
        self.assertEqual(outcome[1].a.shape, (*x.shape[:-1], self.NUM_TERMS))
        for index in np.ndindex(x.shape[:-1]):
            with self.subTest(index=index):
                own_outcome = checked_calls.member(outcome, index)
                self.assert_matches(fit_one(x[index]), own_outcome, x[index], DEFAULT_Y)

    @parameterized.named_parameters(
        ("OLS", MetalogFitMethod.OLS, MetalogBoundedness.BOUNDED),
        ("Lasso", MetalogFitMethod.Lasso, MetalogBoundedness.STRICTLY_LOWER_BOUND),
        ("Feasible", MetalogFitMethod.Feasible, MetalogBoundedness.BOUNDED),
    )
    def test_vectorized_without_jit(self, method, boundedness):
        """jax.vmap alone, which has no error object, gives each direct fit."""
        fit_one = self.fit_function(method, boundedness)
        x = self.datasets(method, boundedness)
        result = jax.vmap(fit_one)(x)
        for index, dataset in enumerate(x):
            with self.subTest(index=index):
                fitted = checked_calls.member(result, index)
                checked_calls.assert_equivalent(
                    fit_one(dataset), fitted, dataset, DEFAULT_Y
                )


# The methods whose solver is a loop
_LASSO_AND_FEASIBLE = [case for case in _METHODS if case[1] != MetalogFitMethod.OLS]


class ReverseModeTest(_CheckedCallTestCase):
    """A reverse-mode derivative through a solver's loop still raises, and says why."""

    # Every term count uses the same loop, and few terms take the least time
    NUM_TERMS = 3

    @parameterized.named_parameters(_LASSO_AND_FEASIBLE)
    def test_gradient(self, method):
        """The gradient of a direct, a checked and a vectorized checked fit."""
        params = parameters(method, num_terms=self.NUM_TERMS)
        _, lasso_params = lasso_arguments(method)

        def total(x: jax.Array) -> jax.Array:
            data = MetalogInputData.from_values(x, DEFAULT_Y, True)
            return jnp.sum(fit(data, params, lasso_params).a)

        def total_of_batch(x: jax.Array) -> jax.Array:
            return jnp.sum(jax.vmap(total)(x))

        def checked_gradient(function: Callable) -> Callable:
            # jax.grad needs one number, and a checked call returns (error, result)
            gradient = jax.grad(lambda x: checked_calls.checked(function)(x)[1])
            # JAX raises while it traces the call, so there is no need to run any of it
            return functools.partial(jax.eval_shape, gradient)

        x = grid_data(MetalogBoundedness.UNBOUNDED, GOOD_DATASETS)
        for name, gradient, data in (
            ("direct", jax.grad(total), x[0]),
            ("checked", checked_gradient(total), x[0]),
            ("vectorized in a checked call", checked_gradient(total_of_batch), x),
        ):
            with (
                self.subTest(name),
                self.assertRaisesRegex(Exception, "(?i)reverse-mode differentiation"),
            ):
                gradient(data)


class ReadmeExampleTest(absltest.TestCase):
    """The README's checked, compiled grid runs as written and prints what it says."""

    REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
    HEADING = "### JAX Transformations"
    CALL = "fit_batch = checkify.checkify("
    # The example takes seconds. This only stops a fit that never ends.
    TIMEOUT_SECONDS = 300

    def example(self) -> str:
        """The one Python block of the section that makes the checked call."""
        readme = (self.REPOSITORY_ROOT / "README.md").read_text(encoding="utf-8")
        _, heading, rest = readme.partition(f"\n{self.HEADING}\n")
        self.assertTrue(heading, f"README.md has no section {self.HEADING!r}")
        section = re.split(r"^#{2,3} ", rest, maxsplit=1, flags=re.MULTILINE)[0]
        blocks = re.findall(
            r"^```python\n(.*?)^```$", section, re.MULTILINE | re.DOTALL
        )
        examples = [block for block in blocks if self.CALL in block]
        self.assertLen(
            examples,
            1,
            f"README.md needs one Python block with {self.CALL!r} "
            f"under {self.HEADING!r}",
        )
        return examples[0]

    def test_prints_its_last_comment(self):
        """A fresh interpreter runs the block and prints the last line's comment."""
        code = self.example()
        last_line = code.rstrip().splitlines()[-1]
        _, comment, expected = last_line.partition("  # ")
        self.assertTrue(comment, f"No comment with the output on: {last_line}")

        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
            cwd=self.REPOSITORY_ROOT,
            timeout=self.TIMEOUT_SECONDS,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), expected.strip(), result.stderr)


class FeasibleMarkTest(_CheckedCallTestCase):
    """A Feasible grid's marks show the fits it can't certify, next to an error or not.

    CheckedReportTest leaves these marks out, and tests the rank message alone.
    """

    # A bad value fails at any term count, and a grid of few terms compiles fastest
    NUM_TERMS = 3
    BOUNDEDNESS = MetalogBoundedness.STRICTLY_LOWER_BOUND
    NOT_CERTIFIED = NOT_FINITE[MetalogFitMethod.Feasible]

    def grid_function(
        self, boundedness=BOUNDEDNESS, method=MetalogFitMethod.Feasible, **options
    ):
        """The grid of one term count, as a function of x and y."""
        params = parameters(method, boundedness, self.NUM_TERMS)

        def grid(x: jax.Array, y: jax.Array) -> GridResult:
            return fit_grid(x, y, params, **options)

        return grid

    def assert_marked(self, good, result, x, bad):
        """Check that only the bad datasets are marked, and the others' fits."""
        others = np.ones(NUM_DATASETS, dtype=bool)
        others[bad] = False
        np.testing.assert_array_equal(result.feasible, others)
        self.assert_same_fits(good, result, x, others)

    def assert_same_fits(self, good, result, x, others):
        """Check the other datasets' fits against the direct grid without a problem."""
        checked_calls.assert_equivalent(
            checked_calls.member(good, others),
            checked_calls.member(result, others),
            np.asarray(x)[others],
            DEFAULT_Y,
        )

    @parameterized.named_parameters(_BOUNDEDNESS)
    def test_flagged_grid(self, boundedness):
        """Only the bad fits are marked, with no error, and none of them is chosen."""
        grid = self.grid_function(boundedness)
        good = grid(good_datasets(boundedness), DEFAULT_Y)

        def choose(x: jax.Array) -> tuple[GridResult, jax.Array, list[jax.Array]]:
            result = grid(x, DEFAULT_Y)
            best = [extract_best_from_grid(result, i) for i in range(NUM_DATASETS)]
            _, best_ks = find_best_config(result.ks_dist, result.feasible)
            return result, best_ks, [fit.ks_dist for fit in best]

        checked_grid = checked_calls.checked(choose)
        every_dataset = slice(None)
        for name, bad in (
            *itertools.product(BAD_VALUES[boundedness], range(NUM_DATASETS)),
            ("not a number", every_dataset),
        ):
            x = with_bad_value(boundedness, name, bad)
            with self.subTest(name, bad=bad):
                error, (result, best_ks, own_best_ks) = checked_grid(x)
                self.assertIsNone(checked_calls.message_of(error))
                self.assert_marked(good, result, x, bad)
                # A choice without a feasible fit has an infinite KS distance
                infeasible = ~np.asarray(result.feasible)
                np.testing.assert_array_equal(np.isinf(own_best_ks), infeasible)
                self.assertEqual(np.isinf(best_ks), np.all(infeasible))

    @parameterized.named_parameters(_BOUNDEDNESS)
    def test_grid_asked_to_raise(self, boundedness):
        """The certification message is reported, and the marks show which fit failed."""
        # The option acts on the solver's verdicts, which test_flagged_grid tests for
        # every position too
        grid = self.grid_function(boundedness, on_infeasible="raise")
        good = grid(good_datasets(boundedness), DEFAULT_Y)
        checked_grid = checked_calls.checked(grid)
        for i, name in enumerate(BAD_VALUES[boundedness]):
            bad = i % NUM_DATASETS
            x = with_bad_value(boundedness, name, bad)
            with self.subTest(name, bad=bad):
                error, result = checked_grid(x, DEFAULT_Y)
                self.assertIn(self.NOT_CERTIFIED, checked_calls.message_of(error))
                self.assert_marked(good, result, x, bad)

    @parameterized.named_parameters(
        (method.name, method)
        for method in (MetalogFitMethod.OLS, MetalogFitMethod.Feasible)
    )
    def test_separate_levels(self, method):
        """The rank message names one dataset, and the marks show the one with a NaN."""
        grid = self.grid_function(method=method)
        checked_grid = checked_calls.checked(grid)
        x = np.asarray(good_datasets(self.BOUNDEDNESS))
        y = np.stack([DEFAULT_Y] * NUM_DATASETS)
        good = grid(x, y)
        for deficient, bad in itertools.permutations(range(NUM_DATASETS), 2):
            with self.subTest("two problems", deficient=deficient, bad=bad):
                error, result = checked_grid(
                    with_bad_value(self.BOUNDEDNESS, "not a number", bad),
                    _changed(y, deficient, few_levels(2)),
                )
                full_rank = np.arange(NUM_DATASETS) != deficient
                message = checked_calls.message_of(error)
                self.assertIn(RANK, message)
                self.assertIn(f"full_rank = {full_rank}", message)
                self.assertFalse(result.feasible[bad])
                others = ~np.isin(np.arange(NUM_DATASETS), (deficient, bad))
                self.assert_same_fits(good, result, x, others)
        for position in range(NUM_DATASETS):
            for name, args in (
                ("quantiles", (_changed(x, position, _out_of_order(x[position])), y)),
                ("levels", (x, _changed(y, position, _out_of_order(DEFAULT_Y)))),
            ):
                with self.subTest("out of order", values=name, position=position):
                    self.assert_matches(grid(*args), checked_grid(*args), *args)
            for name in ("a level of 0", "a level above 1"):
                levels, _ = BAD_LEVELS[name]
                args = x, _changed(y, position, levels)
                with self.subTest(name, position=position):
                    # The basis isn't finite there, so the rank check fails too
                    outcome = checked_grid(*args)
                    _, result = checked_calls.assert_same_report(
                        grid, lambda *_, outcome=outcome: outcome, *args
                    )
                    self.assertIn(RANK, checked_calls.message_of(outcome[0]))
                    self.assert_marked(good, result, x, position)

    def test_vectorized_grid(self):
        """Every bad member of every batch is marked, with no error."""
        grid = self.grid_function()
        good = grid(good_datasets(self.BOUNDEDNESS), DEFAULT_Y)
        bad_members = [0], [1, 3]
        batches = np.stack(
            [
                with_bad_value(self.BOUNDEDNESS, "not a number", np.array(bad))
                for bad in bad_members
            ]
        )
        function = jax.vmap(grid, in_axes=(0, None))
        error, result = checked_calls.checked(function)(batches, DEFAULT_Y)
        self.assertIsNone(checked_calls.message_of(error))
        for i, bad in enumerate(bad_members):
            with self.subTest(batch=i):
                self.assert_marked(
                    good, checked_calls.member(result, i), batches[i], bad
                )

    def test_error_object_per_member(self):
        """A batch reports its own problem, whatever the other batches report."""
        grid = self.grid_function(on_infeasible="raise")
        x = np.asarray(good_datasets(self.BOUNDEDNESS))
        y = np.stack([DEFAULT_Y] * NUM_DATASETS)
        bad = 1
        with_nan = with_bad_value(self.BOUNDEDNESS, "not a number", bad)
        batches = (
            ("no problem", x, y, None),
            ("not a number", with_nan, y, self.NOT_CERTIFIED),
            ("rank deficient", x, _changed(y, 2, few_levels(2)), RANK),
        )
        _, xs, ys, _ = zip(*batches, strict=True)
        outcomes = checked_calls.checked_per_member(grid, (0, 0))(
            np.stack(xs), np.stack(ys)
        )
        good = grid(x, y)
        for i, (name, *args, expected) in enumerate(batches):
            with self.subTest(name):
                own_outcome = checked_calls.member(outcomes, i)
                # The direct call's message, or none
                _, result = checked_calls.assert_same_report(
                    grid, lambda *_, outcome=own_outcome: outcome, *args
                )
                if expected is not None:
                    message = checked_calls.message_of(own_outcome[0])
                    self.assertIn(expected, message)
                if name != "rank deficient":
                    marked = [] if expected is None else [bad]
                    self.assert_marked(good, result, args[0], marked)


if __name__ == "__main__":
    absltest.main()
