# Copyright: Travis Jefferies 2026
"""The derivative properties of a joint model and a scenario (FR-008; P-D rows).

What tests/property/test_derivative_properties.py runs in continuous integration
and tests/validation/test_joint_derivatives.py runs locally: the shapes of joint
model, their strategies, and the assertions of each property.
"""

import contextlib
import dataclasses
import functools
import itertools
import tempfile
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import parameterized
from hypothesis import assume, event, settings
from hypothesis import strategies as st
from jax.experimental import checkify
from jax.experimental.compilation_cache import compilation_cache

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogParameters,
    SPTMetalogParameters,
)
from metalog_jax.copula import empirical_beta
from metalog_jax.copula.enums import (
    ConditionMode,
    CopulaFamily,
    DegreesOfFreedomMethod,
)
from metalog_jax.copula.fit import fit_copula
from metalog_jax.copula.student_t import StudentTMetalogCopula
from metalog_jax.feasibility import TermOrder
from metalog_jax.metalog import Metalog, SPTMetalog
from tests.property import strategies
from tests.property.copula_helpers import FEW, _condition_arrays
from tests.property.derivative_checks import (
    _BOUNDS,
    _COPULA_PACKAGE,
    _DIFFERENCE_REACH,
    _DRAWS,
    _FIRST_ORDER,
    _FIRST_ORDER_STEP,
    _HIGHEST_PROBABILITY,
    _LOWEST_PROBABILITY,
    _NUM_TERMS,
    _REFUSALS,
    _SECOND_ORDER_STEP,
    _another_of_its_kind,
    _assert_matches,
    _assert_modes_agree,
    _assert_resolved_match,
    _bound_steps,
    _coefficient_differences,
    _compiled,
    _derivative_rules_removed,
    _differences_stay_feasible,
    _drop_compiled_programs,
    _edge_values,
    _extrapolated,
    _interior_values,
    _is_feasible,
    _jacobian,
    _library_modules,
    _metalog_steps,
    _Mode,
    _pointwise,
    _probabilities,
    _representable,
    _resolved,
    _size,
    _Tolerance,
    _with_bound,
)
from tests.property.student_t_cdf_reference import (
    exact_first_derivatives,
    exact_second_derivatives,
)

# --- A joint model and a scenario --------------------------------------------
#
# A function here is called as function(subject, values), where the subject is a
# joint model or a scenario of it and the values are (_NUM_POINTS, d). The points
# are independent, so the derivative in the values is each point's gradient in
# its own d values, and the derivative in the marginal coefficients has one row
# per point and one array per marginal. A scenario is conditioned anew from the
# model whenever its marginal coefficients move, so that its derivative includes
# how the conditioning moves with them.

# One row count, so each family's kernels compile for one band of rows
_JOINT_NUM_ROWS = min(strategies.COPULA_SAMPLE_SIZES)
# One fixed mix of boundedness types per dimension, since a new mix of the
# marginals' static fields compiles every function anew. Column
# _THREE_QUANTILE_COLUMN is a three-quantile entry and the others Feasible fits,
# so the fits have all four types between the two dimensions, and the
# three-quantile marginals two of them (FR-047a).
_JOINT_MIXES = {
    2: (MetalogBoundedness.BOUNDED, MetalogBoundedness.UNBOUNDED),
    4: strategies.BOUNDEDNESS,
}
_THREE_QUANTILE_COLUMN = 0
# The three-quantile entry's percentiles: the 10th, 50th and 90th
_THREE_QUANTILE_ALPHA = 0.1
# One number of points, so each derivative compiles once per _JointShape
_NUM_POINTS = 4


@dataclasses.dataclass(frozen=True, slots=True)
class _JointShape:
    """What a joint case's compiled functions depend on, and the data it draws.

    Attributes:
        family: The model's CopulaFamily.
        dim: Its number of variables, a key of _JOINT_MIXES.
        term_order: Its fitted marginals' TermOrder.
        scenario: Whether the case is a scenario of the model.
        dependence: The suite's dependence cases, the one Hypothesis's first
            and simplest example takes first.
    """

    family: CopulaFamily
    dim: int
    term_order: TermOrder
    scenario: bool
    dependence: tuple

    def __str__(self):
        """The shape as a test's name ends in it."""
        kind = "scenario" if self.scenario else "joint"
        return f"{self.family.name}_{self.dim}_{self.term_order.name}_{kind}".lower()


def _joint_shapes():
    """Every family, dimension and term order, as a joint model and as a scenario.

    The combinations FR-047a asks a property of FR-008 to cover. The dependence
    cases are rotated from shape to shape, so that the simplest examples of any
    three consecutive shapes cover all three.
    """
    kinds = itertools.product(
        (CopulaFamily.EMPIRICAL_BETA, CopulaFamily.STUDENT_T),
        _JOINT_MIXES,
        strategies.TERM_ORDERS,
        (False, True),
    )
    cases = strategies.DEPENDENCE
    shapes = []
    for i, kind in enumerate(kinds):
        first = i % len(cases)
        shapes.append(_JointShape(*kind, dependence=cases[first:] + cases[:first]))
    return tuple(shapes)


_JOINT_SHAPES = _joint_shapes()
_JOINT = tuple(shape for shape in _JOINT_SHAPES if not shape.scenario)
_SCENARIOS = tuple(shape for shape in _JOINT_SHAPES if shape.scenario)
_STUDENT_T_JOINT = tuple(s for s in _JOINT if s.family is CopulaFamily.STUDENT_T)
# The shapes whose cdf has a reverse mode: all but the Student-t joint models
_WITH_REVERSE_CDF = tuple(s for s in _JOINT_SHAPES if s not in _STUDENT_T_JOINT)


def _shape(family, dim, term_order, *, scenario):
    """The one of _JOINT_SHAPES with these attributes."""
    wanted = (family, dim, term_order, scenario)
    return next(
        s
        for s in _JOINT_SHAPES
        if (s.family, s.dim, s.term_order, s.scenario) == wanted
    )


def _each(shapes):
    """The shapes as absl's named parameters: one test each."""
    return parameterized.named_parameters(*((f"_{shape}", shape) for shape in shapes))


def _each_with_modes(shapes):
    """The shapes, each with each _Mode."""
    return parameterized.named_parameters(
        *((f"_{s}_{mode.value}", s, mode) for s in shapes for mode in _Mode)
    )


# JAX's settings of its persistent compilation cache: the directory, and the
# shortest compilation it keeps
_CACHE_DIR = "jax_compilation_cache_dir"
_CACHE_THRESHOLD = "jax_persistent_cache_min_compile_time_secs"


@contextlib.contextmanager
def _programs_kept_on_disk():
    """Keep every program JAX compiles in a temporary directory, for the context.

    Where JAX's persistent compilation cache is already on, as in continuous
    integration, it stays as it is.

    Yields:
        None: While the programs are kept.
    """
    if getattr(jax.config, _CACHE_DIR) is not None:
        yield
        return
    threshold = getattr(jax.config, _CACHE_THRESHOLD)
    with tempfile.TemporaryDirectory() as directory:
        jax.config.update(_CACHE_DIR, directory)
        jax.config.update(_CACHE_THRESHOLD, 0)
        # JAX reads the settings once, at the process's first compilation
        compilation_cache.reset_cache()
        try:
            yield
        finally:
            jax.config.update(_CACHE_DIR, None)
            jax.config.update(_CACHE_THRESHOLD, threshold)
            compilation_cache.reset_cache()


class _JointDerivativeTestCase(parameterized.TestCase):
    """A test case that keeps its compiled programs on disk and not in memory.

    Each property runs once per _JointShape it covers, as a test of its own.
    JAX keeps compiled functions in memory for the life of the process: those of
    several shapes grew a process past 20 GB, so each test drops its own, and
    peaks at about 3 GB. Three quarters of a test's time goes into compiling,
    and many of its programs are another test's too, such as the ones that fit
    a model of its shape, so they are read back from disk
    (_programs_kept_on_disk), which halves the time of most tests.
    """

    @classmethod
    def setUpClass(cls):
        """Keep the class's compiled programs on disk."""
        super().setUpClass()
        cls.enterClassContext(_programs_kept_on_disk())

    def tearDown(self):
        """Drop the test's compiled programs from memory."""
        super().tearDown()
        _drop_compiled_programs()


# Examples per shape: a third of FEW, since a property runs for several shapes
_PER_SHAPE = settings(FEW, max_examples=max(3, FEW.max_examples * 3 // 10))
# The same for a property of the Student-t joint cdf, which has two shapes
_PER_STUDENT_T_SHAPE = settings(FEW, max_examples=max(5, FEW.max_examples // 2))
# SC-006: the Student-t joint cdf's own error can reach 1e-4, so its first and
# second derivatives are held to a relative 1e-3 and 1e-2 of the exact
# formula's, plus that error
_STUDENT_T_FIRST_ORDER = _Tolerance(relative=1e-3, absolute=1e-4)
_STUDENT_T_SECOND_ORDER = _Tolerance(relative=1e-2, absolute=1e-4)
# Its derivatives in a bound or a copula parameter have no such formula here:
# P-D13 compares them with central differences of the cdf, which carry the cdf's
# own error, so with the same absolute term. A slope much smaller than 1e-4 is
# therefore not checked closely.
_STUDENT_T_PARAMETER = _Tolerance(relative=1e-3, absolute=1e-4)


@dataclasses.dataclass(frozen=True, slots=True)
class _JointCase:
    """A joint model, or a scenario of it, at values in SC-006's region.

    Attributes:
        model: The fitted joint model.
        condition: The scenario's (modes, lower, upper) arrays, or None for the
            joint model itself.
        values: The (_NUM_POINTS, d) values.
        free: The (d,) booleans of the variables whose values are compared:
            every one of a joint model, the non-EQUAL ones of a scenario.
        direction: One move per marginal, in the size of its coefficients,
            along which second derivatives in the coefficients are taken.
    """

    model: object
    condition: tuple | None
    values: jax.Array
    free: jax.Array
    direction: tuple


def _subject(model, condition):
    """The model itself, or its scenario of the condition."""
    return model if condition is None else model.condition(*condition)


def _coefficients(model):
    """Each marginal's coefficients, in column order."""
    return tuple(m.a for m in model.marginals)


def _with_coefficients(model, coefficients):
    """The model with each marginal's coefficients replaced, in column order."""
    marginals = tuple(
        m.replace(a=a) for m, a in zip(model.marginals, coefficients, strict=True)
    )
    return model.replace(marginals=marginals)


def _free_results(results, free):
    """A per-variable result with the columns that aren't free set to 0.

    An exact-value column's cdf is a step at its value, outside SC-006's
    region. Setting it to 0, rather than dropping it, keeps the shape, so a
    new pattern of modes compiles nothing.
    """
    return jnp.where(free, results, 0.0) if results.ndim > 1 else results


def _in_joint_values(function, case):
    """The function at the case's subject, as a function of the (P, d) values.

    A column that isn't free is held at its value.
    """
    subject = _subject(case.model, case.condition)

    def of_values(values):
        results = function(subject, jnp.where(case.free, values, case.values))
        return _free_results(results, case.free)

    return of_values


def _in_marginal_coefficients(function, case):
    """The function at the case's values, in every marginal's coefficients."""

    def of_coefficients(coefficients):
        model = _with_coefficients(case.model, coefficients)
        results = function(_subject(model, case.condition), case.values)
        return _free_results(results, case.free)

    return of_coefficients


def _joint_value_derivative(function, values, mode):
    """Each point's derivatives in its own values, in one mode, the values' axis last.

    The points are independent, so moving column j of every point at once
    gives column j of each point's gradient.

    Returns:
        jax.Array: (P, *out, d), where function returns (P, *out).
    """
    dim = values.shape[-1]
    if mode is _Mode.FORWARD:
        columns = jax.vmap(
            lambda e: jax.jvp(
                function, (values,), (jnp.broadcast_to(e, values.shape),)
            )[1]
        )(jnp.eye(dim))
        return jnp.moveaxis(columns, 0, -1)
    # The gradient of the sum over the points, one per output column
    rows = jax.jacrev(lambda v: jnp.sum(function(v), axis=0))(values)
    return jnp.moveaxis(rows, -2, 0)


def _joint_labels(case):
    """What each of _joint_first_derivatives' results is taken in."""
    return (
        "in the values",
        *(f"in marginal {k}'s coefficients" for k in range(case.model.dim)),
    )


def _joint_first_derivatives(function, case, mode):
    """The derivatives of function in the values and in each marginal's coefficients.

    Returns:
        tuple: (P, *out, d) in the values, then (P, *out, K) for each marginal.
    """
    return (
        _joint_value_derivative(_in_joint_values(function, case), case.values, mode),
        *_jacobian(
            _in_marginal_coefficients(function, case),
            _coefficients(case.model),
            mode,
        ),
    )


# The oracle of a joint model's or a scenario's first derivatives, but the
# Student-t joint cdf's (exact_first_derivatives): _extrapolated, whose error
# estimate reads the difference at a quarter of the step and so takes in
# rounding, which _first_order_oracle's leaves out. A joint function sums the
# rounding of its marginals and its copula: in a forward-mode run of P-D4, an
# empirical beta logpdf's derivative in a shape coefficient, 4.6e-5, was
# 1.6e-8 from _first_order_oracle's, past SC-006's absolute 1e-8, and the
# larger entries of its row differed by about 1e-8 too. The same run with
# _extrapolated rejected 7 of 106 comparisons, that one among them, and
# failed none.
_JOINT_FIRST_ORDER_ORACLE = _extrapolated


def _column_differences(function, column, steps):
    """Central differences of function in a column of the values, one step per point.

    As _value_differences, for a function of the column that returns
    (P, *out): each point's step divides its own row.
    """
    steps = _representable(column, steps)
    near = function(column + steps) - function(column - steps)
    far = function(column + 2 * steps) - function(column - 2 * steps)
    divisor = jnp.reshape(12 * steps, steps.shape + (1,) * (near.ndim - 1))
    return (8 * near - far) / divisor


def _joint_value_differences(function, case, size):
    """Differences of function(values) in each free column, the values' axis last.

    Returns:
        np.ndarray: The oracle and its error, stacked, each (P, *out, d); 0 in
        a column that isn't free, in which function is constant.
    """
    values = case.values
    shape = (2, *np.shape(function(values)))
    columns = []
    for j, m in enumerate(case.model.marginals):
        if not bool(case.free[j]):
            columns.append(np.zeros(shape))
            continue

        def in_column(column, j=j):
            return function(values.at[:, j].set(column))

        steps = _metalog_steps(m, values[:, j], size).values
        columns.append(
            _extrapolated(_column_differences, in_column, values[:, j], steps)
        )
    return np.stack(columns, axis=-1)


def _joint_first_order_pairs(function, case, size):
    """Differences, with their errors, in _joint_first_derivatives' shapes.

    Args:
        function: The function, called as function(subject, values).
        case: The _JointCase.
        size: The step, relative to the model's scales (_Steps).

    Returns:
        list: In the values, then in each marginal's coefficients: the
        differences and their estimated error, stacked.
    """
    pairs = [_joint_value_differences(_in_joint_values(function, case), case, size)]
    of_coefficients = _in_marginal_coefficients(function, case)
    coefficients = _coefficients(case.model)
    for k, m in enumerate(case.model.marginals):

        def in_marginal(a, k=k):
            return of_coefficients((*coefficients[:k], a, *coefficients[k + 1 :]))

        pairs.append(
            _JOINT_FIRST_ORDER_ORACLE(
                _coefficient_differences,
                in_marginal,
                coefficients[k],
                size * _size(m),
            )
        )
    return pairs


def _joint_first_differences(function, case):
    """Central differences in the shapes _joint_first_derivatives returns.

    An example where one can't decide the match is rejected (_resolved). An
    empirical beta function sums a term for each row, and its rounding, over
    research R12's first-order step, left 1 of 12 examples of a four-variable
    scenario. So each of its entries is the difference at that step or at
    R12's second-order step, ten times as large, whichever has the smaller
    estimated error.

    Args:
        function: The function, called as function(subject, values).
        case: The _JointCase.

    Returns:
        tuple: The differences in the values, then in each marginal's
        coefficients.
    """
    pairs = _joint_first_order_pairs(function, case, _FIRST_ORDER_STEP)
    if case.model.family is CopulaFamily.EMPIRICAL_BETA:
        wider = _joint_first_order_pairs(function, case, _SECOND_ORDER_STEP)
        pairs = [
            np.where(np.abs(other[1]) < np.abs(pair[1]), other, pair)
            for pair, other in zip(pairs, wider, strict=True)
        ]
    return tuple(
        _resolved(pair, _FIRST_ORDER, f"a first derivative {of}")
        for pair, of in zip(pairs, _joint_labels(case), strict=True)
    )


def _assert_each_first_derivative_matches(automatic, expected, tolerance, case, what):
    """Assert SC-006's match in the values and in each marginal's coefficients.

    Args:
        automatic: The tuple _joint_first_derivatives returns.
        expected: Its reference, in the same shapes.
        tolerance: The function's first-order _Tolerance.
        case: The _JointCase.
        what: What is compared, for the failure message.
    """
    for of, derivative, reference in zip(
        _joint_labels(case), automatic, expected, strict=True
    ):
        _assert_matches(derivative, reference, tolerance, f"{what}, {of}")


def _assert_joint_first_derivatives_match(name, function, case):
    """Assert P-D4 or P-D6 for one function: in the values and the coefficients.

    Forward mode is checked first, then reverse mode, then that they agree.

    Args:
        name: The function's name, for failure messages.
        function: The function, called as function(subject, values).
        case: The _JointCase, inside SC-006's region.
    """
    differences = _joint_first_differences(function, case)
    automatic = {}
    for mode in _Mode:
        automatic[mode] = _joint_first_derivatives(function, case, mode)
        _assert_each_first_derivative_matches(
            automatic[mode],
            differences,
            _FIRST_ORDER,
            case,
            f"{name}, {mode.value} mode",
        )
    for forward, reverse in zip(
        automatic[_Mode.FORWARD], automatic[_Mode.REVERSE], strict=True
    ):
        _assert_modes_agree(forward, reverse, f"{name}, forward and reverse")


# What each of a joint function's second derivatives is taken in, in the order of
# _SecondOrderPaths' fields
_JOINT_SECOND_DERIVATIVES = (
    "twice in the values",
    "twice in the coefficients, along the direction",
    "in the values, then along the direction",
)


@dataclasses.dataclass(frozen=True, slots=True)
class _SecondOrderPaths:
    """First derivatives of a joint function, as functions of what moves next.

    Attributes:
        in_values: (P, d) values to each point's derivatives in its values.
        in_coefficients_along: t to the derivatives in every marginal's
            coefficients, concatenated, at the coefficients moved t times the
            case's direction.
        in_values_along: t to the derivatives in the values, at the same
            coefficients.
    """

    in_values: Callable
    in_coefficients_along: Callable
    in_values_along: Callable


def _second_order_paths(function, case, inner):
    """The _SecondOrderPaths of function at the case, in the inner _Mode."""
    coefficients = _coefficients(case.model)

    def moved(t):
        return tuple(
            a + t * s for a, s in zip(coefficients, case.direction, strict=True)
        )

    def in_values(values):
        return _joint_value_derivative(_in_joint_values(function, case), values, inner)

    def in_coefficients_along(t):
        of_coefficients = _in_marginal_coefficients(function, case)
        return jnp.concatenate(_jacobian(of_coefficients, moved(t), inner), axis=-1)

    def in_values_along(t):
        model = _with_coefficients(case.model, moved(t))
        along = dataclasses.replace(case, model=model)
        return _joint_value_derivative(
            _in_joint_values(function, along), case.values, inner
        )

    return _SecondOrderPaths(in_values, in_coefficients_along, in_values_along)


def _joint_second_derivatives(function, case, inner):
    """The second derivatives of function, as forward over inner.

    Twice in the values, each point's d x d Hessian. In the coefficients, the
    Hessian times the case's direction, a move of every marginal's
    coefficients at once: twice in the coefficients, and mixed, in the values
    then along the direction.

    Returns:
        tuple: One for each of _JOINT_SECOND_DERIVATIVES.
    """
    paths = _second_order_paths(function, case, inner)

    def along(derivative):
        return jax.jvp(derivative, (jnp.zeros(()),), (jnp.ones(()),))[1]

    return (
        _joint_value_derivative(paths.in_values, case.values, _Mode.FORWARD),
        along(paths.in_coefficients_along),
        along(paths.in_values_along),
    )


def _joint_second_differences(function, case, inner):
    """Extrapolated differences in the shapes _joint_second_derivatives returns.

    They difference the first derivatives in the inner mode; P-D4 and P-D6
    check those against differences of the function.

    Returns:
        tuple: For each of _JOINT_SECOND_DERIVATIVES, the differences and
        their estimated error, stacked, as _extrapolated gives them.
    """
    paths = _second_order_paths(function, case, inner)

    def along(derivative):
        pair = _extrapolated(
            _coefficient_differences,
            lambda t: derivative(t[0]),
            jnp.zeros(1),
            _SECOND_ORDER_STEP,
        )
        return pair[..., 0]

    return (
        _joint_value_differences(paths.in_values, case, _SECOND_ORDER_STEP),
        along(paths.in_coefficients_along),
        along(paths.in_values_along),
    )


def _compiled_second_derivative(function):
    """The second derivative of a joint function along two moves, compiled.

    Forward over forward, one jax.jvp in another, with no jax.vmap over the
    moves: the Student-t joint cdf's integration, differentiated twice, takes
    0.4 to 0.9 GB to compile, and one program serves every case of a shape.

    Returns:
        A function of (model, values, first, then), where a move is a pair:
        one of the (P, d) values, and one of each marginal's coefficients. It
        gives the (P,) derivative along first, then along then.
    """

    def second(model, values, first, then):
        coefficients = _coefficients(model)

        def moved(s, t):
            shifted = tuple(
                a + s * f + t * g
                for a, f, g in zip(coefficients, first[1], then[1], strict=True)
            )
            at = values + s * first[0] + t * then[0]
            return function(_with_coefficients(model, shifted), at)

        zero, one = jnp.zeros(()), jnp.ones(())

        def slope(t):
            return jax.jvp(lambda s: moved(s, t), (zero,), (one,))[1]

        return jax.jvp(slope, (zero,), (one,))[1]

    return _compiled(second)


def _second_derivatives_by_moves(compiled, case):
    """_joint_second_derivatives of a joint model, one pair of moves at a time.

    Args:
        compiled: _compiled_second_derivative of the function.
        case: The _JointCase of a joint model.

    Returns:
        tuple: One for each of _JOINT_SECOND_DERIVATIVES.
    """
    model, values = case.model, case.values
    still = jax.tree.map(jnp.zeros_like, (values, _coefficients(model)))
    in_values = [
        (jnp.broadcast_to(e, values.shape), still[1]) for e in jnp.eye(case.model.dim)
    ]
    in_coefficients = [
        (still[0], (*still[1][:k], e, *still[1][k + 1 :]))
        for k, a in enumerate(still[1])
        for e in jnp.eye(a.shape[0])
    ]
    along = (still[0], case.direction)

    def columns(firsts, then):
        return np.stack([compiled(model, values, f, then) for f in firsts], axis=-1)

    return (
        np.stack([columns(in_values, then) for then in in_values], axis=-1),
        columns(in_coefficients, along),
        columns(in_values, along),
    )


def _assert_joint_second_derivatives_match(
    name, function, case, *, inner, compiled=True
):
    """Assert P-D7 or P-D10 for one function, as forward over inner.

    An example whose oracle can't resolve a second derivative is rejected
    (_resolved).

    Args:
        name: The function's name, for failure messages.
        function: The function, called as function(subject, values).
        case: The _JointCase, inside SC-006's region.
        inner: The _Mode of the first derivatives.
        compiled: Whether the second derivatives run compiled. If not, they
            run operation by operation, with every compiled function dropped
            before and after. The differences run compiled either way.
    """
    if not compiled:
        _drop_compiled_programs()
    with jax.disable_jit(disable=not compiled):
        second = _joint_second_derivatives(function, case, inner)
    if not compiled:
        _drop_compiled_programs()
    for of, automatic, extrapolated in zip(
        _JOINT_SECOND_DERIVATIVES,
        second,
        _joint_second_differences(function, case, inner),
        strict=True,
    ):
        what = f"{name}, forward over {inner.value}, {of}"
        _assert_resolved_match(automatic, extrapolated, what)


def _joint_entries(dataset):
    """One marginal entry per column: three-quantile, or a Feasible fit's.

    Each carries its column's boundedness and bounds, and a fit the dataset's
    term order.
    """
    entries = []
    for j, boundedness in enumerate(dataset.boundedness):
        lower, upper = dataset.lower_bounds[j], dataset.upper_bounds[j]
        if j == _THREE_QUANTILE_COLUMN:
            entries.append(
                SPTMetalogParameters(
                    boundedness=boundedness,
                    alpha=_THREE_QUANTILE_ALPHA,
                    lower_bound=lower,
                    upper_bound=upper,
                )
            )
        else:
            entries.append(
                MetalogParameters(
                    boundedness=boundedness,
                    method=MetalogFitMethod.Feasible,
                    lower_bound=lower,
                    upper_bound=upper,
                    num_terms=_NUM_TERMS,
                    term_order=dataset.term_order,
                )
            )
    return entries


@st.composite
def _joint_models(draw, shape):
    """A model of the shape, fitted to Gaussian copula data.

    The data draw the dependence case and the IDs (FR-047a). A model whose
    coefficients the central differences would move out of the feasible set is
    rejected.
    """
    dataset = draw(
        strategies.copula_datasets(
            num_rows=_JOINT_NUM_ROWS,
            dependence=draw(st.sampled_from(shape.dependence)),
            boundedness=_JOINT_MIXES[shape.dim],
        )
    )._replace(term_order=shape.term_order)
    model = fit_copula(
        jnp.asarray(dataset.data),
        _joint_entries(dataset),
        list(dataset.variable_ids),
        family=shape.family,
    )
    stays = all(_differences_stay_feasible(m) for m in model.marginals)
    if not stays:
        event("rejected, a difference moves a marginal out of the feasible set")
    assume(stays)
    return model


@st.composite
def _probability_grid(draw, dim):
    """(_NUM_POINTS, dim) probabilities, each column a shuffled probabilities()."""
    columns = [
        draw(st.permutations(list(np.asarray(draw(_probabilities())[:_NUM_POINTS]))))
        for _ in range(dim)
    ]
    return jnp.asarray(np.column_stack(columns))


@st.composite
def _directions(draw, model):
    """A move of every marginal's coefficients, each in its coefficients' size.

    A direction along which the second-order differences would leave the
    feasible set is rejected.
    """
    direction = tuple(
        _size(m) * jnp.asarray(draw(st.lists(st.floats(-1, 1), min_size=k, max_size=k)))
        for m in model.marginals
        for k in (m.a.shape[0],)
    )
    stays = all(
        _is_feasible(m, m.a + sign * _DIFFERENCE_REACH * s)
        for m, s in zip(model.marginals, direction, strict=True)
        for sign in (-1, 1)
    )
    if not stays:
        event("rejected, the direction moves a marginal out of the feasible set")
    assume(stays)
    return direction


@st.composite
def _joint_cases(draw, shape):
    """A joint model at values inside SC-006's region, and a direction."""
    model = draw(_joint_models(shape))
    y = draw(_probability_grid(model.dim))
    values = jnp.stack(
        [_interior_values(m, y[:, j]) for j, m in enumerate(model.marginals)],
        axis=-1,
    )
    return _JointCase(
        model=model,
        condition=None,
        values=values,
        free=jnp.ones(model.dim, dtype=bool),
        direction=draw(_directions(model)),
    )


@st.composite
def _scenario_conditions(draw, model):
    """A condition the model's family accepts, with at least one free variable.

    In half the draws every variable but one is EQUAL, so that FR-032's
    identity applies. The levels are on the copula scale, mapped onto each
    variable's scale by its marginal (_condition_arrays).

    Returns:
        tuple: The (modes, lower, upper) arrays.
    """
    accepted = strategies.FAMILY_CONDITION_MODES[model.family]
    not_equal = tuple(mode for mode in accepted if mode is not ConditionMode.EQUAL)
    if draw(st.booleans()):
        free = draw(st.integers(0, model.dim - 1))
        modes = tuple(
            draw(st.sampled_from(not_equal)) if j == free else ConditionMode.EQUAL
            for j in range(model.dim)
        )
    else:
        modes = tuple(draw(st.sampled_from(accepted)) for _ in range(model.dim))
        assume(any(mode is not ConditionMode.EQUAL for mode in modes))
    levels = [draw(strategies.copula_condition_levels(mode)) for mode in modes]
    condition = strategies.CopulaCondition(
        modes=modes,
        lower_levels=tuple(lower for lower, _ in levels),
        upper_levels=tuple(upper for _, upper in levels),
    )
    return tuple(jnp.asarray(array) for array in _condition_arrays(model, condition))


def _scenario_values(model, condition, p):
    """The scenario's conditional quantiles at p, inside SC-006's region.

    The region for a scenario: each free variable strictly inside its support
    under the conditions (spec Terms), with a marginal and a conditional cdf
    between 0.001 and 0.999. p is squeezed inward as for a metalog, and an
    example with a value outside the region is rejected, after an event that
    says so. An EQUAL column holds its value.
    """
    modes, lower, upper = condition
    scenario = model.condition(*condition)
    x = scenario.ppf(jnp.clip(p, _LOWEST_PROBABILITY, _HIGHEST_PROBABILITY))
    free = modes != ConditionMode.EQUAL
    interval = modes == ConditionMode.INTERVAL
    inside = ~interval | ((x > lower) & (x < upper))
    marginal = jnp.stack(
        [m.cdf(x[:, j]) for j, m in enumerate(model.marginals)], axis=-1
    )
    for j, m in enumerate(model.marginals):
        if strategies.uses_lower(m.boundedness):
            inside = inside.at[:, j].set(inside[:, j] & (x[:, j] > m.lower_bound))
        if strategies.uses_upper(m.boundedness):
            inside = inside.at[:, j].set(inside[:, j] & (x[:, j] < m.upper_bound))
    in_region = inside
    for probabilities in (marginal, scenario.cdf(x)):
        in_region &= (probabilities >= _LOWEST_PROBABILITY / 2) & (
            probabilities <= 1 - _LOWEST_PROBABILITY / 2
        )
    ok = bool(jnp.all(in_region | ~free))
    if not ok:
        event("rejected, a free value isn't inside the scenario's region")
    assume(ok)
    return x


@st.composite
def _scenario_cases(draw, shape):
    """A scenario at values inside SC-006's region, and a direction."""
    model = draw(_joint_models(shape))
    condition = draw(_scenario_conditions(model))
    p = draw(_probability_grid(model.dim))
    return _JointCase(
        model=model,
        condition=condition,
        values=_scenario_values(model, condition, p),
        free=condition[0] != ConditionMode.EQUAL,
        direction=draw(_directions(model)),
    )


def _cases(shape):
    """The _JointCases of a shape."""
    return _scenario_cases(shape) if shape.scenario else _joint_cases(shape)


# The functions of FR-008 for a joint model of either family and for a
# scenario, each called as function(subject, values)
_DENSITIES = {
    "logpdf": lambda s, x: s.logpdf(x),
    "pdf": lambda s, x: s.pdf(x),
}
_CDF = {"cdf": lambda s, x: s.cdf(x)}
# The Student-t joint cdf, with and without its error estimate: forward mode only
_STUDENT_T_CDFS = {
    "cdf": lambda s, x: s.cdf(x),
    "cdf_with_error": lambda s, x: s.cdf_with_error(x)[0],
}


_COMPILED_STUDENT_T_SECOND_DERIVATIVES = {
    name: _compiled_second_derivative(function)
    for name, function in _STUDENT_T_CDFS.items()
}


def _differences_miss_log_density(case):
    """Whether differences can't check the case's log density, so its slopes are.

    That is so for the empirical beta joint model of four variables: its log
    density sums terms of a few hundred, whose rounding, over research R12's
    steps, is past SC-006's absolute 1e-8. The differences resolve the
    derivatives in the values and coefficients in 10 of 24 examples (_resolved),
    and one they seemed to resolve was 1.7e-8 from a derivative that wider
    steps confirm. P-D4, P-D12 and P-D13 then use _assert_log_slopes_match.

    Not for a scenario of that model: there the differences resolve the log
    density about as often as the density, which the slopes would lean on.
    """
    beta = case.model.family is CopulaFamily.EMPIRICAL_BETA
    return beta and case.condition is None and case.model.dim > min(_JOINT_MIXES)


def _joint_first_order_functions(case):
    """The functions P-D4 differences: the densities, and the empirical beta cdf.

    Not a log density _differences_miss_log_density names.
    """
    functions = dict(_DENSITIES)
    if _differences_miss_log_density(case):
        del functions["logpdf"]
    if case.model.family is CopulaFamily.EMPIRICAL_BETA:
        functions.update(_CDF)
    return functions


def _assert_log_slopes_match(of_log, of_density, density, what):
    """Assert a log density's derivative times the density is the density's own.

    Within SC-006's first-order tolerance. The density's derivative is checked
    against differences, so the chain ends in a reference independent of the
    library's derivatives. Where the density is below 1, both sides are divided
    by it, since the tolerance's absolute term would pass any slope of a density
    of 1e-20; one that underflows is left as it is.

    Args:
        of_log: The derivative of the log density, one row per point.
        of_density: The derivative of the density, of the same shape.
        density: The (P,) densities.
        what: What is compared, for the failure message.
    """
    of_log, of_density = np.asarray(of_log), np.asarray(of_density)
    density = np.reshape(density, (-1,) + (1,) * (of_log.ndim - 1))
    divisible = (density < 1) & (density >= np.finfo(density.dtype).tiny)
    divisor = np.where(divisible, density, 1.0)
    _assert_matches(
        of_log * (density / divisor),
        of_density / divisor,
        _FIRST_ORDER,
        f"{what}, times the density",
    )


def _assert_each_log_slope_matches(of_log, of_density, case, what):
    """Assert _assert_log_slopes_match in the values and each marginal's coefficients.

    Args:
        of_log: The tuple _joint_first_derivatives returns for the log density.
        of_density: The one it returns for the density.
        case: The _JointCase of a joint model.
        what: What is compared, for the failure message.
    """
    density = np.asarray(case.model.pdf(case.values))
    for of, own, reference in zip(_joint_labels(case), of_log, of_density, strict=True):
        _assert_log_slopes_match(own, reference, density, f"{what}, {of}")


# How many of a joint case's edge rows an example checks, drawn from all of
# them, besides the row with a NaN beside a value outside its support: a fixed
# number, so their derivatives compile once per _JointShape, and few, since each
# row's derivatives in the coefficients condition a scenario anew
_NUM_EDGE_PICKS = 4
# Draws an edge row's index, taken modulo the number of rows
_EDGE_PICKS = st.lists(
    st.integers(0, 2**16), min_size=_NUM_EDGE_PICKS, max_size=_NUM_EDGE_PICKS
)


@dataclasses.dataclass(frozen=True, slots=True)
class _EdgeRow:
    """What an edge row of a joint case holds.

    Attributes:
        column: The column whose value is at an edge.
        nan: Whether that value is NaN.
    """

    column: int
    nan: bool


def _interval_edges(case, j, distance):
    """A scenario's interval ends for column j, and a value beyond each.

    Only finite ends of an INTERVAL column count; none for a joint model.
    """
    if case.condition is None:
        return []
    modes, lower, upper = case.condition
    if int(modes[j]) != ConditionMode.INTERVAL.value:
        return []
    ends = []
    for end, sign in ((float(lower[j]), -1), (float(upper[j]), 1)):
        if np.isfinite(end):
            ends += [end, end + sign * distance]
    return ends


def _outside(m, distance):
    """A finite value outside m's support, or +inf for an unbounded metalog."""
    if strategies.uses_lower(m.boundedness):
        return m.lower_bound - distance
    if strategies.uses_upper(m.boundedness):
        return m.upper_bound + distance
    return jnp.inf


def _edge_points(case, distance, picks):
    """FR-008b's edge points of a joint case, and what each holds.

    A row is the case's first point with one free column's value at one of
    its edge values (_edge_values, and a scenario's interval ends and beyond).
    The picks choose _NUM_EDGE_PICKS such rows, and a last row has a NaN in
    the first free column and a value outside its support in another column.

    Returns:
        tuple: The (_NUM_EDGE_PICKS + 1, d) points and an _EdgeRow for each.
    """
    base = case.values[0]
    rows, kinds = [], []
    free = np.flatnonzero(np.asarray(case.free))
    for j in free:
        m = case.model.marginals[j]
        edges = [
            *np.asarray(_edge_values(m, distance)),
            *_interval_edges(case, j, distance),
        ]
        for value in edges:
            rows.append(base.at[j].set(value))
            kinds.append(_EdgeRow(column=int(j), nan=bool(np.isnan(value))))
    rows = [rows[pick % len(rows)] for pick in picks]
    kinds = [kinds[pick % len(kinds)] for pick in picks]
    first, other = int(free[0]), (int(free[0]) + 1) % case.model.dim
    rows.append(
        base.at[first]
        .set(jnp.nan)
        .at[other]
        .set(_outside(case.model.marginals[other], distance))
    )
    kinds.append(_EdgeRow(column=first, nan=True))
    return jnp.stack(rows), kinds


def _is_student_t_joint(case):
    """Whether the case is a Student-t joint model itself, not a scenario of it."""
    return case.condition is None and case.model.family is CopulaFamily.STUDENT_T


def _is_beta_scenario(case):
    """Whether the case is a scenario of the empirical beta copula.

    Its per-variable cdf reads the incomplete beta function, whose derivatives
    in the coefficients are the largest programs of this file: a first one
    takes XLA over 1 GB, and a second one over 5 GB, with two variables as with
    four.
    """
    beta = case.model.family is CopulaFamily.EMPIRICAL_BETA
    return beta and case.condition is not None


def _make_room_for_cdf(case):
    """Drop every compiled function if the case is a _is_beta_scenario.

    Called before its cdf's derivatives, so that one of their programs is held
    at a time.
    """
    if _is_beta_scenario(case):
        _drop_compiled_programs()


def _pointwise_joint_derivatives(function, case, points, mode):
    """The derivatives of function at each point alone, in one mode.

    Returns:
        tuple: (N, *out, d) in the values, then (N, *out, K) for each marginal,
        where function gives (*out) for one point.
    """
    if _is_student_t_joint(case) and mode is _Mode.FORWARD:
        # Under jax.vmap over the points the Student-t joint cdf would run every
        # stage of its integration for each, for minutes, so they run in turn
        rows = [
            _joint_first_derivatives(
                function, dataclasses.replace(case, values=point[None]), mode
            )
            for point in points
        ]
        return tuple(jnp.concatenate(columns) for columns in zip(*rows, strict=True))
    subject = _subject(case.model, case.condition)
    coefficients = _coefficients(case.model)

    def in_values(point):
        return _jacobian(lambda v: function(subject, v[None])[0], point, mode)

    def in_coefficients(point):
        def of_coefficients(c):
            model = _with_coefficients(case.model, c)
            return function(_subject(model, case.condition), point[None])[0]

        return _jacobian(of_coefficients, coefficients, mode)

    return (_pointwise(in_values, points), *_pointwise(in_coefficients, points))


def _assert_cdf_edge_outcomes(derivatives, kinds, case, what):
    """Assert FR-008b's outcomes for a joint or a scenario's per-variable cdf.

    At an edge value of column j, the derivatives in its value and in the
    coefficients are 0: for a joint cdf, those in column j's value and
    marginal j's coefficients; for a scenario's cdf, those of column j's cdf
    in its value and in every marginal's coefficients. Where column j is NaN,
    the same derivatives are NaN, and for a joint cdf, which reads every
    value, so are those in every value and every marginal's coefficients.

    Args:
        derivatives: _pointwise_joint_derivatives' tuple for the cdf.
        kinds: The _EdgeRow of each point.
        case: The _JointCase.
        what: What is checked, for the failure message.
    """
    in_values, *in_coefficients = (np.asarray(d) for d in derivatives)
    scenario = case.condition is not None
    for i, kind in enumerate(kinds):
        j = kind.column
        if scenario:
            checked = [in_values[i, j, j], *(c[i, j] for c in in_coefficients)]
        elif kind.nan:
            checked = [in_values[i], *(c[i] for c in in_coefficients)]
        else:
            checked = [in_values[i, j], in_coefficients[j][i]]
        flat = np.concatenate([np.ravel(c) for c in checked])
        ok = np.all(np.isnan(flat)) if kind.nan else np.all(flat == 0)
        if not ok:
            expected = "NaN" if kind.nan else "0"
            raise AssertionError(
                f"{what}: expected {expected} at point {i}, whose column {j} is "
                f"at an edge, got\n{flat}"
            )


def _assert_exact_columns_unread(derivatives, case, what):
    """Assert a scenario's derivatives in an exact-value column's value are 0.

    Args:
        derivatives: (N, *out, d) derivatives in the values, at points whose
            exact-value columns are values or NaN.
        case: The _JointCase of a scenario.
        what: What is checked, for the failure message.
    """
    exact = ~np.asarray(case.free)
    in_exact = np.asarray(derivatives)[..., exact]
    if not np.all(in_exact == 0):
        raise AssertionError(f"{what}: expected 0 in an exact value, got\n{in_exact}")


def _assert_other_free_values_unread(in_values, case, what):
    """Assert each free variable's cdf has derivative 0 in another one's value.

    Args:
        in_values: The (N, d, d) derivatives of the per-variable cdf in the
            values, at points inside the scenario's region.
        case: The _JointCase of a scenario.
        what: What is checked, for the failure message.
    """
    free = np.asarray(case.free)
    across = (free[:, None] & free[None, :]) & ~np.eye(free.size, dtype=bool)
    off = np.asarray(in_values)[:, across]
    if not np.all(off == 0):
        raise AssertionError(f"{what}: expected 0 across free variables, got\n{off}")


def _cdf_modes(case):
    """The modes FR-009 supports for the case's cdf: forward only for Student-t's."""
    if _is_student_t_joint(case):
        return (_Mode.FORWARD,)
    return tuple(_Mode)


def _all_functions(case):
    """Every function of FR-008 for the case, with each result as an array."""
    functions = {**_DENSITIES, **_CDF}
    if _is_student_t_joint(case):
        functions["cdf_with_error"] = lambda s, x: jnp.stack(s.cdf_with_error(x))
    return functions


def _joint_sample_derivatives(model):
    """The derivative of the model's samples in every marginal's coefficients.

    Returns:
        dict: For each _Mode, one Jacobian per marginal.
    """

    def samples(coefficients):
        return _with_coefficients(model, coefficients).rvs(_DRAWS)

    return {mode: _jacobian(samples, _coefficients(model), mode) for mode in _Mode}


# JAX's own error for reverse mode through a loop, which the Student-t joint cdf
# raises (FR-009)
_REVERSE_THROUGH_A_LOOP = "Reverse-mode differentiation does not work"


def _student_t_case(*, df, correlation, term_order, coefficients, values, direction):
    """A Student-t joint case as _joint_cases draws one, from written-out numbers.

    The marginals have _JOINT_MIXES' boundedness types for their number, with
    SUPPORT_BOUNDS' bounds, the first of three quantiles and the others Feasible
    fits in the term order.
    """
    marginals = []
    mix = _JOINT_MIXES[len(coefficients)]
    for j, (boundedness, a) in enumerate(zip(mix, coefficients, strict=True)):
        lower, upper = strategies.SUPPORT_BOUNDS[boundedness]
        if j == _THREE_QUANTILE_COLUMN:
            params = SPTMetalogParameters(
                boundedness=boundedness,
                alpha=_THREE_QUANTILE_ALPHA,
                lower_bound=lower,
                upper_bound=upper,
            )
            marginals.append(SPTMetalog(metalog_params=params, a=jnp.asarray(a)))
        else:
            params = MetalogParameters(
                boundedness=boundedness,
                method=MetalogFitMethod.Feasible,
                lower_bound=lower,
                upper_bound=upper,
                num_terms=_NUM_TERMS,
                term_order=term_order,
            )
            marginals.append(Metalog(metalog_params=params, a=jnp.asarray(a)))
    model = StudentTMetalogCopula.from_correlation(
        correlation=jnp.asarray(correlation),
        df=df,
        df_method=DegreesOfFreedomMethod.PROFILE_LIKELIHOOD,
        projected=False,
        marginals=tuple(marginals),
        variable_ids=list(strategies.COPULA_VARIABLE_IDS[: len(marginals)]),
    )
    return _JointCase(
        model=model,
        condition=None,
        values=jnp.asarray(values),
        free=jnp.ones(model.dim, dtype=bool),
        direction=tuple(jnp.asarray(d) for d in direction),
    )


# At this case's first point the cdf is 8.2e-4 and its derivatives in the values
# 0.0474 and 0.0014. The five-point difference in the first value misses the
# derivative by 1.8e-3 of it, which is the integration's own error; the
# derivative is within 2.7e-5 of the exact formula.
_SMALL_JOINT_PROBABILITY = _student_t_case(
    df=8.0,
    correlation=[[1.0, 0.79954245], [0.79954245, 1.0]],
    term_order=TermOrder.KEELIN_2016,
    coefficients=[
        [0.05388056, 0.6112079, -0.18622367],
        [
            0.09183586,
            0.16801519,
            -0.17039869,
            1.51655713,
            0.60736172,
            0.15951289,
            3.74575749,
        ],
    ],
    values=[[0.01313223, -2.79217954], [0.2, -1.0], [0.5, 0.1], [0.7, 0.6]],
    direction=[
        [0.05, 0.3, -0.1],
        [0.1, 0.2, -0.1, 0.5, 0.3, 0.1, 1.0],
    ],
)
# Two nearly independent variables with 100 degrees of freedom: differences of
# the cdf's first derivatives give 0.1187 where the second derivative is 0.0101
_NEARLY_INDEPENDENT = _student_t_case(
    df=100.0,
    correlation=[[1.0, 0.07066635], [0.07066635, 1.0]],
    term_order=TermOrder.KEELIN_2016,
    coefficients=[
        [-0.13178953, 0.561162, 0.11624124],
        [
            -0.02437284,
            1.19902003,
            -0.13075687,
            -2.22099824,
            1.37138096,
            -2.80986547,
            7.63192955,
        ],
    ],
    values=[
        [0.03702508, -3.04507821],
        [0.24251554, -1.06081201],
        [0.32819438, -0.66289724],
        [0.39866683, -0.33863838],
    ],
    direction=[
        [-0.1, 0.5, 0.1],
        [0.2, 1.2, -0.1, -2.2, 1.4, -2.8, 7.6],
    ],
)
# Four variables, whose derivatives for one model alone and in a batch of models
# differ in the last digits
_FOUR_VARIABLES = _student_t_case(
    df=40.0,
    correlation=[
        [1.0, -0.60111435, 0.06877654, -0.01436558],
        [-0.60111435, 1.0, -0.06987896, -0.01673333],
        [0.06877654, -0.06987896, 1.0, -0.66367695],
        [-0.01436558, -0.01673333, -0.66367695, 1.0],
    ],
    term_order=TermOrder.METALOG_2,
    coefficients=[
        [-0.0841352, 0.60973917, 0.05364524],
        [
            -0.04102015,
            -0.01226789,
            0.39795806,
            2.17204611,
            -1.09346398,
            1.15651749,
            -1.33284227,
        ],
        [
            0.05125896,
            0.16632979,
            0.24494648,
            2.2243821,
            -0.2530893,
            0.32048108,
            -1.73593649,
        ],
        [
            -0.0842425,
            0.05499431,
            0.18862352,
            2.34857083,
            -1.04602479,
            0.75262011,
            -0.01080955,
        ],
    ],
    values=[
        [-2.76517168, 0.488524, -0.96941169, 0.31206035],
        [-0.73615078, 0.69041038, -8.03541777, 0.4317855],
        [-0.37188674, 0.82265389, -2.3738741, 0.26259653],
        [-1.11377514, 0.19190943, -1.71290214, 0.1991684],
    ],
    direction=[
        [-0.2, -0.6, 0.2],
        [1.1, 0.3, -0.4, 2.2, 1.5, 1.2, 0.8],
        [-0.1, -1.2, 1.8, -2.1, -0.6, 1.3, 0.2],
        [-1.4, -0.7, -1.6, 0.8, -2.3, -0.4, 0.1],
    ],
)


def _compiled_joint_derivatives(function, mode, *, batched=False):
    """_joint_first_derivatives of function in one mode, compiled as _compiled does.

    The compiled function takes (model, condition, values, free), so a new
    model, condition or set of values compiles nothing. With batched, it runs
    jax.vmap over a batch of models and their values, sharing the condition.
    The batch is taken outside checkify.checkify, which can't functionalize a
    check inside a batched loop, such as a marginal's cdf solve.
    """

    def derivatives(model, condition, values, free):
        case = _JointCase(model, condition, values, free, direction=())
        return _joint_first_derivatives(function, case, mode)

    if not batched:
        return _compiled(derivatives)
    checked = jax.vmap(
        checkify.checkify(jax.jit(derivatives)), in_axes=(0, None, 0, None)
    )

    def run(*args):
        error, result = checked(*args)
        error.throw()
        return result

    return run


# The compiled derivatives P-D12 checks, built once each: (function's name,
# mode, batched) for every function of _all_functions but cdf_with_error's
# stacked error, for which cdf_with_error's p stands
_JOINT_COMPILED_FUNCTIONS = {
    **_DENSITIES,
    **_CDF,
    "cdf_with_error": _STUDENT_T_CDFS["cdf_with_error"],
}
_COMPILED_JOINT_DERIVATIVES = {
    (name, mode, batched): _compiled_joint_derivatives(function, mode, batched=batched)
    for name, function in _JOINT_COMPILED_FUNCTIONS.items()
    for mode in _Mode
    for batched in (False, True)
}


def _compiled_functions_of(case):
    """The functions P-D13 checks for the case, with FR-009's modes.

    The densities come first: a case whose density no difference resolves is
    rejected there (_resolved), before a cdf's programs compile.

    Returns:
        dict: Each function's modes, by its name in _JOINT_COMPILED_FUNCTIONS.
    """
    cdfs = _STUDENT_T_CDFS if _is_student_t_joint(case) else _CDF
    return {
        **dict.fromkeys(_DENSITIES, tuple(_Mode)),
        **dict.fromkeys(cdfs, _cdf_modes(case)),
    }


def _another_joint_model(model):
    """A second model like model, to stack with it into a batch of models.

    Each marginal is _another_of_its_kind's: its location moves and its bounds
    move outwards, so its values stay inside its support.
    """
    marginals = tuple(_another_of_its_kind(m) for m in model.marginals)
    return model.replace(marginals=marginals)


def _batch_of_two_models(case):
    """The case's model stacked with _another_joint_model, and values for each.

    Returns:
        tuple: The batched model and the (2, P, d) values, the case's twice.
    """
    other = _another_joint_model(case.model)
    models = jax.tree.map(lambda *leaves: jnp.stack(leaves), case.model, other)
    return models, jnp.stack([case.values, case.values])


def _derivatives_by_marginal(function):
    """A joint function's forward derivatives, two for each marginal.

    Returns:
        A function of (model, values) that gives (P, 2 d): the derivative in
        each of the d values, then with each marginal's coefficients moved
        together. They share one evaluation of the function.
    """

    def along(model, values):
        point = (values, _coefficients(model))

        def push(value_move, coefficient_move):
            moves = tuple(
                jnp.full_like(a, move)
                for a, move in zip(point[1], coefficient_move, strict=True)
            )
            return jax.jvp(
                lambda v, a: function(_with_coefficients(model, a), v),
                point,
                (jnp.broadcast_to(value_move, values.shape), moves),
            )[1]

        each, still = jnp.eye(model.dim), jnp.zeros((model.dim, model.dim))
        return jax.vmap(push, out_axes=-1)(
            jnp.concatenate([each, still]), jnp.concatenate([still, each])
        )

    return along


# The cdfs whose derivatives, for the Student-t family, must have the same bits
# for a point alone as in a batch of points (FR-008c, FR-045). Everything else is
# compared at SC-006's first-order tolerance, as FR-008c asks, because XLA
# compiles the two differently and they differ in the last digits:
# - The Student-t cdfs in a batch of models: the joint cdf's derivatives by
#   3.4e-16 of their size, with or without the library's derivative rule, and a
#   scenario's by 1.7e-16 of it (measured).
# - The empirical beta cdfs, in a batch of points and of models: by 6.9e-16.
# - The densities, which read their marginals' densities (see
#   _IDENTICAL_IN_A_BATCH).
_JOINT_IDENTICAL_IN_A_BATCH = ("cdf", "cdf_with_error")


def _batch_tolerance(case, name):
    """The _Tolerance of a function's derivatives for a point alone and in a batch.

    Returns:
        _Tolerance | None: None where they must have the same bits
        (_JOINT_IDENTICAL_IN_A_BATCH).
    """
    beta = case.model.family is CopulaFamily.EMPIRICAL_BETA
    identical = name in _JOINT_IDENTICAL_IN_A_BATCH and not beta
    return None if identical else _FIRST_ORDER


def _assert_joint_same_in_a_batch(alone, batch, i, what, *, tolerance):
    """Assert each derivative alone is row i of the batch's (FR-008c, FR-045).

    Args:
        alone: The derivatives _joint_first_derivatives gives alone.
        batch: The ones it gives for the batch.
        i: The row of the batch that alone belongs to.
        what: What is compared, for the failure message.
        tolerance: The _Tolerance to compare them at, or None for the same bits.
    """
    for k, (own, in_batch) in enumerate(zip(alone, batch, strict=True)):
        message = f"{what}, result {k}"
        if tolerance is None:
            np.testing.assert_array_equal(own, in_batch[i], err_msg=message)
        else:
            _assert_matches(own, in_batch[i], tolerance, message)


def _assert_points_alone_match(name, mode, case, batch, tolerance):
    """Assert each point's compiled derivatives alone are its row of the batch's.

    Args:
        name: The function's name in _JOINT_COMPILED_FUNCTIONS.
        mode: The _Mode of the derivatives.
        case: The _JointCase, whose points are the batch.
        batch: The compiled derivatives of all its points at once.
        tolerance: As _assert_joint_same_in_a_batch takes it.
    """
    compiled = _COMPILED_JOINT_DERIVATIVES[name, mode, False]
    for i in range(_NUM_POINTS):
        alone = compiled(case.model, case.condition, case.values[i : i + 1], case.free)
        _assert_joint_same_in_a_batch(
            [d[0] for d in alone],
            batch,
            i,
            f"compiled {name}, {mode.value} mode, point {i}",
            tolerance=tolerance,
        )


def _assert_models_alone_match(name, mode, case):
    """Assert a model's compiled derivatives alone match its row of a batch of models'.

    The batch is the case's model and _another_joint_model, each at the case's
    values, with the condition shared. They match within SC-006's first-order
    tolerance (FR-008c; see _JOINT_IDENTICAL_IN_A_BATCH).

    Args:
        name: The function's name in _JOINT_COMPILED_FUNCTIONS.
        mode: The _Mode of the derivatives.
        case: The _JointCase.
    """
    models, values = _batch_of_two_models(case)
    batch = _COMPILED_JOINT_DERIVATIVES[name, mode, True](
        models, case.condition, values, case.free
    )
    for i, model in enumerate((case.model, _another_joint_model(case.model))):
        alone = _COMPILED_JOINT_DERIVATIVES[name, mode, False](
            model, case.condition, case.values, case.free
        )
        _assert_joint_same_in_a_batch(
            alone,
            batch,
            i,
            f"compiled {name}, {mode.value} mode, model {i}",
            tolerance=_FIRST_ORDER,
        )


def _scalar_derivative_or_refusal(function, parameter, mode):
    """The derivative of function in a scalar parameter, or None where it raises.

    Forward mode is one jax.jvp, not jax.jacfwd, so that no jax.vmap stands
    between the parameter and the function. A _REFUSALS error is FR-010a's
    other outcome.
    """
    try:
        if mode is _Mode.FORWARD:
            return jax.jvp(function, (parameter,), (jnp.ones_like(parameter),))[1]
        return jax.jacrev(function)(parameter)
    except _REFUSALS:
        return None


def _scalar_differences(function, parameter, step, tolerance, what):
    """Extrapolated central differences of function in a scalar parameter.

    An example they can't resolve is rejected (_resolved).
    """
    pair = _JOINT_FIRST_ORDER_ORACLE(
        _coefficient_differences,
        lambda p: function(p[0]),
        jnp.reshape(parameter, (1,)),
        step,
    )
    return _resolved(pair[..., 0], tolerance, what)


def _copula_parameters(model):
    """The copula's own parameters, each as (name, value, step, function of it).

    The Student-t family's degrees of freedom and the correlation of its first
    two variables, and the empirical beta family's rank of the first row in
    the first column. Each function rebuilds the model with the parameter
    moved, its cached leaves computed again.
    """
    if model.family is CopulaFamily.STUDENT_T:

        def with_df(df):
            return model.replace(df=df)

        def with_correlation(rho):
            correlation = model.correlation.at[0, 1].set(rho).at[1, 0].set(rho)
            return model.replace(
                correlation=correlation, cholesky=jnp.linalg.cholesky(correlation)
            )

        return [
            ("df", model.df, _FIRST_ORDER_STEP * model.df, with_df),
            (
                "correlation",
                model.correlation[0, 1],
                _FIRST_ORDER_STEP,
                with_correlation,
            ),
        ]

    def with_rank(rank):
        ranks = model.ranks.at[0, 0].set(rank)
        norm = empirical_beta._log_beta_norm(ranks, model.mask, model.num_rows)
        return model.replace(ranks=ranks, log_beta_norm=norm)

    rank = model.ranks[0, 0]
    return [("rank", rank, _FIRST_ORDER_STEP * rank, with_rank)]


def _condition_parameters(case):
    """A scenario's condition values, each as (name, value, step, function of it).

    Each finite end of an INTERVAL and each EQUAL value, with a step of
    _FIRST_ORDER_STEP over its marginal's density there. Each function
    conditions the model with the value moved.
    """
    if case.condition is None:
        return []
    modes = case.condition[0]
    parameters = []
    for j, m in enumerate(case.model.marginals):
        mode = int(modes[j])
        ends = (("lower", 1),) if mode == ConditionMode.EQUAL.value else ()
        if mode == ConditionMode.INTERVAL.value:
            ends = (("lower", 1), ("upper", 2))
        for label, index in ends:
            value = case.condition[index][j]
            if not bool(jnp.isfinite(value)):
                continue

            def with_value(v, j=j, index=index):
                moved = list(case.condition)
                moved[index] = moved[index].at[j].set(v)
                return case.model.condition(*moved)

            step = _FIRST_ORDER_STEP / float(m.d(value))
            parameters.append((f"{label} end of variable {j}", value, step, with_value))
    return parameters


def _bound_parameters(case):
    """Each bound a marginal uses, as (name, value, step, function of it).

    The step is _bound_steps' smallest over the free values of that column,
    and the function rebuilds the model, and its scenario, with the bound
    moved.
    """
    parameters = []
    for j, m in enumerate(case.model.marginals):
        for field, uses in _BOUNDS:
            if not uses(m.boundedness):
                continue

            def with_bound(b, j=j, field=field):
                marginals = list(case.model.marginals)
                marginals[j] = _with_bound(marginals[j], field, b)
                model = case.model.replace(marginals=tuple(marginals))
                return _subject(model, case.condition)

            bound = jnp.asarray(getattr(m.metalog_params, field), dtype=jnp.float64)
            step = float(
                jnp.min(_bound_steps(m, case.values[:, j], field, _FIRST_ORDER_STEP))
            )
            parameters.append((f"{field} of marginal {j}", bound, step, with_bound))
    return parameters


def _assert_student_t_cdf_matches_the_formula(case):
    """P-D5: the Student-t joint cdf's forward derivatives match the exact ones.

    With and without its error estimate, in the values and in every marginal's
    coefficients (FR-008, FR-009). The derivative in a value is that marginal's
    density times the conditional Student-t cdf of the other variables, and
    those in its coefficients follow by the chain rule. The reference reads no
    derivative rule of the library and is within 1e-9 of that formula
    (student_t_cdf_reference), against SC-006's relative 1e-3 plus 1e-4.
    Forward mode only: reverse mode is P-D11's.
    """
    expected = exact_first_derivatives(case.model, case.values)
    for name, function in _STUDENT_T_CDFS.items():
        _assert_each_first_derivative_matches(
            _joint_first_derivatives(function, case, _Mode.FORWARD),
            expected,
            _STUDENT_T_FIRST_ORDER,
            case,
            name,
        )


def _assert_student_t_cdf_second_derivatives_match_the_formula(case):
    """P-D11: the Student-t joint cdf's second derivatives match the exact ones.

    With and without its error estimate, forward over forward: twice in the
    values, in the coefficients and mixed, they match the derivative of P-D5's
    exact formula, to a relative 1e-2 plus 1e-4 (FR-009a; SC-006). Central
    differences of the first derivatives would difference the integration's
    own error. They are compiled, and taken one pair of moves at a time
    (_compiled_second_derivative).
    """
    expected = exact_second_derivatives(case.model, case.values, case.direction)
    for name, compiled in _COMPILED_STUDENT_T_SECOND_DERIVATIVES.items():
        automatic = _second_derivatives_by_moves(compiled, case)
        for of, derivative, reference in zip(
            _JOINT_SECOND_DERIVATIVES, automatic, expected, strict=True
        ):
            what = f"{name}, forward over forward, {of}"
            _assert_matches(derivative, reference, _STUDENT_T_SECOND_ORDER, what)


def _assert_compiled_derivatives_hold(case, mode, names):
    """P-D12: derivatives hold under jax.jit, alone as in a batch (FR-008c).

    Compiled first derivatives match central differences, the Student-t joint
    cdf's match P-D5's exact formula, and a log density's match its density's
    where differences can't check them (_differences_miss_log_density). Each
    point's derivatives alone are its row of the batch's: with the same bits for
    the Student-t family's cdfs, and within SC-006's tolerance for the empirical
    beta ones and the densities (FR-045; see _JOINT_IDENTICAL_IN_A_BATCH). A
    batch of models is _assert_batch_of_models_holds'.

    Args:
        case: The _JointCase.
        mode: The _Mode to check, one FR-009 supports for these names. Each has
            a test of its own, and so do the densities, the cdfs and the batches
            of models: together they compile over 4 GB of programs.
        names: The names of the functions to check.
    """
    arguments = (case.condition, case.values, case.free)
    for name in names:
        in_a_batch = _batch_tolerance(case, name)
        what = f"compiled {name}, {mode.value} mode"
        if name == "logpdf" and _differences_miss_log_density(case):
            batch, of_density = (
                _COMPILED_JOINT_DERIVATIVES[density, mode, False](
                    case.model, *arguments
                )
                for density in (name, "pdf")
            )
            _assert_each_log_slope_matches(batch, of_density, case, what)
            _assert_points_alone_match(name, mode, case, batch, in_a_batch)
            continue
        if _is_student_t_joint(case) and name in _STUDENT_T_CDFS:
            tolerance = _STUDENT_T_FIRST_ORDER
            expected = exact_first_derivatives(case.model, case.values)
        else:
            tolerance = _FIRST_ORDER
            expected = _joint_first_differences(_JOINT_COMPILED_FUNCTIONS[name], case)
        if name in _CDF:
            _make_room_for_cdf(case)
        batch = _COMPILED_JOINT_DERIVATIVES[name, mode, False](case.model, *arguments)
        _assert_each_first_derivative_matches(batch, expected, tolerance, case, what)
        if name in _CDF:
            _make_room_for_cdf(case)
        _assert_points_alone_match(name, mode, case, batch, in_a_batch)


def _assert_batch_of_models_holds(case, mode, names):
    """P-D12: a model's compiled derivatives are the same in a batch of models.

    In a batch of two models under jax.vmap, each with its own values and the
    condition shared, each model's first derivatives are the ones it has alone,
    within SC-006's first-order tolerance (FR-008c; see
    _JOINT_IDENTICAL_IN_A_BATCH). The Student-t joint cdf's are
    _assert_student_t_cdf_batch_of_models_holds'.

    Args:
        case: The _JointCase.
        mode: The _Mode to check.
        names: The names of the functions to check.
    """
    for name in names:
        _assert_models_alone_match(name, mode, case)


def _assert_first_derivatives_hold(case):
    """P-D4: first derivatives match central differences; the modes agree.

    The log density and density of either family, and the empirical beta
    joint cdf, in the values and in every marginal's coefficients, in
    forward and in reverse mode, which agree to a relative 1e-10 (FR-008,
    FR-009). The differences are extrapolated, and an example they can't
    resolve is rejected. A log density they rarely resolve is checked
    against its density's derivatives instead (_differences_miss_log_density).
    """
    functions = _joint_first_order_functions(case)
    for name, function in functions.items():
        _assert_joint_first_derivatives_match(name, function, case)
    if _differences_miss_log_density(case):
        for mode in _Mode:
            of_log, of_density = (
                _joint_first_derivatives(_DENSITIES[name], case, mode)
                for name in ("logpdf", "pdf")
            )
            what = f"logpdf, {mode.value} mode"
            _assert_each_log_slope_matches(of_log, of_density, case, what)


def _assert_scenario_first_derivatives_hold(case):
    """P-D6: a scenario's first derivatives match differences; the modes agree.

    Its log density, density and per-variable cdf, in the free variables'
    values and in every marginal's coefficients, with the scenario
    conditioned anew as they move, in forward and in reverse mode, which
    agree to a relative 1e-10 (FR-008, FR-009). With one free variable,
    the derivative of its cdf in its value is the scenario's density, to
    SC-006's first-order tolerance, in both modes (FR-032).
    """
    for name, function in {**_DENSITIES, **_CDF}.items():
        if name in _CDF:
            _make_room_for_cdf(case)
        _assert_joint_first_derivatives_match(name, function, case)
    free = np.flatnonzero(np.asarray(case.free))
    if free.size != 1:
        return
    k = int(free[0])
    density = _subject(case.model, case.condition).pdf(case.values)
    cdf = _in_joint_values(_CDF["cdf"], case)
    for mode in _Mode:
        slope = _joint_value_derivative(cdf, case.values, mode)[:, k, k]
        what = f"d cdf/dx of the free variable, {mode.value} mode, against pdf"
        _assert_matches(slope, density, _FIRST_ORDER, what)


def _assert_density_second_derivatives_hold(case, inners=tuple(_Mode)):
    """P-D7: the densities' second derivatives match central differences.

    The log density and density of a joint model or of a scenario, twice
    in the values, in the coefficients and mixed, as forward over forward
    and as forward over reverse (FR-009a). An example whose oracle can't
    resolve a second derivative is rejected.

    Args:
        case: The _JointCase.
        inners: The _Modes of the first derivatives to check.
    """
    for name, function in _DENSITIES.items():
        for inner in inners:
            _assert_joint_second_derivatives_match(name, function, case, inner=inner)


def _assert_values_hold_without_the_rules(case, distance, picks):
    """P-D8: values are identical with the derivative rules removed (FR-010).

    Every function of FR-008 for a joint model or a scenario, inside
    SC-006's region and at FR-008b's edge points alike, with every
    derivative rule of the library removed, the copula's among them. The
    derivatives of the joint samples in every marginal's coefficients, which
    the rules aren't meant to touch, are identical too, in both modes.

    Args:
        case: The _JointCase.
        distance: How far outside a support an edge value lies.
        picks: Which edge points to check (_edge_points).
    """
    edges, _ = _edge_points(case, distance, picks)
    values = jnp.concatenate([case.values, edges])
    functions = _all_functions(case)
    subject = _subject(case.model, case.condition)
    expected = {name: f(subject, values) for name, f in functions.items()}
    expected_of_samples = _joint_sample_derivatives(case.model)
    with _derivative_rules_removed(_library_modules()) as removed:
        subject = _subject(case.model, case.condition)
        without = {name: f(subject, values) for name, f in functions.items()}
        without_of_samples = _joint_sample_derivatives(case.model)
    copula_rules = [name for name in removed if name.startswith(_COPULA_PACKAGE)]
    if not copula_rules:
        raise AssertionError("no derivative rule of the copula was found")
    for name, results in expected.items():
        np.testing.assert_array_equal(results, without[name], err_msg=name)
    for mode, derivatives in expected_of_samples.items():
        for k, derivative in enumerate(derivatives):
            np.testing.assert_array_equal(
                derivative,
                without_of_samples[mode][k],
                err_msg=f"samples in marginal {k}'s coefficients, {mode.value}",
            )


def _assert_edge_points_hold(case, mode, distance, picks):
    """P-D9: at FR-008b's edge points the cdfs have the outcomes it gives.

    A joint cdf, coordinate by coordinate: at a value outside its
    marginal's support, on a bound or infinite, the derivatives in that
    value and in that marginal's coefficients are 0; where it is NaN,
    every derivative is NaN, beside a value outside its support too. A
    scenario's per-variable cdf, variable by variable, with an interval's
    ends and the values beyond them as edges too: that variable's cdf has
    derivative 0 in its value and in every marginal's coefficients, and
    NaN where its value is NaN. A scenario's results have derivative 0 in
    an exact value, NaN or not, and each free variable's cdf has 0 in
    another's value. Each point is alone, and a mode FR-009 doesn't support
    for a cdf is left out. The densities' derivatives there aren't promised,
    but asking for them doesn't raise (FR-008b).

    Args:
        case: The _JointCase.
        mode: The _Mode to check.
        distance: How far outside a support an edge value lies.
        picks: Which edge points to check (_edge_points).
    """
    edges, kinds = _edge_points(case, distance, picks)
    what = f"cdf, {mode.value} mode"
    for function in _DENSITIES.values():
        _pointwise_joint_derivatives(function, case, edges, mode)
    if mode in _cdf_modes(case):
        _make_room_for_cdf(case)
        derivatives = _pointwise_joint_derivatives(_CDF["cdf"], case, edges, mode)
        _assert_cdf_edge_outcomes(derivatives, kinds, case, what)
    if case.condition is None:
        return
    exact = ~case.free
    unread = jnp.concatenate([case.values, jnp.where(exact, jnp.nan, case.values)])
    for name, function in _DENSITIES.items():
        in_values = _pointwise_joint_derivatives(function, case, unread, mode)[0]
        _assert_exact_columns_unread(in_values, case, f"{name}, {mode.value} mode")
    _make_room_for_cdf(case)
    in_values = _pointwise_joint_derivatives(_CDF["cdf"], case, unread, mode)[0]
    _assert_other_free_values_unread(in_values, case, what)
    in_values = in_values[:, np.asarray(case.free)]
    _assert_exact_columns_unread(in_values, case, what)


def _assert_cdf_second_derivatives_hold(case, inner):
    """P-D10: the cdfs' second derivatives match central differences.

    The empirical beta joint cdf and either family's per-variable scenario
    cdf, twice in the values, in the coefficients and mixed, as forward
    over the inner _Mode, either of the two (FR-009a). An example whose oracle
    can't resolve a second derivative is rejected.

    The empirical beta scenario's run operation by operation, since they
    take too much memory to compile (_is_beta_scenario).
    """
    _assert_joint_second_derivatives_match(
        "cdf",
        _CDF["cdf"],
        case,
        inner=inner,
        compiled=not _is_beta_scenario(case),
    )


def _assert_student_t_cdf_reverse_mode_raises(case):
    """P-D11: the Student-t joint cdf's reverse-mode derivative raises (FR-009).

    With and without its error estimate, in the values or in the
    coefficients, it raises JAX's ValueError for a loop and returns
    nothing. The derivative is only built, with jax.eval_shape, as FR-009
    asks the error then: run, its linearization of a 4-variable cdf took
    over 30 GB before the error.
    """
    for name, function in _STUDENT_T_CDFS.items():
        reverse = {
            "in the values": lambda f=function: _joint_value_derivative(
                _in_joint_values(f, case), case.values, _Mode.REVERSE
            ),
            "in the coefficients": lambda f=function: _jacobian(
                _in_marginal_coefficients(f, case),
                _coefficients(case.model),
                _Mode.REVERSE,
            ),
        }
        for of, derivative in reverse.items():
            try:
                jax.eval_shape(derivative)
            except ValueError as error:
                if _REVERSE_THROUGH_A_LOOP not in str(error):
                    raise
            else:
                raise AssertionError(f"{name}, {of}: reverse mode didn't raise")


def _assert_student_t_cdf_second_order_holds(case):
    """P-D11: the Student-t joint cdf's second derivatives, and its reverse mode."""
    _assert_student_t_cdf_second_derivatives_match_the_formula(case)
    _assert_student_t_cdf_reverse_mode_raises(case)


def _assert_student_t_cdf_batch_of_models_holds(case, name):
    """P-D12: the Student-t joint cdf's derivatives in a batch of models.

    Under jax.vmap over two models, each one's forward derivatives are the
    ones it has alone, within SC-006's first-order tolerance for this
    function (FR-008c): in each value, and in each marginal's coefficients
    moved together. A batch of models runs every stage of the integration,
    which takes 40 seconds or more where one model takes 0.04.

    Args:
        case: The _JointCase of a Student-t joint model.
        name: The function's name in _STUDENT_T_CDFS.
    """
    along = _derivatives_by_marginal(_STUDENT_T_CDFS[name])
    both, values = _batch_of_two_models(case)
    error, batch = jax.vmap(checkify.checkify(jax.jit(along)))(both, values)
    error.throw()
    alone = _compiled(along)
    for i, model in enumerate((case.model, _another_joint_model(case.model))):
        _assert_matches(
            alone(model, case.values),
            batch[i],
            _STUDENT_T_FIRST_ORDER,
            f"{name}, model {i} alone and in a batch",
        )


def _assert_log_slope_in_a_parameter_matches(log_density, density, value, mode, what):
    """Assert _assert_log_slopes_match in a scalar parameter, or that it raises.

    Args:
        log_density: The log densities as a function of the parameter.
        density: The densities as a function of it.
        value: The parameter's value.
        mode: The _Mode of both derivatives.
        what: What is compared, for the failure message.
    """
    of_log, of_density = (
        _scalar_derivative_or_refusal(function, value, mode)
        for function in (log_density, density)
    )
    if of_log is None:
        return
    what = f"{what}, {mode.value} mode"
    if of_density is None:
        raise AssertionError(f"{what}: only the density's derivative raises")
    _assert_log_slopes_match(of_log, of_density, np.asarray(density(value)), what)


def _assert_parameter_derivatives_hold(
    case, mode, names=tuple(_JOINT_COMPILED_FUNCTIONS)
):
    """P-D13: a derivative in a bound, copula parameter or condition is right.

    Or it raises (FR-010a). Each bound a marginal uses, the copula's own
    parameters, and a scenario's condition values, for every function of
    FR-008 whose mode FR-009 supports: a derivative JAX returns matches
    central differences, so it is never 0, nor NaN, where they aren't. Forward
    mode is one jax.jvp. The differences are extrapolated, and an example they
    can't resolve is rejected. A log density they can't check
    (_differences_miss_log_density) has its density's derivative, where it
    returns one.

    Args:
        case: The _JointCase.
        mode: The _Mode to check.
        names: The names of the functions to check, those the case doesn't have
            left out.
    """
    built = [
        (
            name,
            value,
            step,
            lambda p, with_model=with_model: _subject(with_model(p), case.condition),
        )
        for name, value, step, with_model in _copula_parameters(case.model)
    ]
    parameters = _bound_parameters(case) + built + _condition_parameters(case)
    for name, modes in _compiled_functions_of(case).items():
        if mode not in modes or name not in names:
            continue
        # A cdf's programs, one for each parameter, take over 4 GB with
        # another function's
        is_cdf = name in _STUDENT_T_CDFS
        if is_cdf:
            _drop_compiled_programs()
        function = _JOINT_COMPILED_FUNCTIONS[name]
        is_t_cdf = is_cdf and _is_student_t_joint(case)
        tolerance = _STUDENT_T_PARAMETER if is_t_cdf else _FIRST_ORDER
        for parameter, value, step, subject in parameters:
            if is_t_cdf:
                # Those of a model of four variables' six parameters take 4 GB
                _drop_compiled_programs()

            def in_parameter(p, function=function, subject=subject):
                return _free_results(function(subject(p), case.values), case.free)

            what = f"{name} in the {parameter}"
            if name == "logpdf" and _differences_miss_log_density(case):
                density = functools.partial(in_parameter, function=_DENSITIES["pdf"])
                _assert_log_slope_in_a_parameter_matches(
                    in_parameter, density, value, mode, what
                )
                continue
            difference = _scalar_differences(in_parameter, value, step, tolerance, what)
            derivative = _scalar_derivative_or_refusal(in_parameter, value, mode)
            if derivative is not None:
                what = f"{what}, {mode.value} mode"
                _assert_matches(derivative, difference, tolerance, what)
