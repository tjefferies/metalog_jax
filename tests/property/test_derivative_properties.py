# Copyright: Travis Jefferies 2026
"""Property-based tests: derivatives of the functions FR-008 covers (P-D rows).

Each property differentiates a function in the values it is evaluated at and in
the coefficients of the model, and checks the result against an oracle that
doesn't use the derivative: the density (FR-007), or central differences of the
function itself, or of its first derivatives at second order (SC-006; spec
research R12). For the Student-t joint cdf, a numerical integration, it is the
exact formula of tests/property/student_t_cdf_reference.py instead. The
differences are five-point ones, and those in the values and the coefficients
are extrapolated from research R12's step and its half, accurate enough that the
comparison tests the derivative and not the difference; where their estimated
error says they can't decide a comparison, the example is rejected. A
first-order comparison is made in both modes, forward and reverse, and the two
modes must also agree with each other.

The generic tools come first: the tolerances, the comparisons and the central
differences. Each model family then has its own functions and strategies. A
function here is called as ``function(model, values)`` and is elementwise in the
values, so the derivative in the values is the diagonal of its Jacobian, and the
derivative in the coefficients has one row per value.

Comparisons are made where SC-006 makes them: at feasible coefficient vectors,
fitted or moved away from a fit (FR-008a), and at values strictly inside the
support with a cumulative probability between 0.001 and 0.999.
"""

import contextlib
import dataclasses
import enum
import functools
import gc
import itertools
import sys
from collections.abc import Callable
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from hypothesis import assume, event, example, given, settings
from hypothesis import strategies as st
from jax.experimental import checkify

from metalog_jax import metalog as metalog_module
from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogParameters,
    MetalogRandomVariableParameters,
    SPTMetalogParameters,
)
from metalog_jax.base import core as base_core
from metalog_jax.copula import empirical_beta
from metalog_jax.copula.enums import (
    ConditionMode,
    CopulaFamily,
    DegreesOfFreedomMethod,
)
from metalog_jax.copula.fit import fit_copula
from metalog_jax.copula.student_t import StudentTMetalogCopula
from metalog_jax.feasibility import TermOrder, check_feasibility, get_engine
from metalog_jax.metalog import Metalog, SPTMetalog, fit, fit_spt_metalog
from metalog_jax.utils import HDRPRNGParameters
from tests.property import strategies
from tests.property.copula_helpers import FEW, _condition_arrays
from tests.property.student_t_cdf_reference import (
    exact_first_derivatives,
    exact_second_derivatives,
)


@dataclasses.dataclass(frozen=True, slots=True)
class _Tolerance:
    """SC-006's match: |a - f| <= relative * max(|a|, |f|) + absolute."""

    relative: float
    absolute: float


# SC-006: first derivatives against central differences of the function
_FIRST_ORDER = _Tolerance(relative=1e-5, absolute=1e-8)
# SC-006: second derivatives against central differences of first derivatives
_SECOND_ORDER = _Tolerance(relative=1e-4, absolute=1e-6)
# SC-006: forward and reverse mode agree to a relative 1e-10, taken relative to
# the largest entry of the derivative, since an entry that is 0 in exact
# arithmetic is a rounding error of a different size in each mode
_MODES_AGREE = 1e-10
# SC-006: d cdf/dx of a metalog equals its density to a relative 1e-9
_DENSITY_IDENTITY = _Tolerance(relative=1e-9, absolute=0.0)
# Research R12: the central-difference steps at first and at second order. Each
# family takes them relative to its model's own scales (_Steps), so that they
# suit a model in any units: an absolute step of 1e-6 is a large one for a
# metalog whose spread is 0.01.
_FIRST_ORDER_STEP = 1e-6
_SECOND_ORDER_STEP = 1e-5
# What _extrapolated divides research R12's step by: the step, its half and its
# quarter
_HALVINGS = (1, 2, 4)
# A comparison is made only where the oracle's estimated error is at most this
# fraction of SC-006's tolerance (_resolved). In a scan of three-quantile
# metalogs towards the feasible boundary, the estimate of a second derivative's
# was within 10% of the actual error wherever that exceeded 1e-3 of the
# tolerance, up to 2e4 times it. At first order the estimate is an upper bound
# (_first_order_oracle).
_RESOLVED = 0.1


@dataclasses.dataclass(frozen=True, slots=True)
class _Steps:
    """The central-difference steps for one model and its values.

    Attributes:
        values: One step per value, in the values' units.
        coefficients: One step for every coefficient.
    """

    values: jax.Array
    coefficients: float


@enum.unique
class _Mode(enum.Enum):
    """JAX's two modes of automatic differentiation."""

    FORWARD = "forward"
    REVERSE = "reverse"


def _assert_matches(automatic, expected, tolerance, what):
    """Assert SC-006's match everywhere; a NaN on either side fails.

    Args:
        automatic: The automatic derivative.
        expected: Its oracle, of the same shape.
        tolerance: The _Tolerance to apply.
        what: What is compared, for the failure message.
    """
    automatic, expected = np.asarray(automatic), np.asarray(expected)
    gap = np.abs(automatic - expected)
    scale = np.maximum(np.abs(automatic), np.abs(expected))
    within = gap <= tolerance.relative * scale + tolerance.absolute
    if not np.all(within):
        raise AssertionError(
            f"{what}: {np.size(within) - np.count_nonzero(within)} of "
            f"{np.size(within)} entries out of tolerance\nautomatic\n{automatic}\n"
            f"expected\n{expected}"
        )


def _assert_modes_agree(forward, reverse, what):
    """Assert forward and reverse agree to _MODES_AGREE of the largest entry.

    Args:
        forward: The derivative in forward mode.
        reverse: The same derivative in reverse mode.
        what: What is compared, for the failure message.
    """
    forward, reverse = np.asarray(forward), np.asarray(reverse)
    scale = max(np.max(np.abs(forward)), np.max(np.abs(reverse)))
    if not np.all(np.abs(forward - reverse) <= _MODES_AGREE * scale):
        raise AssertionError(f"{what}:\nforward\n{forward}\nreverse\n{reverse}")


def _value_derivative(function, values, mode):
    """The derivative of an elementwise function at each value, in one mode."""
    if mode is _Mode.FORWARD:
        return jax.jvp(function, (values,), (jnp.ones_like(values),))[1]
    # Each output reads only its own value, so the gradient of the sum is the
    # Jacobian's diagonal
    return jax.grad(lambda v: jnp.sum(function(v)))(values)


def _jacobian(function, point, mode):
    """The Jacobian of function at point in one mode, point's axes last."""
    jacobian = jax.jacfwd if mode is _Mode.FORWARD else jax.jacrev
    return jacobian(function)(point)


# Errors FR-010a accepts in place of a derivative: JAX raises a TypeError or a
# ValueError for a derivative it can't build, and a rule may refuse one with
# NotImplementedError
_REFUSALS = (TypeError, ValueError, NotImplementedError)


def _jacobian_or_refusal(function, point, mode):
    """_jacobian(function, point, mode), or None where it raises a _REFUSALS error."""
    try:
        return _jacobian(function, point, mode)
    except _REFUSALS:
        return None


def _central_difference(function, point, shift, step):
    """The five-point central difference of function at point along shift.

    Its error is of order step**4, where the three-point difference's is of
    order step**2, which in a metalog's tails exceeds SC-006's tolerance.

    Args:
        function: The function to difference.
        point: Where to difference it.
        shift: The step as a displacement of point.
        step: The step's length, which divides the difference.

    Returns:
        The difference quotient, with the shape of function(point).
    """
    near = function(point + shift) - function(point - shift)
    far = function(point + 2 * shift) - function(point - 2 * shift)
    return (8 * near - far) / (12 * step)


def _representable(point, step):
    """The step nearest to step that point + step represents exactly.

    A value close to a bound, such as 3 + 1.5e-5 next to 3, needs a step far
    below the bound's own rounding, which would otherwise change the step by
    more than SC-006's tolerance.
    """
    return (point + step) - point


def _spacing(point):
    """The spacing of the floats at each entry of point: the gap above its size."""
    magnitude = jnp.abs(point)
    return jnp.nextafter(magnitude, jnp.inf) - magnitude


def _value_differences(function, values, steps):
    """Central differences of an elementwise function, one step per value."""
    steps = _representable(values, steps)
    return _central_difference(function, values, steps, steps)


def _coefficient_differences(function, coefficients, step):
    """Central differences of function(coefficients), the coefficients last."""
    columns = []
    for i in range(coefficients.shape[0]):
        exact = _representable(coefficients[i], step)
        shift = jnp.zeros_like(coefficients).at[i].set(exact)
        columns.append(_central_difference(function, coefficients, shift, exact))
    return np.stack(columns, axis=-1)


def _extrapolated(differences, function, point, step):
    """Richardson's extrapolation of central differences, with its error.

    The five-point difference's error is c * step**4 plus terms of order
    step**6, so sixteen times the difference at half the step, less the one at
    the step, over fifteen, cancels its leading term. The same extrapolation
    from step / 2 and step / 4 is closer to the derivative by a factor of about
    64, so where the terms shrink as they should, the two extrapolations differ
    by about the first one's error. The moves reach twice the step, as the
    five-point difference's do.

    Next to the feasible boundary a metalog's density peaks sharply, and there
    the five-point difference of a second derivative at research R12's step
    can miss by more than SC-006's tolerance: by 1.07 times it on a nightly
    example whose density is 48.8 at its peak and 0.7 to 9 elsewhere, whose
    automatic derivatives are symmetric to 3e-15 and agree across modes to
    1.5e-14. Extrapolated from the same step, it misses by 1e-3 of the
    tolerance. Closer still, no difference at R12's step resolves the
    derivative, and the estimate says so (_resolved).

    Args:
        differences: _value_differences or _coefficient_differences.
        function: The function to difference.
        point: Where to difference it.
        step: The step differences takes, as the largest of three.

    Returns:
        np.ndarray: Two stacked: the extrapolation from step and step / 2, and
        its difference from the one from step / 2 and step / 4, its estimated
        error. Each has the shape differences returns.
    """
    quotients = [differences(function, point, step / halving) for halving in _HALVINGS]
    first, second = (
        (16 * fine - coarse) / 15 for coarse, fine in itertools.pairwise(quotients)
    )
    return np.stack([first, first - second])


def _first_order_oracle(differences, function, point, step):
    """Richardson's extrapolation from step and its half, with a bound on its error.

    The extrapolation is _extrapolated's from step and step / 2. Its error is
    estimated by the five-point difference's at step / 2, which is a
    sixteenth of the one at step, so (difference at step - difference at
    step / 2) / 15. The extrapolation removes that error's leading term, so
    where the terms shrink as they should, the estimate exceeds the
    extrapolation's error.

    At first order the extrapolation is needed where a large location a1 makes
    the coefficients' step coarse against the shape coefficients: there the
    five-point difference at research R12's step missed SC-006's tolerance by
    up to 1.41 times it (_LARGE_LOCATION). A smaller step isn't the remedy:
    the step is as small as the quantile function's rounding allows
    (_metalog_steps), and 1e-6 of the shape coefficients' size instead let
    rounding miss by up to half the tolerance in nightly examples. Nor is
    _extrapolated's error estimate, which reads the difference at step / 4:
    at first order, where SC-006's absolute tolerance is 1e-8, that
    difference's rounding alone made the estimate exceed _RESOLVED of the
    tolerance in 4 of 174 nightly examples whose oracle missed by 0.01 to 0.13
    of it. Rounding is left out of this estimate, as it is of the five-point
    difference R12 measured: the extrapolation's rounding is about that of the
    difference at step / 2, at most 0.13 of the tolerance in the same 174
    examples, none of which this estimate rejected.

    Args:
        differences: _value_differences or _coefficient_differences.
        function: The function to difference.
        point: Where to difference it.
        step: The step differences takes, as the larger of two.

    Returns:
        np.ndarray: Two stacked: the extrapolation and its estimated error,
        each of the shape differences returns.
    """
    coarse, fine = (
        np.asarray(differences(function, point, step / halving))
        for halving in _HALVINGS[:2]
    )
    return np.stack([(16 * fine - coarse) / 15, (coarse - fine) / 15])


def _compiled(derivative):
    """Compile derivative with jax.jit, raising what the library's checks find.

    The library checks feasibility with checkify, so the compiled function is
    functionalized with checkify.checkify, as in the library's own tests.
    Build it once per derivative: JAX keeps one compiled copy per function.

    Returns:
        A function with derivative's arguments and results.
    """
    checked = checkify.checkify(jax.jit(derivative))

    def run(*args):
        error, result = checked(*args)
        error.throw()
        return result

    return run


def _drop_compiled_programs():
    """Drop every function JAX compiled, which it otherwise keeps for good."""
    jax.clear_caches()
    gc.collect()


def _pointwise(derivative, values):
    """derivative(value) for each value alone, batched with jax.vmap.

    Each value's derivative is its own computation, so a NaN at one value
    can't reach another's, as it can through a Jacobian's shared reverse pass.
    """
    return jax.vmap(derivative)(values)


def _assert_edge_outcomes(derivative, nan, what):
    """Assert FR-008b's outcomes: NaN at a NaN value, and 0 everywhere else.

    Args:
        derivative: A derivative, one row per value.
        nan: Which values are NaN.
        what: What is checked, for the failure message.
    """
    derivative, nan = np.asarray(derivative), np.asarray(nan)
    if not (np.all(np.isnan(derivative[nan])) and np.all(derivative[~nan] == 0)):
        raise AssertionError(
            f"{what}: expected NaN where the value is NaN and 0 elsewhere, got\n"
            f"{derivative}\nwhere the values that are NaN are {nan}"
        )


# The library modules whose derivative rules P-D8 removes for a metalog. A rule
# is a module-level jax.custom_jvp or jax.custom_vjp of one of them; it is
# replaced by the function it wraps, and every function those modules compile
# is compiled again, before and after, so that no compiled copy keeps or loses
# the rule.
_RULE_MODULES = (base_core, metalog_module)
# The copula's package: P-D8 for a joint model removes the rules of every
# library module, and asserts that some are the copula's
_COPULA_PACKAGE = "metalog_jax.copula"
_RULE_TYPES = (jax.custom_jvp, jax.custom_vjp)


def _library_modules():
    """Every module of the library imported so far, the copula's included."""
    return tuple(
        module
        for name, module in sorted(sys.modules.items())
        if module is not None
        and (name == "metalog_jax" or name.startswith("metalog_jax."))
    )


def _derivative_rules(modules):
    """The derivative rules the modules define: (module, name, rule) for each.

    Only rules a module defines count: one it imports, such as JAX's own rule
    for logit, isn't the library's.
    """
    return [
        (module, name, value)
        for module in modules
        for name, value in vars(module).items()
        if isinstance(value, _RULE_TYPES)
        and getattr(value, "__module__", None) == module.__name__
    ]


def _compiled_functions(modules):
    """The functions of the modules compiled by jax.jit, their classes' included."""
    found = []
    for module in modules:
        for value in vars(module).values():
            members = vars(value).values() if isinstance(value, type) else ()
            for member in (value, *members):
                # A static or class method holds its function in __func__
                function = getattr(member, "__func__", member)
                if callable(getattr(function, "clear_cache", None)):
                    found.append(function)
    return found


def _clear_compiled_functions(modules):
    """Drop the compiled copies of the modules' functions, so they trace again."""
    for function in _compiled_functions(modules):
        function.clear_cache()


@contextlib.contextmanager
def _derivative_rules_removed(modules=_RULE_MODULES):
    """Evaluate the library with each derivative rule replaced by its function.

    Args:
        modules: The modules whose rules are removed.

    Yields:
        list[str]: The qualified names of the rules removed inside the
        context, as module.name. A caller asserts there is one, or it would
        compare the library with itself.
    """
    rules = _derivative_rules(modules)
    with contextlib.ExitStack() as patches:
        for module, name, rule in rules:
            patches.enter_context(mock.patch.object(module, name, rule.fun))
        if rules:
            _clear_compiled_functions(modules)
        try:
            yield [f"{module.__name__}.{name}" for module, name, _ in rules]
        finally:
            if rules:
                _clear_compiled_functions(modules)


def _in_values(function, model):
    """function(model, values) as a function of the values."""
    return lambda values: function(model, values)


def _in_coefficients(function, model, values):
    """function(model, values) as a function of the model's coefficients."""
    return lambda a: function(model.replace(a=a), values)


# What each of a pair of first derivatives is taken in, for failure messages
_FIRST_DERIVATIVES = ("in the values", "in the coefficients")


def _first_derivatives(function, mode, model, values):
    """The derivatives of function in the values and in the coefficients.

    Args:
        function: The function, called as function(model, values).
        mode: The _Mode to take them in.
        model: The model whose coefficients are differentiated.
        values: The values.

    Returns:
        tuple: One derivative per value, and a Jacobian with one row per value.
    """
    return (
        _value_derivative(_in_values(function, model), values, mode),
        _jacobian(_in_coefficients(function, model, values), model.a, mode),
    )


def _resolved(extrapolated, tolerance, what):
    """The oracle of an extrapolated pair, where it can decide SC-006's match.

    Where the oracle's estimated error exceeds _RESOLVED of the tolerance at
    any entry, the differences at research R12's step can't decide the
    comparison, and the example is rejected with hypothesis.assume, after an
    event that names what can't be resolved. That happens next to the
    feasible boundary: in a scan of three-quantile metalogs towards it, the
    five-point difference of a second derivative and its extrapolation both
    missed by up to 2e4 times the tolerance where the moves the differences
    make were still feasible. It would happen too at a value so close to a
    bound that the moves in it cross the bound (_metalog_steps). The estimate
    doesn't read the automatic derivative.

    Args:
        extrapolated: The oracle and its estimated error, stacked, from
            _extrapolated or _first_order_oracle.
        tolerance: SC-006's _Tolerance for the derivative's order.
        what: What the oracle is of, for the event.

    Returns:
        np.ndarray: The oracle.
    """
    oracle, error = np.asarray(extrapolated)
    allowed = tolerance.relative * np.abs(oracle) + tolerance.absolute
    # Written so that a NaN isn't rejected: _assert_matches fails it
    unresolved = bool(np.any(np.abs(error) > _RESOLVED * allowed))
    if unresolved:
        event(f"rejected, the oracle can't resolve {what}")
    assume(not unresolved)
    return oracle


def _first_differences(function, model, values, steps):
    """Central differences in the shapes _first_derivatives returns.

    Each is _first_order_oracle's extrapolation, and an example where one
    can't decide SC-006's first-order match is rejected (_resolved).

    Args:
        function: The function, called as function(model, values).
        model: The model whose coefficients are differenced.
        values: The values.
        steps: The first-order _Steps for the model and values.

    Returns:
        tuple: The differences in the values and in the coefficients.
    """
    in_values = _first_order_oracle(
        _value_differences, _in_values(function, model), values, steps.values
    )
    in_coefficients = _first_order_oracle(
        _coefficient_differences,
        _in_coefficients(function, model, values),
        model.a,
        steps.coefficients,
    )
    return tuple(
        _resolved(pair, _FIRST_ORDER, f"a first derivative {of}")
        for pair, of in zip(
            (in_values, in_coefficients), _FIRST_DERIVATIVES, strict=True
        )
    )


def _eager_first_derivatives(function):
    """_first_derivatives of function in each mode, evaluated without jax.jit.

    Returns:
        dict: For each _Mode, a function of (model, values) that returns the
        pair _first_derivatives returns.
    """
    return {
        mode: functools.partial(_first_derivatives, function, mode) for mode in _Mode
    }


def _assert_first_derivatives_match(
    name, function, model, values, steps, *, derivatives=None
):
    """Assert P-D2 for one function: both modes, in the values and coefficients.

    Args:
        name: The function's name, for failure messages.
        function: The function, called as function(model, values).
        model: The model whose coefficients are differentiated.
        values: The values, inside SC-006's region.
        steps: The first-order _Steps for the model and values.
        derivatives: The first derivatives to check, as _eager_first_derivatives
            returns them; by default, those.
    """
    derivatives = derivatives or _eager_first_derivatives(function)
    differences = _first_differences(function, model, values, steps)
    automatic = {}
    for mode in _Mode:
        automatic[mode] = derivatives[mode](model, values)
        for of, derivative, difference in zip(
            _FIRST_DERIVATIVES, automatic[mode], differences, strict=True
        ):
            what = f"{name}, {mode.value} mode, {of}"
            _assert_matches(derivative, difference, _FIRST_ORDER, what)
    for forward, reverse in zip(
        automatic[_Mode.FORWARD], automatic[_Mode.REVERSE], strict=True
    ):
        _assert_modes_agree(forward, reverse, f"{name}, forward and reverse")


def _assert_resolved_match(automatic, extrapolated, what):
    """Assert SC-006's second-order match where the oracle resolves the derivative.

    An example where it doesn't is rejected (_resolved).

    Args:
        automatic: The automatic second derivative.
        extrapolated: _extrapolated's pair, the oracle and its
            estimated error, each of automatic's shape.
        what: What is compared, for the event and the failure message.
    """
    oracle = _resolved(extrapolated, _SECOND_ORDER, what)
    _assert_matches(automatic, oracle, _SECOND_ORDER, what)


def _assert_second_derivatives_match(
    name, function, model, values, steps, *, inner, compiled
):
    """Assert P-D3 for one function, as forward over the inner mode.

    The automatic second derivatives are evaluated without jax.jit. The oracle
    is extrapolated central differences (_extrapolated) of the
    compiled first derivatives, so a caller checks those first (P-D2):
    otherwise a derivative wrong at both orders would agree with itself. The
    differences evaluate them twelve times for the values and twelve times per
    coefficient twice over, so they are compiled once, as a user compiles
    first derivatives (P-D12), rather than run one operation at a time. An
    example whose oracle can't resolve a second derivative is rejected
    (_assert_resolved_match).

    Args:
        name: The function's name, for failure messages.
        function: The function, called as function(model, values).
        model: The model whose coefficients are differentiated.
        values: The values, inside SC-006's region.
        steps: The second-order _Steps for the model and values.
        inner: The _Mode of the first derivatives.
        compiled: _first_derivatives of function in the inner mode, under
            _compiled.
    """
    a = model.a
    what = f"{name}, forward over {inner.value}"

    def in_values(m, v):
        return _value_derivative(_in_values(function, m), v, inner)

    def in_coefficients(coefficients):
        of_coefficients = _in_coefficients(function, model, values)
        return _jacobian(of_coefficients, coefficients, inner)

    # compiled returns the pair (in the values, in the coefficients)
    def compiled_in_values(v):
        return compiled(model, v)[0]

    def compiled_in_coefficients(coefficients):
        return compiled(model.replace(a=coefficients), values)[1]

    def compiled_mixed(coefficients):
        return compiled(model.replace(a=coefficients), values)[0]

    _assert_resolved_match(
        _value_derivative(_in_values(in_values, model), values, _Mode.FORWARD),
        _extrapolated(_value_differences, compiled_in_values, values, steps.values),
        f"{what}, twice in the values",
    )
    _assert_resolved_match(
        jax.jacfwd(in_coefficients)(a),
        _extrapolated(
            _coefficient_differences, compiled_in_coefficients, a, steps.coefficients
        ),
        f"{what}, twice in the coefficients",
    )
    _assert_resolved_match(
        jax.jacfwd(_in_coefficients(in_values, model, values))(a),
        _extrapolated(_coefficient_differences, compiled_mixed, a, steps.coefficients),
        f"{what}, in the values then the coefficients",
    )


# --- A single metalog -------------------------------------------------------

# The metalog's functions of FR-008, each called as function(model, values)
_METALOG_FUNCTIONS = {
    "cdf": lambda m, x: m.cdf(x),
    "sf": lambda m, x: m.sf(x),
    "logsf": lambda m, x: m.logsf(x),
    "density": lambda m, x: m.d(x),
}

# The functions FR-008b gives zero outcomes: those constant at an edge point
_CONSTANT_AT_EDGES = ("cdf", "sf")
# How far outside the support an edge value lies
_DISTANCES = st.floats(1e-3, 1e3)

# Seven terms, the fewest for which the two term orders span different
# functions; one count bounds compilation
_NUM_TERMS = 7
# One number of values, so each derivative compiles once per model type
_NUM_VALUES = 8
# The values' probabilities are kept in [0.002, 0.998], so their cumulative
# probabilities stay in SC-006's [0.001, 0.999] after rounding
_LOWEST_PROBABILITY = 0.002
_HIGHEST_PROBABILITY = 0.998
# A move away from a fit shifts each coefficient by up to this fraction of the
# metalog's spread (_spread)
_LARGEST_MOVE = 0.05
# The central differences move one coefficient at a time by up to twice the
# second-order step, so a model is drawn only if those moves keep it feasible
_DIFFERENCE_REACH = 2 * _SECOND_ORDER_STEP
# SC-006's absolute tolerances suit derivatives of order 1. A metalog of
# smaller spread, its shape coefficients all below this, has derivatives of
# order 1 / spread squared and beyond, where the central differences' own
# error at an entry that is 0 exceeds them, so it isn't drawn.
_SMALLEST_SPREAD = 0.1


@st.composite
def _fitted_metalogs(draw):
    """A Feasible fit of any boundedness type, in either term order."""
    boundedness = draw(st.sampled_from(strategies.BOUNDEDNESS))
    data, params = draw(
        strategies.fit_inputs(boundedness, MetalogFitMethod.Feasible, _NUM_TERMS)
    )
    term_order = draw(st.sampled_from(strategies.TERM_ORDERS))
    return fit(data, params.replace(term_order=term_order))


@st.composite
def _three_quantile_metalogs(draw):
    """A metalog of a feasible three-quantile triplet, of any boundedness type."""
    triplet, params = draw(strategies.spt_triplets(feasible=True))
    return fit_spt_metalog(jnp.asarray(triplet), params, precomputed_quantiles=True)


def _spread(m):
    """The size of the metalog's shape coefficients, all but the location a1."""
    return float(jnp.max(jnp.abs(m.a[1:])))


def _size(m):
    """The size of the metalog's coefficients, the location a1 included."""
    return float(jnp.max(jnp.abs(m.a)))


def _metalogs():
    """A three-quantile metalog or a fitted one (shrinking prefers the first).

    Either has a spread of at least _SMALLEST_SPREAD.
    """
    models = st.one_of(_three_quantile_metalogs(), _fitted_metalogs())
    return models.filter(lambda m: _spread(m) >= _SMALLEST_SPREAD)


def _is_feasible(m, a):
    """Whether the certificate passes coefficients a in m's term order."""
    engine = get_engine(a.shape[0], m.term_order)
    return bool(check_feasibility(engine, jnp.asarray(a)).feasible)


def _differences_stay_feasible(m):
    """Whether every move the central differences make keeps m feasible.

    They move one coefficient at a time, and the feasible coefficient vectors
    are convex, so the farthest move each way along each coefficient suffices.
    The location a1 doesn't change feasibility.
    """
    reach = _DIFFERENCE_REACH * _size(m)
    return all(
        _is_feasible(m, m.a.at[i].add(sign * reach))
        for i in range(1, m.a.shape[0])
        for sign in (-1, 1)
    )


@st.composite
def _moved_metalogs(draw):
    """A metalog from _metalogs(), or one moved away from it to a feasible vector.

    FR-008a promises the derivatives at every feasible coefficient vector, not
    only at fits, so that an optimiser can move the coefficients.
    """
    m = draw(_metalogs())
    if draw(st.booleans()):
        k = m.a.shape[0]
        shifts = draw(st.lists(st.floats(-1, 1), min_size=k, max_size=k))
        m = m.replace(a=m.a + _LARGEST_MOVE * _spread(m) * jnp.asarray(shifts))
    assume(_is_feasible(m, m.a) and _differences_stay_feasible(m))
    return m


# A three-quantile metalog next to the feasible boundary, drawn by the nightly
# profile: its density is 48.8 at a probability of 0.09 and 0.7 to 9 at the
# values below. The five-point difference of its density's second derivative in
# the coefficients missed SC-006's tolerance there, where the extrapolated one
# meets it (_extrapolated).
_NEAR_THE_BOUNDARY = SPTMetalog(
    metalog_params=SPTMetalogParameters(
        boundedness=MetalogBoundedness.UNBOUNDED,
        alpha=0.01,
        lower_bound=0.0,
        upper_bound=0.0,
    ),
    a=jnp.asarray([1.07479461, 0.08160832, 0.13332929]),
)
_NEAR_THE_BOUNDARY_Y = jnp.asarray([0.1, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875])
# The probabilities at which the nightly profile drew the next two metalogs, and
# the ci profile _SPREAD_ON_THE_LOGIT_SCALE
_NIGHTLY_Y = jnp.asarray([0.001, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875])
# A three-quantile metalog drawn by the nightly profile whose first value lies
# 4.1e-14 above its lower bound of 1, where the density is 9.1e9: research R12's
# first-order step in that value, 1e-6 / density, is 1.1e-16, below half the
# spacing of the floats there, 2.2e-16, so it rounded to 0 and the difference
# was NaN. _metalog_steps takes 4 spacings there.
_NEXT_TO_A_BOUND = SPTMetalog(
    metalog_params=SPTMetalogParameters(
        boundedness=MetalogBoundedness.STRICTLY_LOWER_BOUND,
        alpha=0.37,
        lower_bound=1.0,
        upper_bound=0.0,
    ),
    a=jnp.asarray([2.21672471, 3.757867, -3.13239469]),
)
# A three-quantile metalog drawn by the nightly profile whose location a1 is 276
# times its largest shape coefficient. The coefficients' step, 1e-6 of a1, is
# coarse against the shape coefficients, and close to the feasible boundary the
# five-point difference of cdf, sf and the density in the coefficients missed
# SC-006's tolerance by up to 1.41 times it. Extrapolated from the same step, it
# misses by 8.3e-3 of it.
_LARGE_LOCATION = SPTMetalog(
    metalog_params=SPTMetalogParameters(
        boundedness=MetalogBoundedness.UNBOUNDED,
        alpha=0.01,
        lower_bound=0.0,
        upper_bound=0.0,
    ),
    a=jnp.asarray([49.09972614, 0.10881109, 0.17777239]),
)
# A three-quantile metalog drawn by the nightly profile whose last value lies
# 8.7e-10 below its upper bound of 8. Research R12's first-order step in that
# bound, 1e-6 of the distance, is 8.7e-16, below half the spacing of the floats
# at the bound, 1.8e-15, so it rounded to 0 and P-D13's difference was NaN.
# _bound_steps takes two spacings there.
_NEXT_TO_THE_UPPER_BOUND = SPTMetalog(
    metalog_params=SPTMetalogParameters(
        boundedness=MetalogBoundedness.STRICTLY_UPPER_BOUND,
        alpha=0.36,
        lower_bound=0.0,
        upper_bound=8.0,
    ),
    a=jnp.asarray([3.54414876, 3.4760595, 5.65916444]),
)
_NEXT_TO_THE_UPPER_BOUND_Y = jnp.asarray(
    [0.001, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.947]
)
# A three-quantile metalog drawn by the nightly profile whose quantile at 0.933
# is its upper bound of 1: the value's distance to the bound is below half the
# spacing of the floats there, so it rounds onto the bound, outside SC-006's
# region. There logsf's derivative in the value is FR-008b's 0 and its
# difference NaN. _interior_values rejects it.
_ON_THE_UPPER_BOUND = SPTMetalog(
    metalog_params=SPTMetalogParameters(
        boundedness=MetalogBoundedness.STRICTLY_UPPER_BOUND,
        alpha=0.45,
        lower_bound=0.0,
        upper_bound=1.0,
    ),
    a=jnp.asarray([1.91664434, 9.96657731, 8.30770589]),
)
_ON_THE_UPPER_BOUND_Y = jnp.asarray(
    [0.001, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.933]
)


# A seven-term BOUNDED metalog drawn by the ci profile whose spread, 36.5, is on
# the logit scale. Moving its location a1 by the spread put every value of the
# second model of P-D12's batch on its upper bound, where the density's
# derivatives are NaN or 1e27; _another_of_its_kind keeps them inside.
_SPREAD_ON_THE_LOGIT_SCALE = Metalog(
    metalog_params=MetalogParameters(
        boundedness=MetalogBoundedness.BOUNDED,
        method=MetalogFitMethod.Feasible,
        lower_bound=-2.5357524106803657,
        upper_bound=2.1399121289278495,
        num_terms=_NUM_TERMS,
        term_order=TermOrder.KEELIN_2016,
    ),
    a=jnp.asarray(
        [
            0.18702663,
            -2.85728869,
            -0.22668699,
            13.88075011,
            1.70415528,
            12.15487042,
            -36.47600585,
        ]
    ),
)


def _interior_values(m, y):
    """Values strictly inside the support, at probabilities y squeezed inward.

    A quantile whose distance to a bound is below half the spacing of the
    floats there rounds onto the bound, outside SC-006's region
    (_ON_THE_UPPER_BOUND), so an example with a value that isn't strictly
    inside the support is rejected with hypothesis.assume, after an event that
    says so.
    """
    x = m.ppf(jnp.clip(y, _LOWEST_PROBABILITY, _HIGHEST_PROBABILITY))
    inside = jnp.ones_like(x, dtype=bool)
    if strategies.uses_lower(m.boundedness):
        inside &= x > m.lower_bound
    if strategies.uses_upper(m.boundedness):
        inside &= x < m.upper_bound
    strictly_inside = bool(jnp.all(inside))
    if not strictly_inside:
        event("rejected, a value isn't strictly inside the support")
    assume(strictly_inside)
    return x


def _metalog_steps(m, x, size):
    """Central-difference steps of the given size in the metalog's own scales.

    In a value, the scale is 1 / density, the distance over which the cdf
    changes by one. In the coefficients, it is the coefficients' size, the
    largest of them in absolute value, as in the monotonicity check: rounding
    in the quantile function is of that size times the machine epsilon, so a
    smaller step would difference rounding.

    A value's step is at least _HALVINGS[-1] spacings of the floats at the
    value, so that each step the oracles take moves it. Next to a bound,
    size / density can be below half a spacing, which _representable would
    round to 0 (_NEXT_TO_A_BOUND), and a step of a few spacings is still small
    against the value's distance to the bound, the scale on which the
    function changes there; the oracle's error estimate checks that it is.

    Args:
        m: The metalog.
        x: The values.
        size: The step in those scales, _FIRST_ORDER_STEP or _SECOND_ORDER_STEP.

    Returns:
        _Steps: The steps for the values x.
    """
    finest = _HALVINGS[-1] * _spacing(x)
    return _Steps(
        values=jnp.maximum(size / m.d(x), finest), coefficients=size * _size(m)
    )


def _edge_values(m, distance):
    """FR-008b's edge values for m: infinite, NaN, and on and beyond each bound.

    An unbounded metalog has no bound, so only infinite values and NaN.
    """
    values = [-jnp.inf, jnp.inf, jnp.nan]
    if strategies.uses_lower(m.boundedness):
        values += [m.lower_bound, m.lower_bound - distance]
    if strategies.uses_upper(m.boundedness):
        values += [m.upper_bound, m.upper_bound + distance]
    return jnp.asarray(values, dtype=jnp.float64)


def _pointwise_derivatives(function, m, x, mode):
    """The derivatives of function at each value of x alone, in one mode.

    Returns:
        dict: "in the value", one per value, and "in the coefficients", one row
        per value.
    """
    return {
        "in the value": _pointwise(
            lambda v: _value_derivative(_in_values(function, m), v, mode), x
        ),
        "in the coefficients": _pointwise(
            lambda v: _jacobian(_in_coefficients(function, m, v), m.a, mode),
            x,
        ),
    }


# The first derivatives of each function and mode under jax.jit, built once
_COMPILED_FIRST_DERIVATIVES = {
    (name, mode): _compiled(functools.partial(_first_derivatives, function, mode))
    for name, function in _METALOG_FUNCTIONS.items()
    for mode in _Mode
}
# The same for a batch of models, each with its own values, built once
_COMPILED_FIRST_DERIVATIVES_OF_A_BATCH = {
    (name, mode): _compiled(
        jax.vmap(functools.partial(_first_derivatives, function, mode))
    )
    for name, function in _METALOG_FUNCTIONS.items()
    for mode in _Mode
}
# The functions whose compiled derivative for one value, or one model, has the
# same bits alone as in a batch (FR-008c, FR-045): those that read only the
# cdf's logit, whose derivative rule is written to round the same way in both.
# The density also runs pdf's own arithmetic, which JAX differentiates and XLA
# compiles differently for one value and for a batch. Its derivative alone
# differs from its row of a batch in the last digits (2e-12 of its size at
# most, measured), as the derivative of pdf itself does with no cdf in it, and
# as it did before the derivative rule. So the density is compared at SC-006's
# first-order tolerance, the outcome research R17 gives for this case.
_IDENTICAL_IN_A_BATCH = ("cdf", "sf", "logsf")


def _assert_same_in_a_batch(name, alone, batch, i, what):
    """Assert first derivatives alone are row i of a batch's (FR-008c, FR-045).

    Args:
        name: The function's name; see _IDENTICAL_IN_A_BATCH.
        alone: The pair _first_derivatives gives for one value, or one model.
        batch: The pair it gives for the batch.
        i: The row of the batch that alone belongs to.
        what: What is compared, for the failure message.
    """
    for of, own, in_batch in zip(_FIRST_DERIVATIVES, alone, batch, strict=True):
        if name in _IDENTICAL_IN_A_BATCH:
            np.testing.assert_array_equal(own, in_batch[i], err_msg=f"{what}, {of}")
        else:
            _assert_matches(own, in_batch[i], _FIRST_ORDER, f"{what}, {of}")


# _another_of_its_kind moves the location a1 of a metalog with a bound by this
# much. There a1 lives on the scale of log(x - lower), -log(upper - x) or
# log((x - lower) / (upper - x)), so the move changes a value's distance to a
# bound by a factor of e^0.25, about 1.28, at most.
_LOG_SCALE_MOVE = 0.25
# The direction of that move for each boundedness type with a bound: away from a
# strict bound, which takes every value away from it. A BOUNDED metalog's values
# move towards its upper bound, by less than its bounds move apart.
_LOG_SCALE_DIRECTION = {
    MetalogBoundedness.STRICTLY_LOWER_BOUND: 1,
    MetalogBoundedness.STRICTLY_UPPER_BOUND: -1,
    MetalogBoundedness.BOUNDED: 1,
}


def _another_of_its_kind(m):
    """A second metalog of m's type, to stack with m into a batch of models.

    Its location a1 moves, which leaves the shape of the quantile function
    alone, so it is feasible too, and its bounds move outwards, so the
    coefficients and both bounds differ from m's. Its values stay strictly
    inside its support, each farther from a bound than m's is.

    An unbounded metalog's a1 is in the values' units and moves by m's spread.
    Otherwise a1 lives on a log scale, where a move of the spread could take
    every value onto a bound: a spread of 36 on the logit scale gives 1 - 1e-16
    of the way to the upper bound. There a1 moves by _LOG_SCALE_MOVE, in
    _LOG_SCALE_DIRECTION. Each bound the type uses moves outwards by half its
    distance to m's median, which widens a BOUNDED metalog's support by half,
    more than e^_LOG_SCALE_MOVE makes up for, and a bound it doesn't use moves
    by the spread.
    """
    spread = _spread(m)
    params = m.metalog_params
    median = float(m.ppf(jnp.asarray(0.5)))
    if m.boundedness is MetalogBoundedness.UNBOUNDED:
        location_move = spread
    else:
        location_move = _LOG_SCALE_MOVE * _LOG_SCALE_DIRECTION[m.boundedness]
    lower_move = spread
    if strategies.uses_lower(m.boundedness):
        lower_move = (median - params.lower_bound) / 2
    upper_move = spread
    if strategies.uses_upper(m.boundedness):
        upper_move = (params.upper_bound - median) / 2
    moved = params.replace(
        lower_bound=params.lower_bound - lower_move,
        upper_bound=params.upper_bound + upper_move,
    )
    return m.replace(a=m.a.at[0].add(location_move), metalog_params=moved)


# The bounds a metalog's parameters hold, and whether a boundedness type uses each
_BOUNDS = (
    ("lower_bound", strategies.uses_lower),
    ("upper_bound", strategies.uses_upper),
)


def _with_bound(m, field, value):
    """The metalog m with the bound named field set to value."""
    return m.replace(metalog_params=m.metalog_params.replace(**{field: value}))


def _bound_steps(m, x, field, size):
    """Central-difference steps for a bound: size times its distance to each value.

    A value's transform to the unbounded scale changes with the bound on the
    scale of that distance, as log(x - lower) does, and the distances of the
    values can differ by many orders of magnitude.

    A step is at least _HALVINGS[1] spacings of the floats at the bound: for a
    value next to the bound, size times the distance can be below half a
    spacing, which _representable would round to 0 (_NEXT_TO_THE_UPPER_BOUND).
    P-D13 differences at the step and at its half (_first_order_oracle), so
    this is enough for every move to change the bound; there it is 3.6e-15
    against the value's distance of 8.7e-10. For a value within a few spacings
    of the bound, the step isn't small against the distance, or its moves
    cross the bound, and the oracle's error estimate says so (_resolved).

    Returns:
        jax.Array: One step per value.
    """
    bound = getattr(m.metalog_params, field)
    return jnp.maximum(size * jnp.abs(x - bound), _HALVINGS[1] * _spacing(bound))


def _bound_differences(function, bound, steps):
    """Central differences of an elementwise function(bound), one step per value.

    The bound is shared by every value, so each value's difference takes its
    own evaluations.

    Returns:
        np.ndarray: One difference per value.
    """
    exact = _representable(bound, steps)
    return np.array(
        [
            _central_difference(function, bound, step, step)[i]
            for i, step in enumerate(exact)
        ]
    )


def _probabilities():
    """Probabilities for _interior_values, one number of them for every draw."""
    return strategies.probabilities(_NUM_VALUES)


# The draws whose derivatives P-D8 compares: the first few of the HDR
# generator's default stream, so they are the same on every call
_DRAWS = MetalogRandomVariableParameters(
    prng_params=HDRPRNGParameters(), size=_NUM_VALUES
)


def _sample_derivatives(m):
    """The derivative of m's samples in its coefficients, in each mode.

    Returns:
        dict: A Jacobian with one row per draw, for each _Mode.
    """

    def samples(a):
        return m.replace(a=a).rvs(_DRAWS)

    return {mode: _jacobian(samples, m.a, mode) for mode in _Mode}


# A fixed three-quantile metalog, for the test of P-D8's own tool: its 10th, 50th
# and 90th percentiles
_TRIPLET = (1.0, 1.6, 2.8)
_TRIPLET_PARAMS = SPTMetalogParameters(
    boundedness=MetalogBoundedness.UNBOUNDED,
    alpha=0.1,
    lower_bound=0.0,
    upper_bound=0.0,
)


class MetalogDerivativePropertiesTest(parameterized.TestCase):
    """Derivatives of a metalog's cdf, sf, logsf and density at a value."""

    @classmethod
    def tearDownClass(cls):
        """Drop the class's compiled functions, 2 GB of them, before the next."""
        super().tearDownClass()
        _drop_compiled_programs()

    @given(m=_metalogs(), y=_probabilities())
    def test_derivative_of_cdf_in_the_value_is_the_density(self, m, y):
        """P-D1: d cdf/dx is the density, in both modes (FR-007; SC-006)."""
        x = _interior_values(m, y)
        density = m.d(x)
        for mode in _Mode:
            _assert_matches(
                _value_derivative(m.cdf, x, mode),
                density,
                _DENSITY_IDENTITY,
                f"d cdf/dx in {mode.value} mode against the density",
            )

    @FEW
    @given(m=_moved_metalogs(), y=_probabilities())
    @example(m=_NEXT_TO_A_BOUND, y=_NIGHTLY_Y)
    @example(m=_LARGE_LOCATION, y=_NIGHTLY_Y)
    @example(m=_ON_THE_UPPER_BOUND, y=_ON_THE_UPPER_BOUND_Y)
    def test_first_derivatives_match_differences(self, m, y):
        """P-D2: first derivatives match central differences; the modes agree.

        In the value and in the coefficients, at fits and at coefficients moved
        away from one (FR-007 to FR-009). The differences are extrapolated, and
        an example they can't resolve is rejected (_first_differences).
        """
        x = _interior_values(m, y)
        steps = _metalog_steps(m, x, _FIRST_ORDER_STEP)
        for name, function in _METALOG_FUNCTIONS.items():
            _assert_first_derivatives_match(name, function, m, x, steps)

    @FEW
    @given(m=_moved_metalogs(), y=_probabilities())
    @example(m=_NEAR_THE_BOUNDARY, y=_NEAR_THE_BOUNDARY_Y)
    def test_second_derivatives_match_differences(self, m, y):
        """P-D3: second derivatives, mixed included, match central differences.

        Forward over forward and forward over reverse (FR-009a), evaluated
        without jax.jit. The oracle differences the first derivatives compiled
        with jax.jit, so they are checked first (P-D2), as are the ones
        evaluated without it. An example next to the feasible boundary, where
        the oracle can't resolve a second derivative at research R12's step,
        is rejected (_assert_resolved_match).
        """
        x = _interior_values(m, y)
        first = _metalog_steps(m, x, _FIRST_ORDER_STEP)
        second = _metalog_steps(m, x, _SECOND_ORDER_STEP)
        for name, function in _METALOG_FUNCTIONS.items():
            compiled = {mode: _COMPILED_FIRST_DERIVATIVES[name, mode] for mode in _Mode}
            _assert_first_derivatives_match(name, function, m, x, first)
            _assert_first_derivatives_match(
                f"compiled {name}", function, m, x, first, derivatives=compiled
            )
            for inner in _Mode:
                _assert_second_derivatives_match(
                    name, function, m, x, second, inner=inner, compiled=compiled[inner]
                )

    @FEW
    @given(m=_moved_metalogs(), y=_probabilities())
    @example(m=_SPREAD_ON_THE_LOGIT_SCALE, y=_NIGHTLY_Y)
    def test_compiled_derivatives_are_right_alone_and_in_a_batch(self, m, y):
        """P-D12: derivatives hold under jax.jit, alone as in a batch (FR-008c).

        Compiled first derivatives match central differences. Each value's
        derivative alone is its row of the batch's, and in a batch of two
        models under jax.vmap, each with its own values, each model's
        derivative is the one it has alone: with the same bits for cdf, sf and
        logsf, and within SC-006's tolerance for the density (FR-045; see
        _IDENTICAL_IN_A_BATCH).
        """
        x = _interior_values(m, y)
        steps = _metalog_steps(m, x, _FIRST_ORDER_STEP)
        other = _another_of_its_kind(m)
        x_other = _interior_values(other, y)
        models = jax.tree.map(lambda *leaves: jnp.stack(leaves), m, other)
        values = jnp.stack([x, x_other])
        for name, function in _METALOG_FUNCTIONS.items():
            differences = _first_differences(function, m, x, steps)
            for mode in _Mode:
                compiled = _COMPILED_FIRST_DERIVATIVES[name, mode]
                batch = compiled(m, x)
                what = f"compiled {name}, {mode.value} mode"
                for of, derivative, difference in zip(
                    _FIRST_DERIVATIVES, batch, differences, strict=True
                ):
                    _assert_matches(
                        derivative, difference, _FIRST_ORDER, f"{what}, {of}"
                    )
                for i, value in enumerate(x):
                    alone = compiled(m, value)
                    _assert_same_in_a_batch(name, alone, batch, i, f"{what}, value {i}")
                of_models = _COMPILED_FIRST_DERIVATIVES_OF_A_BATCH[name, mode]
                both = of_models(models, values)
                for i, own in enumerate((batch, compiled(other, x_other))):
                    _assert_same_in_a_batch(name, own, both, i, f"{what}, model {i}")

    @FEW
    @given(m=_metalogs(), y=_probabilities())
    @example(m=_NEXT_TO_THE_UPPER_BOUND, y=_NEXT_TO_THE_UPPER_BOUND_Y)
    def test_bound_derivatives_are_right_or_raise(self, m, y):
        """P-D13: a derivative in a bound is right or raises (FR-010a).

        Each bound the boundedness type uses, each function, both modes: a
        derivative JAX returns matches central differences, so it is never 0
        where they aren't. The differences are extrapolated, and an example
        they can't resolve, such as one with a value a few spacings from a
        bound, is rejected (_resolved).
        """
        x = _interior_values(m, y)
        for field, uses in _BOUNDS:
            if not uses(m.boundedness):
                continue
            bound = jnp.asarray(getattr(m.metalog_params, field), dtype=jnp.float64)
            steps = _bound_steps(m, x, field, _FIRST_ORDER_STEP)
            for name, function in _METALOG_FUNCTIONS.items():

                def in_bound(b, function=function, field=field):
                    return function(_with_bound(m, field, b), x)

                difference = _resolved(
                    _first_order_oracle(_bound_differences, in_bound, bound, steps),
                    _FIRST_ORDER,
                    f"a first derivative in the {field}",
                )
                for mode in _Mode:
                    derivative = _jacobian_or_refusal(in_bound, bound, mode)
                    if derivative is not None:
                        what = f"{name} in its {field}, {mode.value} mode"
                        _assert_matches(derivative, difference, _FIRST_ORDER, what)

    @FEW
    @given(m=_metalogs(), y=_probabilities(), distance=_DISTANCES)
    def test_values_are_those_without_the_derivative_rule(self, m, y, distance):
        """P-D8: values are identical with the derivative rule removed (FR-010).

        Inside the support and at the edge values of FR-008b alike. The
        derivatives of samples in the coefficients, which the rule isn't meant
        to touch, are identical too, in both modes.
        """
        x = jnp.concatenate([_interior_values(m, y), _edge_values(m, distance)])
        expected = {name: f(m, x) for name, f in _METALOG_FUNCTIONS.items()}
        expected_of_samples = _sample_derivatives(m)
        with _derivative_rules_removed() as removed:
            without = {name: f(m, x) for name, f in _METALOG_FUNCTIONS.items()}
            without_of_samples = _sample_derivatives(m)
        self.assertNotEmpty(removed, "no derivative rule was found to remove")
        for name, values in expected.items():
            np.testing.assert_array_equal(values, without[name], err_msg=name)
        for mode, derivative in expected_of_samples.items():
            np.testing.assert_array_equal(
                derivative,
                without_of_samples[mode],
                err_msg=f"samples in the coefficients, {mode.value} mode",
            )

    def test_cdf_has_no_derivative_with_its_rule_removed(self):
        """Removing the rule, as P-D8 does, removes the derivative of cdf.

        The derivative in the value is the density with the rule and exactly 0
        without it, as it was before the rule, so P-D8 compares the library with
        and without its rule and not with itself.
        """
        m = fit_spt_metalog(
            jnp.asarray(_TRIPLET), _TRIPLET_PARAMS, precomputed_quantiles=True
        )
        x = m.ppf(jnp.asarray(0.5))
        with _derivative_rules_removed():
            without = jax.grad(m.cdf)(x)
        self.assertEqual(float(without), 0.0)
        self.assertGreater(float(jax.grad(m.cdf)(x)), 0.0)

    @given(m=_metalogs(), distance=_DISTANCES)
    def test_edge_points_have_their_outcomes(self, m, distance):
        """P-D9: at FR-008b's edge points cdf and sf have the outcomes it gives.

        Outside the support, on a bound and at an infinite value, for an
        unbounded metalog too, their derivatives in the value and in the
        coefficients are 0; at a NaN value they are NaN. The derivatives of
        logsf and of the density there aren't promised, but asking for them
        doesn't raise. Each in both modes, each value alone (FR-008b).
        """
        x = _edge_values(m, distance)
        nan = jnp.isnan(x)
        for name, function in _METALOG_FUNCTIONS.items():
            for mode in _Mode:
                derivatives = _pointwise_derivatives(function, m, x, mode)
                if name not in _CONSTANT_AT_EDGES:
                    continue
                for of, derivative in derivatives.items():
                    _assert_edge_outcomes(
                        derivative, nan, f"{name}, {mode.value} mode, {of}"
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
    """Every family and dimension, as a joint model and as a scenario of one.

    A joint model of two variables takes Keelin's term order and one of four
    the Metalog 2.0 order, and a scenario the other way round, so each family
    and dimension has both. Each half of the list has both families, both
    dimensions and both orders among its joint models, and among its scenarios
    (FR-047a). The dependence cases are rotated from shape to shape, so that
    the simplest examples of any three consecutive shapes cover all three.
    """
    beta, student_t = CopulaFamily.EMPIRICAL_BETA, CopulaFamily.STUDENT_T
    keelin, metalog_2 = TermOrder.KEELIN_2016, TermOrder.METALOG_2
    kinds = [
        (beta, 2, keelin, False),
        (student_t, 4, metalog_2, False),
        (beta, 4, keelin, True),
        (student_t, 2, metalog_2, True),
        (beta, 4, metalog_2, False),
        (student_t, 2, keelin, False),
        (beta, 2, metalog_2, True),
        (student_t, 4, keelin, True),
    ]
    cases = strategies.DEPENDENCE
    shapes = []
    for i, kind in enumerate(kinds):
        first = i % len(cases)
        shapes.append(_JointShape(*kind, dependence=cases[first:] + cases[:first]))
    return tuple(shapes)


_JOINT_SHAPES = _joint_shapes()
# A property of joint models and scenarios alike takes one half or the other: a
# shape costs up to six minutes, most of it compiling, whatever its examples
_FIRST_HALF, _SECOND_HALF = _JOINT_SHAPES[:4], _JOINT_SHAPES[4:]
_JOINT = tuple(shape for shape in _JOINT_SHAPES if not shape.scenario)
_SCENARIOS = tuple(shape for shape in _JOINT_SHAPES if shape.scenario)
_STUDENT_T_FOUR, _STUDENT_T_TWO = (
    shape for shape in _JOINT if shape.family is CopulaFamily.STUDENT_T
)
# The shapes of P-D10: the empirical beta joint models, whose cdf has a reverse
# mode, and a scenario of each family
_WITH_REVERSE_CDF = tuple(
    shape
    for shape in _JOINT_SHAPES
    if (shape in _JOINT and shape.family is CopulaFamily.EMPIRICAL_BETA)
    or (shape in _SCENARIOS and shape in _FIRST_HALF)
)


def _each(shapes):
    """The shapes as absl's named parameters: one test each."""
    return parameterized.named_parameters(*((f"_{shape}", shape) for shape in shapes))


def _each_with_modes(shapes):
    """The shapes, each with each _Mode."""
    return parameterized.named_parameters(
        *((f"_{s}_{mode.value}", s, mode) for s in shapes for mode in _Mode)
    )


# Examples per shape. A property's examples used to be FEW over all the shapes
# together; three for each of a property's four shapes are more.
_PER_SHAPE = settings(FEW, max_examples=max(3, FEW.max_examples * 3 // 10))
# The same for a property of the Student-t joint cdf, which has two shapes
_PER_STUDENT_T_SHAPE = settings(FEW, max_examples=max(5, FEW.max_examples // 2))
# SC-006: the Student-t joint cdf's own error can reach 1e-4, so its first and
# second derivatives are held to a relative 1e-3 and 1e-2 of the exact
# formula's, plus that error
_STUDENT_T_FIRST_ORDER = _Tolerance(relative=1e-3, absolute=1e-4)
_STUDENT_T_SECOND_ORDER = _Tolerance(relative=1e-2, absolute=1e-4)
# Its derivatives in a bound or a copula parameter have no such formula here:
# P-D13 compares them with central differences of the cdf, with no absolute
# term for its error
_STUDENT_T_PARAMETER = _Tolerance(relative=1e-3, absolute=1e-8)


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


def _joint_first_order_functions(case):
    """The functions P-D4 differences: the densities, and the empirical beta cdf.

    Not the log density of four variables' empirical beta model: it sums terms
    of a few hundred, whose rounding, over research R12's steps, is past
    SC-006's absolute 1e-8. The differences resolved it in 2 of 12 examples
    (_resolved), and an example is rejected whole.
    _assert_log_density_slopes_match checks it.
    """
    if case.model.family is not CopulaFamily.EMPIRICAL_BETA:
        return dict(_DENSITIES)
    if case.model.dim > min(_JOINT_MIXES):
        return {"pdf": _DENSITIES["pdf"], **_CDF}
    return {**_DENSITIES, **_CDF}


def _assert_log_density_slopes_match(case):
    """Assert the log density's first derivatives times the density are its own.

    In both modes, within SC-006's first-order tolerance.
    """
    density = np.asarray(_DENSITIES["pdf"](case.model, case.values))[:, None]
    for mode in _Mode:
        slopes = _joint_first_derivatives(_DENSITIES["pdf"], case, mode)
        of_log = _joint_first_derivatives(_DENSITIES["logpdf"], case, mode)
        for own, of, expected in zip(of_log, _joint_labels(case), slopes, strict=True):
            what = f"logpdf times pdf, {mode.value} mode, {of}"
            _assert_matches(own * density, expected, _FIRST_ORDER, what)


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


# The joint and scenario functions whose derivatives must have the same bits
# alone as in a batch (FR-008c, FR-045), for the Student-t family, but its joint
# cdf's in a batch of models: XLA compiles its integration differently for one
# model and for a batch, and its derivatives differ in the last digits (3.4e-16
# of their size, measured), with or without the library's derivative rule, so
# FR-008c compares them at SC-006's first-order tolerance. It compares the
# empirical beta cdfs' at that tolerance in a batch of points and of models: they
# differ as little (6.9e-16 of their size, measured). The densities read their
# marginals' densities, whose derivatives FR-008c lets differ in the last digits
# (see _IDENTICAL_IN_A_BATCH), so they are compared at it too
_JOINT_IDENTICAL_IN_A_BATCH = ("cdf", "cdf_with_error")


def _batch_tolerance(case, name):
    """The _Tolerance of a function's derivatives alone against in a batch.

    Returns:
        _Tolerance | None: None where they must have the same bits
        (_JOINT_IDENTICAL_IN_A_BATCH).
    """
    beta = case.model.family is CopulaFamily.EMPIRICAL_BETA
    identical = name in _JOINT_IDENTICAL_IN_A_BATCH and not beta
    return None if identical else _FIRST_ORDER


def _assert_joint_same_in_a_batch(alone, batch, i, what, *, tolerance=None):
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


def _assert_models_alone_match(name, mode, case, tolerance):
    """Assert a model's compiled derivatives alone are its row of a batch of models'.

    The batch is the case's model and _another_joint_model, each at the case's
    values, with the condition shared.

    Args:
        name: The function's name in _JOINT_COMPILED_FUNCTIONS.
        mode: The _Mode of the derivatives.
        case: The _JointCase.
        tolerance: As _assert_joint_same_in_a_batch takes it.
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
            tolerance=tolerance,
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


def _assert_compiled_derivatives_hold(case, names, modes):
    """P-D12: derivatives hold under jax.jit, alone as in a batch (FR-008c).

    Compiled first derivatives of every function of FR-008, in every mode
    FR-009 supports, match central differences, and the Student-t joint cdf's
    match P-D5's exact formula. Each point's derivatives alone are its row of
    the batch's: with the same bits for the Student-t family's cdfs, and within
    SC-006's tolerance for the empirical beta ones and the densities (FR-045;
    see _JOINT_IDENTICAL_IN_A_BATCH). A batch of models is
    _assert_batch_of_models_holds'.

    Args:
        case: The _JointCase.
        names: The names of the functions to check.
        modes: The _Modes to check, each one FR-009 supports for these names.
            Each has a test of its own, and so do the densities, the cdfs and
            the batches of models: together they compile over 4 GB of programs.
    """
    arguments = (case.condition, case.values, case.free)
    for name in names:
        in_a_batch = _batch_tolerance(case, name)
        if _is_student_t_joint(case) and name in _STUDENT_T_CDFS:
            tolerance = _STUDENT_T_FIRST_ORDER
            expected = exact_first_derivatives(case.model, case.values)
        else:
            tolerance = _FIRST_ORDER
            expected = _joint_first_differences(_JOINT_COMPILED_FUNCTIONS[name], case)
        for mode in modes:
            what = f"compiled {name}, {mode.value} mode"
            if name in _CDF:
                _make_room_for_cdf(case)
            batch = _COMPILED_JOINT_DERIVATIVES[name, mode, False](
                case.model, *arguments
            )
            _assert_each_first_derivative_matches(
                batch, expected, tolerance, case, what
            )
            if name in _CDF:
                _make_room_for_cdf(case)
            _assert_points_alone_match(name, mode, case, batch, in_a_batch)


def _assert_batch_of_models_holds(case, names, modes=tuple(_Mode)):
    """P-D12: a model's compiled derivatives are the same in a batch of models.

    In a batch of two models under jax.vmap, each with its own values and the
    condition shared, each model's first derivatives are the ones it has alone,
    in every mode FR-009 supports: with the same bits for a Student-t scenario's
    cdf, and within SC-006's tolerance for the empirical beta cdfs and the
    densities (FR-008c; see _JOINT_IDENTICAL_IN_A_BATCH). Not for the Student-t
    joint cdf, which has a test of its own.

    Args:
        case: The _JointCase.
        names: The names of the functions to check.
        modes: The _Modes to check.
    """
    for name in names:
        tolerance = _batch_tolerance(case, name)
        for mode in modes:
            _assert_models_alone_match(name, mode, case, tolerance)


class JointDerivativePropertiesTest(parameterized.TestCase):
    """Derivatives of a joint model's and a scenario's functions (FR-008).

    Each property runs once per _JointShape it applies to, as a test of its
    own, and JAX's compiled functions are dropped after each test. JAX keeps
    them for the life of the process: properties that drew the shape with each
    example held several shapes' at once, and grew a process past 20 GB over
    the class. A test here peaks at about 3 GB, alone in its process.
    """

    def tearDown(self):
        """Drop the functions this test compiled: no other test has its shape."""
        super().tearDown()
        _drop_compiled_programs()

    @_each(_JOINT)
    @_PER_SHAPE
    @given(data=st.data())
    def test_first_derivatives_match_differences(self, shape, data):
        """P-D4: first derivatives match central differences; the modes agree.

        The log density and density of either family, and the empirical beta
        joint cdf, in the values and in every marginal's coefficients, in
        forward and in reverse mode, which agree to a relative 1e-10 (FR-008,
        FR-009). The differences are extrapolated, and an example they can't
        resolve is rejected. A log density they rarely resolve is
        checked against its density's derivatives instead.
        """
        case = data.draw(_cases(shape))
        functions = _joint_first_order_functions(case)
        for name, function in functions.items():
            _assert_joint_first_derivatives_match(name, function, case)
        if "logpdf" not in functions:
            _assert_log_density_slopes_match(case)

    @_PER_STUDENT_T_SHAPE
    @given(case=_cases(_STUDENT_T_TWO))
    @example(case=_SMALL_JOINT_PROBABILITY)
    def test_student_t_cdf_derivatives_match_the_exact_formula_for_two(self, case):
        """P-D5 for two variables: see _assert_student_t_cdf_matches_the_formula."""
        _assert_student_t_cdf_matches_the_formula(case)

    @_PER_STUDENT_T_SHAPE
    @given(case=_cases(_STUDENT_T_FOUR))
    def test_student_t_cdf_derivatives_match_the_exact_formula_for_four(self, case):
        """P-D5 for four variables: see _assert_student_t_cdf_matches_the_formula."""
        _assert_student_t_cdf_matches_the_formula(case)

    @_each(_FIRST_HALF)
    @_PER_SHAPE
    @given(data=st.data())
    def test_density_second_derivatives_match_differences(self, shape, data):
        """P-D7: the densities' second derivatives match central differences.

        The log density and density of a joint model or of a scenario, twice
        in the values, in the coefficients and mixed, as forward over forward
        and as forward over reverse (FR-009a). An example whose oracle can't
        resolve a second derivative is rejected.
        """
        case = data.draw(_cases(shape))
        for name, function in _DENSITIES.items():
            for inner in _Mode:
                _assert_joint_second_derivatives_match(
                    name, function, case, inner=inner
                )

    @_each(_SCENARIOS)
    @_PER_SHAPE
    @given(data=st.data())
    def test_scenario_first_derivatives_match_differences(self, shape, data):
        """P-D6: a scenario's first derivatives match differences; the modes agree.

        Its log density, density and per-variable cdf, in the free variables'
        values and in every marginal's coefficients, with the scenario
        conditioned anew as they move, in forward and in reverse mode, which
        agree to a relative 1e-10 (FR-008, FR-009). With one free variable,
        the derivative of its cdf in its value is the scenario's density, to
        SC-006's first-order tolerance, in both modes (FR-032).
        """
        case = data.draw(_cases(shape))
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

    @_each(_SECOND_HALF)
    @_PER_SHAPE
    @given(data=st.data(), distance=_DISTANCES, picks=_EDGE_PICKS)
    def test_values_are_those_without_the_derivative_rules(
        self, shape, data, distance, picks
    ):
        """P-D8: values are identical with the derivative rules removed (FR-010).

        Every function of FR-008 for a joint model or a scenario, inside
        SC-006's region and at FR-008b's edge points alike, with every
        derivative rule of the library removed, the copula's among them. The
        derivatives of the joint samples in every marginal's coefficients, which
        the rules aren't meant to touch, are identical too, in both modes.
        """
        case = data.draw(_cases(shape))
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
        self.assertNotEmpty(copula_rules, "no derivative rule of the copula was found")
        for name, results in expected.items():
            np.testing.assert_array_equal(results, without[name], err_msg=name)
        for mode, derivatives in expected_of_samples.items():
            for k, derivative in enumerate(derivatives):
                np.testing.assert_array_equal(
                    derivative,
                    without_of_samples[mode][k],
                    err_msg=f"samples in marginal {k}'s coefficients, {mode.value}",
                )

    @_each_with_modes(_FIRST_HALF)
    @_PER_SHAPE
    @given(data=st.data(), distance=_DISTANCES, picks=_EDGE_PICKS)
    def test_edge_points_have_their_outcomes(self, shape, mode, data, distance, picks):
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
        another's value. Each in every mode FR-009 supports, one test for
        each, and each point alone;
        the densities' derivatives there aren't promised, but asking for them
        doesn't raise (FR-008b).
        """
        case = data.draw(_cases(shape))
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

    @_each_with_modes(_WITH_REVERSE_CDF)
    @_PER_SHAPE
    @given(data=st.data())
    def test_cdf_second_derivatives_match_differences(self, shape, inner, data):
        """P-D10: the cdfs' second derivatives match central differences.

        The empirical beta joint cdf and either family's per-variable scenario
        cdf, twice in the values, in the coefficients and mixed, as forward
        over forward and as forward over reverse (FR-009a), each in a test of
        its own. An example whose oracle can't resolve a second derivative is
        rejected.

        The empirical beta scenario's run operation by operation, since they
        take too much memory to compile (_is_beta_scenario).
        """
        case = data.draw(_cases(shape))
        _assert_joint_second_derivatives_match(
            "cdf",
            _CDF["cdf"],
            case,
            inner=inner,
            compiled=not _is_beta_scenario(case),
        )

    @_PER_STUDENT_T_SHAPE
    @given(case=_cases(_STUDENT_T_TWO))
    @example(case=_SMALL_JOINT_PROBABILITY)
    @example(case=_NEARLY_INDEPENDENT)
    def test_student_t_cdf_second_derivatives_and_reverse_mode_for_two(self, case):
        """P-D11 for two variables: see the two assertions it makes."""
        _assert_student_t_cdf_second_derivatives_match_the_formula(case)
        self._assert_student_t_cdf_reverse_mode_raises(case)

    @_PER_STUDENT_T_SHAPE
    @given(case=_cases(_STUDENT_T_FOUR))
    def test_student_t_cdf_second_derivatives_and_reverse_mode_for_four(self, case):
        """P-D11 for four variables: see the two assertions it makes."""
        _assert_student_t_cdf_second_derivatives_match_the_formula(case)
        self._assert_student_t_cdf_reverse_mode_raises(case)

    def _assert_student_t_cdf_reverse_mode_raises(self, case):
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
                with self.assertRaisesRegex(
                    ValueError, _REVERSE_THROUGH_A_LOOP, msg=f"{name}, {of}"
                ):
                    jax.eval_shape(derivative)

    @_each_with_modes(_FIRST_HALF)
    @_PER_SHAPE
    @given(data=st.data())
    def test_compiled_density_derivatives_are_right_alone_and_in_a_batch(
        self, shape, mode, data
    ):
        """P-D12 for the densities: see _assert_compiled_derivatives_hold."""
        _assert_compiled_derivatives_hold(data.draw(_cases(shape)), _DENSITIES, (mode,))

    @_each_with_modes(_FIRST_HALF)
    @_PER_SHAPE
    @given(data=st.data())
    def test_density_derivatives_of_a_batch_of_models_match_each_alone(
        self, shape, mode, data
    ):
        """P-D12 for the densities: see _assert_batch_of_models_holds."""
        _assert_batch_of_models_holds(data.draw(_cases(shape)), _DENSITIES, (mode,))

    @_each_with_modes(shape for shape in _SECOND_HALF if shape is not _STUDENT_T_TWO)
    @_PER_SHAPE
    @given(data=st.data())
    def test_compiled_cdf_derivatives_are_right_alone_and_in_a_batch(
        self, shape, mode, data
    ):
        """P-D12 for the cdfs: see _assert_compiled_derivatives_hold."""
        _assert_compiled_derivatives_hold(data.draw(_cases(shape)), _CDF, (mode,))

    @parameterized.named_parameters(
        *(
            (f"_{name}_{shape.dim}", name, shape)
            for name in _STUDENT_T_CDFS
            for shape in (_STUDENT_T_TWO, _STUDENT_T_FOUR)
        )
    )
    @_PER_SHAPE
    @given(data=st.data())
    def test_compiled_student_t_cdf_derivatives_are_right_alone_and_in_a_batch(
        self, name, shape, data
    ):
        """P-D12 for the Student-t joint cdf: see _assert_compiled_derivatives_hold."""
        case = data.draw(_cases(shape))
        _assert_compiled_derivatives_hold(case, (name,), _cdf_modes(case))

    @_each(shape for shape in _SECOND_HALF if shape is not _STUDENT_T_TWO)
    @_PER_SHAPE
    @given(data=st.data())
    def test_cdf_derivatives_of_a_batch_of_models_match_each_alone(self, shape, data):
        """P-D12 for the cdfs: see _assert_batch_of_models_holds."""
        _assert_batch_of_models_holds(data.draw(_cases(shape)), _CDF)

    @parameterized.named_parameters(
        ("_cdf_for_two", "cdf", _SMALL_JOINT_PROBABILITY),
        ("_cdf_with_error_for_four", "cdf_with_error", _FOUR_VARIABLES),
    )
    def test_student_t_cdf_derivatives_of_a_batch_of_models_match_each_alone(
        self, name, case
    ):
        """P-D12: the Student-t joint cdf's derivatives in a batch of models.

        Under jax.vmap over two models, each one's forward derivatives are the
        ones it has alone, within SC-006's first-order tolerance for this
        function (FR-008c): in each value, and in each marginal's coefficients
        moved together. Fixed cases, one for each function and dimension: a
        batch of models runs every stage of the integration, which takes 40
        seconds or more where one model takes 0.04.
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

    @_each_with_modes(_SECOND_HALF)
    @_PER_SHAPE
    @given(data=st.data())
    def test_parameter_derivatives_are_right_or_raise(self, shape, mode, data):
        """P-D13: a derivative in a bound, copula parameter or condition is right.

        Or it raises (FR-010a). Each bound a marginal uses, the copula's own
        parameters, and a scenario's condition values, for every function of
        FR-008, in every mode FR-009 supports, one test for each: a derivative
        JAX returns matches central differences, so it is never 0, nor NaN,
        where they aren't. Forward mode is one jax.jvp. The differences are
        extrapolated, and an example they can't resolve is rejected.
        """
        case = data.draw(_cases(shape))
        built = [
            (
                name,
                value,
                step,
                lambda p, with_model=with_model: _subject(
                    with_model(p), case.condition
                ),
            )
            for name, value, step, with_model in _copula_parameters(case.model)
        ]
        parameters = _bound_parameters(case) + built + _condition_parameters(case)
        for name, modes in _compiled_functions_of(case).items():
            if mode not in modes:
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

                def in_parameter(p, function=function, subject=subject):
                    return _free_results(function(subject(p), case.values), case.free)

                what = f"{name} in the {parameter}"
                difference = _scalar_differences(
                    in_parameter, value, step, tolerance, what
                )
                derivative = _scalar_derivative_or_refusal(in_parameter, value, mode)
                if derivative is not None:
                    what = f"{what}, {mode.value} mode"
                    _assert_matches(derivative, difference, tolerance, what)


if __name__ == "__main__":
    absltest.main()
