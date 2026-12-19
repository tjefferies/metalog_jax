# Copyright: Travis Jefferies 2026
"""Property-based tests: derivatives of the functions FR-008 covers (P-D rows).

Each property differentiates a function in the values it is evaluated at and in
the coefficients of the model, and checks the result against an oracle that
doesn't use the derivative: the density (FR-007), or central differences of the
function itself, or of its first derivatives at second order (SC-006; spec
research R12). The differences are five-point ones, accurate enough that the
comparison tests the derivative and not the difference. A first-order comparison is made in both modes, forward and
reverse, and the two modes must also agree with each other.

The generic tools come first: the tolerances, the comparisons and the central
differences. Each model family then has its own functions and strategies. A
function here is called as ``function(model, values)`` and is elementwise in the
values, so the derivative in the values is the diagonal of its Jacobian, and the
derivative in the coefficients has one row per value.

Comparisons are made where SC-006 makes them: at feasible coefficient vectors,
fitted or moved away from a fit (FR-008a), and at values strictly inside the
support with a cumulative probability between 0.001 and 0.999.
"""

import dataclasses
import enum

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from hypothesis import assume, given
from hypothesis import strategies as st

from metalog_jax.base import MetalogFitMethod
from metalog_jax.feasibility import check_feasibility, get_engine
from metalog_jax.metalog import fit, fit_spt_metalog
from tests.property import strategies
from tests.property.copula_helpers import FEW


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


def _coefficient_derivative(function, coefficients, mode):
    """The Jacobian of function(coefficients), the coefficients as the last axis."""
    jacobian = jax.jacfwd if mode is _Mode.FORWARD else jax.jacrev
    return jacobian(function)(coefficients)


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


def _value_differences(function, values, steps):
    """Central differences of an elementwise function, one step per value."""
    return _central_difference(function, values, steps, steps)


def _coefficient_differences(function, coefficients, step):
    """Central differences of function(coefficients), the coefficients last."""
    columns = [
        _central_difference(
            function, coefficients, jnp.zeros_like(coefficients).at[i].set(step), step
        )
        for i in range(coefficients.shape[0])
    ]
    return np.stack(columns, axis=-1)


def _in_values(function, model):
    """function(model, values) as a function of the values."""
    return lambda values: function(model, values)


def _in_coefficients(function, model, values):
    """function(model, values) as a function of the model's coefficients."""
    return lambda a: function(model.replace(a=a), values)


def _assert_first_derivatives_match(name, function, model, values, steps):
    """Assert P-D2 for one function: both modes, in the values and coefficients.

    Args:
        name: The function's name, for failure messages.
        function: The function, called as function(model, values).
        model: The model whose coefficients are differentiated.
        values: The values, inside SC-006's region.
        steps: The first-order _Steps for the model and values.
    """
    of_values = _in_values(function, model)
    of_coefficients = _in_coefficients(function, model, values)
    in_values = _value_differences(of_values, values, steps.values)
    in_coefficients = _coefficient_differences(
        of_coefficients, model.a, steps.coefficients
    )
    automatic = {}
    for mode in _Mode:
        automatic[mode] = (
            _value_derivative(of_values, values, mode),
            _coefficient_derivative(of_coefficients, model.a, mode),
        )
        by_value, by_coefficient = automatic[mode]
        what = f"{name}, {mode.value} mode"
        _assert_matches(by_value, in_values, _FIRST_ORDER, f"{what}, in the values")
        _assert_matches(
            by_coefficient, in_coefficients, _FIRST_ORDER, f"{what}, in coefficients"
        )
    for forward, reverse in zip(
        automatic[_Mode.FORWARD], automatic[_Mode.REVERSE], strict=True
    ):
        _assert_modes_agree(forward, reverse, f"{name}, forward and reverse")


def _assert_second_derivatives_match(name, function, model, values, steps, inner):
    """Assert P-D3 for one function, as forward over the inner mode.

    The oracle is central differences of the first derivatives in the inner
    mode, so a caller checks those first derivatives first (P-D2): otherwise a
    derivative wrong at both orders would agree with itself.

    Args:
        name: The function's name, for failure messages.
        function: The function, called as function(model, values).
        model: The model whose coefficients are differentiated.
        values: The values, inside SC-006's region.
        steps: The second-order _Steps for the model and values.
        inner: The _Mode of the first derivative.
    """
    a = model.a
    what = f"{name}, forward over {inner.value}"

    def in_values(m, v):
        return _value_derivative(_in_values(function, m), v, inner)

    def in_coefficients(coefficients):
        of_coefficients = _in_coefficients(function, model, values)
        return _coefficient_derivative(of_coefficients, coefficients, inner)

    _assert_matches(
        _value_derivative(_in_values(in_values, model), values, _Mode.FORWARD),
        _value_differences(_in_values(in_values, model), values, steps.values),
        _SECOND_ORDER,
        f"{what}, twice in the values",
    )
    _assert_matches(
        jax.jacfwd(in_coefficients)(a),
        _coefficient_differences(in_coefficients, a, steps.coefficients),
        _SECOND_ORDER,
        f"{what}, twice in the coefficients",
    )
    mixed = _in_coefficients(in_values, model, values)
    _assert_matches(
        jax.jacfwd(mixed)(a),
        _coefficient_differences(mixed, a, steps.coefficients),
        _SECOND_ORDER,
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


def _interior_values(m, y):
    """Values strictly inside the support, at probabilities y squeezed inward."""
    return m.ppf(jnp.clip(y, _LOWEST_PROBABILITY, _HIGHEST_PROBABILITY))


def _metalog_steps(m, x, size):
    """Central-difference steps of the given size in the metalog's own scales.

    In a value, the scale is 1 / density, the distance over which the cdf
    changes by one. In the coefficients, it is the coefficients' size, the
    largest of them in absolute value, as in the monotonicity check: rounding
    in the quantile function is of that size times the machine epsilon, so a
    smaller step would difference rounding.

    Args:
        m: The metalog.
        x: The values.
        size: The step in those scales, _FIRST_ORDER_STEP or _SECOND_ORDER_STEP.

    Returns:
        _Steps: The steps for the values x.
    """
    return _Steps(values=size / m.d(x), coefficients=size * _size(m))


def _probabilities():
    """Probabilities for _interior_values, one number of them for every draw."""
    return strategies.probabilities(_NUM_VALUES)


class MetalogDerivativePropertiesTest(parameterized.TestCase):
    """Derivatives of a metalog's cdf, sf, logsf and density at a value."""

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
    def test_first_derivatives_match_differences(self, m, y):
        """P-D2: first derivatives match central differences; the modes agree.

        In the value and in the coefficients, at fits and at coefficients moved
        away from one (FR-007 to FR-009).
        """
        x = _interior_values(m, y)
        steps = _metalog_steps(m, x, _FIRST_ORDER_STEP)
        for name, function in _METALOG_FUNCTIONS.items():
            _assert_first_derivatives_match(name, function, m, x, steps)

    @FEW
    @given(m=_moved_metalogs(), y=_probabilities())
    def test_second_derivatives_match_differences(self, m, y):
        """P-D3: second derivatives, mixed included, match central differences.

        Forward over forward and forward over reverse (FR-009a). The oracle
        differences the first derivatives, so they are checked first (P-D2).
        """
        x = _interior_values(m, y)
        first = _metalog_steps(m, x, _FIRST_ORDER_STEP)
        second = _metalog_steps(m, x, _SECOND_ORDER_STEP)
        for name, function in _METALOG_FUNCTIONS.items():
            _assert_first_derivatives_match(name, function, m, x, first)
            for inner in _Mode:
                _assert_second_derivatives_match(name, function, m, x, second, inner)


if __name__ == "__main__":
    absltest.main()
