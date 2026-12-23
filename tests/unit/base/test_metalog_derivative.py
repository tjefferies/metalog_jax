# Copyright: Travis Jefferies 2026
"""Regression tests: derivatives through a metalog's cumulative probability (D3).

``cdf`` inverts the quantile function by bisection, a loop of ``jnp.where`` on
comparisons, so JAX differentiates it to zero: ``jax.grad`` of ``cdf`` returned 0
in the value and in the coefficients. The density at a value, ``d(x) =
pdf(cdf(x))``, differentiated only the outer ``pdf`` and missed how ``cdf(x)``
moves with the coefficients, so its gradient in the coefficients was partly wrong.
Neither raised. Each test runs a fitted metalog of every boundedness type in both
term orders, and a three-quantile metalog of every boundedness type.

The oracles are the density (FR-007) and central differences of the functions
themselves, with the step and tolerances of SC-006 (spec research R12). Next to a
bound, where the density is large, the oracle is the density computed from the
value in high precision.
"""

import decimal
import functools

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from jax.experimental import checkify

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogInputData,
    MetalogParameters,
    SPTMetalogParameters,
)
from metalog_jax.feasibility import TermOrder
from metalog_jax.metalog import SPTMetalog, fit, fit_spt_metalog
from metalog_jax.utils import DEFAULT_Y

# Seven terms, the fewest for which the two term orders span different functions
_NUM_TERMS = 7
_SAMPLE_SEED = 3
_SAMPLE_SIZE = 200
# The sample is lognormal, inside (0, 20) for this seed, so these bounds hold it
_LOWER_BOUND = 0.0
_UPPER_BOUND = 20.0
# A three-quantile metalog's 10th, 50th and 90th percentiles
_ALPHA = 0.1
_TRIPLET = (1.0, 1.6, 2.8)
# Probabilities of the points, inside [0.001, 0.999] as SC-006 requires
_PROBABILITIES = (0.05, 0.25, 0.5, 0.75, 0.95)

# SC-006: d cdf/dx equals the density to a relative 1e-9
_DENSITY_RTOL = 1e-9
# SC-006 and research R12: central differences with step 1e-6 match a first
# derivative a when |a - f| <= 1e-5 max(|a|, |f|) + 1e-8
_STEP = 1e-6
_RELATIVE = 1e-5
_ABSOLUTE = 1e-8


@functools.cache
def _fitted(boundedness, term_order):
    """A Feasible fit of the fixed sample with the given boundedness and order."""
    rng = np.random.default_rng(_SAMPLE_SEED)
    sample = jnp.asarray(rng.lognormal(sigma=0.5, size=_SAMPLE_SIZE))
    data = MetalogInputData.from_values(sample, DEFAULT_Y, precomputed_quantiles=False)
    params = MetalogParameters(
        boundedness=boundedness,
        method=MetalogFitMethod.Feasible,
        lower_bound=_LOWER_BOUND,
        upper_bound=_UPPER_BOUND,
        num_terms=_NUM_TERMS,
        term_order=term_order,
    )
    return fit(data, params)


@functools.cache
def _three_quantile(boundedness):
    """A three-quantile metalog of the fixed triplet; it has no term order."""
    params = SPTMetalogParameters(
        boundedness=boundedness,
        alpha=_ALPHA,
        lower_bound=_LOWER_BOUND,
        upper_bound=_UPPER_BOUND,
    )
    return fit_spt_metalog(jnp.asarray(_TRIPLET), params, precomputed_quantiles=True)


# (test name, a function that builds the metalog)
_CASES = [
    (
        f"{boundedness.name.lower()}_{order.name.lower()}",
        functools.partial(_fitted, boundedness, order),
    )
    for boundedness in MetalogBoundedness
    for order in TermOrder
] + [
    (
        f"{boundedness.name.lower()}_three_quantile",
        functools.partial(_three_quantile, boundedness),
    )
    for boundedness in MetalogBoundedness
]


def _coefficient_differences(function, a):
    """Central differences of function(a) in each coefficient, as the last axis."""
    columns = []
    for i in range(a.shape[0]):
        step = jnp.zeros_like(a).at[i].set(_STEP)
        columns.append((function(a + step) - function(a - step)) / (2 * _STEP))
    return np.stack(columns, axis=-1)


def _assert_matches_differences(automatic, differences):
    """Assert |a - f| <= 1e-5 max(|a|, |f|) + 1e-8 everywhere (SC-006)."""
    automatic, differences = np.asarray(automatic), np.asarray(differences)
    gap = np.abs(automatic - differences)
    bound = _RELATIVE * np.maximum(np.abs(automatic), np.abs(differences)) + _ABSOLUTE
    # Written so that a NaN on either side fails
    if not np.all(gap <= bound):
        raise AssertionError(
            f"automatic derivatives\n{automatic}\ndon't match central "
            f"differences\n{differences}"
        )


class MetalogCdfDerivativeTest(parameterized.TestCase):
    """Regression test: derivatives through cdf are the density and differences."""

    @parameterized.named_parameters(*_CASES)
    def test_derivative_of_cdf_in_the_value_is_the_density(self, build):
        """jax.grad of cdf in the value is the density there (FR-007).

        It was 0, because cdf's bisection has no derivative.
        """
        m = build()
        values = m.ppf(jnp.asarray(_PROBABILITIES))
        slopes = np.array([jax.grad(m.cdf)(value) for value in values])
        np.testing.assert_allclose(slopes, m.d(values), rtol=_DENSITY_RTOL)

    @parameterized.named_parameters(*_CASES)
    def test_derivative_of_cdf_in_the_coefficients_matches_differences(self, build):
        """jax.grad of cdf in the coefficients matches central differences.

        It was 0 for every coefficient (FR-007).
        """
        m = build()
        values = m.ppf(jnp.asarray(_PROBABILITIES))

        def cdf(a):
            return m.replace(a=a).cdf(values)

        _assert_matches_differences(
            jax.jacrev(cdf)(m.a), _coefficient_differences(cdf, m.a)
        )

    @parameterized.named_parameters(*_CASES)
    def test_derivative_of_density_in_the_coefficients_matches_differences(self, build):
        """jax.grad of the density at a value in the coefficients matches differences.

        It was partly wrong: it left out how cdf(x) moves with the coefficients
        (FR-008).
        """
        m = build()
        values = m.ppf(jnp.asarray(_PROBABILITIES))

        def density(a):
            return m.replace(a=a).d(values)

        _assert_matches_differences(
            jax.jacrev(density)(m.a), _coefficient_differences(density, m.a)
        )


# A three-quantile metalog drawn by the nightly profile. BOUNDED on [0, 1], its
# value at a probability of 0.947 lies 1.04e-11 below the upper bound, where the
# density is 5.2e8 and d cdf/dx was off by a relative 1.07e-5: the rule took the
# distance to the bound from the quantile's sigmoid, rounded to 1 - 1.04e-11.
# Mirrored, a = (-a1, a2, -a3) at 1 - 0.947 puts the value as close to the lower
# bound, so each boundedness type is tested next to each bound it has.
_NEAR_ALPHA = 0.43
_NEAR_A = (1.36871484, 5.32195802, 6.65422953)
_NEAR_MIRRORED_A = (-_NEAR_A[0], _NEAR_A[1], -_NEAR_A[2])
_NEAR_PROBABILITY = 0.947
_NEAR_LOWER_BOUND = 0.0
_NEAR_UPPER_BOUND = 1.0
# The reference's decimal digits, and Newton's steps from cdf(x), whose
# 16 digits each step about doubles
_DIGITS = 50
_NEWTON_STEPS = 8
_HALF = decimal.Decimal("0.5")


def _near_a_bound(boundedness, a):
    """The three-quantile metalog of _NEAR_ALPHA with coefficients a."""
    params = SPTMetalogParameters(
        boundedness=boundedness,
        alpha=_NEAR_ALPHA,
        lower_bound=_NEAR_LOWER_BOUND,
        upper_bound=_NEAR_UPPER_BOUND,
    )
    return SPTMetalog(metalog_params=params, a=jnp.asarray(a))


# (test name, boundedness type, coefficients, probability of the value)
_NEAR_CASES = [
    (f"{boundedness.name.lower()}_{tail}_tail", boundedness, a, probability)
    for boundedness in MetalogBoundedness
    for tail, a, probability in (
        ("upper", _NEAR_A, _NEAR_PROBABILITY),
        ("lower", _NEAR_MIRRORED_A, 1 - _NEAR_PROBABILITY),
    )
]


def _unbounded_and_slope(boundedness, x):
    """The value x on the unbounded scale z, and dx/dz there, both exact from x."""
    lower = decimal.Decimal(_NEAR_LOWER_BOUND)
    upper = decimal.Decimal(_NEAR_UPPER_BOUND)
    if boundedness is MetalogBoundedness.STRICTLY_LOWER_BOUND:
        return (x - lower).ln(), x - lower
    if boundedness is MetalogBoundedness.STRICTLY_UPPER_BOUND:
        return -(upper - x).ln(), upper - x
    if boundedness is MetalogBoundedness.BOUNDED:
        width = upper - lower
        return ((x - lower) / (upper - x)).ln(), (x - lower) * (upper - x) / width
    return x, decimal.Decimal(1)


def _reference_density(m, x):
    """The density of the three-quantile metalog m at x, to _DIGITS digits.

    Newton's method, from cdf(x), finds the probability y at which the
    unbounded quantile a1 + a2 L + a3 (y - 0.5) L, with L = logit(y), equals x
    on the unbounded scale. The density is 1 / (dx/dz M'(y)).
    """
    with decimal.localcontext() as context:
        context.prec = _DIGITS
        a1, a2, a3 = (decimal.Decimal(float(c)) for c in m.a)
        z, dx_dz = _unbounded_and_slope(m.boundedness, decimal.Decimal(float(x)))
        y = decimal.Decimal(float(m.cdf(x)))
        for _ in range(_NEWTON_STEPS):
            logit = (y / (1 - y)).ln()
            centred = y - _HALF
            slope = (a2 + a3 * centred) / (y * (1 - y)) + a3 * logit
            y -= (a1 + (a2 + a3 * centred) * logit - z) / slope
        return float(1 / (dx_dz * slope))


class MetalogCdfDerivativeNearABoundTest(parameterized.TestCase):
    """Regression test: d cdf/dx next to a bound is the density there."""

    @parameterized.named_parameters(*_NEAR_CASES)
    def test_derivative_of_cdf_in_the_value_is_the_density(self, boundedness, a, y):
        """The derivative of cdf in the value next to a bound is the density (FR-007).

        Next to a BOUNDED metalog's upper bound, where the density is 5.2e8, it
        was off by a relative 1e-5.
        """
        m = _near_a_bound(boundedness, a)
        x = m.ppf(jnp.asarray(y))
        slopes = {
            "reverse": jax.grad(m.cdf)(x),
            "forward": jax.jvp(m.cdf, (x,), (jnp.ones_like(x),))[1],
            "the density d": m.d(x),
        }
        reference = _reference_density(m, x)
        for mode, slope in slopes.items():
            np.testing.assert_allclose(
                slope, reference, rtol=_DENSITY_RTOL, err_msg=mode
            )


# SC-006's second-order tolerance, against differences of the first derivatives,
# and how closely the two modes agree
_SECOND_RELATIVE = 1e-4
_SECOND_ABSOLUTE = 1e-6
_MODES_AGREE = 1e-10


def _checked(function):
    """The function, compiled, with the fit's checks a loop needs checkify for."""
    checked = checkify.checkify(jax.jit(function))
    return lambda inputs: checked(inputs)[1]


def _summed_by_scan(function, values):
    """The sum of function over the values, in the carry of a lax.scan."""

    def add(total, value):
        return total + function(value), None

    return jax.lax.scan(add, jnp.zeros_like(function(values[0])), values)[0]


def _summed_by_map(function, values):
    """The sum of function over the values, through lax.map."""
    return jnp.sum(jax.lax.map(function, values), axis=0)


class VmappedDerivativeTest(parameterized.TestCase):
    """Regression test: the derivative of a function mapped over metalogs.

    Under ``jax.vmap`` the density's check for a NaN covers the whole batch, but
    in a derivative of the mapped function it was one flag for each metalog, and
    pdf, logpdf and d raised a shape error (FR-008c).
    """

    @parameterized.product(
        boundedness=tuple(MetalogBoundedness),
        name=("pdf", "logpdf", "cdf", "d"),
        jacobian=(jax.jacfwd, jax.jacrev),
    )
    def test_derivatives_match_each_metalog_alone(self, boundedness, name, jacobian):
        """Each metalog's derivatives in its coefficients are its own.

        Args:
            boundedness: The metalog's boundedness type.
            name: The function.
            jacobian: The mode of differentiation.
        """
        m = _three_quantile(boundedness)
        y = jnp.asarray(_PROBABILITIES)
        points = y if name in ("pdf", "logpdf") else m.ppf(y)

        def evaluate(a):
            return getattr(m.replace(a=a), name)(points)

        coefficients = jnp.stack([m.a, 1.01 * m.a])

        batch = jacobian(jax.vmap(evaluate))(coefficients)

        for k, a in enumerate(coefficients):
            np.testing.assert_allclose(
                batch[k, :, k], jacobian(evaluate)(a), rtol=_MODES_AGREE, atol=_ABSOLUTE
            )
            np.testing.assert_array_equal(batch[k, :, 1 - k], 0.0)


class CheckedDerivativeTest(parameterized.TestCase):
    """Regression test: the derivative of a function checkify has transformed.

    checkify threads an error value through every call. In the derivative of a
    call with a derivative rule, JAX took the bisection's constants for that
    value, so the next check raised a TypeError.
    """

    @parameterized.product(
        boundedness=tuple(MetalogBoundedness), jacobian=(jax.jacfwd, jax.jacrev)
    )
    def test_a_check_after_cdf_leaves_its_derivative_right(self, boundedness, jacobian):
        """The derivative through checkify is the derivative without it.

        Args:
            boundedness: The metalog's boundedness type.
            jacobian: The mode of differentiation.
        """
        m = _three_quantile(boundedness)
        x = m.ppf(jnp.asarray(_PROBABILITIES))

        def cdf(a):
            return m.replace(a=a).cdf(x)

        def checked_cdf(a):
            p = cdf(a)
            checkify.check(jnp.all(p >= 0), "a negative probability")
            return p

        def through_checkify(a):
            error, p = checkify.checkify(checked_cdf)(a)
            return p, error

        derivative, error = jacobian(through_checkify, has_aux=True)(m.a)

        error.throw()
        np.testing.assert_allclose(
            derivative, jacobian(cdf)(m.a), rtol=_MODES_AGREE, atol=_ABSOLUTE
        )


class MetalogSecondDerivativeInALoopTest(parameterized.TestCase):
    """Regression test: second derivatives of a metalog called in a caller's loop.

    Forward over reverse and reverse over reverse, JAX before 0.12.0 dropped a
    derivative rule called inside a loop and differentiated the function. The
    bisection's derivative is 0, so these second derivatives were 0, or wrong,
    where forward over forward was right (FR-009a).
    """

    @parameterized.product(
        boundedness=tuple(MetalogBoundedness),
        summed=(_summed_by_map, _summed_by_scan),
    )
    def test_second_derivatives_match_forward_over_forward(self, boundedness, summed):
        """Every second derivative of cdf, sf, logsf and d in a loop is right.

        Args:
            boundedness: The metalog's boundedness type.
            summed: The loop.
        """
        m = _three_quantile(boundedness)
        values = m.ppf(jnp.asarray(_PROBABILITIES))

        def functions(inputs):
            own = m.replace(a=inputs[:-1])
            return summed(
                lambda x: jnp.stack(
                    [f(x + inputs[-1]) for f in (own.cdf, own.sf, own.logsf, own.d)]
                ),
                values,
            )

        # The coefficients, then a shift of every value
        inputs = jnp.append(m.a, 0.0)
        forward = _checked(jax.jacfwd(jax.jacfwd(functions)))(inputs)
        for name, second in (
            ("forward over reverse", jax.hessian(functions)),
            ("reverse over reverse", jax.jacrev(jax.jacrev(functions))),
        ):
            np.testing.assert_allclose(
                _checked(second)(inputs),
                forward,
                rtol=_MODES_AGREE,
                atol=_ABSOLUTE,
                err_msg=name,
            )
        differences = _coefficient_differences(_checked(jax.jacfwd(functions)), inputs)
        np.testing.assert_allclose(
            forward, differences, rtol=_SECOND_RELATIVE, atol=_SECOND_ABSOLUTE
        )


if __name__ == "__main__":
    absltest.main()
