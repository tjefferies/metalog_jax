"""Property-based tests of a metalog's moments, special cases and identities.

Each property holds the library to a reference written apart from it:

- P-M1: the mean and variance against Simpson's rule on the logit scale, with
  the quantile function rebuilt in NumPy, for all four boundedness types.
- P-M2 and P-M3: Pearson's inequality, a positive variance, a mean inside the
  support, and for a bounded metalog the Bhatia-Davis bound on the variance.
- P-M4: a mirror image has the same variance and kurtosis and the opposite
  skewness.
- P-M5: the unbounded mean is linear in the coefficients (Baucells et al. 2025,
  Proposition 3).
- P-M6 and P-M7: closed forms. A metalog with no logit terms has the support its
  location polynomial gives at probabilities 0 and 1; the log-uniform and
  logit-logistic metalogs match their quantiles, densities and cumulative
  probabilities, and the logit-logistic density is unimodal, uniform or U-shaped
  as a2 is below, at or above 1 (Keelin 2016, Tables 3 and 4).
- P-M8 and P-M9: the inverse identities and the log forms, and a cumulative
  probability that never decreases and is 0 and 1 beyond the support.
- P-M10 and P-M11: a fit does not depend on the order of the samples, and a
  Lasso fit with zero penalty is the least-squares fit.

Moments that do not exist are not compared: a semi-bounded metalog's k-th moment
is finite only when k times its scale polynomial at the open end is below 1
(see ``Metalog.var``). The property names follow contracts/property-catalogue.md,
section M, of the property-contracts spec. A failure shrinks to a minimal
counterexample; pin it with ``@example`` and, if it's a real bug, add a
regression test in tests/unit.
"""
# Copyright: Travis Jefferies 2026

import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from hypothesis import assume, event, given
from hypothesis import strategies as st
from jax.experimental import checkify
from scipy.integrate import simpson
from scipy.special import expit

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogInputData,
    MetalogParameters,
)
from metalog_jax.feasibility import DEFAULT_TERM_ORDER
from metalog_jax.metalog import Metalog, fit
from metalog_jax.regression import LassoParameters
from metalog_jax.utils import DEFAULT_Y
from tests.property import strategies
from tests.property.copula_helpers import FEW

# P-M1's oracle: Simpson's rule over u = logit(y) in [-SPAN, SPAN], where
# dy = y (1 - y) du. A step of 0.005 resolves every drawn quantile function, whose
# terms vary on a scale of 1 in u, far below the tolerances.
SIMPSON_LOGIT_SPAN = 80.0
SIMPSON_POINTS = 32_001
# A moment of order k is compared only where k times the scale polynomial at a
# semi-bounded metalog's open end is at most this: the integrand then decays at
# least like exp(-|u| / 2), so the mass beyond |u| = 80 is below e^-40 of it.
# Heavier tails converge too slowly for the oracle to decide.
SIMPSON_TAIL_LIMIT = 0.5
# P-M1's tolerances (spec SC-006 and research.md R12; measured 7e-13 and 1.5e-8).
# The mean's error is relative to E|X|, the integral of its absolute integrand,
# since the mean itself may be 0.
MEAN_RTOL = 1e-6
VARIANCE_RTOL = 1e-5
# P-M4: a mirror image's moments (research.md R12). Skewness is standardized, so
# its natural scale is 1 and the same figure is its absolute tolerance.
MIRROR_RTOL = 1e-8
# P-M5: linearity holds to rounding, relative to the coefficients' size
LINEARITY_RTOL = 1e-12
# P-M5's weights: positive, so the combination stays feasible (a convex cone), and
# at least 1e-3, so no product of a weight and a coefficient underflows into the
# subnormal range, where rounding is no longer relative
LINEARITY_WEIGHTS = (1e-3, 10.0)
# P-M6, P-M7 and P-M8: closed forms and the log forms agree to rounding
CLOSED_FORM_RTOL = 1e-12
# P-M8: ppf(cdf(x)) returns x to the bisection's precision (research.md R12)
INVERSE_RTOL = 1e-9
# P-M11: Lasso stops when its optimality conditions hold to a relative 1e-6
# (LassoParameters.tol), which bounds its distance from the least-squares fit
LASSO_RTOL = 1e-6

# P-M6: metalogs whose scale polynomial is zero everywhere, with 4 terms (the
# orders agree) and 7 (they differ: Keelin's order has one more location term).
# The location polynomial mu(v) = a1 + a4 v + ... must increase on [-1/2, 1/2]:
# the higher terms' slopes add up to at most this fraction of a4.
NO_LOGIT_TERM_COUNTS = (4, 7)
NO_LOGIT_SLOPE_FRACTION = 0.9
# Probabilities at the ends of (0, 1): y - 1/2 is -1/2 exactly at the first and
# 2^-53 from 1/2 at the second, so ppf there is the location polynomial's value at
# an end of the support, to rounding
EDGE_PROBABILITIES = (1e-300, float(np.nextafter(1.0, 0.0)))
# Bounded types keep |mu| small, so the back-transform stays off the bounds:
# (largest |a1|, range of a4) for each kind of support
NO_LOGIT_UNBOUNDED_SIZES = (100.0, (0.1, 10.0))
NO_LOGIT_BOUNDED_SIZES = (3.0, (0.05, 3.0))
# P-M7's logit-logistic slope a2: below 1 the density is unimodal, at 1 (with
# a1 = 0) uniform, above 1 U-shaped. The ranges stay clear of 1, where the density
# is nearly flat and its slope's sign is rounding.
UNIMODAL_A2 = (0.2, 0.9)
U_SHAPED_A2 = (1.1, 5.0)
# The shape is read from the density at probabilities sigmoid(t), t on this grid.
# For every drawn a1 and a2 the mode or anti-mode is at |t| < 4.4, well inside it.
SHAPE_LOGIT_SPAN = 25.0
SHAPE_POINTS = 501
# P-M9: arbitrary values drawn beside the quantiles, the infinities included
ARBITRARY_VALUE_COUNT = 8

_B = MetalogBoundedness


def _coefficient_size(a):
    """The coefficients' size: their largest absolute value."""
    return float(np.max(np.abs(np.asarray(a))))


def _metalog(boundedness, a, lower=0.0, upper=0.0, order=DEFAULT_TERM_ORDER):
    """A Metalog with hand-set coefficients; a bound the type doesn't use is 0."""
    params = MetalogParameters(
        boundedness=boundedness,
        method=MetalogFitMethod.OLS,
        lower_bound=lower,
        upper_bound=upper,
        num_terms=len(a),
        term_order=order,
    )
    return Metalog(params, jnp.asarray(a, dtype=jnp.float64))


def _quantiles_at_logits(m, u):
    """The quantile at y = sigmoid(u), rebuilt in NumPy from the term powers.

    y - 0.5 is 0.5 tanh(u / 2) and logit(y) is u, so both tails keep full
    precision; a bounded metalog's back-transform is written with the logistic
    function, which doesn't overflow.

    Args:
        m: A Metalog.
        u: Logits of the probabilities.

    Returns:
        np.ndarray: The quantiles, with the shape of u.
    """
    v = 0.5 * np.tanh(0.5 * u)
    z = np.zeros_like(u)
    for j, coefficient in enumerate(np.asarray(m.a), start=1):
        power, with_logit = strategies.term_power(j, m.term_order)
        z += coefficient * v**power * (u if with_logit else 1.0)
    lower, upper = float(m.lower_bound), float(m.upper_bound)
    if m.boundedness == _B.BOUNDED:
        return lower + (upper - lower) * expit(z)
    return strategies.from_unbounded_scale(z, m.boundedness, lower, upper)


def _open_tail(m):
    """The scale polynomial at a semi-bounded metalog's open end, else 0.

    X behaves like a Pareto variable with index 1 / s there, so its k-th moment
    is finite only when k s < 1 (``Metalog.var``).

    Args:
        m: A Metalog.

    Returns:
        float: s(1) for a lower bound, s(0) for an upper bound, 0 otherwise.
    """
    at_zero, at_one = strategies.s_at_ends(m.a, m.term_order)
    return {
        _B.STRICTLY_LOWER_BOUND: float(at_one),
        _B.STRICTLY_UPPER_BOUND: float(at_zero),
    }.get(m.boundedness, 0.0)


def _moment_exists(m, order):
    """Whether the metalog's moment of this order is finite."""
    return order * _open_tail(m) < 1


def _simpson_moments(m):
    """E|X|, the mean and the variance by Simpson's rule on the logit scale.

    Args:
        m: A Metalog whose first two moments exist.

    Returns:
        tuple[float, float, float]: E|X|, E[X] and Var[X].
    """
    u = np.linspace(-SIMPSON_LOGIT_SPAN, SIMPSON_LOGIT_SPAN, SIMPSON_POINTS)
    weight = expit(u) * expit(-u)
    x = _quantiles_at_logits(m, u)
    mean = simpson(x * weight, x=u)
    return (
        simpson(np.abs(x) * weight, x=u),
        mean,
        simpson((x - mean) ** 2 * weight, x=u),
    )


@st.composite
def no_logit_metalogs(draw):
    """A metalog of any boundedness whose scale polynomial is zero everywhere.

    The location coefficients are drawn so that mu increases on [-1/2, 1/2]: the
    higher terms' slopes there add up to at most NO_LOGIT_SLOPE_FRACTION of a4.

    Args:
        draw: Hypothesis's draw function.

    Returns:
        A Metalog with every logit coefficient 0.
    """
    boundedness = draw(st.sampled_from(strategies.BOUNDEDNESS))
    num_terms = draw(st.sampled_from(NO_LOGIT_TERM_COUNTS))
    order = draw(st.sampled_from(strategies.TERM_ORDERS))
    lower, upper = draw(strategies.hand_set_bounds(boundedness))
    a1_size, a4_range = (
        NO_LOGIT_UNBOUNDED_SIZES
        if boundedness == _B.UNBOUNDED
        else NO_LOGIT_BOUNDED_SIZES
    )
    a = np.zeros(num_terms)
    a[0] = draw(st.floats(-a1_size, a1_size))
    a[3] = draw(st.floats(*a4_range))
    terms = range(5, num_terms + 1)
    higher = {j: strategies.term_power(j, order) for j in terms}
    higher = {j: power for j, (power, with_logit) in higher.items() if not with_logit}
    budget = NO_LOGIT_SLOPE_FRACTION * a[3]
    for j, power in higher.items():
        # power |a_j| (1/2)^(power - 1) is the term's largest slope on [-1/2, 1/2]
        share = draw(st.floats(-1, 1)) * budget / len(higher)
        a[j - 1] = share / (power * 0.5 ** (power - 1))
    return _metalog(boundedness, a, lower, upper, order)


@st.composite
def raw_fit_inputs(draw):
    """Raw samples from samples() and fit parameters whose bounds contain them.

    Args:
        draw: Hypothesis's draw function.

    Returns:
        tuple[np.ndarray, MetalogParameters]: The samples and the parameters.
    """
    x = draw(strategies.samples())
    boundedness = draw(st.sampled_from(strategies.BOUNDEDNESS))
    lower, upper = draw(strategies.bounds_around(boundedness, x))
    params = MetalogParameters(
        boundedness=boundedness,
        method=draw(st.sampled_from(strategies.FIT_METHODS)),
        lower_bound=lower,
        upper_bound=upper,
        num_terms=draw(st.sampled_from(strategies.NUM_TERMS)),
    )
    return x, params


def _fit_outcome(x, params, regression_hyperparams=None):
    """The fitted coefficients for raw samples x, or None if the fit is refused.

    Args:
        x: Raw samples.
        params: The fit parameters.
        regression_hyperparams: Lasso's settings, or None for the defaults.

    Returns:
        np.ndarray | None: The coefficients, or None when the fit raises the
            library's runtime error (an infeasible or rank-deficient fit).
    """
    data = MetalogInputData.from_values(
        jnp.asarray(x), DEFAULT_Y, precomputed_quantiles=False
    )
    try:
        return np.asarray(fit(data, params, regression_hyperparams).a)
    except checkify.JaxRuntimeError:
        return None


class MomentPropertiesTest(parameterized.TestCase):
    """P-M1 to P-M5: moments against integrals, inequalities and symmetries."""

    @FEW
    @given(m=strategies.metalogs())
    def test_mean_and_variance_match_simpsons_rule(self, m):
        """P-M1: the mean and variance are the integrals of the quantile function."""
        light_enough = _open_tail(m) * 2 <= SIMPSON_TAIL_LIMIT
        event(f"{m.boundedness.name}: compared: {light_enough}")
        if not light_enough:
            return
        absolute, mean, var = _simpson_moments(m)
        np.testing.assert_allclose(
            m.mean, mean, rtol=0, atol=MEAN_RTOL * absolute, err_msg="mean"
        )
        np.testing.assert_allclose(m.var, var, rtol=VARIANCE_RTOL, err_msg="variance")

    @given(m=strategies.metalogs())
    def test_kurtosis_obeys_pearsons_inequality(self, m):
        """P-M2: kurtosis >= skewness^2 + 1 and the variance is positive."""
        self.assertGreater(float(m.var), 0.0)
        has_kurtosis = _moment_exists(m, 4)
        event(f"{m.boundedness.name}: kurtosis exists: {has_kurtosis}")
        if not has_kurtosis:
            return
        skewness, kurtosis = float(m.skewness), float(m.kurtosis)
        self.assertTrue(np.isfinite(kurtosis), f"kurtosis={kurtosis}")
        self.assertGreaterEqual(kurtosis, skewness**2 + 1)

    @given(m=strategies.metalogs())
    def test_mean_lies_inside_the_support(self, m):
        """P-M3: the mean is in the support; bounded, var < (mean - L)(U - mean)."""
        has_mean = _moment_exists(m, 1)
        event(f"{m.boundedness.name}: mean exists: {has_mean}")
        if not has_mean:
            return
        mean = float(m.mean)
        self.assertTrue(np.isfinite(mean), f"mean={mean}")
        lower, upper = float(m.lower_bound), float(m.upper_bound)
        if strategies.uses_lower(m.boundedness):
            self.assertGreater(mean, lower)
        if strategies.uses_upper(m.boundedness):
            self.assertLess(mean, upper)
        if m.boundedness == _B.BOUNDED:
            # Bhatia and Davis (2000): equality only for mass at the two bounds
            self.assertLess(float(m.var), (mean - lower) * (upper - mean))

    @given(m=strategies.metalogs())
    def test_mirror_image_has_mirrored_moments(self, m):
        """P-M4: -X has the same variance and kurtosis and the opposite skewness.

        A moment that doesn't exist is infinite or NaN for both, and they compare
        equal.
        """
        mirrored = strategies.mirror(m)
        np.testing.assert_allclose(mirrored.var, m.var, rtol=MIRROR_RTOL)
        np.testing.assert_allclose(mirrored.kurtosis, m.kurtosis, rtol=MIRROR_RTOL)
        np.testing.assert_allclose(
            mirrored.skewness, -m.skewness, rtol=MIRROR_RTOL, atol=MIRROR_RTOL
        )

    @given(
        pair=strategies.coefficient_pairs(),
        alpha=st.floats(*LINEARITY_WEIGHTS),
        beta=st.floats(*LINEARITY_WEIGHTS),
    )
    def test_unbounded_mean_is_linear_in_the_coefficients(self, pair, alpha, beta):
        """P-M5: mean(alpha a + beta b) = alpha mean(a) + beta mean(b)."""
        a, b = (np.asarray(c) for c in pair)
        combined = _metalog(_B.UNBOUNDED, alpha * a + beta * b)
        expected = alpha * _metalog(_B.UNBOUNDED, a).mean + beta * (
            _metalog(_B.UNBOUNDED, b).mean
        )
        size = alpha * _coefficient_size(a) + beta * _coefficient_size(b)
        np.testing.assert_allclose(
            combined.mean, expected, rtol=0, atol=LINEARITY_RTOL * size
        )


class SpecialCasePropertiesTest(parameterized.TestCase):
    """P-M6 and P-M7: special cases with closed forms."""

    @given(m=no_logit_metalogs(), y=strategies.probabilities())
    def test_no_logit_terms_give_the_location_polynomials_support(self, m, y):
        """P-M6: the support is the location polynomial's values at 0 and 1.

        With every logit coefficient 0, M(y) = mu(y - 1/2), so the quantiles fill
        the interval from mu(-1/2) to mu(1/2), back-transformed.
        """
        ends = strategies.from_unbounded_scale(
            [
                np.polynomial.polynomial.polyval(edge, _location_coefficients(m))
                for edge in (-0.5, 0.5)
            ],
            m.boundedness,
            float(m.lower_bound),
            float(m.upper_bound),
        )
        edges = jnp.array(EDGE_PROBABILITIES)
        tolerance = CLOSED_FORM_RTOL * (_coefficient_size(m.a) + np.max(np.abs(ends)))
        np.testing.assert_allclose(m.ppf(edges), ends, rtol=0, atol=tolerance)
        x = np.asarray(m.ppf(y))
        np.testing.assert_array_less(ends[0] - tolerance, x)
        np.testing.assert_array_less(x, ends[1] + tolerance)

    @given(
        y=strategies.probabilities(),
        a1=st.floats(-3, 3),
        a4=st.floats(0.05, 3),
        lower=st.floats(-10, 10),
    )
    def test_log_uniform_matches_its_closed_form(self, y, a1, a4, lower):
        """P-M7: a = (a1, 0, 0, a4) with a lower bound is log-uniform (K16 Table 3).

        log(X - L) is uniform on [a1 - a4 / 2, a1 + a4 / 2], so X has quantile
        L + exp(a1 + a4 (y - 1/2)) and density 1 / (a4 (x - L)).
        """
        m = _metalog(_B.STRICTLY_LOWER_BOUND, [a1, 0.0, 0.0, a4], lower)
        growth = np.exp(a1 + a4 * (np.asarray(y) - 0.5))  # x - L
        _assert_closed_form(
            m, y, lower + growth, density=1 / (a4 * growth), name="log-uniform"
        )

    @given(
        y=strategies.probabilities(),
        a1=st.floats(-2, 2),
        a2=st.floats(0.1, 5),
        lower=st.floats(-10, 10),
        width=st.floats(0.5, 50),
    )
    def test_logit_logistic_matches_its_closed_form(self, y, a1, a2, lower, width):
        """P-M7: a = (a1, a2) with both bounds is logit-logistic (K16 Table 4).

        logit((X - L) / (U - L)) = a1 + a2 logit(Y), so the cumulative probability
        is sigmoid((logit((x - L) / (U - L)) - a1) / a2), and the density is
        y (1 - y) / (a2 (U - L) w (1 - w)), with w = (x - L) / (U - L).
        """
        m = _metalog(_B.BOUNDED, [a1, a2], lower, lower + width)
        yy = np.asarray(y)
        z = a1 + a2 * np.log(yy / (1 - yy))
        w = expit(z)
        # expit(-z) is 1 - w without the cancellation of 1 - w near w = 1
        density = yy * (1 - yy) / (a2 * width * w * expit(-z))
        _assert_closed_form(
            m, y, lower + width * w, density=density, name="logit-logistic"
        )

    @given(
        a1=st.floats(-2, 2),
        a2=st.one_of(st.floats(*UNIMODAL_A2), st.just(1.0), st.floats(*U_SHAPED_A2)),
        lower=st.floats(-10, 10),
        width=st.floats(0.5, 50),
    )
    def test_logit_logistic_shape_follows_a2(self, a1, a2, lower, width):
        """P-M7: a2 below, at and above 1: unimodal, uniform and U-shaped densities."""
        if a2 == 1:
            a1 = 0.0  # logit-uniform only when the location is 0
        m = _metalog(_B.BOUNDED, [a1, a2], lower, lower + width)
        t = np.linspace(-SHAPE_LOGIT_SPAN, SHAPE_LOGIT_SPAN, SHAPE_POINTS)
        density = np.asarray(m.pdf(jnp.asarray(expit(t))))
        if a2 == 1:
            np.testing.assert_allclose(density, 1 / width, rtol=CLOSED_FORM_RTOL)
            return
        # The signs of the slope's runs: up then down, or down then up
        slopes = np.sign(np.diff(density))
        slopes = slopes[slopes != 0]
        runs = slopes[np.concatenate([[True], np.diff(slopes) != 0])]
        expected = [1.0, -1.0] if a2 < 1 else [-1.0, 1.0]
        self.assertEqual(runs.tolist(), expected, f"density={density.tolist()}")


def _location_coefficients(m):
    """The ascending coefficients of mu, the polynomial without logit(y).

    Args:
        m: A Metalog.

    Returns:
        np.ndarray: mu's coefficient of (y - 1/2)^p at index p.
    """
    mu = np.zeros(m.num_terms)
    for j, coefficient in enumerate(np.asarray(m.a), start=1):
        power, with_logit = strategies.term_power(j, m.term_order)
        if not with_logit:
            mu[power] += coefficient
    return mu


def _assert_closed_form(m, y, x, *, density, name):
    """The quantiles, densities and cumulative probabilities match a closed form.

    Quantiles are compared to CLOSED_FORM_RTOL of the scale of the values (the
    largest of |x| and the bounds), since L + something rounds to that scale. The
    closed form's cumulative probability at x is y itself. The cdf is compared by
    its backward error: it must be the closed form's at a value within
    CLOSED_FORM_RTOL of that scale of x, which moves the probability by up to
    that much times the density.

    Args:
        m: The Metalog.
        y: The probabilities.
        x: The closed form's quantiles at y.
        density: The closed form's density at those quantiles.
        name: The case's name, for the failure message.
    """
    scale = max(np.max(np.abs(x)), abs(float(m.lower_bound)), abs(float(m.upper_bound)))
    tolerance = CLOSED_FORM_RTOL * scale
    np.testing.assert_allclose(
        m.ppf(y), x, rtol=CLOSED_FORM_RTOL, atol=tolerance, err_msg=name
    )
    np.testing.assert_allclose(m.pdf(y), density, rtol=CLOSED_FORM_RTOL, err_msg=name)
    allowed = CLOSED_FORM_RTOL * np.asarray(y) + tolerance * np.asarray(density)
    np.testing.assert_array_less(
        np.abs(np.asarray(m.cdf(jnp.asarray(x))) - y), allowed, err_msg=name
    )


class IdentityPropertiesTest(parameterized.TestCase):
    """P-M8 and P-M9: the inverse identities, the log forms and the cdf's range."""

    @given(m=strategies.metalogs(), y=strategies.probabilities())
    def test_inverses_and_log_forms_match_their_definitions(self, m, y):
        """P-M8: ppf(cdf(x)) = x; isf(q) = ppf(1 - q); the log forms are logs."""
        quantiles = np.asarray(m.ppf(y))
        # Midpoints, so x is not a quantile at a drawn probability
        x = jnp.asarray(0.5 * (quantiles[:-1] + quantiles[1:]))
        scale = np.max(np.abs(quantiles))
        np.testing.assert_allclose(
            m.ppf(m.cdf(x)), x, rtol=INVERSE_RTOL, atol=CLOSED_FORM_RTOL * scale
        )
        np.testing.assert_allclose(
            m.isf(y), m.ppf(1 - y), rtol=CLOSED_FORM_RTOL, atol=CLOSED_FORM_RTOL * scale
        )
        with np.errstate(divide="ignore", invalid="ignore"):  # ppf <= 0
            log_quantiles = np.log(quantiles)
        for got, want, name in (
            (m.logpdf(y), np.log(np.asarray(m.pdf(y))), "logpdf"),
            (m.logppf(y), log_quantiles, "logppf"),
            (m.logsf(x), np.log(np.asarray(m.sf(x))), "logsf"),
        ):
            np.testing.assert_allclose(got, want, rtol=CLOSED_FORM_RTOL, err_msg=name)

    @given(
        m=strategies.metalogs(),
        y=strategies.probabilities(),
        arbitrary=st.lists(
            st.floats(allow_nan=False),
            min_size=ARBITRARY_VALUE_COUNT,
            max_size=ARBITRARY_VALUE_COUNT,
        ),
    )
    def test_cdf_rises_from_0_to_1_across_the_support(self, m, y, arbitrary):
        """P-M9: cdf never decreases, is 0 at or below the support, 1 at or above."""
        lower, upper = float(m.lower_bound), float(m.upper_bound)
        values = np.sort(
            np.concatenate(
                [
                    np.asarray(m.ppf(y)),
                    arbitrary,
                    [-np.inf, np.inf, lower, lower - 1, upper, upper + 1],
                ]
            )
        )
        probability = np.asarray(m.cdf(jnp.asarray(values)))
        self.assertTrue(np.all((probability >= 0) & (probability <= 1)))
        self.assertTrue(np.all(np.diff(probability) >= 0), probability.tolist())
        below = values == -np.inf
        above = values == np.inf
        if strategies.uses_lower(m.boundedness):
            below |= values <= lower
        if strategies.uses_upper(m.boundedness):
            above |= values >= upper
        np.testing.assert_array_equal(probability[below], 0.0)
        np.testing.assert_array_equal(probability[above], 1.0)


class FitInvariancePropertiesTest(parameterized.TestCase):
    """P-M10 and P-M11: what a fit must not depend on."""

    @given(inputs=raw_fit_inputs(), seed=st.integers(0, 2**32 - 1))
    def test_fit_does_not_depend_on_the_sample_order(self, inputs, seed):
        """P-M10: shuffled samples give identical coefficients, or both refuse."""
        x, params = inputs
        shuffled = np.random.default_rng(seed).permutation(x)
        original = _fit_outcome(x, params)
        event(f"{params.method.name} fit refused: {original is None}")
        if original is None:
            self.assertIsNone(_fit_outcome(shuffled, params))
            return
        np.testing.assert_array_equal(_fit_outcome(shuffled, params), original)

    @FEW
    @given(inputs=raw_fit_inputs())
    def test_lasso_with_zero_penalty_is_ols(self, inputs):
        """P-M11: Lasso with lam = 0 gives the least-squares coefficients."""
        x, params = inputs
        ols = _fit_outcome(x, params.replace(method=MetalogFitMethod.OLS))
        event(f"OLS fit refused: {ols is None}")
        assume(ols is not None)
        lasso = _fit_outcome(
            x, params.replace(method=MetalogFitMethod.Lasso), LassoParameters(lam=0.0)
        )
        self.assertIsNotNone(lasso, "Lasso with lam = 0 refused a fit OLS accepts")
        np.testing.assert_allclose(
            lasso, ols, rtol=0, atol=LASSO_RTOL * _coefficient_size(ols)
        )


if __name__ == "__main__":
    absltest.main()
