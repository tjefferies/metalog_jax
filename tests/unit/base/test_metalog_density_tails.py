# Copyright: Travis Jefferies 2026
"""Regression tests: a metalog's density far in a tail, where it underflows.

``d(q)`` is ``pdf(cdf(q))`` where ``cdf(q)`` is inside (0, 1). Far in an
unbounded tail the cumulative probability can still be inside (0, 1) where the
density at it underflows to 0: in the lower tail of an unbounded metalog whose
scale exceeds about 1.8e4, the quantile function's slope a / y overflows; in the
lower tail of a strictly upper-bounded metalog, or the upper tail of a strictly
lower-bounded one, the slope of the back-transform underflows. ``pdf`` rejected
a density that isn't positive as the sign of an infeasible fit, so ``d``, and
``pdf`` and ``logpdf`` at such a probability, raised checkify's JaxRuntimeError
there, for a feasible metalog. FR-040 asks that no density query raise for any
float value (P-X1). A negative or NaN density is still the sign of an
infeasible fit, and still raises.

The density's formula can also overflow for a feasible metalog: at the smallest
normal probability the slope y (1 - y) / M'(y) underflows to 0 while the
back-transform's factor exp(-M) of a lower-bounded metalog overflows, and next
to the upper bound of a steep bounded metalog (1 + e^M)^2 and e^M overflow
together. 0 times inf and inf over inf are NaN, so ``pdf``, ``logpdf`` and ``d``
raised there too. There the density is computed from its log on the logit
scale instead.
"""

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from jax.experimental import checkify

from metalog_jax.base import MetalogBoundedness, SPTMetalogParameters
from metalog_jax.metalog import SPTMetalog, fit_spt_metalog

# A three-quantile metalog's 10th, 50th and 90th percentiles
_ALPHA = 0.1
_LARGEST = float(np.finfo(np.float64).max)
# Values far in each tail: past every bound the metalogs below have, so each is
# outside a bounded side of the support and far in an unbounded one
_FAR = (-_LARGEST, -1e300, -1e100, 1e100, 1e300, _LARGEST)

# For each boundedness type, a three-quantile metalog whose density underflows
# far in each unbounded tail it has, with its triplet and bounds. The unbounded
# metalog's scale, 4.1e5, makes its density underflow in its lower tail only,
# since a / y overflows near y = 0 and a / (1 - y) can't near y = 1. The
# strictly bounded ones have a scale of 21 on the log scale of the distance to
# their bound. The bounded metalog has no unbounded tail and is a control.
_TAILS = {
    MetalogBoundedness.UNBOUNDED: ((1e6, 1.6e6, 2.8e6), 0.0, 0.0),
    MetalogBoundedness.STRICTLY_LOWER_BOUND: ((1e-20, 1.0, 1e20), 0.0, 0.0),
    MetalogBoundedness.STRICTLY_UPPER_BOUND: ((-1e20, -1.0, -1e-20), 0.0, 0.0),
    MetalogBoundedness.BOUNDED: ((1e-20, 0.5, 1 - 1e-16), 0.0, 1.0),
}

# The coefficients of a three-quantile metalog drawn by the nightly profile of
# the derivative properties: strictly upper-bounded, d(-1e300) raised where
# cdf(-1e300) is 2e-151
_DRAWN_A = (1.36871484, 5.32195802, 6.65422953)


def _drawn(boundedness):
    """The drawn metalog's coefficients with the boundedness type, on (0, 1)."""
    params = SPTMetalogParameters(
        boundedness=boundedness, alpha=0.43, lower_bound=0.0, upper_bound=1.0
    )
    return SPTMetalog(metalog_params=params, a=jnp.asarray(_DRAWN_A))


_DRAWN = _drawn(MetalogBoundedness.STRICTLY_UPPER_BOUND)

# A steep bounded metalog, M(y) = 25 logit(y), on (-1e10, 0). Next to its upper
# bound e^M reaches 1e154, where (1 + e^M)^2 overflows, and then 1e299, where
# (U - L) e^M overflows too.
_STEEP_LOWER_BOUND = -1e10
_STEEP_A = (0.0, 25.0, 0.0)


def _steep(a=_STEEP_A):
    """The steep bounded metalog, or one on its bounds with coefficients a."""
    params = SPTMetalogParameters(
        boundedness=MetalogBoundedness.BOUNDED,
        alpha=_ALPHA,
        lower_bound=_STEEP_LOWER_BOUND,
        upper_bound=0.0,
    )
    return SPTMetalog(metalog_params=params, a=jnp.asarray(a))


def _three_quantile(boundedness):
    """The three-quantile metalog of _TAILS for the boundedness type."""
    triplet, lower_bound, upper_bound = _TAILS[boundedness]
    params = SPTMetalogParameters(
        boundedness=boundedness,
        alpha=_ALPHA,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
    )
    return fit_spt_metalog(jnp.asarray(triplet), params, precomputed_quantiles=True)


# (test name, a function that builds the metalog)
_CASES = [
    *(
        (boundedness.name.lower(), lambda b=boundedness: _three_quantile(b))
        for boundedness in MetalogBoundedness
    ),
    ("drawn_strictly_upper_bound", lambda: _DRAWN),
    (
        "drawn_strictly_lower_bound",
        lambda: _drawn(MetalogBoundedness.STRICTLY_LOWER_BOUND),
    ),
    ("drawn_bounded", lambda: _drawn(MetalogBoundedness.BOUNDED)),
    ("steep_bounded", _steep),
]


def _compiled(density):
    """Compile density with jax.jit, raising what the library's checks find."""
    checked = checkify.checkify(jax.jit(density))

    def run(values):
        error, result = checked(values)
        error.throw()
        return result

    return run


def _assert_densities(densities, what):
    """Assert each density is finite and not negative."""
    densities = np.asarray(densities)
    if not np.all(np.isfinite(densities) & (densities >= 0)):
        raise AssertionError(f"{what}: {densities}")


class MetalogDensityFarInATailTest(parameterized.TestCase):
    """Regression test: d doesn't raise far in a tail, and is unchanged elsewhere."""

    @parameterized.named_parameters(*_CASES)
    def test_density_far_in_a_tail_alone_does_not_raise(self, build):
        """The density d at each far value alone is finite, not an error (FR-040)."""
        m = build()
        for value in _FAR:
            _assert_densities(m.d(jnp.asarray(value)), f"d({value})")

    @parameterized.named_parameters(*_CASES)
    def test_density_in_a_batch_is_the_density_alone(self, build):
        """In a batch with the median, each far value's d is the one it has alone.

        Evaluated as it is, under jax.jit and under jax.vmap, with the same
        bits as each value alone (FR-045).
        """
        m = build()
        values = jnp.asarray([*_FAR, float(m.ppf(jnp.asarray(0.5)))])
        alone = np.array([m.d(value) for value in values])
        _assert_densities(alone, "alone")
        for how, density in (
            ("as it is", m.d),
            ("under jax.jit", _compiled(m.d)),
            ("under jax.vmap", jax.vmap(m.d)),
        ):
            np.testing.assert_array_equal(density(values), alone, err_msg=how)


# Probabilities in each tail. Where a density underflows above, it does at
# some of these: the unbounded metalog's at 1e-304, the strictly upper-bounded
# ones' in the lower tail, the strictly lower-bounded one's at 1 - 1e-15 and the
# largest float below 1. The density's formula overflows to NaN at the smallest
# normal float for the drawn lower-bounded and bounded metalogs, and from
# 1 - 1e-12 up for the steep one. The median is a control in every case.
_SMALLEST_NORMAL = float(np.finfo(np.float64).tiny)
_TAIL_PROBABILITIES = (
    _SMALLEST_NORMAL,
    1e-304,
    2e-151,
    1e-100,
    0.5,
    1 - 1e-12,
    1 - 1e-15,
    float(np.nextafter(1.0, 0.0)),
)

# (test name, a function that builds the metalog, a probability at which its
# density underflows to 0): the unbounded metalog's a / y overflows at 1e-304,
# and the drawn metalog's back-transform slope underflows at 2e-151
_UNDERFLOWS = [
    (
        "unbounded",
        lambda: _three_quantile(MetalogBoundedness.UNBOUNDED),
        1e-304,
    ),
    ("drawn_strictly_upper_bound", lambda: _DRAWN, 2e-151),
]


def _unbounded_spt(a):
    """An unbounded three-quantile metalog with coefficients a, fitted or not."""
    params = SPTMetalogParameters(
        boundedness=MetalogBoundedness.UNBOUNDED,
        alpha=_ALPHA,
        lower_bound=0.0,
        upper_bound=0.0,
    )
    return SPTMetalog(metalog_params=params, a=jnp.asarray(a))


# (test name, coefficients of an infeasible unbounded metalog, a probability at
# which its density is negative, minus zero or NaN). A slope of -1e10 makes
# M'(1e-300) = -1e310, which overflows to -inf, so the density is -0.0.
_INFEASIBLE = [
    ("negative", (0.0, -1.0, 0.0), 0.5),
    ("minus_zero", (0.0, -1e10, 0.0), 1e-300),
    ("nan", (0.0, float("nan"), 0.0), 0.5),
]


def _assert_not_nan(values, what):
    """Assert no value is NaN; a density here may be 0 or overflow to inf."""
    if np.any(np.isnan(np.asarray(values))):
        raise AssertionError(f"{what}: {values}")


class MetalogDensityAtATailProbabilityTest(parameterized.TestCase):
    """Regression test: pdf and logpdf don't raise where a density underflows."""

    @parameterized.named_parameters(*_CASES)
    def test_density_at_a_tail_probability_alone_does_not_raise(self, build):
        """At each tail probability alone, pdf and logpdf aren't an error (FR-040).

        The density isn't NaN and isn't negative, and nor is its log NaN.
        """
        m = build()
        for probability in _TAIL_PROBABILITIES:
            y = jnp.asarray(probability)
            density = m.pdf(y)
            _assert_not_nan(density, f"pdf({probability})")
            self.assertGreaterEqual(float(density), 0.0, f"pdf({probability})")
            _assert_not_nan(m.logpdf(y), f"logpdf({probability})")

    @parameterized.named_parameters(*_CASES)
    def test_densities_in_a_batch_are_the_densities_alone(self, build):
        """In a batch, each probability's pdf and logpdf are the ones it has alone.

        Evaluated as it is, under jax.jit and under jax.vmap, with the same
        bits as each probability alone (FR-045).
        """
        m = build()
        y = jnp.asarray(_TAIL_PROBABILITIES)
        for name in ("pdf", "logpdf"):
            function = getattr(m, name)
            alone = np.array([function(probability) for probability in y])
            for how, evaluate in (
                ("as it is", function),
                ("under jax.jit", _compiled(function)),
                ("under jax.vmap", jax.vmap(function)),
            ):
                np.testing.assert_array_equal(
                    evaluate(y), alone, err_msg=f"{name} {how}"
                )

    @parameterized.named_parameters(*_UNDERFLOWS)
    def test_underflowing_density_is_zero(self, build, probability):
        """The density that underflows is 0, and logpdf is its log, -inf.

        logpdf is the log of pdf, so it doesn't recover the finite log density
        that the logit scale would give there.
        """
        m = build()
        y = jnp.asarray(probability)
        self.assertEqual(float(m.pdf(y)), 0.0)
        self.assertEqual(float(m.logpdf(y)), -np.inf)

    @parameterized.named_parameters(*_INFEASIBLE)
    def test_infeasible_density_still_raises(self, a, probability):
        """A negative, minus zero or NaN density raises, as an infeasible fit's.

        Alone, under jax.jit and under jax.vmap, for pdf and for logpdf.
        """
        m = _unbounded_spt(a)
        y = jnp.asarray([probability])
        for name in ("pdf", "logpdf"):
            function = getattr(m, name)
            for how, evaluate in (
                ("alone", lambda v, f=function: f(v[0])),
                ("under jax.jit", _compiled(function)),
                ("under jax.vmap", jax.vmap(function)),
            ):
                with (
                    self.subTest(function=name, how=how),
                    self.assertRaisesRegex(
                        checkify.JaxRuntimeError, "Metalog PDF returned a"
                    ),
                ):
                    evaluate(y)


def _expected_log_density(m, probability):
    """The log density of a three-quantile metalog at y, from its own formula.

    M(y) = a0 + a1 L + a2 (y - 0.5) L with L = logit(y), so M'(y) is
    (a1 + a2 (y - 0.5) + a2 y (1 - y) L) / (y (1 - y)), and the density of X is
    1 / (M'(y) dX/dM). Written in logs, in NumPy, independently of the library,
    for the lower-bounded and bounded types.
    """
    a0, a1, a2 = np.asarray(m.a)
    y = np.float64(probability)
    logit = np.log(y) - np.log1p(-y)
    big_m = a0 + a1 * logit + a2 * (y - 0.5) * logit
    log_slope = (
        np.log(a1 + a2 * (y - 0.5) + a2 * y * (1 - y) * logit)
        - np.log(y)
        - np.log1p(-y)
    )
    if m.boundedness == MetalogBoundedness.STRICTLY_LOWER_BOUND:
        log_dx_dm = big_m
    else:
        width = float(m.upper_bound) - float(m.lower_bound)
        log_dx_dm = np.log(width) + big_m - 2 * np.logaddexp(0.0, big_m)
    return -log_slope - log_dx_dm


# (test name, a function that builds the metalog, a probability at which its
# density's formula overflows to NaN while the density itself is finite)
_OVERFLOWS = [
    (
        "drawn_strictly_lower_bound",
        lambda: _drawn(MetalogBoundedness.STRICTLY_LOWER_BOUND),
        _SMALLEST_NORMAL,
    ),
    ("drawn_bounded", lambda: _drawn(MetalogBoundedness.BOUNDED), _SMALLEST_NORMAL),
    ("steep_bounded", _steep, 1 - 1e-12),
]

# A value next to the steep metalog's upper bound, 0, whose cumulative
# probability, 1 - 5.8e-13, is one at which the density's formula overflows
_STEEP_NEAR_UPPER_BOUND = -1e-296

# The log density from the logit scale and the one from the formula above
# differ only by rounding: each sums terms near 700 in magnitude
_LOG_DENSITY_RTOL = 1e-12


class MetalogDensityWhereItsFormulaOverflowsTest(parameterized.TestCase):
    """Regression test: pdf, logpdf and d don't raise where the formula overflows."""

    @parameterized.named_parameters(*_OVERFLOWS)
    def test_density_is_the_one_its_log_gives(self, build, probability):
        """There pdf and logpdf are the finite density and its log (FR-040)."""
        m = build()
        y = jnp.asarray(probability)
        expected = _expected_log_density(m, probability)
        np.testing.assert_allclose(float(m.logpdf(y)), expected, rtol=_LOG_DENSITY_RTOL)
        # An absolute error e in the log is a relative error of about e in exp
        np.testing.assert_allclose(
            float(m.pdf(y)), np.exp(expected), rtol=_LOG_DENSITY_RTOL * abs(expected)
        )

    def test_density_too_large_for_a_float_is_inf(self):
        """Where the density exceeds the largest float, pdf is inf.

        logpdf is still the finite log density there.
        """
        m = _steep()
        y = jnp.asarray(1 - 1e-15)
        expected = _expected_log_density(m, 1 - 1e-15)
        self.assertGreater(expected, np.log(_LARGEST))
        self.assertEqual(float(m.pdf(y)), np.inf)
        np.testing.assert_allclose(float(m.logpdf(y)), expected, rtol=_LOG_DENSITY_RTOL)

    def test_density_at_a_value_is_pdf_at_its_probability(self):
        """Next to the steep metalog's upper bound, d(q) is pdf(cdf(q)), finite.

        Alone, in a batch with the median, under jax.jit and under jax.vmap,
        with the same bits (FR-045).
        """
        m = _steep()
        q = jnp.asarray(_STEEP_NEAR_UPPER_BOUND)
        density = m.d(q)
        _assert_densities(density, f"d({_STEEP_NEAR_UPPER_BOUND})")
        self.assertGreater(float(density), 0.0)
        np.testing.assert_array_equal(density, m.pdf(m.cdf(q)))
        values = jnp.asarray([_STEEP_NEAR_UPPER_BOUND, float(m.ppf(jnp.asarray(0.5)))])
        alone = np.array([m.d(value) for value in values])
        for how, evaluate in (
            ("as it is", m.d),
            ("under jax.jit", _compiled(m.d)),
            ("under jax.vmap", jax.vmap(m.d)),
        ):
            np.testing.assert_array_equal(evaluate(values), alone, err_msg=how)

    def test_infeasible_density_whose_formula_overflows_still_raises(self):
        """A negative slope whose formula overflows to NaN still raises.

        The steep metalog with its slope's sign flipped: at 1e-12 its density's
        formula is -inf / inf, and its log is the log of a negative slope.
        Alone, under jax.jit and under jax.vmap, for pdf and logpdf.
        """
        m = _steep(a=(0.0, -25.0, 0.0))
        y = jnp.asarray([1e-12])
        for name in ("pdf", "logpdf"):
            function = getattr(m, name)
            for how, evaluate in (
                ("alone", lambda v, f=function: f(v[0])),
                ("under jax.jit", _compiled(function)),
                ("under jax.vmap", jax.vmap(function)),
            ):
                with (
                    self.subTest(function=name, how=how),
                    self.assertRaisesRegex(
                        checkify.JaxRuntimeError, "Metalog PDF returned a"
                    ),
                ):
                    evaluate(y)


if __name__ == "__main__":
    absltest.main()
