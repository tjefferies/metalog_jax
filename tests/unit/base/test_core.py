# Copyright: Travis Jefferies 2026
"""Tests for metalog_jax.base.core module."""

import itertools
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import parameterized

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogParameters,
    SPTMetalogParameters,
)
from metalog_jax.feasibility import TermOrder
from metalog_jax.metalog import Metalog, SPTMetalog


class TestCoreImport(unittest.TestCase):
    """Test that core class can be imported from the new module location."""

    def test_import_metalog_base(self):
        """Test MetalogBase can be imported."""
        from metalog_jax.base.core import MetalogBase

        self.assertTrue(callable(MetalogBase))


class TestMetalogBase(unittest.TestCase):
    """Tests for MetalogBase class."""

    def test_instantiation(self):
        """Test MetalogBase can be instantiated."""
        from metalog_jax.base.core import MetalogBase
        from metalog_jax.base.enums import MetalogBoundedness, MetalogFitMethod
        from metalog_jax.base.parameters import MetalogParameters

        params = MetalogParameters(
            boundedness=MetalogBoundedness.UNBOUNDED,
            lower_bound=0.0,
            upper_bound=0.0,
            method=MetalogFitMethod.OLS,
            num_terms=3,
        )
        a = jnp.array([1.0, 0.5, 0.1])

        metalog = MetalogBase(metalog_params=params, a=a)

        self.assertEqual(metalog.boundedness, MetalogBoundedness.UNBOUNDED)
        self.assertEqual(metalog.num_terms, 3)

    def test_properties(self):
        """Test MetalogBase properties work correctly."""
        from metalog_jax.base.core import MetalogBase
        from metalog_jax.base.enums import MetalogBoundedness, MetalogFitMethod
        from metalog_jax.base.parameters import MetalogParameters

        params = MetalogParameters(
            boundedness=MetalogBoundedness.BOUNDED,
            lower_bound=0.0,
            upper_bound=100.0,
            method=MetalogFitMethod.Lasso,
            num_terms=5,
        )
        a = jnp.array([1.0, 0.5, 0.1, 0.05, 0.02])

        metalog = MetalogBase(metalog_params=params, a=a)

        self.assertEqual(metalog.lower_bound, 0.0)
        self.assertEqual(metalog.upper_bound, 100.0)
        self.assertEqual(metalog.num_terms, 5)

    def test_static_transformations(self):
        """Test static transformation methods."""
        from metalog_jax.base.core import MetalogBase

        x = jnp.array([2.0, 3.0, 4.0])

        # Test strictly lower bound transform
        result = MetalogBase.strictly_lower_bound_quantile_transform(x, 1.0)
        expected = jnp.log(x - 1.0)
        self.assertTrue(jnp.allclose(result, expected))

        # Test strictly upper bound transform
        result = MetalogBase.strictly_upper_bound_quantile_transform(x, 5.0)
        expected = -jnp.log(5.0 - x)
        self.assertTrue(jnp.allclose(result, expected))

        # Test bounded transform
        result = MetalogBase.bounded_quantile_transform(x, 0.0, 5.0)
        expected = jnp.log((x - 0.0) / (5.0 - x))
        self.assertTrue(jnp.allclose(result, expected))

    def test_helper_terms(self):
        """Test helper term methods."""
        from metalog_jax.base.core import MetalogBase

        x = jnp.array([0.25, 0.5, 0.75])

        # Test delta term
        delta = MetalogBase.delta_term(x)
        self.assertTrue(jnp.allclose(delta, x - 0.5))

        # Test log term
        log_term = MetalogBase.log_term(x)
        self.assertTrue(jnp.allclose(log_term, jnp.log(x / (1 - x))))

        # Test product term
        product = MetalogBase.product_term(x)
        self.assertTrue(jnp.allclose(product, x * (1 - x)))


class TestMetalogBaseEquality(unittest.TestCase):
    """Tests for MetalogBase __eq__ method."""

    def _create_metalog_base(
        self,
        boundedness=None,
        lower_bound=0.0,
        upper_bound=0.0,
        method=None,
        num_terms=3,
        a=None,
    ):
        """Helper to create a MetalogBase instance."""
        from metalog_jax.base.core import MetalogBase
        from metalog_jax.base.enums import MetalogBoundedness, MetalogFitMethod
        from metalog_jax.base.parameters import MetalogParameters

        if boundedness is None:
            boundedness = MetalogBoundedness.UNBOUNDED
        if method is None:
            method = MetalogFitMethod.OLS
        if a is None:
            a = jnp.array([1.0, 0.5, 0.1])

        params = MetalogParameters(
            boundedness=boundedness,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            method=method,
            num_terms=num_terms,
        )
        return MetalogBase(metalog_params=params, a=a)

    def test_equal_metalog_instances(self):
        """Test that two identical MetalogBase instances are equal."""
        metalog1 = self._create_metalog_base()
        metalog2 = self._create_metalog_base()

        self.assertTrue(metalog1 == metalog2)

    def test_equal_metalog_different_a_values(self):
        """Test that metalogs with different coefficient arrays are not equal."""
        metalog1 = self._create_metalog_base(a=jnp.array([1.0, 0.5, 0.1]))
        metalog2 = self._create_metalog_base(a=jnp.array([1.0, 0.6, 0.1]))

        self.assertFalse(metalog1 == metalog2)

    def test_equal_metalog_different_boundedness(self):
        """Test that metalogs with different boundedness are not equal."""
        from metalog_jax.base.enums import MetalogBoundedness

        metalog1 = self._create_metalog_base(boundedness=MetalogBoundedness.UNBOUNDED)
        metalog2 = self._create_metalog_base(
            boundedness=MetalogBoundedness.STRICTLY_LOWER_BOUND
        )

        self.assertFalse(metalog1 == metalog2)

    def test_equal_metalog_different_method(self):
        """Test that metalogs with different methods are not equal."""
        from metalog_jax.base.enums import MetalogFitMethod

        metalog1 = self._create_metalog_base(method=MetalogFitMethod.OLS)
        metalog2 = self._create_metalog_base(method=MetalogFitMethod.Lasso)

        self.assertFalse(metalog1 == metalog2)

    def test_equal_metalog_different_num_terms(self):
        """Test that metalogs with different num_terms are not equal."""
        metalog1 = self._create_metalog_base(num_terms=3, a=jnp.array([1.0, 0.5, 0.1]))
        metalog2 = self._create_metalog_base(
            num_terms=5, a=jnp.array([1.0, 0.5, 0.1, 0.05, 0.02])
        )

        self.assertFalse(metalog1 == metalog2)

    def test_equal_metalog_different_bounds(self):
        """Test that metalogs with different bounds are not equal."""
        metalog1 = self._create_metalog_base(lower_bound=0.0, upper_bound=100.0)
        metalog2 = self._create_metalog_base(lower_bound=0.0, upper_bound=200.0)

        self.assertFalse(metalog1 == metalog2)

    def test_equal_with_non_metalog_returns_false(self):
        """Test that comparing MetalogBase with non-MetalogBase returns False."""
        metalog = self._create_metalog_base()

        self.assertFalse(metalog == "not a metalog")
        self.assertFalse(metalog == 42)
        self.assertFalse(metalog == None)

    def test_equal_with_subclass(self):
        """Test that MetalogBase can compare with its subclasses (Metalog)."""
        from metalog_jax.base.enums import MetalogBoundedness, MetalogFitMethod
        from metalog_jax.base.parameters import MetalogParameters
        from metalog_jax.metalog import Metalog

        params = MetalogParameters(
            boundedness=MetalogBoundedness.UNBOUNDED,
            lower_bound=0.0,
            upper_bound=0.0,
            method=MetalogFitMethod.OLS,
            num_terms=3,
        )
        a = jnp.array([1.0, 0.5, 0.1])

        metalog1 = Metalog(metalog_params=params, a=a)
        metalog2 = Metalog(metalog_params=params, a=a)

        self.assertTrue(metalog1 == metalog2)


# Keelin (2016) basis of a 7-term metalog in each term order: entry j says that a_j
# multiplies (y - 1/2)^p, times ln(y / (1 - y)) if has_logit. The orders differ in
# the 7th term, x^3 against x^3 L, so a 7-term model tells them apart.
_KEELIN_BASIS = {
    TermOrder.KEELIN_2016: (
        (0, False),
        (0, True),
        (1, True),
        (1, False),
        (2, False),
        (2, True),
        (3, False),
    ),
    TermOrder.METALOG_2: (
        (0, False),
        (0, True),
        (1, True),
        (1, False),
        (2, False),
        (2, True),
        (3, True),
    ),
}
# A feasible 7-term model in either order. Its scale polynomial is about 0.45 at
# y = 0 and 1, so M stays near 300 at |t| = 600 and exp(M) doesn't overflow.
_COEFFICIENTS = (0.5, 0.4, 0.1, 0.3, 0.2, 0.1, 0.05)
# A feasible SPT model: 3 terms, where both orders agree
_SPT_COEFFICIENTS = (0.5, 1.0, 0.25)
# Bounds at 0 (and the bounded upper bound at 1) keep the value's relative precision
# where it approaches a bound, so the deep tails test the logit evaluation rather
# than the rounding of a value next to a nonzero bound.
_BOUNDS = {
    MetalogBoundedness.UNBOUNDED: (0.0, 0.0),
    MetalogBoundedness.STRICTLY_LOWER_BOUND: (0.0, 0.0),
    MetalogBoundedness.STRICTLY_UPPER_BOUND: (0.0, 0.0),
    MetalogBoundedness.BOUNDED: (0.0, 1.0),
}
# Probabilities that ppf and logpdf take without rounding their logit
_INTERIOR_Y = (1e-6, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 1 - 1e-6)
# Logits where y rounds: to 1 above about 37, and 1 - y to 1 below about -37
_TAIL_T = (-600.0, -300.0, -100.0, -40.0, 40.0, 100.0, 300.0, 600.0)
_ROUND_TRIP_LIMIT = 600.0
_ROUND_TRIP_POINTS = 241

# (name, boundedness, term order, or None for an SPT metalog)
_LOGIT_CASES = (
    *(
        (f"{boundedness.name.lower()}_{order.name.lower()}", boundedness, order)
        for boundedness, order in itertools.product(_BOUNDS, _KEELIN_BASIS)
    ),
    ("spt_strictly_lower_bound", MetalogBoundedness.STRICTLY_LOWER_BOUND, None),
)


def _logit_model(boundedness, term_order):
    """Build a model and the Keelin (2016) basis that defines its quantile function.

    Args:
        boundedness: The model's MetalogBoundedness.
        term_order: The TermOrder of a 7-term Metalog, or None for an SPTMetalog.

    Returns:
        tuple: ``(model, coefficients, basis)``, with the basis as in
        ``_KEELIN_BASIS``.
    """
    lower, upper = _BOUNDS[boundedness]
    if term_order is None:
        params = SPTMetalogParameters(
            boundedness=boundedness, alpha=0.1, lower_bound=lower, upper_bound=upper
        )
        model = SPTMetalog(metalog_params=params, a=jnp.asarray(_SPT_COEFFICIENTS))
        basis = _KEELIN_BASIS[TermOrder.KEELIN_2016][: len(_SPT_COEFFICIENTS)]
        return model, _SPT_COEFFICIENTS, basis
    params = MetalogParameters(
        boundedness=boundedness,
        lower_bound=lower,
        upper_bound=upper,
        method=MetalogFitMethod.OLS,
        num_terms=len(_COEFFICIENTS),
        term_order=term_order,
    )
    model = Metalog(metalog_params=params, a=jnp.asarray(_COEFFICIENTS))
    return model, _COEFFICIENTS, _KEELIN_BASIS[term_order]


def _reference_unbounded_at_logit(coefficients, basis, t):
    """NumPy float64 M and log(dM/dt) at logit t, from the Keelin (2016) basis.

    M(y) = sum_j a_j (y - 1/2)^p_j [ln(y / (1 - y))], with ln(y / (1 - y))
    replaced by t, and y - 1/2 and y(1 - y) computed from t without rounding y.

    Args:
        coefficients: The coefficients a_j.
        basis: ``(p_j, has_logit_j)`` for each coefficient.
        t: Logits, a NumPy float64 array.

    Returns:
        tuple: ``(m, log_slope)``: M and log(dM/dt), with the shape of t.
    """
    # y - 1/2 from the larger of y and 1 - y, which doesn't underflow
    x = np.sign(t) * (1.0 / (1.0 + np.exp(-np.abs(t))) - 0.5)
    # dy/dt = y(1 - y), from log y + log(1 - y)
    dy_dt = np.exp(-np.logaddexp(0.0, t) - np.logaddexp(0.0, -t))
    m = np.zeros_like(t)
    slope = np.zeros_like(t)
    for a, (power, has_logit) in zip(coefficients, basis, strict=True):
        x_power = x**power
        dx_power_dt = power * x ** (power - 1) * dy_dt if power else 0.0
        if has_logit:
            m += a * x_power * t
            slope += a * (dx_power_dt * t + x_power)
        else:
            m += a * x_power
            slope += a * dx_power_dt
    return m, np.log(slope)


def _reference_to_support(m, boundedness, lower, upper):
    """NumPy float64 value X and log(dX/dM) for the unbounded quantile M.

    Args:
        m: Values of M, a NumPy float64 array.
        boundedness: The MetalogBoundedness of the back-transform.
        lower: The lower bound.
        upper: The upper bound.

    Returns:
        tuple: ``(x, log_dx_dm)``, with the shape of m.
    """
    if boundedness == MetalogBoundedness.STRICTLY_LOWER_BOUND:
        return lower + np.exp(m), m
    if boundedness == MetalogBoundedness.STRICTLY_UPPER_BOUND:
        return upper - np.exp(-m), -m
    if boundedness == MetalogBoundedness.BOUNDED:
        # sigmoid(M) and log sigmoid(+-M), stable for M of either sign
        sigmoid = np.exp(-np.logaddexp(0.0, -m))
        log_dx_dm = np.log(upper - lower) - np.logaddexp(0.0, -m) - np.logaddexp(0.0, m)
        return lower + (upper - lower) * sigmoid, log_dx_dm
    return m, np.zeros_like(m)


def _reference_at_logit(boundedness, term_order, t):
    """NumPy float64 quantile and log density at logit t (Keelin 2016).

    The log density of the value at y = sigmoid(t) is
    log y + log(1 - y) - log(dM/dt) - log(dX/dM).

    Args:
        boundedness: The model's MetalogBoundedness.
        term_order: The TermOrder of a 7-term Metalog, or None for an SPTMetalog.
        t: Logits.

    Returns:
        tuple: ``(x, logpdf)``, NumPy float64 arrays with the shape of t.
    """
    _, coefficients, basis = _logit_model(boundedness, term_order)
    t = np.asarray(t, dtype=np.float64)
    m, log_slope = _reference_unbounded_at_logit(coefficients, basis, t)
    lower, upper = _BOUNDS[boundedness]
    x, log_dx_dm = _reference_to_support(m, boundedness, lower, upper)
    log_dy_dt = -np.logaddexp(0.0, t) - np.logaddexp(0.0, -t)
    return x, log_dy_dt - log_slope - log_dx_dm


class MetalogLogitScaleTest(parameterized.TestCase):
    """_ppf_logit and _logpdf_logit evaluate the quantile and density at a logit.

    t = logit(y) on the probability scale. _ppf_logit(t) is the quantile at
    sigmoid(t), and _logpdf_logit(t) the log density of the value at that quantile.
    Tolerances follow contracts/python-api.md § Tolerances: a relative 1e-8 on
    quantiles and an absolute 1e-8 on log densities.
    """

    @parameterized.named_parameters(*_LOGIT_CASES)
    def test_ppf_logit_matches_ppf_in_interior(self, boundedness, term_order):
        """_ppf_logit(logit(y)) matches ppf(y) where y doesn't round."""
        model, _, _ = _logit_model(boundedness, term_order)
        y = np.asarray(_INTERIOR_Y)
        t = np.log(y) - np.log1p(-y)
        # Relative 1e-8, the quantile tolerance (contracts § Tolerances)
        np.testing.assert_allclose(
            model._ppf_logit(jnp.asarray(t)), model.ppf(jnp.asarray(y)), rtol=1e-8
        )

    @parameterized.named_parameters(*_LOGIT_CASES)
    def test_logpdf_logit_matches_logpdf_in_interior(self, boundedness, term_order):
        """_logpdf_logit(logit(y)) matches logpdf(y) where y doesn't round."""
        model, _, _ = _logit_model(boundedness, term_order)
        y = np.asarray(_INTERIOR_Y)
        t = np.log(y) - np.log1p(-y)
        # Absolute 1e-8 on the log density (contracts § Tolerances)
        np.testing.assert_allclose(
            model._logpdf_logit(jnp.asarray(t)),
            model.logpdf(jnp.asarray(y)),
            rtol=0.0,
            atol=1e-8,
        )

    @parameterized.named_parameters(*_LOGIT_CASES)
    def test_ppf_logit_matches_reference_in_tails(self, boundedness, term_order):
        """In the tails, where y rounds, _ppf_logit matches the NumPy reference."""
        model, _, _ = _logit_model(boundedness, term_order)
        expected, _ = _reference_at_logit(boundedness, term_order, _TAIL_T)
        # Relative 1e-8, the quantile tolerance (contracts § Tolerances)
        np.testing.assert_allclose(
            model._ppf_logit(jnp.asarray(_TAIL_T)), expected, rtol=1e-8
        )

    @parameterized.named_parameters(*_LOGIT_CASES)
    def test_logpdf_logit_matches_reference_in_tails(self, boundedness, term_order):
        """In the tails, where y rounds, _logpdf_logit matches the NumPy reference."""
        model, _, _ = _logit_model(boundedness, term_order)
        _, expected = _reference_at_logit(boundedness, term_order, _TAIL_T)
        # Absolute 1e-8 on the log density (contracts § Tolerances)
        np.testing.assert_allclose(
            model._logpdf_logit(jnp.asarray(_TAIL_T)), expected, rtol=0.0, atol=1e-8
        )

    @parameterized.named_parameters(*_LOGIT_CASES)
    def test_cdf_logit_inverts_ppf_logit(self, boundedness, term_order):
        """_cdf_logit(_ppf_logit(t)) recovers t for |t| up to 600."""
        model, _, _ = _logit_model(boundedness, term_order)
        upper_t = _ROUND_TRIP_LIMIT
        if boundedness == MetalogBoundedness.BOUNDED:
            # Near the upper bound 1 a value has only absolute precision, so 1 - x,
            # and with it t, is lost to rounding above a moderate t: the value
            # itself rounds, whatever computed it. Below t = 0 it approaches 0,
            # where it keeps its relative precision.
            upper_t = 0.0
        t = jnp.linspace(-_ROUND_TRIP_LIMIT, upper_t, _ROUND_TRIP_POINTS)
        # The bisection narrows to the float64 spacing of t, and rounding in M moves
        # it by a few spacings: about 4e-16 measured. 1e-12, relative and absolute
        # (for t near 0), leaves room for other backends.
        np.testing.assert_allclose(
            model._cdf_logit(model._ppf_logit(t)), t, rtol=1e-12, atol=1e-12
        )

    @parameterized.named_parameters(*_LOGIT_CASES)
    def test_logit_methods_work_under_jit_and_vmap(self, boundedness, term_order):
        """Both methods trace under jax.jit and map under jax.vmap, one t at a time."""
        model, _, _ = _logit_model(boundedness, term_order)
        t = jnp.asarray((*_TAIL_T, -2.0, 0.0, 2.0))
        for method in (model._ppf_logit, model._logpdf_logit):
            expected = method(t)
            # Compiled and batched code may fuse or reorder floating-point
            # operations: a relative 1e-12 allows that and nothing more
            np.testing.assert_allclose(jax.jit(method)(t), expected, rtol=1e-12)
            np.testing.assert_allclose(jax.vmap(method)(t), expected, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
