# Copyright: Travis Jefferies 2026
"""Regression tests: every single fit is certified (defect D2).

Before every fit was certified, a least-squares or Lasso fit was checked only by
the grid check: its density had to be positive on DEFAULT_Y, from 0.001 to
0.999. A heavy-tailed fit can pass that and still decrease beyond the grid, so
it was returned though it isn't a valid distribution (spec.md, Background, D2).
Every fit now ends with the full feasibility certificate and raises the
infeasibility error, a ``checkify.JaxRuntimeError`` whose message says the
model failed the certificate and names ``MetalogFitMethod.Feasible`` as the
remedy (FR-002, FR-002b).

The cases are fixed by family, seed, shape and settings, the data coming from
``heavy_tailed_values`` in tests/property/strategies.py, the families of
property P-F5. One search, run on the code before every fit was certified, over
seeds 0 to 9, every family at shape 0 and every term count of P-F5, found the
first case for each boundedness type and term order where the least-squares and
the Lasso fit both returned, the certificate rejected the fit, the independent
monotonicity check decided it infeasible, and the Feasible method fitted the
same samples. It found one for every combination. ``FIRST_CASE`` is the one the
joint-model, grid-search and saved-text regression tests reuse.
"""

import functools
from typing import NamedTuple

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
)
from metalog_jax.feasibility import TermOrder
from metalog_jax.metalog import Metalog, fit
from metalog_jax.utils import DEFAULT_Y, NotFittedError
from tests.property import strategies
from tests.property.monotonicity import Verdict, monotonicity_verdict

# Each bound sits this fraction of the data's range beyond the data, so the
# bounds contain every sample
BOUND_MARGIN = 0.1
# What the infeasibility error says (spec FR-002b)
CERTIFICATE_MESSAGE = "feasibility certificate"
REMEDY_MESSAGE = "MetalogFitMethod.Feasible"


class HeavyTailedCase(NamedTuple):
    """A fixed heavy-tailed dataset and the settings it is fitted with.

    Attributes:
        family: One of strategies.HEAVY_TAILED_FAMILIES.
        seed: The seed heavy_tailed_values() draws the data with.
        shape: The shape heavy_tailed_values() draws the data with.
        boundedness: The MetalogBoundedness of the fit.
        term_order: The TermOrder of the fit.
        num_terms: The number of terms of the fit.
    """

    family: str
    seed: int
    shape: float
    boundedness: MetalogBoundedness
    term_order: TermOrder
    num_terms: int

    def values(self):
        """The case's samples, from heavy_tailed_values()."""
        return strategies.heavy_tailed_values(self.family, self.seed, self.shape)

    def data(self):
        """The fit input: the samples at DEFAULT_Y.

        Returns:
            MetalogInputData: The samples' quantiles at DEFAULT_Y.
        """
        return MetalogInputData.from_values(
            jnp.asarray(self.values()), DEFAULT_Y, precomputed_quantiles=False
        )

    def params(self, method):
        """The fit's parameters, with bounds BOUND_MARGIN beyond the data.

        Args:
            method: The MetalogFitMethod.

        Returns:
            MetalogParameters: The case's settings; a bound the type doesn't use
                is 0.
        """
        x = self.values()
        low, high = float(np.min(x)), float(np.max(x))
        margin = BOUND_MARGIN * (high - low)
        return MetalogParameters(
            boundedness=self.boundedness,
            method=method,
            lower_bound=low - margin
            if strategies.uses_lower(self.boundedness)
            else 0.0,
            upper_bound=high + margin
            if strategies.uses_upper(self.boundedness)
            else 0.0,
            num_terms=self.num_terms,
            term_order=self.term_order,
        )


def _cases(boundedness, family, seed, num_terms):
    """The case in each term order, which the search found at the same data."""
    return tuple(
        HeavyTailedCase(family, seed, 0.0, boundedness, order, num_terms)
        for order in (TermOrder.METALOG_2, TermOrder.KEELIN_2016)
    )


D2_CASES = (
    *_cases(MetalogBoundedness.UNBOUNDED, "student_t", 0, 12),
    *_cases(MetalogBoundedness.STRICTLY_LOWER_BOUND, "mixture", 1, 10),
    *_cases(MetalogBoundedness.STRICTLY_UPPER_BOUND, "student_t", 0, 12),
    *_cases(MetalogBoundedness.BOUNDED, "mixture", 1, 12),
)
# Unbounded, in the default Metalog 2.0 order, fitted by least squares
FIRST_CASE = D2_CASES[0]
FIRST_CASE_METHOD = MetalogFitMethod.OLS
# The least-squares coefficients of FIRST_CASE, recorded when the search found
# it, before every fit was certified; a fit refuses them now
FIRST_CASE_COEFFICIENTS = (
    -0.15583227156509766,
    -365.78453033348313,
    171.21934581568576,
    1466.9453029642393,
    -678.8117180569908,
    2347.031374243098,
    -874.0955355452319,
    -7490.770304904698,
    2447.4767031051097,
    -3535.1679412264707,
    818.3970614979509,
    7025.986585383511,
)


def first_case_metalog():
    """FIRST_CASE's least-squares fit, built by hand from its recorded coefficients.

    Returns:
        Metalog: The rejected fit, unchecked, as building by hand leaves it.
    """
    return Metalog(
        FIRST_CASE.params(FIRST_CASE_METHOD),
        jnp.asarray(FIRST_CASE_COEFFICIENTS, dtype=jnp.float64),
    )


def _named_cases(methods):
    """Named parameters for each case and method, for named_parameters."""
    return [
        {
            "testcase_name": (
                f"_{case.boundedness.name}_{case.term_order.name}_{method.name}"
            ),
            "case": case,
            "method": method,
        }
        for case in D2_CASES
        for method in methods
    ]


class SingleFitCertificationTest(parameterized.TestCase):
    """A least-squares or Lasso fit that decreases beyond the grid is refused."""

    def test_first_case_passes_the_grid_check_and_decreases(self):
        """The recorded fit passes the grid check yet is no distribution."""
        metalog = first_case_metalog()
        metalog.assert_fitted()
        a = np.asarray(metalog.a)
        self.assertFalse(strategies.is_certified(a, FIRST_CASE.term_order))
        self.assertIs(
            monotonicity_verdict(a, order=FIRST_CASE.term_order), Verdict.INFEASIBLE
        )

    @parameterized.named_parameters(
        _named_cases((MetalogFitMethod.OLS, MetalogFitMethod.Lasso))
    )
    def test_fit_raises_the_infeasibility_error(self, case, method):
        """The fit raises, naming the certificate and the Feasible method."""
        with self.assertRaises(checkify.JaxRuntimeError) as raised:
            fit(case.data(), case.params(method))
        message = str(raised.exception)
        self.assertIn(CERTIFICATE_MESSAGE, message)
        self.assertIn(REMEDY_MESSAGE, message)

    @parameterized.named_parameters(_named_cases((MetalogFitMethod.Feasible,)))
    def test_feasible_method_fits_the_same_samples(self, case, method):
        """The remedy works: a Feasible fit of the samples returns, certified."""
        metalog = fit(case.data(), case.params(method))
        self.assertTrue(strategies.is_certified(np.asarray(metalog.a), case.term_order))


# Seeds of Student-t samples whose least-squares fits, at FIRST_CASE's
# settings, the certificate accepts
ACCEPTED_SEEDS = (1, 4)


@functools.cache
def _accepted_coefficients():
    """Certified coefficients at FIRST_CASE's settings, one row per seed.

    Returns:
        jax.Array: The least-squares coefficients of each of ACCEPTED_SEEDS.
    """
    rows = []
    for seed in ACCEPTED_SEEDS:
        case = FIRST_CASE._replace(seed=seed)
        rows.append(fit(case.data(), case.params(FIRST_CASE_METHOD)).a)
    return jnp.stack(rows)


def _assert_certified_each(a):
    """Certify each row of a as a metalog with FIRST_CASE's settings, batched."""
    params = FIRST_CASE.params(FIRST_CASE_METHOD)
    return jax.vmap(lambda row: Metalog(params, row).assert_certified())(a)


def _assert_certified_compiled(a):
    """Certify a as a metalog with FIRST_CASE's settings, compiled."""
    return Metalog(FIRST_CASE.params(FIRST_CASE_METHOD), a).assert_certified()


class CertifyOnRequestTest(absltest.TestCase):
    """assert_certified certifies any metalog, compiled and batched (FR-002c)."""

    def setUp(self):
        """Fit the accepted coefficients and check the certificate accepts them."""
        super().setUp()
        self.accepted = _accepted_coefficients()
        for row in np.asarray(self.accepted):
            self.assertTrue(strategies.is_certified(row, FIRST_CASE.term_order))

    def assert_infeasibility_error(self, err):
        """Throwing a checkify error raises the infeasibility error."""
        with self.assertRaises(checkify.JaxRuntimeError) as raised:
            err.throw()
        message = str(raised.exception)
        self.assertIn(CERTIFICATE_MESSAGE, message)
        self.assertIn(REMEDY_MESSAGE, message)

    def test_metalog_without_coefficients_raises_not_fitted(self):
        """A metalog with no coefficients isn't fitted, so it can't be certified."""
        metalog = Metalog(
            FIRST_CASE.params(FIRST_CASE_METHOD), jnp.zeros((0,), dtype=jnp.float64)
        )
        with self.assertRaises(NotFittedError):
            metalog.assert_certified()

    def test_rejected_metalog_raises_the_infeasibility_error(self):
        """Called directly, it refuses the first case's coefficients."""
        with self.assertRaises(checkify.JaxRuntimeError) as raised:
            first_case_metalog().assert_certified()
        self.assertIn(CERTIFICATE_MESSAGE, str(raised.exception))

    def test_accepted_metalog_returns_nothing(self):
        """Called directly, it returns None for certified coefficients."""
        params = FIRST_CASE.params(FIRST_CASE_METHOD)
        self.assertIsNone(Metalog(params, self.accepted[0]).assert_certified())

    def test_compiled_call_raises_for_rejected_coefficients(self):
        """Under jax.jit, a rejected metalog gives the infeasibility error."""
        certify = checkify.checkify(jax.jit(_assert_certified_compiled))
        err, _ = certify(first_case_metalog().a)
        self.assert_infeasibility_error(err)

    def test_compiled_call_returns_for_accepted_coefficients(self):
        """Under jax.jit, an accepted metalog gives no error."""
        certify = checkify.checkify(jax.jit(_assert_certified_compiled))
        err, _ = certify(self.accepted[0])
        self.assertIsNone(err.get())

    def test_batched_call_raises_when_one_member_is_rejected(self):
        """Under jax.vmap, one rejected member gives the infeasibility error."""
        batch = jnp.stack([self.accepted[0], first_case_metalog().a])
        err, _ = checkify.checkify(_assert_certified_each)(batch)
        self.assert_infeasibility_error(err)

    def test_batched_call_returns_when_every_member_is_accepted(self):
        """Under jax.vmap, a batch of accepted members gives no error."""
        err, _ = checkify.checkify(_assert_certified_each)(self.accepted)
        self.assertIsNone(err.get())


if __name__ == "__main__":
    absltest.main()
