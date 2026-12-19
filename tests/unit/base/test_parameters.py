# Copyright: Travis Jefferies 2026
"""Tests for metalog_jax.base.parameters module.

The term-limit tests check that a metalog has from 2 to 30 terms wherever one is
made: creating parameters, fitting, a grid search with any fit method, and
loading a saved file. A saved term count far above the limit is refused within
the 5-second time limit for loading, before any work that grows with the count.
"""

import json
import tempfile
import time
import unittest
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from absl.testing import parameterized
from jax.experimental import checkify

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogInputData,
    MetalogParameters,
)
from metalog_jax.grid_search import fit_grid
from metalog_jax.metalog import Metalog, fit
from metalog_jax.regression import LassoParameters
from metalog_jax.utils import DEFAULT_Y

# The spec's time limit for one load, in seconds
_LOAD_TIME_LIMIT_SECONDS = 5.0

# Saved term counts that hung or ended the process before the limit existed
_OVERSIZED_TERM_COUNTS = (2000, 4000, 10**30)

# The error both ends of the term range give
_TERM_RANGE_MESSAGE = "num_terms must be an integer from 2 to 30"


def _unbounded(num_terms, method=MetalogFitMethod.Lasso):
    """Unbounded parameters with the given term count and fit method.

    Args:
        num_terms: The number of terms.
        method: The fit method.

    Returns:
        MetalogParameters: The parameters.
    """
    return MetalogParameters(
        boundedness=MetalogBoundedness.UNBOUNDED,
        lower_bound=0.0,
        upper_bound=0.0,
        method=method,
        num_terms=num_terms,
    )


class TestParametersImport(unittest.TestCase):
    """Test that parameter classes can be imported from the new module location."""

    def test_import_metalog_random_variable_parameters(self):
        """Test MetalogRandomVariableParameters can be imported."""
        from metalog_jax.base.parameters import MetalogRandomVariableParameters

        self.assertTrue(callable(MetalogRandomVariableParameters))

    def test_import_metalog_parameters_base(self):
        """Test MetalogParametersBase can be imported."""
        from metalog_jax.base.parameters import MetalogParametersBase

        self.assertTrue(callable(MetalogParametersBase))

    def test_import_metalog_parameters(self):
        """Test MetalogParameters can be imported."""
        from metalog_jax.base.parameters import MetalogParameters

        self.assertTrue(callable(MetalogParameters))

    def test_import_spt_metalog_parameters(self):
        """Test SPTMetalogParameters can be imported."""
        from metalog_jax.base.parameters import SPTMetalogParameters

        self.assertTrue(callable(SPTMetalogParameters))


class TestMetalogParametersBase(unittest.TestCase):
    """Tests for MetalogParametersBase class."""

    def test_instantiation(self):
        """Test MetalogParametersBase can be instantiated."""
        from metalog_jax.base.enums import MetalogBoundedness
        from metalog_jax.base.parameters import MetalogParametersBase

        params = MetalogParametersBase(
            boundedness=MetalogBoundedness.UNBOUNDED,
            lower_bound=0.0,
            upper_bound=0.0,
        )

        self.assertEqual(params.boundedness, MetalogBoundedness.UNBOUNDED)
        self.assertEqual(params.lower_bound, 0.0)
        self.assertEqual(params.upper_bound, 0.0)


class TestMetalogParameters(unittest.TestCase):
    """Tests for MetalogParameters class."""

    def test_instantiation(self):
        """Test MetalogParameters can be instantiated."""
        from metalog_jax.base.enums import MetalogBoundedness, MetalogFitMethod
        from metalog_jax.base.parameters import MetalogParameters

        params = MetalogParameters(
            boundedness=MetalogBoundedness.UNBOUNDED,
            lower_bound=0.0,
            upper_bound=0.0,
            method=MetalogFitMethod.OLS,
            num_terms=5,
        )

        self.assertEqual(params.method, MetalogFitMethod.OLS)
        self.assertEqual(params.num_terms, 5)

    def test_inherits_from_base(self):
        """Test MetalogParameters inherits from MetalogParametersBase."""
        from metalog_jax.base.parameters import MetalogParameters, MetalogParametersBase

        self.assertTrue(issubclass(MetalogParameters, MetalogParametersBase))


class TestSPTMetalogParameters(unittest.TestCase):
    """Tests for SPTMetalogParameters class."""

    def test_instantiation(self):
        """Test SPTMetalogParameters can be instantiated."""
        from metalog_jax.base.enums import MetalogBoundedness
        from metalog_jax.base.parameters import SPTMetalogParameters

        params = SPTMetalogParameters(
            boundedness=MetalogBoundedness.UNBOUNDED,
            lower_bound=0.0,
            upper_bound=0.0,
            alpha=0.1,
        )

        self.assertEqual(params.alpha, 0.1)

    def test_inherits_from_base(self):
        """Test SPTMetalogParameters inherits from MetalogParametersBase."""
        from metalog_jax.base.parameters import (
            MetalogParametersBase,
            SPTMetalogParameters,
        )

        self.assertTrue(issubclass(SPTMetalogParameters, MetalogParametersBase))


class TestMetalogRandomVariableParameters(unittest.TestCase):
    """Tests for MetalogRandomVariableParameters class."""

    def test_instantiation_with_jax_prng(self):
        """Test instantiation with JAX PRNG parameters."""
        from metalog_jax.base.parameters import MetalogRandomVariableParameters
        from metalog_jax.utils import JaxUniformDistributionParameters

        prng_params = JaxUniformDistributionParameters(seed=42)
        params = MetalogRandomVariableParameters(
            prng_params=prng_params,
            size=100,
        )

        self.assertEqual(params.size, 100)

    def test_validates_positive_size(self):
        """Test that size must be positive."""
        from metalog_jax.base.parameters import MetalogRandomVariableParameters
        from metalog_jax.utils import JaxUniformDistributionParameters

        prng_params = JaxUniformDistributionParameters(seed=42)

        with self.assertRaises(AssertionError):
            MetalogRandomVariableParameters(
                prng_params=prng_params,
                size=-1,
            )


class TermLimitTest(parameterized.TestCase):
    """Parameters hold from 2 to 30 terms, and a grid fits no more."""

    @parameterized.parameters(2, 30)
    def test_counts_in_the_range_are_accepted(self, num_terms):
        """2 and 30 terms, the ends of the range, make parameters."""
        self.assertEqual(_unbounded(num_terms).num_terms, num_terms)

    @parameterized.parameters(1, 31)
    def test_counts_outside_the_range_raise_the_same_error(self, num_terms):
        """1 and 31 terms raise one ValueError, which states the range."""
        with self.assertRaisesRegex(ValueError, _TERM_RANGE_MESSAGE):
            _unbounded(num_terms)

    def test_feasible_grid_refuses_more_than_30_terms(self):
        """A Feasible grid up to 31 terms raises ValueError, as OLS and Lasso do."""
        x = jnp.quantile(np.random.default_rng(0).standard_normal(500), DEFAULT_Y)
        with self.assertRaisesRegex(ValueError, "at most 30 terms"):
            fit_grid(
                x,
                DEFAULT_Y,
                _unbounded(5, MetalogFitMethod.Feasible),
                num_terms=[5, 31],
            )


class ThirtyTermLassoFitTest(unittest.TestCase):
    """A 30-term Lasso fit is saved and loaded; 31 terms are refused at each step.

    Only Lasso fits reach 30 terms: least-squares and Feasible fits raise the
    rank-deficient error from 27 or 28 terms on. This Lasso fit passes the
    feasibility certificate, so the test holds once every fit is certified.
    """

    @classmethod
    def setUpClass(cls):
        """Fit the 30-term model once and save its JSON."""
        super().setUpClass()
        samples = np.random.default_rng(0).standard_normal(5000)
        cls.data = MetalogInputData.from_values(
            jnp.asarray(samples),
            jnp.linspace(0.002, 0.998, 401),
            precomputed_quantiles=False,
        )
        cls.lasso = LassoParameters(lam=0.01, num_iters=1000)
        cls.model = fit(cls.data, _unbounded(30), cls.lasso)
        cls.text = cls.model.dumps()

    def _saved_with_term_count(self, num_terms, *, pad_coefficients):
        """The saved JSON with its term count replaced.

        Args:
            num_terms: The term count to write.
            pad_coefficients: Whether to add zero coefficients up to num_terms,
                so that only the limit is broken.

        Returns:
            str: The edited JSON.
        """
        payload = json.loads(self.text)
        payload["metalog_params"]["num_terms"] = num_terms
        if pad_coefficients:
            payload["a"] += [0.0] * (num_terms - len(payload["a"]))
        return json.dumps(payload)

    def test_30_terms_fit_save_and_load(self):
        """The fitted model loads from its file with the same terms and coefficients."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            self.model.save(path)
            loaded = Metalog.load(path)
        self.assertEqual(loaded.metalog_params.num_terms, 30)
        np.testing.assert_array_equal(loaded.a, self.model.a)

    def test_fit_refuses_31_terms(self):
        """Fitting with 31 terms raises the term range's ValueError."""
        with self.assertRaisesRegex(ValueError, _TERM_RANGE_MESSAGE):
            fit(self.data, _unbounded(31), self.lasso)

    def test_loads_refuses_31_terms(self):
        """A file of 31 terms and 31 coefficients raises ValueError on load."""
        text = self._saved_with_term_count(31, pad_coefficients=True)
        with self.assertRaisesRegex(ValueError, _TERM_RANGE_MESSAGE):
            Metalog.loads(text)

    def test_loads_refuses_an_oversized_term_count_in_time(self):
        """A term count far above 30 raises ValueError within the time limit."""
        for num_terms in _OVERSIZED_TERM_COUNTS:
            with self.subTest(num_terms=num_terms):
                text = self._saved_with_term_count(num_terms, pad_coefficients=False)
                start = time.perf_counter()
                with self.assertRaises(ValueError) as caught:
                    Metalog.loads(text)
                self.assertLess(time.perf_counter() - start, _LOAD_TIME_LIMIT_SECONDS)
                # The invalid-file error, not a check run on the oversized model
                self.assertNotIsInstance(caught.exception, checkify.JaxRuntimeError)


if __name__ == "__main__":
    unittest.main()
