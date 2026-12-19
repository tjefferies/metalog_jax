# Copyright: Travis Jefferies 2026
"""Tests for the term count of a marginal in a saved joint model.

A marginal's saved term count far above the 30-term limit is refused with
ValueError within the 5-second time limit for loading, before any work that
grows with the count. Before the limit existed, 2,000 and 4,000 terms took
seconds to load and 10**30 ended the process.
"""

import json
import time

import numpy as np
from absl.testing import parameterized
from jax.experimental import checkify

from metalog_jax.base import MetalogBoundedness, MetalogFitMethod, MetalogParameters
from metalog_jax.copula import MetalogCopula
from metalog_jax.copula.fit import fit_copula

# The spec's time limit for one load, in seconds
_LOAD_TIME_LIMIT_SECONDS = 5.0


class OversizedMarginalTermCountTest(parameterized.TestCase):
    """A joint-model file whose first marginal has too many terms is refused."""

    @classmethod
    def setUpClass(cls):
        """Fit a two-variable model and save its JSON."""
        super().setUpClass()
        data = np.random.default_rng(0).standard_normal((200, 2))
        params = MetalogParameters(
            boundedness=MetalogBoundedness.UNBOUNDED,
            lower_bound=0.0,
            upper_bound=0.0,
            method=MetalogFitMethod.Feasible,
            num_terms=3,
        )
        cls.text = fit_copula(data, params, [101, 205]).dumps()

    @parameterized.parameters(2000, 4000, 10**30)
    def test_loads_refuses_the_count_in_time(self, num_terms):
        """The count raises ValueError from MetalogCopula.loads within the limit."""
        payload = json.loads(self.text)
        payload["marginals"][0]["model"]["metalog_params"]["num_terms"] = num_terms
        text = json.dumps(payload)
        start = time.perf_counter()
        with self.assertRaises(ValueError) as caught:
            MetalogCopula.loads(text)
        self.assertLess(time.perf_counter() - start, _LOAD_TIME_LIMIT_SECONDS)
        # The invalid-file error, not a marginal's certificate failing
        self.assertNotIsInstance(caught.exception, checkify.JaxRuntimeError)
