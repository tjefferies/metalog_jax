# Copyright: Travis Jefferies 2026
"""Tests for the term count of a marginal in a saved joint model or scenario.

A marginal's saved term count far above the 30-term limit is refused with
ValueError within the 5-second time limit for loading, before any work that
grows with the count. Before the limit existed, 2,000 and 4,000 terms took
seconds to load and 10**30 ended the process.

The regression tests of defect D4 change one marginal of a valid joint-model
or scenario file of each family (tests/unit/copula/saved_models.py). Before
the count was compared with the coefficients, a metalog marginal of five
coefficients whose saved count said 3 or 7 loaded, and a three-quantile
marginal with 2 or 4 coefficients loaded. Each is now refused with the
invalid-file error (FR-011; data-model.md, Saved file, steps 3 and 4).
"""

import json
import time

import numpy as np
from absl.testing import parameterized
from jax.experimental import checkify

from metalog_jax.base import MetalogBoundedness, MetalogFitMethod, MetalogParameters
from metalog_jax.copula import MetalogCopula
from metalog_jax.copula.fit import fit_copula
from tests.unit.base import saved_metalogs
from tests.unit.copula import saved_models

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


class MarginalTermCountTest(parameterized.TestCase):
    """A count that disagrees with one marginal's coefficients is refused."""

    @parameterized.named_parameters(
        saved_metalogs.named_cases(
            family=saved_models.FAMILIES,
            kind=tuple(saved_models.LOADERS),
            num_terms=(3, 7),
        )
    )
    def test_a_metalog_marginal_count_other_than_its_coefficients_is_refused(
        self, family, kind, num_terms
    ):
        """A count of 3 or 7 on five coefficients raises the invalid-file error."""
        text = saved_models.edited_marginal_text(
            family,
            kind,
            saved_models.METALOG_POSITION,
            saved_metalogs.with_num_terms(num_terms),
        )
        saved_metalogs.assert_invalid_file_error(
            self, saved_models.LOADERS[kind].loads, text
        )

    @parameterized.named_parameters(
        saved_metalogs.named_cases(
            family=saved_models.FAMILIES,
            kind=tuple(saved_models.LOADERS),
            count=(2, 4),
        )
    )
    def test_a_three_quantile_marginal_without_three_coefficients_is_refused(
        self, family, kind, count
    ):
        """Two or four coefficients raise the invalid-file error."""
        text = saved_models.edited_marginal_text(
            family,
            kind,
            saved_models.THREE_QUANTILE_POSITION,
            saved_metalogs.with_coefficient_count(count),
        )
        saved_metalogs.assert_invalid_file_error(
            self, saved_models.LOADERS[kind].loads, text
        )

    @parameterized.named_parameters(
        saved_metalogs.named_cases(
            family=saved_models.FAMILIES, kind=tuple(saved_models.LOADERS)
        )
    )
    def test_the_unedited_file_loads(self, family, kind):
        """The file the edits start from loads, so only the edit is refused."""
        loaded = saved_models.LOADERS[kind].loads(saved_models.saved_text(family, kind))
        self.assertEqual(loaded.dumps(), saved_models.saved_text(family, kind))
