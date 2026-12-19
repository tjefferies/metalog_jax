"""Regression test: a grid search's feasible mark agrees with the single fit.

``fit_grid`` marks each fit feasible by the full certificate (FR-004). Before
every single fit was certified, ``fit`` checked only the grid check, so a
heavy-tailed fit could be marked infeasible by the grid and still be returned
by ``fit`` (spec.md, Background, D2). This is the fixed-case counterpart of
property P-F7 in tests/property/test_feasibility_properties.py: on a fixed set
of datasets, the mark is true exactly when ``fit`` returns and false exactly
when it raises the infeasibility error.

The datasets are fitted with the settings of the first case of the single-fit
regression test, tests/unit/base/test_fit_certification.py, and are drawn by
``heavy_tailed_values`` in tests/property/strategies.py: that case itself, which
passes the grid check and fails the certificate, so its mark is false; a
Student-t sample whose fit the certificate accepts; and a lognormal sample whose
fit fails the grid check too.
"""
# Copyright: Travis Jefferies 2026

import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from jax.experimental import checkify

from metalog_jax.base import MetalogFitMethod, MetalogInputData
from metalog_jax.grid_search import fit_grid
from metalog_jax.metalog import fit
from metalog_jax.utils import DEFAULT_Y
from tests.property import strategies
from tests.unit.base.test_fit_certification import FIRST_CASE

# (family, seed, shape) of each dataset, FIRST_CASE first
DATASETS = (
    (FIRST_CASE.family, FIRST_CASE.seed, FIRST_CASE.shape),
    ("student_t", 1, 0.0),
    ("lognormal", 0, 0.0),
)


def _single_fit_returns(x, params):
    """Whether fit of the samples returns, or raises the infeasibility error.

    Args:
        x: The samples.
        params: The fit's MetalogParameters.

    Returns:
        bool: True if fit returns a model, False if it raises a
            ``checkify.JaxRuntimeError``.
    """
    data = MetalogInputData.from_values(
        jnp.asarray(x), DEFAULT_Y, precomputed_quantiles=False
    )
    try:
        fit(data, params)
    except checkify.JaxRuntimeError:
        return False
    return True


class GridMarkTest(parameterized.TestCase):
    """The grid's feasible mark agrees with the single fit on fixed datasets."""

    @parameterized.named_parameters(
        ("_OLS", MetalogFitMethod.OLS), ("_Lasso", MetalogFitMethod.Lasso)
    )
    def test_mark_is_true_exactly_when_the_single_fit_returns(self, method):
        """Each mark matches fit; the first case's mark is false."""
        params = FIRST_CASE.params(method)
        samples = np.stack([strategies.heavy_tailed_values(*d) for d in DATASETS])
        result = fit_grid(samples, DEFAULT_Y, params, precomputed_quantiles=False)
        marks = np.asarray(result.feasible)
        self.assertFalse(marks[0], "the first case's fit fails the certificate")
        for dataset, x, mark in zip(DATASETS, samples, marks, strict=True):
            self.assertEqual(
                bool(mark),
                _single_fit_returns(x, params),
                f"dataset {dataset}: the grid marks it {bool(mark)}",
            )


if __name__ == "__main__":
    absltest.main()
