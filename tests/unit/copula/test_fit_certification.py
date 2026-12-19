# Copyright: Travis Jefferies 2026
"""Regression tests: every joint-model marginal is certified (defect D2).

Before every marginal was certified, ``fit_copula`` fitted a least-squares
column with ``fit``, which checked only the density on DEFAULT_Y, so a marginal
that decreases beyond the grid joined the model (spec.md, Background, D2). Now
every column's marginal passes the full certificate, or the fit raises the
infeasibility error; on a direct call the message starts ``column {i}:``, the
first failing column's zero-based position (FR-003). A batch is all or nothing
and raises the error of the first dataset that fails alone (FR-003a).

The failing column holds the first case of the single-fit regression test,
tests/unit/base/test_fit_certification.py: a Student-t sample whose 12-term
least-squares fit passes the grid check and fails the certificate. The other
columns are Student-t samples of the same family whose fit by the same
settings is certified, as a check on the code before every marginal was
certified found (a standard normal sample of 200 rows is not: its 12-term
least-squares fit also fails the certificate). Both families are fitted, at dimension 2 with the failing column
first or last, and at dimension 4 with it last.
"""

import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from jax.experimental import checkify

from metalog_jax.copula.enums import CopulaFamily
from metalog_jax.copula.fit import fit_copula
from tests.property import strategies
from tests.unit.base.test_fit_certification import (
    CERTIFICATE_MESSAGE,
    FIRST_CASE,
    FIRST_CASE_METHOD,
)

# The ordinary columns' (family, seed, shape), one per column: samples whose
# fit by FIRST_CASE's settings the certificate accepts
_ORDINARY_SAMPLES = (
    ("student_t", 1, 0.0),
    ("student_t", 4, 0.0),
    ("student_t", 5, 0.0),
    ("student_t", 6, 0.0),
)
# Every column is fitted with FIRST_CASE's least-squares settings
_ENTRY = FIRST_CASE.params(FIRST_CASE_METHOD)


def _dataset(dim, failing=()):
    """An (n, dim) dataset whose columns in failing hold FIRST_CASE's samples.

    Args:
        dim: Number of columns.
        failing: The positions of the columns that hold FIRST_CASE's samples.

    Returns:
        np.ndarray: The _ORDINARY_SAMPLES columns, except those in failing.
    """
    return np.column_stack(
        [
            FIRST_CASE.values()
            if column in failing
            else strategies.heavy_tailed_values(*_ORDINARY_SAMPLES[column])
            for column in range(dim)
        ]
    )


def _fit(data, family):
    """Fit data with _ENTRY for every column and IDs 0 to d - 1."""
    dim = data.shape[-1]
    return fit_copula(jnp.asarray(data), _ENTRY, list(range(dim)), family=family)


def _family_cases(cases):
    """Named parameters for each case and family, for named_parameters."""
    return [
        {"testcase_name": f"_{name}_{family.name}", "family": family, **case}
        for name, case in cases
        for family in CopulaFamily
    ]


class FitCopulaCertificationTest(parameterized.TestCase):
    """A marginal the certificate rejects makes fit_copula raise."""

    @parameterized.named_parameters(_family_cases([("d4", {"dim": 4})]))
    def test_ordinary_columns_fit(self, family, dim):
        """Without the failing column the same settings fit."""
        model = _fit(_dataset(dim), family)
        self.assertLen(model.marginals, dim)

    @parameterized.named_parameters(
        _family_cases(
            [
                ("d2_first", {"dim": 2, "column": 0}),
                ("d2_last", {"dim": 2, "column": 1}),
                ("d4_last", {"dim": 4, "column": 3}),
            ]
        )
    )
    def test_rejected_marginal_names_its_column(self, family, dim, column):
        """The fit raises the infeasibility error naming the failing column."""
        with self.assertRaisesRegex(
            checkify.JaxRuntimeError,
            rf"(?s)^column {column}: .*{CERTIFICATE_MESSAGE}",
        ):
            _fit(_dataset(dim, failing=(column,)), family)

    @parameterized.named_parameters(_family_cases([("d2", {"dim": 2})]))
    def test_first_failing_column_is_named(self, family, dim):
        """With every column failing, the first is named."""
        with self.assertRaisesRegex(checkify.JaxRuntimeError, r"^column 0: "):
            _fit(_dataset(dim, failing=range(dim)), family)

    @parameterized.named_parameters(_family_cases([("d2", {"dim": 2})]))
    def test_batch_raises_the_first_failing_datasets_error(self, family, dim):
        """A batch raises the error the first failing dataset raises alone."""
        datasets = [
            _dataset(dim),
            _dataset(dim, failing=(1,)),
            _dataset(dim, failing=(0,)),
        ]
        with self.assertRaises(checkify.JaxRuntimeError) as alone:
            _fit(datasets[1], family)
        with self.assertRaises(checkify.JaxRuntimeError) as batch:
            _fit(np.stack(datasets), family)
        self.assertEqual(str(batch.exception), str(alone.exception))


if __name__ == "__main__":
    absltest.main()
