# Copyright: Travis Jefferies 2026
"""Loading fixed saved joint models and scenarios (P-X13; FR-005).

Loading a saved joint model or scenario runs the full feasibility certificate
on each marginal, so a text with a marginal the certificate rejects is refused
with the infeasibility error, its message starting with the marginal's
zero-based position. The texts are fixed files in tests/unit/copula/data/, so
the tests do not change when the library does. For each family, the valid
model was fitted with ``fit_copula`` to three columns of
``heavy_tailed_values("student_t", seed, 0.0)`` from
tests/property/strategies.py, at seeds 1, 4 and 5, each marginal unbounded
and fitted by the Feasible method at five terms, with variable ids 0, 1 and
2; the scenario conditions variable 0 to equal 0.5 and leaves the others free.
In each saved text, the entry of marginal 1 (the scenario's parent's, for a
scenario) was then replaced by the saved form of ``first_case_metalog()`` from
tests/unit/base/test_fit_certification.py, the single-fit regression test's
first case, which passes the grid check yet decreases beyond it.
"""

import re
from pathlib import Path

from absl.testing import absltest, parameterized
from jax.experimental import checkify

from metalog_jax.copula import (
    CopulaFamily,
    EmpiricalBetaConditionalMetalogCopula,
    EmpiricalBetaMetalogCopula,
    StudentTConditionalMetalogCopula,
    StudentTMetalogCopula,
)
from tests.unit.base.test_fit_certification import CERTIFICATE_MESSAGE

DATA = Path(__file__).resolve().parent / "data"
# The zero-based position of the replaced marginal in every text
REJECTED_POSITION = 1
# Each family's joint-model and scenario loaders
LOADERS = {
    CopulaFamily.EMPIRICAL_BETA: {
        "joint": EmpiricalBetaMetalogCopula,
        "scenario": EmpiricalBetaConditionalMetalogCopula,
    },
    CopulaFamily.STUDENT_T: {
        "joint": StudentTMetalogCopula,
        "scenario": StudentTConditionalMetalogCopula,
    },
}


def _named_texts():
    """Named parameters for each family and kind of text, for named_parameters."""
    return [
        {
            "testcase_name": f"_{family.name}_{kind}",
            "loader": loader,
            "path": DATA / f"rejected_marginal_{family.name.lower()}_{kind}.json",
        }
        for family, loaders in LOADERS.items()
        for kind, loader in loaders.items()
    ]


class FixedSavedTextsTest(parameterized.TestCase):
    """A saved joint model or scenario loads only if every marginal is certified."""

    @parameterized.named_parameters(_named_texts())
    def test_loading_a_rejected_marginal_raises_the_infeasibility_error(
        self, loader, path
    ):
        """Loading refuses the text and names the rejected marginal's position."""
        with self.assertRaisesRegex(
            checkify.JaxRuntimeError,
            rf"(?s)^marginal {REJECTED_POSITION}: .*{re.escape(CERTIFICATE_MESSAGE)}",
        ):
            loader.loads(path.read_text())


if __name__ == "__main__":
    absltest.main()
