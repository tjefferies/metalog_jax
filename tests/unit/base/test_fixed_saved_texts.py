# Copyright: Travis Jefferies 2026
"""Loading fixed saved texts of a single metalog (P-X13; FR-005, FR-015).

Loading a saved metalog runs the full feasibility certificate, so a text whose
coefficients fail it is refused with the infeasibility error, while a text an
earlier release wrote, whose fit the certificate accepts, loads and saves back
unchanged. The texts are fixed files in tests/unit/base/data/, so the tests do
not change when the library does:

- release_302_metalog.json was written by release 3.0.2's own ``save``, run
  with only metalog-jax 3.0.2 installed. It is the seven-term,
  strictly-lower-bounded (bound 0) least-squares fit of the values
  2.0, 3.1, 3.9, 4.6, 5.4, 6.5, 8.2, 11.0 and 15.5 given as the quantiles at
  0.05, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9 and 0.95.
- rejected_fit_metalog.json was written by ``first_case_metalog().save`` from
  tests/unit/base/test_fit_certification.py: the least-squares fit of the
  single-fit regression test's first case, which passes the grid check yet
  decreases beyond it.
"""

from pathlib import Path

import numpy as np
from absl.testing import absltest
from jax.experimental import checkify

from metalog_jax.feasibility import TermOrder
from metalog_jax.metalog import Metalog
from tests.property import strategies
from tests.unit.base.test_fit_certification import (
    CERTIFICATE_MESSAGE,
    REMEDY_MESSAGE,
    first_case_metalog,
)

DATA = Path(__file__).resolve().parent / "data"
RELEASE_302_TEXT = DATA / "release_302_metalog.json"
REJECTED_FIT_TEXT = DATA / "rejected_fit_metalog.json"


class FixedSavedTextsTest(absltest.TestCase):
    """A saved metalog loads only if the certificate accepts it."""

    def test_release_302_text_loads_and_saves_back_unchanged(self):
        """Release 3.0.2's text loads, certified, and dumps to the same text."""
        text = RELEASE_302_TEXT.read_text()
        metalog = Metalog.loads(text)
        self.assertTrue(
            strategies.is_certified(np.asarray(metalog.a), TermOrder.METALOG_2)
        )
        self.assertEqual(metalog.dumps(), text)

    def test_rejected_fit_text_is_the_first_case(self):
        """The rejected text holds the regression test's first case, unchanged."""
        self.assertEqual(REJECTED_FIT_TEXT.read_text(), first_case_metalog().dumps())

    def test_loading_the_rejected_fit_raises_the_infeasibility_error(self):
        """Loading refuses the text, naming the certificate and the remedy."""
        with self.assertRaises(checkify.JaxRuntimeError) as raised:
            Metalog.loads(REJECTED_FIT_TEXT.read_text())
        message = str(raised.exception)
        self.assertIn(CERTIFICATE_MESSAGE, message)
        self.assertIn(REMEDY_MESSAGE, message)


if __name__ == "__main__":
    absltest.main()
