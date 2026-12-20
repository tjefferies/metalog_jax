# Copyright: Travis Jefferies 2026
"""Regression tests: a saved term count must match the coefficients (defect D4).

A metalog file states its term count, ``num_terms``, beside its coefficients
``a``. Before the count was compared with the coefficients, a 5-coefficient
file whose count said 3 or 7 loaded, and the model's answers depended on the
count rather than on the coefficients (spec.md, Background, D4). A
three-quantile file states no count: its model always has three terms, and a
file whose ``a`` held 2 or 4 coefficients loaded too. Each is now refused with
the invalid-file error (FR-011; data-model.md, Saved file, steps 3 and 4).
Counts far above the 30-term limit are tested with the limit itself.
"""

from absl.testing import absltest, parameterized

from metalog_jax.metalog import Metalog, SPTMetalog
from tests.unit.base import saved_metalogs


class MetalogTermCountTest(parameterized.TestCase):
    """Metalog.loads refuses a term count that disagrees with the coefficients."""

    def test_the_saved_file_holds_the_term_count_and_its_coefficients(self):
        """The unedited file states 5 terms and holds 5 coefficients."""
        metalog = Metalog.loads(saved_metalogs.saved_text("metalog"))
        self.assertEqual(metalog.num_terms, saved_metalogs.NUM_TERMS)
        self.assertLen(metalog.a, saved_metalogs.NUM_TERMS)

    @parameterized.named_parameters(("_fewer_terms", 3), ("_more_terms", 7))
    def test_a_count_other_than_the_coefficients_is_refused(self, num_terms):
        """A count of 3 or 7 on five coefficients raises the invalid-file error."""
        text = saved_metalogs.edited_text(
            saved_metalogs.saved_text("metalog"),
            saved_metalogs.with_num_terms(num_terms),
        )
        saved_metalogs.assert_invalid_file_error(self, Metalog.loads, text)


class ThreeQuantileCoefficientCountTest(parameterized.TestCase):
    """SPTMetalog.loads refuses a file whose ``a`` doesn't hold three entries."""

    def test_the_saved_file_holds_three_coefficients_and_no_count(self):
        """The unedited file has no num_terms and three coefficients."""
        text = saved_metalogs.saved_text("three_quantile")
        self.assertNotIn("num_terms", text)
        self.assertLen(SPTMetalog.loads(text).a, saved_metalogs.SPT_NUM_TERMS)

    @parameterized.named_parameters(("_two", 2), ("_four", 4))
    def test_a_coefficient_count_other_than_three_is_refused(self, count):
        """Two or four coefficients raise the invalid-file error."""
        text = saved_metalogs.edited_text(
            saved_metalogs.saved_text("three_quantile"),
            saved_metalogs.with_coefficient_count(count),
        )
        saved_metalogs.assert_invalid_file_error(self, SPTMetalog.loads, text)


if __name__ == "__main__":
    absltest.main()
