# Copyright: Travis Jefferies 2026
"""Regression tests: unused bounds and alpha are checked on load (defect D5).

A marginal's ``lower_bound`` and ``upper_bound`` are saved whether or not its
boundedness uses them, and a three-quantile marginal also saves its ``alpha``.
Before every saved number was checked on load, a non-finite or wrongly typed
value in a field the model doesn't read loaded, to a model whose ``dumps``
then failed, or raised JAX's ``TypeError`` (spec.md, Background, D5). Now each
is refused with the invalid-file error, in every field, used or not (FR-013;
data-model.md: Metalog parameters.lower_bound, upper_bound, Three-quantile
parameters.alpha). Both marginals of the saved files are unbounded
(tests/unit/copula/saved_models.py), so neither reads its bounds.
"""

import math

from absl.testing import absltest, parameterized

from metalog_jax.base import MetalogBoundedness
from tests.unit.base import saved_metalogs
from tests.unit.copula import saved_models

# Values a real-number field refuses (FR-013), by label: the non-finite numbers,
# which a saved file writes as the tokens NaN, Infinity and -Infinity, and the
# values of other kinds
_REFUSED_REALS = {
    "nan": math.nan,
    "infinity": math.inf,
    "minus_infinity": -math.inf,
    "text": "0.0",
    "true": True,
    "null": None,
    "list": [0.0],
}
# The unused fields, by label: the marginal's position and the parameter's name
_UNUSED_FIELDS = {
    "metalog_lower_bound": (saved_models.METALOG_POSITION, "lower_bound"),
    "metalog_upper_bound": (saved_models.METALOG_POSITION, "upper_bound"),
    "three_quantile_alpha": (saved_models.THREE_QUANTILE_POSITION, "alpha"),
}


def _setting_parameter(name, value):
    """An edit that sets one of a marginal's saved parameters.

    Args:
        name: The parameter's key in ``metalog_params``.
        value: The value to save.

    Returns:
        Callable[[dict], None]: The edit of the marginal's parsed model.
    """

    def edit(model):
        model["metalog_params"][name] = value

    return edit


class UnusedFieldTest(parameterized.TestCase):
    """A non-finite or wrongly typed unused field is an invalid file."""

    @parameterized.named_parameters(
        saved_metalogs.named_cases(
            family=saved_models.FAMILIES, kind=tuple(saved_models.LOADERS)
        )
    )
    def test_the_marginals_do_not_use_their_bounds(self, family, kind):
        """Both saved marginals are unbounded, and load from the unedited file."""
        loaded = saved_models.LOADERS[kind].loads(saved_models.saved_text(family, kind))
        marginals = loaded.marginals if kind == "joint" else loaded.parent.marginals
        for marginal in marginals:
            self.assertEqual(marginal.boundedness, MetalogBoundedness.UNBOUNDED)

    @parameterized.named_parameters(
        saved_metalogs.named_cases(
            family=saved_models.FAMILIES,
            kind=tuple(saved_models.LOADERS),
            field=_UNUSED_FIELDS,
            value=_REFUSED_REALS,
        )
    )
    def test_a_refused_value_raises_the_invalid_file_error(
        self, family, kind, field, value
    ):
        """The loader raises the invalid-file error for the unused field."""
        position, name = field
        text = saved_models.edited_marginal_text(
            family, kind, position, _setting_parameter(name, value)
        )
        saved_metalogs.assert_invalid_file_error(
            self, saved_models.LOADERS[kind].loads, text
        )


if __name__ == "__main__":
    absltest.main()
