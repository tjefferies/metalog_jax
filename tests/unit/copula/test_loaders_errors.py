# Copyright: Travis Jefferies 2026
"""Regression tests: the joint-model and scenario loaders' error types (D5).

The joint-model and scenario loaders document one error for a malformed file,
the invalid-file error, a ``ValueError`` (FR-012). Before every saved number
was checked on load, a coefficient or a bound that wasn't a number reached
JAX and raised its ``TypeError`` instead (spec.md, Background, D5). The tests
change one marginal of a valid file of each family
(tests/unit/copula/saved_models.py) and load it with ``MetalogCopula.loads``
or ``ConditionalMetalogCopula.loads``.

A file with a missing top-level field already raises the invalid-file error,
not the ``KeyError`` the metalog loaders keep (FR-012); those tests pass
before the fix and guard the behaviour.
"""

import json

from absl.testing import absltest, parameterized

from tests.unit.base import saved_metalogs
from tests.unit.copula import saved_models

# Values that aren't numbers, by label
_NON_NUMERIC = {"text": "1.0", "null": None}
# Where a number is replaced: the marginal's position, and the edit that puts a
# value in its place
_NUMERIC_FIELDS = {
    "metalog_coefficient": (saved_models.METALOG_POSITION, ("a", 1)),
    "three_quantile_coefficient": (saved_models.THREE_QUANTILE_POSITION, ("a", 1)),
    "lower_bound": (saved_models.METALOG_POSITION, ("metalog_params", "lower_bound")),
    "upper_bound": (
        saved_models.THREE_QUANTILE_POSITION,
        ("metalog_params", "upper_bound"),
    ),
}
# Each kind of file's top-level fields, as dumps writes them
_TOP_LEVEL_FIELDS = {
    "joint": (
        "format",
        "format_version",
        "family",
        "estimator",
        "variable_ids",
        "marginals",
        "parameters",
    ),
    "scenario": ("format", "format_version", "parent", "modes", "lower", "upper"),
}


def _replacing(path, value):
    """An edit that puts a value at a path in a marginal's saved model.

    Args:
        path: The keys and index leading to the value, such as ("a", 1).
        value: The value to put there.

    Returns:
        Callable[[dict], None]: The edit of the marginal's parsed model.
    """

    def edit(model):
        *parents, last = path
        for key in parents:
            model = model[key]
        model[last] = value

    return edit


def _missing_field_cases():
    """Named parameters: each family, kind of file and top-level field."""
    return [
        case | {"testcase_name": f"{case['testcase_name']}_{field}", "field": field}
        for case in saved_metalogs.named_cases(
            family=saved_models.FAMILIES, kind=tuple(saved_models.LOADERS)
        )
        for field in _TOP_LEVEL_FIELDS[case["kind"]]
    ]


class NonNumericValueTest(parameterized.TestCase):
    """A coefficient or a bound that isn't a number is an invalid file."""

    @parameterized.named_parameters(
        saved_metalogs.named_cases(
            family=saved_models.FAMILIES,
            kind=tuple(saved_models.LOADERS),
            field=_NUMERIC_FIELDS,
            value=_NON_NUMERIC,
        )
    )
    def test_a_non_numeric_value_raises_the_invalid_file_error(
        self, family, kind, field, value
    ):
        """The loader raises the invalid-file error, not JAX's TypeError."""
        position, path = field
        text = saved_models.edited_marginal_text(
            family, kind, position, _replacing(path, value)
        )
        saved_metalogs.assert_invalid_file_error(
            self, saved_models.LOADERS[kind].loads, text
        )


class MissingTopLevelFieldTest(parameterized.TestCase):
    """A joint-model or scenario file without a top-level field is invalid."""

    @parameterized.named_parameters(
        saved_metalogs.named_cases(
            family=saved_models.FAMILIES, kind=tuple(saved_models.LOADERS)
        )
    )
    def test_the_fields_are_those_dumps_writes(self, family, kind):
        """The listed fields are exactly the saved file's top-level fields."""
        document = json.loads(saved_models.saved_text(family, kind))
        self.assertCountEqual(document, _TOP_LEVEL_FIELDS[kind])

    @parameterized.named_parameters(_missing_field_cases())
    def test_a_missing_field_raises_the_invalid_file_error(self, family, kind, field):
        """The loader raises the invalid-file error, not KeyError."""
        document = json.loads(saved_models.saved_text(family, kind))
        del document[field]
        saved_metalogs.assert_invalid_file_error(
            self, saved_models.LOADERS[kind].loads, json.dumps(document)
        )


if __name__ == "__main__":
    absltest.main()
