# Copyright: Travis Jefferies 2026
"""The metalog loaders refuse a value of the wrong kind in every field.

``Metalog.loads`` and ``SPTMetalog.loads`` read a saved file whose every field
has a kind: a real number, a whole number, a list or an object. A value of
another kind, or a non-finite number, is refused with the invalid-file error, a
``ValueError`` that isn't the infeasibility error, in every field, including
the bounds and ``alpha`` that the model doesn't read. Before the loaders checked
each field, a text coefficient reached JAX and raised its ``TypeError``, a
non-finite unused bound loaded to a model whose ``dumps`` wrote a token no JSON
reader takes, and a decimal or a boolean where a whole number belongs loaded as
the enum member it equals. A missing top-level field keeps its ``KeyError``
(tests/unit/base/test_loads_errors.py).
"""

import json
import math

from absl.testing import absltest, parameterized

from metalog_jax.feasibility.engine import TermOrder
from metalog_jax.metalog import Metalog
from tests.unit.base import saved_metalogs

# Values a real-number field refuses, by label: the non-finite numbers, which a
# saved file writes as the tokens NaN, Infinity and -Infinity, a whole number
# too large for a float, and the values of other kinds
_REFUSED_REALS = {
    "nan": math.nan,
    "infinity": math.inf,
    "minus_infinity": -math.inf,
    "too_large_for_a_float": 10**400,
    "text": "0.5",
    "true": True,
    "null": None,
    "list": [0.5],
    "object": {"value": 0.5},
}
# Each loader's real-number fields, by label: the path to the value
_REAL_FIELDS = {
    "metalog": {
        "coefficient": ("a", 1),
        "lower_bound": ("metalog_params", "lower_bound"),
        "upper_bound": ("metalog_params", "upper_bound"),
    },
    "three_quantile": {
        "coefficient": ("a", 1),
        "lower_bound": ("metalog_params", "lower_bound"),
        "upper_bound": ("metalog_params", "upper_bound"),
        "alpha": ("metalog_params", "alpha"),
    },
}
# Each loader's whole-number fields: the term count and the enum values
_WHOLE_FIELDS = {
    "metalog": ("boundedness", "method", "num_terms", "term_order"),
    "three_quantile": ("boundedness",),
}
# Values a whole-number field refuses besides the decimal equal to it, by label
_REFUSED_WHOLES = {
    "true": True,
    "false": False,
    "text": "1",
    "null": None,
    "list": [1],
}
# Coefficients that aren't a flat list of numbers, by label: each takes the
# saved list and returns what replaces it
_MALFORMED_COEFFICIENTS = {
    "nested": lambda a: [[value] for value in a],
    "single_value": lambda a: a[0],
    "object": lambda a: {"a": a},
    "text": lambda a: json.dumps(a),
}
# Documents that aren't a JSON object, by label
_NOT_OBJECTS = {"list": [], "number": 1, "text": "a", "null": None}
_UNKNOWN_FIELD = "unknown_field"


def _setting(path, value):
    """An edit that puts a value at a path in a parsed metalog file.

    Args:
        path: The keys and index leading to the value, such as ("a", 1).
        value: The value to put there.

    Returns:
        Callable[[dict], None]: The edit of the parsed file.
    """

    def edit(document):
        *parents, last = path
        for key in parents:
            document = document[key]
        document[last] = value

    return edit


def _real_field_cases():
    """Named parameters: each loader, its real-number fields and refused values."""
    return [
        case
        for loader, fields in _REAL_FIELDS.items()
        for case in saved_metalogs.named_cases(
            loader={loader: loader}, field=fields, value=_REFUSED_REALS
        )
    ]


def _whole_field_cases(**axes):
    """Named parameters: each loader and its whole-number fields, with more axes.

    Args:
        **axes: Further axes, as ``saved_metalogs.named_cases`` takes them.

    Returns:
        list[dict]: One case per loader, field and combination of the axes.
    """
    return [
        case
        for loader, fields in _WHOLE_FIELDS.items()
        for case in saved_metalogs.named_cases(
            loader={loader: loader}, field=fields, **axes
        )
    ]


def _with_repeated_key(text, key, value):
    """A saved text whose object holding ``key`` writes it a second time.

    Args:
        text: A saved text.
        key: A top-level key, or a key of ``metalog_params``.
        value: The value the repeat writes.

    Returns:
        str: The text with ``"key": value`` added at the end of that object.
    """
    repeat = f", {json.dumps(key)}: {json.dumps(value)}}}"
    if key in saved_metalogs.TOP_LEVEL_FIELDS:
        return text[:-1] + repeat
    params = json.dumps(json.loads(text)["metalog_params"])
    return text.replace(params, params[:-1] + repeat, 1)


class RealFieldTest(parameterized.TestCase):
    """A coefficient, a bound or alpha that isn't a finite number is refused."""

    @parameterized.named_parameters(
        saved_metalogs.named_cases(loader=tuple(saved_metalogs.METALOG_LOADERS))
    )
    def test_the_saved_metalog_does_not_use_its_bounds(self, loader):
        """The unedited file loads, and its boundedness reads neither bound."""
        text = saved_metalogs.saved_text(loader)
        loaded = saved_metalogs.METALOG_LOADERS[loader].loads(text)
        self.assertEqual(loaded.dumps(), text)
        self.assertEqual(loaded.boundedness.name, "UNBOUNDED")

    @parameterized.named_parameters(_real_field_cases())
    def test_a_refused_value_raises_the_invalid_file_error(self, loader, field, value):
        """The loader raises the invalid-file error, in a used field or not."""
        text = saved_metalogs.edited_text(
            saved_metalogs.saved_text(loader), _setting(field, value)
        )
        saved_metalogs.assert_invalid_file_error(
            self, saved_metalogs.METALOG_LOADERS[loader].loads, text
        )

    @parameterized.named_parameters(
        saved_metalogs.named_cases(
            loader=tuple(saved_metalogs.METALOG_LOADERS),
            coefficients=_MALFORMED_COEFFICIENTS,
        )
    )
    def test_coefficients_that_are_not_a_flat_list_are_refused(
        self, loader, coefficients
    ):
        """A nested list, a single value, an object or text is an invalid file."""

        def edit(document):
            document["a"] = coefficients(document["a"])

        text = saved_metalogs.edited_text(saved_metalogs.saved_text(loader), edit)
        saved_metalogs.assert_invalid_file_error(
            self, saved_metalogs.METALOG_LOADERS[loader].loads, text
        )


class WholeFieldTest(parameterized.TestCase):
    """A term count or an enum value that isn't a JSON integer is refused."""

    @parameterized.named_parameters(_whole_field_cases(value=_REFUSED_WHOLES))
    def test_a_refused_value_raises_the_invalid_file_error(self, loader, field, value):
        """A boolean, text, null or a list raises the invalid-file error."""
        text = saved_metalogs.edited_text(
            saved_metalogs.saved_text(loader),
            _setting(("metalog_params", field), value),
        )
        saved_metalogs.assert_invalid_file_error(
            self, saved_metalogs.METALOG_LOADERS[loader].loads, text
        )

    @parameterized.named_parameters(_whole_field_cases())
    def test_the_decimal_equal_to_the_value_is_refused(self, loader, field):
        """The saved integer written as a decimal, such as 5.0, is refused."""

        def edit(document):
            params = document["metalog_params"]
            params[field] = float(params[field])

        text = saved_metalogs.edited_text(saved_metalogs.saved_text(loader), edit)
        saved_metalogs.assert_invalid_file_error(
            self, saved_metalogs.METALOG_LOADERS[loader].loads, text
        )

    def test_a_stated_2016_term_order_is_refused(self):
        """A file that states the order its missing term_order means is refused.

        ``dumps`` writes ``term_order`` only for the Metalog 2.0 order, so such
        a file would load and save again without the field.
        """
        text = saved_metalogs.edited_text(
            saved_metalogs.saved_text("metalog"),
            _setting(("metalog_params", "term_order"), TermOrder.KEELIN_2016.value),
        )
        saved_metalogs.assert_invalid_file_error(self, Metalog.loads, text)


class ObjectTest(parameterized.TestCase):
    """The file and its parameters are objects with each expected field once."""

    @parameterized.named_parameters(
        saved_metalogs.named_cases(
            loader=tuple(saved_metalogs.METALOG_LOADERS),
            where={"top_level": (), "metalog_params": ("metalog_params",)},
        )
    )
    def test_an_unknown_field_is_refused(self, loader, where):
        """A field the file doesn't define raises the invalid-file error."""
        text = saved_metalogs.edited_text(
            saved_metalogs.saved_text(loader), _setting((*where, _UNKNOWN_FIELD), 0)
        )
        saved_metalogs.assert_invalid_file_error(
            self, saved_metalogs.METALOG_LOADERS[loader].loads, text
        )

    @parameterized.named_parameters(
        saved_metalogs.named_cases(
            loader=tuple(saved_metalogs.METALOG_LOADERS),
            key=("a", "metalog_params", "lower_bound"),
        )
    )
    def test_a_repeated_field_is_refused(self, loader, key):
        """A field written twice, even with its own value, is refused."""
        text = saved_metalogs.saved_text(loader)
        document = json.loads(text)
        value = document.get(key, document["metalog_params"].get(key))
        saved_metalogs.assert_invalid_file_error(
            self,
            saved_metalogs.METALOG_LOADERS[loader].loads,
            _with_repeated_key(text, key, value),
        )

    @parameterized.named_parameters(
        saved_metalogs.named_cases(
            loader=tuple(saved_metalogs.METALOG_LOADERS),
            where={"document": (), "metalog_params": ("metalog_params",)},
            value=_NOT_OBJECTS,
        )
    )
    def test_a_value_that_is_not_an_object_is_refused(self, loader, where, value):
        """The file, or its parameters, as a list, number, text or null is refused."""
        text = json.dumps(value)
        if where:
            text = saved_metalogs.edited_text(
                saved_metalogs.saved_text(loader), _setting(where, value)
            )
        saved_metalogs.assert_invalid_file_error(
            self, saved_metalogs.METALOG_LOADERS[loader].loads, text
        )


if __name__ == "__main__":
    absltest.main()
