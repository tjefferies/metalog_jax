# Copyright: Travis Jefferies 2026
"""The metalog loaders keep ``KeyError`` for a missing top-level field (FR-012).

``Metalog.loads`` and ``SPTMetalog.loads`` document ``KeyError`` for a file
without ``a`` or ``metalog_params``. The stricter validation keeps it, because
changing it would be one more breaking change, while every other malformed
file raises the invalid-file error. These tests pass before and after the
validation is added.
"""

import json

from absl.testing import absltest, parameterized

from tests.unit.base import saved_metalogs

# The top-level fields of a saved metalog, as dumps writes them
_TOP_LEVEL_FIELDS = ("a", "metalog_params")


class MissingTopLevelFieldTest(parameterized.TestCase):
    """A metalog file without a top-level field raises KeyError."""

    @parameterized.named_parameters(
        saved_metalogs.named_cases(loader=tuple(saved_metalogs.METALOG_LOADERS))
    )
    def test_the_fields_are_those_dumps_writes(self, loader):
        """The listed fields are exactly the saved file's top-level fields."""
        document = json.loads(saved_metalogs.saved_text(loader))
        self.assertCountEqual(document, _TOP_LEVEL_FIELDS)

    @parameterized.named_parameters(
        saved_metalogs.named_cases(
            loader=tuple(saved_metalogs.METALOG_LOADERS), field=_TOP_LEVEL_FIELDS
        )
    )
    def test_a_missing_field_raises_key_error(self, loader, field):
        """Loading raises KeyError naming the missing field."""
        document = json.loads(saved_metalogs.saved_text(loader))
        del document[field]
        with self.assertRaisesRegex(KeyError, field):
            saved_metalogs.METALOG_LOADERS[loader].loads(json.dumps(document))


if __name__ == "__main__":
    absltest.main()
