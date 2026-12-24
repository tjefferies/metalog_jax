# Copyright: Travis Jefferies 2026
"""The certificate's reports for ordinary coefficient vectors match the record.

``data/ordinary_vectors.json`` holds every field of the certificate's report for
coefficient vectors with no edge zero, recorded by
``data/generate_ordinary_vectors.py``. It was first recorded before the
certificate's handling of edge zeros was repaired, and the repair left every
report bit-identical. It was recorded again on JAX 0.12.2, where every verdict is
the same and roots and slopes differ from the first record only by rounding, at
most 2e-15 of their size or the coefficients'. It was recorded a third time when
every product in the certificate came to be rounded before it is added, so that a
report doesn't depend on the batch; again every verdict is the same, and roots and
slopes moved by at most 2.5e-15. A change to the certificate must leave the reports
bit-identical. Identical values are promised only on the
backend, platform and library versions that made the record, and continuous
integration runs other platforms and the lowest dependency versions, so this
module is a local validation test: it is skipped unless pytest is given
``--release-validation``::

    uv run --locked pytest tests/feasibility/test_ordinary_vectors.py \
        --release-validation -q
"""

import json

import jax.numpy as jnp
import pytest
from absl.testing import absltest

from metalog_jax.feasibility import TermOrder, check_feasibility, get_engine
from tests.feasibility.data.generate_ordinary_vectors import (
    OUTPUT,
    PER_VERDICT,
    TERM_COUNTS,
    encode_report,
    metadata,
)

pytestmark = pytest.mark.release_validation

# The metadata entries that say where the record was made
_ENVIRONMENT_KEYS = ("platform", "backend", "versions")

# Every combination keeps PER_VERDICT feasible and PER_VERDICT infeasible vectors
_RECORDED_VECTORS = len(TERM_COUNTS) * len(TermOrder) * 2 * PER_VERDICT

_ENVIRONMENT_MESSAGE = (
    "The installed platform or library versions differ from those that recorded "
    f"{OUTPUT.name}:\n{{differences}}\nBit-identical reports are promised only on "
    "the platform and versions that recorded them. Run this test there, or "
    "regenerate the record with tests/feasibility/data/generate_ordinary_vectors.py; "
    "regenerating it is a declared numerical change."
)


def _environment_differences(recorded: dict) -> list[str]:
    """Compare the record's platform, backend and versions with the installed ones.

    Args:
        recorded: The record's metadata.

    Returns:
        One line for each entry that differs; empty when all match.
    """
    installed = metadata()
    return [
        f"  {key}: recorded {recorded.get(key)!r}, installed {installed[key]!r}"
        for key in _ENVIRONMENT_KEYS
        if recorded.get(key) != installed[key]
    ]


def _report_differences(vector: dict) -> list[str]:
    """Run the certificate on one recorded vector and name the fields that differ.

    Args:
        vector: One entry of the record's ``vectors``.

    Returns:
        The names of the report fields whose encoding differs from the record, in
        declaration order; empty when every field matches.
    """
    a = jnp.asarray(
        [float.fromhex(x) for x in vector["coefficients"]], dtype=jnp.float64
    )
    engine = get_engine(vector["terms"], TermOrder[vector["order"]])
    current = encode_report(check_feasibility(engine, a))
    recorded = vector["report"]
    return [
        name
        for name in dict.fromkeys([*current, *recorded])
        if current.get(name) != recorded.get(name)
    ]


def _mismatch_summary(vectors: list[dict]) -> list[str]:
    """Compare every recorded vector's report and describe each mismatch.

    Args:
        vectors: The record's ``vectors``.

    Returns:
        One line per vector whose report differs, naming its index, term count,
        order and differing fields; empty when every report matches.
    """
    lines = []
    for index, vector in enumerate(vectors):
        fields = _report_differences(vector)
        if fields:
            lines.append(
                f"  vector {index} ({vector['terms']} terms, {vector['order']}): "
                + ", ".join(fields)
            )
    return lines


class OrdinaryVectorsTest(absltest.TestCase):
    """Tests that the certificate reproduces the recorded reports bit for bit."""

    @classmethod
    def setUpClass(cls):
        """Load the record."""
        super().setUpClass()
        cls.record = json.loads(OUTPUT.read_text(encoding="utf-8"))

    def test_every_report_field_matches_the_record(self):
        """Every field of every recorded vector's report is identical."""
        differences = _environment_differences(self.record["metadata"])
        if differences:
            self.fail(_ENVIRONMENT_MESSAGE.format(differences="\n".join(differences)))
        vectors = self.record["vectors"]
        self.assertLen(vectors, _RECORDED_VECTORS)

        mismatches = _mismatch_summary(vectors)

        if mismatches:
            self.fail(
                f"{len(mismatches)} of {len(vectors)} reports differ from "
                f"{OUTPUT.name}:\n" + "\n".join(mismatches)
            )


if __name__ == "__main__":
    absltest.main()
