# Copyright: Travis Jefferies 2026
"""Single-metalog fits match the values stored from release 3.0.2.

``release_values.json``, written by ``generate_release_values.py`` with release 3.0.2
installed, holds 36 fits of one seeded gamma sample: each boundedness type, fit method
and term count of the generator, with the coefficients, quantiles, densities, cumulative
probabilities, moments, median, mode, seeded draws and saved text the release gave.
Today's code must give every stored value bit for bit, except the mode, and each stored
saved text must load to the same model: the same values and the same text.

The mode is compared within rounding (``_MODE_RELATIVE_TOLERANCE``). It lies at a root
the feasibility certificate finds, and the certificate's arithmetic has changed since
3.0.2, so that a vector gets the same report alone and in a batch on every processor.
Two of the stored modes moved, by 1 and 5 units in the last place.

A fit the release returned and the feasibility certificate now refuses is not
compared. Its stored text must raise the infeasibility error when loaded, and
the run names it with the certificate's report, as a ``RefusedReleaseFit``
warning in pytest's warnings summary.

Identical values are promised only on the platform and library versions that
stored them, and continuous integration runs others, so the test first compares
the stored platform and versions with the installed ones. It is a local
validation test, skipped unless pytest is given ``--release-validation``, and it
never runs in continuous integration. Run it with::

    uv run pytest tests/validation --release-validation -q
"""

import json
import math
import warnings

import jax.numpy as jnp
import numpy as np
import pytest
from absl.testing import absltest
from jax.experimental import checkify

from metalog_jax.base.core import CERTIFICATE_FAILED_MESSAGE
from metalog_jax.feasibility import check_feasibility, get_engine
from metalog_jax.metalog import Metalog, fit
from tests.validation.generate_release_values import (
    ERROR,
    FIELDS,
    OUTPUT,
    RELEASE,
    TERM_ORDER,
    environment,
    fit_key,
    fit_record,
    fit_settings,
    input_data,
    inputs,
    model_values,
    parameters,
)

pytestmark = pytest.mark.release_validation

# The mode moved by at most 7.4e-16 of its size
_MODE_RELATIVE_TOLERANCE = 1e-14

_ENVIRONMENT_MESSAGE = (
    "The installed platform, Python or library versions differ from those that "
    f"stored {OUTPUT.name}:\n{{differences}}\nBit-identical values are promised "
    "only where they were stored. Run this test there, or regenerate the values "
    "with tests/validation/generate_release_values.py; regenerating them is a "
    "declared numerical change."
)
_INPUTS_MESSAGE = (
    f"The inputs stored in {OUTPUT.name} differ from generate_release_values.py's:"
    "\n{differences}\nRegenerate the values with the release installed; "
    "regenerating them is a declared numerical change."
)


class RefusedReleaseFit(UserWarning):
    """A fit release 3.0.2 returned that the feasibility certificate now refuses."""


def _differences(stored: dict, current: dict) -> list[str]:
    """Name each key whose stored and current values differ.

    Args:
        stored: The stored entries.
        current: Today's entries.

    Returns:
        One line for each key that differs; empty when all match.
    """
    return [
        f"  {key}: stored {stored.get(key)!r}, now {current.get(key)!r}"
        for key in dict.fromkeys([*stored, *current])
        if stored.get(key) != current.get(key)
    ]


def _report_text(record: dict) -> str:
    """The certificate's report for a record's stored coefficients.

    Args:
        record: A stored fit's record.

    Returns:
        str: The verdicts, and the roots of M'' with M' at each.
    """
    a = jnp.asarray([float.fromhex(x) for x in record["a"]], dtype=jnp.float64)
    report = check_feasibility(get_engine(a.shape[0], TERM_ORDER), a)
    roots, slopes = np.asarray(report.roots), np.asarray(report.slopes)
    found = ~np.isnan(roots)
    return (
        f"feasible={bool(report.feasible)}, "
        f"interior_feasible={bool(report.interior_feasible)}, "
        f"tail_feasible_zero={bool(report.tail_feasible_zero)}, "
        f"tail_feasible_one={bool(report.tail_feasible_one)}, "
        f"roots={roots[found].tolist()}, slopes={slopes[found].tolist()}"
    )


def _same_mode(current: object, stored: object) -> bool:
    """Whether two encoded modes agree within rounding.

    Args:
        current: Today's encoded mode, or what the call gave instead.
        stored: The stored one.

    Returns:
        True when they are equal, or are two numbers within
        ``_MODE_RELATIVE_TOLERANCE``.
    """
    if not (isinstance(current, str) and isinstance(stored, str)):
        return current == stored
    return math.isclose(
        float.fromhex(current),
        float.fromhex(stored),
        rel_tol=_MODE_RELATIVE_TOLERANCE,
    )


def _value_differences(current: dict, stored: dict) -> list[str]:
    """Name the fields whose encoded values differ, the mode's beyond rounding.

    Args:
        current: Today's encoded values.
        stored: The stored record.

    Returns:
        The differing field names, in ``FIELDS`` order.
    """
    return [
        field
        for field in FIELDS
        if current.get(field) != stored.get(field)
        and not (field == "mode" and _same_mode(current.get(field), stored.get(field)))
    ]


def _refusal(setting: tuple) -> checkify.JaxRuntimeError | None:
    """Fit one setting today; the error when the certificate refuses it.

    Args:
        setting: The boundedness, fit method and term count.

    Returns:
        The infeasibility error the fit raised, or None when it raised no
        such error.
    """
    try:
        fit(input_data(), parameters(*setting))
    except checkify.JaxRuntimeError as exc:
        if CERTIFICATE_FAILED_MESSAGE in str(exc):
            return exc
    return None


class ReleaseValuesTest(absltest.TestCase):
    """Today's fits and loads give release 3.0.2's values bit for bit."""

    @classmethod
    def setUpClass(cls):
        """Load the stored values."""
        super().setUpClass()
        cls.stored = json.loads(OUTPUT.read_text(encoding="utf-8"))

    def compare_returned_fit(self, key: str, record: dict) -> list[str]:
        """Compare a fit today, and the load of its stored text, with the record.

        Args:
            key: The fit's key.
            record: Its stored record, values or an error's name.

        Returns:
            One line per mismatch; empty when both match.
        """
        setting = next(s for s in fit_settings() if fit_key(*s) == key)
        lines = []
        fitted = _value_differences(fit_record(*setting), record)
        if fitted:
            lines.append(f"  {key}, fitted today: {', '.join(fitted)}")
        if ERROR not in record:
            loaded = model_values(Metalog.loads(record["dumps"]))
            reloaded = _value_differences(loaded, record)
            if reloaded:
                lines.append(f"  {key}, stored text loaded: {', '.join(reloaded)}")
        return lines

    def check_refused_fit(self, key: str, record: dict) -> None:
        """Name a refused fit, and check that its stored text is refused on load.

        Args:
            key: The fit's key.
            record: Its stored record, which holds values.
        """
        warnings.warn(
            f"{key}: release {RELEASE} returned this fit and the certificate now "
            f"refuses it; report: {_report_text(record)}",
            RefusedReleaseFit,
            stacklevel=2,
        )
        with self.assertRaisesRegex(
            checkify.JaxRuntimeError, "feasibility certificate"
        ):
            Metalog.loads(record["dumps"])

    def test_every_fit_matches_release_3_0_2(self):
        """Every stored fit and saved text gives the stored values today."""
        stored_inputs = self.stored["inputs"]
        installed = environment()
        stored_environment = {key: stored_inputs.get(key) for key in installed}
        differences = _differences(stored_environment, installed)
        if differences:
            self.fail(_ENVIRONMENT_MESSAGE.format(differences="\n".join(differences)))
        differences = _differences(stored_inputs, inputs())
        if differences:
            self.fail(_INPUTS_MESSAGE.format(differences="\n".join(differences)))
        self.assertEqual(self.stored["release"], RELEASE)
        fits = self.stored["fits"]
        self.assertEqual(list(fits), [fit_key(*s) for s in fit_settings()])

        mismatches = []
        for setting in fit_settings():
            key = fit_key(*setting)
            record = fits[key]
            if ERROR not in record and _refusal(setting) is not None:
                self.check_refused_fit(key, record)
            else:
                mismatches.extend(self.compare_returned_fit(key, record))

        if mismatches:
            self.fail(
                f"{len(mismatches)} differences from release {RELEASE}'s values in "
                f"{OUTPUT.name}:\n" + "\n".join(mismatches)
            )


if __name__ == "__main__":
    absltest.main()
