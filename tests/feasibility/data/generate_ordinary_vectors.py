# Copyright: Travis Jefferies 2026
"""Record the certificate's reports for ordinary coefficient vectors.

An ordinary vector has no edge zero: neither s(0) nor s(1), the scale polynomial at
the two ends of (0, 1), is within ``EDGE_ZERO`` times the largest absolute
coefficient of zero. The certificate's reports for these vectors must not change
when its code does, so this script records them, and the recorded-reports test
compares every field against them. Record them again only for a change that is
meant to move the numbers, such as a new JAX version, after comparing the old and
the new record.

For each term count in ``TERM_COUNTS`` and each :class:`TermOrder` the script
draws dyadic coefficient vectors from a generator seeded by ``SEED``, the term
count and the order, redraws any vector with an edge zero, and keeps the first
``PER_VERDICT`` feasible and the first ``PER_VERDICT`` infeasible vectors, in the
order they were drawn. Each vector is stored with every field of
``check_feasibility(get_engine(terms, order), a)``.

Floats are stored as ``float.hex()`` strings, so ``float.fromhex`` gives back the
exact bits; the NaN padding of ``roots`` and ``slopes`` is the string ``"nan"``.
Booleans are JSON booleans. The output does not depend on the time or the
machine's state, so running the script twice writes the same bytes.

Run from the repository root::

    uv run --locked python tests/feasibility/data/generate_ordinary_vectors.py
"""

import dataclasses
import json
import platform
from importlib.metadata import version
from pathlib import Path
from typing import Final

import jax
import jax.numpy as jnp
import numpy as np
from numpy.polynomial import polynomial

from metalog_jax.feasibility import (
    Engine,
    FeasibilityReport,
    TermOrder,
    check_feasibility,
    get_engine,
)

SEED: Final = 20261219
TERM_COUNTS: Final = (4, 5, 6, 7, 8, 9, 16)
# Vectors kept per verdict and combination: 44 per combination, 616 in all
PER_VERDICT: Final = 22
# Coefficients are multiples of 1 / DENOMINATOR, so s(0) and s(1) are exact
DENOMINATOR: Final = 64
# Numerator ranges: the location constant within [-1, 1], the scale constant
# within (0, 2], every other coefficient within [-2, 2]
LOCATION_NUMERATOR: Final = 64
COEFFICIENT_NUMERATOR: Final = 128
# Term 2, the logit term, is the scale polynomial's constant in both orders
SCALE_CONSTANT_INDEX: Final = 1
# An edge value at most this fraction of the largest absolute coefficient is a zero
EDGE_ZERO: Final = 1e-12
# The ends of (0, 1) in the engine's variable x = y - 1/2
EDGES: Final = (-0.5, 0.5)
OUTPUT: Final = Path(__file__).with_name("ordinary_vectors.json")


def draw_vector(rng: np.random.Generator, num_terms: int) -> np.ndarray:
    """Draw one dyadic coefficient vector.

    Args:
        rng: Generator for this term count and order.
        num_terms: Number of metalog terms.

    Returns:
        Coefficients, shape (num_terms,), float64.
    """
    numerators = rng.integers(
        -COEFFICIENT_NUMERATOR, COEFFICIENT_NUMERATOR, size=num_terms, endpoint=True
    )
    numerators[0] = rng.integers(-LOCATION_NUMERATOR, LOCATION_NUMERATOR, endpoint=True)
    numerators[SCALE_CONSTANT_INDEX] = rng.integers(
        1, COEFFICIENT_NUMERATOR, endpoint=True
    )
    return numerators / DENOMINATOR


def has_edge_zero(engine: Engine, a: np.ndarray) -> bool:
    """Whether s(0) or s(1) is an edge zero (spec.md, Terms).

    Args:
        engine: Engine for the term count and order.
        a: Coefficients, shape (num_terms,).

    Returns:
        True when either edge value is at most ``EDGE_ZERO`` times the largest
        absolute coefficient.
    """
    _, s = engine.split(jnp.asarray(a))
    size = np.max(np.abs(a))
    return any(
        abs(polynomial.polyval(edge, np.asarray(s))) <= EDGE_ZERO * size
        for edge in EDGES
    )


def encode_field(value: jax.Array) -> bool | list[bool] | list[str]:
    """Encode one report field so that it round-trips bit for bit.

    Args:
        value: A field of a :class:`FeasibilityReport`.

    Returns:
        A boolean for a scalar verdict, a list of booleans for ``is_mode``, or a
        list of ``float.hex()`` strings (``"nan"`` for padding) for a float array.
    """
    array = np.asarray(value)
    if array.dtype == np.bool_:
        return array.tolist()
    return [float(x).hex() for x in array.tolist()]


def encode_report(report: FeasibilityReport) -> dict[str, bool | list]:
    """Encode every field of a report, in declaration order.

    Args:
        report: The certificate's report.

    Returns:
        Field name to encoded value.
    """
    return {
        field.name: encode_field(getattr(report, field.name))
        for field in dataclasses.fields(report)
    }


def combination_records(num_terms: int, order: TermOrder) -> list[dict]:
    """Draw the ordinary vectors of one combination and record their reports.

    Args:
        num_terms: Number of metalog terms.
        order: Term order.

    Returns:
        ``2 * PER_VERDICT`` records in the order drawn, half feasible.
    """
    engine = get_engine(num_terms, order)
    rng = np.random.default_rng((SEED, num_terms, order.value))
    records = []
    kept = {True: 0, False: 0}
    while min(kept.values()) < PER_VERDICT:
        a = draw_vector(rng, num_terms)
        if has_edge_zero(engine, a):
            continue
        report = check_feasibility(engine, jnp.asarray(a, dtype=jnp.float64))
        verdict = bool(report.feasible)
        if kept[verdict] == PER_VERDICT:
            continue
        kept[verdict] += 1
        records.append(
            {
                "terms": num_terms,
                "order": order.name,
                "coefficients": [float(x).hex() for x in a.tolist()],
                "report": encode_report(report),
            }
        )
    return records


def metadata() -> dict:
    """Describe how and where the reports were produced.

    Returns:
        The seed, the platform, the backend, the library versions and the encoding.
    """
    return {
        "seed": SEED,
        "platform": {"system": platform.system(), "machine": platform.machine()},
        "backend": jax.default_backend(),
        "versions": {name: version(name) for name in ("jax", "jaxlib", "numpy")},
        "call": "check_feasibility(get_engine(terms, TermOrder[order]), a)",
        "encoding": (
            "floats are float.hex() strings (float.fromhex restores the bits); "
            "'nan' is the NaN padding of roots and slopes"
        ),
    }


def to_json(meta: dict, records: list[dict]) -> str:
    """Serialize the document with one vector per line, for readable diffs.

    Args:
        meta: The output of :func:`metadata`.
        records: Every combination's records.

    Returns:
        The JSON text, ending in a newline.

    Raises:
        RuntimeError: If the text does not parse back to the same document.
    """
    lines = ",\n".join(json.dumps(record, separators=(",", ":")) for record in records)
    text = f'{{"metadata": {json.dumps(meta, indent=1)},\n"vectors": [\n{lines}\n]}}\n'
    if json.loads(text) != {"metadata": meta, "vectors": records}:
        msg = "the JSON text does not parse back to the records"
        raise RuntimeError(msg)
    return text


def main() -> None:
    """Draw every combination and write ``ordinary_vectors.json``."""
    records = [
        record
        for num_terms in TERM_COUNTS
        for order in TermOrder
        for record in combination_records(num_terms, order)
    ]
    OUTPUT.write_text(to_json(metadata(), records), encoding="utf-8")
    print(f"wrote {len(records)} vectors to {OUTPUT}")


if __name__ == "__main__":
    main()
