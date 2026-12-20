# Copyright: Travis Jefferies 2026
r"""Store single-metalog results computed by release 3.0.2 (FR-044a).

The release comparison (``test_release_values.py``) holds today's single-metalog
fits to the values release 3.0.2 gave, bit for bit. This script computes those
values once, with the release installed, and writes them to
``release_values.json``: 36 fits of one seeded gamma sample, one for each
boundedness type, fit method (OLS, Lasso and Feasible) and term count in
``TERM_COUNTS``. Each record holds the coefficients, the quantiles and densities
at ``PROBABILITIES``, the cumulative probabilities at ``CDF_POINTS``, the mean,
variance, skewness, kurtosis, median and mode, ``NUM_DRAWS`` seeded draws and
the saved text; a value the release raised for is stored as the name of the
error it raised, and a fit it refused as that error's name alone.

Floats are stored as ``float.hex()`` strings, so ``float.fromhex`` gives back the
exact bits. The output does not depend on the time or the machine's state, so
running the script twice on one machine writes the same bytes. The comparison
uses the same functions on today's code, so both sides compute each value the
same way.

Run it from the repository root against the installed release, never the
working tree, with ``jax``, ``jaxlib`` and ``numpy`` at the versions in
``uv.lock``::

    uv run --no-project --with "metalog-jax==3.0.2" --with "jax==0.12.2" \
        --with "jaxlib==0.12.2" --with "numpy==2.5.4" \
        python tests/validation/generate_release_values.py

Python puts this script's folder, not the working directory, first on the
import path, so ``import metalog_jax`` finds the installed release; the script
refuses to write when it finds another version or the working tree's package.
Changing the stored values is a declared numerical change.
"""

import json
import platform
import sys
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path
from typing import Final

import jax
import jax.numpy as jnp
import numpy as np

import metalog_jax
from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogInputData,
    MetalogParameters,
    MetalogRandomVariableParameters,
)
from metalog_jax.feasibility import TermOrder
from metalog_jax.metalog import Metalog, fit
from metalog_jax.utils import DEFAULT_Y, JaxUniformDistributionParameters

RELEASE: Final = "3.0.2"
DISTRIBUTION: Final = "metalog-jax"
SEED: Final = 20261220
# The sample: SAMPLE_SIZE draws from a gamma distribution of shape GAMMA_SHAPE
# and scale 1, every one of them far below UPPER_BOUND
SAMPLE_FAMILY: Final = "gamma"
GAMMA_SHAPE: Final = 2.0
SAMPLE_SIZE: Final = 300
# The bounds a boundedness type uses: 0 below, UPPER_BOUND above
LOWER_BOUND: Final = 0.0
UPPER_BOUND: Final = 50.0
UNUSED_BOUND: Final = 0.0
TERM_COUNTS: Final = (3, 5, 8)
FIT_METHODS: Final = (
    MetalogFitMethod.OLS,
    MetalogFitMethod.Lasso,
    MetalogFitMethod.Feasible,
)
# Named, not left to the default, so the inputs do not change with it
TERM_ORDER: Final = TermOrder.METALOG_2
PROBABILITIES: Final = (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
# Values inside the support of every boundedness type
CDF_POINTS: Final = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0)
DRAW_SEED: Final = 7
NUM_DRAWS: Final = 64
# The record's fields, in order; "error" replaces them all for a refused fit
FIELDS: Final = (
    "a",
    "ppf",
    "pdf",
    "cdf",
    "mean",
    "var",
    "skewness",
    "kurtosis",
    "median",
    "mode",
    "rvs",
    "dumps",
)
ERROR: Final = "error"
REPOSITORY_ROOT: Final = Path(__file__).resolve().parents[2]
OUTPUT: Final = Path(__file__).with_name("release_values.json")


def fit_settings() -> list[tuple[MetalogBoundedness, MetalogFitMethod, int]]:
    """Every stored fit's boundedness, fit method and term count, in order.

    Returns:
        The 36 combinations.
    """
    return [
        (boundedness, method, num_terms)
        for boundedness in MetalogBoundedness
        for method in FIT_METHODS
        for num_terms in TERM_COUNTS
    ]


def fit_key(
    boundedness: MetalogBoundedness, method: MetalogFitMethod, num_terms: int
) -> str:
    """The key a fit's record is stored under.

    Args:
        boundedness: The fit's boundedness type.
        method: The fit method.
        num_terms: The number of terms.

    Returns:
        str: For example ``"BOUNDED/OLS/5"``.
    """
    return f"{boundedness.name}/{method.name}/{num_terms}"


def parameters(
    boundedness: MetalogBoundedness, method: MetalogFitMethod, num_terms: int
) -> MetalogParameters:
    """The fit's parameters, with the bounds its boundedness type uses.

    Args:
        boundedness: The fit's boundedness type.
        method: The fit method.
        num_terms: The number of terms.

    Returns:
        MetalogParameters: The parameters.
    """
    has_lower = boundedness in (
        MetalogBoundedness.STRICTLY_LOWER_BOUND,
        MetalogBoundedness.BOUNDED,
    )
    has_upper = boundedness in (
        MetalogBoundedness.STRICTLY_UPPER_BOUND,
        MetalogBoundedness.BOUNDED,
    )
    return MetalogParameters(
        boundedness=boundedness,
        method=method,
        lower_bound=LOWER_BOUND if has_lower else UNUSED_BOUND,
        upper_bound=UPPER_BOUND if has_upper else UNUSED_BOUND,
        num_terms=num_terms,
        term_order=TERM_ORDER,
    )


def input_data() -> MetalogInputData:
    """The seeded gamma sample at the default probabilities.

    Returns:
        MetalogInputData: The data every stored fit is fitted to.
    """
    x = np.random.default_rng(SEED).gamma(GAMMA_SHAPE, size=SAMPLE_SIZE)
    return MetalogInputData.from_values(
        jnp.asarray(x), DEFAULT_Y, precomputed_quantiles=False
    )


def encode(value: object) -> str | list[str]:
    """Encode a float or an array of floats so that it round-trips bit for bit.

    Args:
        value: A scalar or an array.

    Returns:
        One ``float.hex()`` string for a scalar, else a list of them.
    """
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 0:
        return float(array).hex()
    return [float(x).hex() for x in array.tolist()]


def guarded(compute: Callable[[], object]) -> object:
    """Compute one stored value, or the name of the error computing it raised.

    The release and today's code may raise for a value, and a raise is recorded
    as what the value is, so every error is caught here, the one place a value
    is computed.

    Args:
        compute: Computes the encoded value.

    Returns:
        The encoded value, or ``{"error": <the error's class name>}``.
    """
    try:
        return compute()
    except Exception as exc:  # a raise is the value stored
        return {ERROR: type(exc).__name__}


def model_values(m: Metalog) -> dict[str, object]:
    """Every stored field of a model, each value or the error it raised.

    Args:
        m: A fitted or loaded metalog.

    Returns:
        Field name to encoded value, in ``FIELDS`` order.
    """
    probabilities = jnp.asarray(PROBABILITIES)
    draws = MetalogRandomVariableParameters(
        prng_params=JaxUniformDistributionParameters(seed=DRAW_SEED), size=NUM_DRAWS
    )
    computations = {
        "a": lambda: encode(m.a),
        "ppf": lambda: encode(m.ppf(probabilities)),
        "pdf": lambda: encode(m.pdf(probabilities)),
        "cdf": lambda: encode(m.cdf(jnp.asarray(CDF_POINTS))),
        "mean": lambda: encode(m.mean),
        "var": lambda: encode(m.var),
        "skewness": lambda: encode(m.skewness),
        "kurtosis": lambda: encode(m.kurtosis),
        "median": lambda: encode(m.median),
        "mode": lambda: encode(m.mode),
        "rvs": lambda: encode(m.rvs(draws)),
        "dumps": m.dumps,
    }
    return {field: guarded(computations[field]) for field in FIELDS}


def fit_record(
    boundedness: MetalogBoundedness, method: MetalogFitMethod, num_terms: int
) -> dict[str, object]:
    """Fit the sample with one setting and record every field.

    Args:
        boundedness: The fit's boundedness type.
        method: The fit method.
        num_terms: The number of terms.

    Returns:
        ``model_values`` of the fit, or ``{"error": <class name>}`` when the fit
        raised.
    """
    fitted = guarded(
        lambda: fit(input_data(), parameters(boundedness, method, num_terms))
    )
    if isinstance(fitted, Metalog):
        return model_values(fitted)
    return fitted


def environment() -> dict[str, object]:
    """Where the values are computed: the platform, Python and library versions.

    Returns:
        The platform (system, machine and JAX backend), the Python version and
        the ``jax``, ``jaxlib`` and ``numpy`` versions.
    """
    return {
        "platform": {
            "system": platform.system(),
            "machine": platform.machine(),
            "backend": jax.default_backend(),
        },
        "python": platform.python_version(),
        "versions": {name: version(name) for name in ("jax", "jaxlib", "numpy")},
    }


def inputs() -> dict[str, object]:
    """Describe the fixed inputs and where the values were computed.

    Returns:
        The sample, bounds, term order, query grids and draws, then
        ``environment()``, then the encoding.
    """
    return {
        "seed": SEED,
        "sample": {"family": SAMPLE_FAMILY, "shape": GAMMA_SHAPE, "size": SAMPLE_SIZE},
        "bounds": {"lower": LOWER_BOUND, "upper": UPPER_BOUND},
        "term_order": TERM_ORDER.name,
        "probabilities": list(PROBABILITIES),
        "cdf_points": list(CDF_POINTS),
        "draw_seed": DRAW_SEED,
        "draws": NUM_DRAWS,
        **environment(),
        "encoding": (
            "floats are float.hex() strings (float.fromhex restores the bits); "
            'a value the release raised for is {"error": <class name>}'
        ),
    }


def to_json(document: dict) -> str:
    """Serialize the document with one fit per line, for readable diffs.

    Args:
        document: The release, the inputs and the fits.

    Returns:
        The JSON text, ending in a newline.

    Raises:
        RuntimeError: If the text does not parse back to the same document.
    """
    fits = ",\n".join(
        f"{json.dumps(key)}: {json.dumps(record, separators=(',', ':'))}"
        for key, record in document["fits"].items()
    )
    text = (
        f'{{"release": {json.dumps(document["release"])},\n'
        f'"inputs": {json.dumps(document["inputs"], indent=1)},\n'
        f'"fits": {{\n{fits}\n}}}}\n'
    )
    if json.loads(text) != document:
        msg = "the JSON text does not parse back to the document"
        raise RuntimeError(msg)
    return text


def check_release() -> None:
    """Refuse to run on anything but the installed release.

    Raises:
        SystemExit: If the installed distribution is not ``RELEASE``, or
            ``metalog_jax`` was imported from the working tree.
    """
    installed = version(DISTRIBUTION)
    if installed != RELEASE:
        msg = f"{DISTRIBUTION} {installed} is installed; the values come from {RELEASE}"
        raise SystemExit(msg)
    package = Path(metalog_jax.__file__).resolve()
    if package.is_relative_to(REPOSITORY_ROOT):
        msg = "metalog_jax was imported from the working tree, not the release"
        raise SystemExit(msg)


def main() -> None:
    """Fit every setting with the installed release and write the values."""
    check_release()
    document = {
        "release": RELEASE,
        "inputs": inputs(),
        "fits": {fit_key(*setting): fit_record(*setting) for setting in fit_settings()},
    }
    OUTPUT.write_text(to_json(document), encoding="utf-8")
    sys.stdout.write(f"wrote {len(document['fits'])} fits to {OUTPUT.name}\n")


if __name__ == "__main__":
    main()
