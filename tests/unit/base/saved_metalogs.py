# Copyright: Travis Jefferies 2026
"""Fitted metalogs that the saved-file tests share, each fitted once per process.

The loader and save tests start from a valid saved file and change one thing in
it. The files come from these fits: a 5-term unbounded metalog fitted by the
Feasible method, and an unbounded three-quantile metalog at alpha 0.1, both to
the first column of one seeded standard normal sample. The joint models of
tests/unit/copula/saved_models.py use the same settings for their marginals.
"""

import functools
import itertools
import json

import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogInputData,
    MetalogParameters,
    SPTMetalogParameters,
)
from metalog_jax.metalog import Metalog, SPTMetalog, fit, fit_spt_metalog
from metalog_jax.utils import DEFAULT_Y

SEED = 20261220
NUM_ROWS = 200
NUM_TERMS = 5
SPT_ALPHA = 0.1
# A three-quantile metalog always has three terms, and its file states no count
SPT_NUM_TERMS = 3

METALOG_PARAMS = MetalogParameters(
    boundedness=MetalogBoundedness.UNBOUNDED,
    method=MetalogFitMethod.Feasible,
    lower_bound=0.0,
    upper_bound=0.0,
    num_terms=NUM_TERMS,
)
SPT_PARAMS = SPTMetalogParameters(
    boundedness=MetalogBoundedness.UNBOUNDED,
    alpha=SPT_ALPHA,
    lower_bound=0.0,
    upper_bound=0.0,
)


def sample(num_columns=1):
    """The seeded standard normal sample every saved model is fitted to.

    Args:
        num_columns: Number of independent columns.

    Returns:
        np.ndarray: (NUM_ROWS, num_columns) draws.
    """
    return np.random.default_rng(SEED).standard_normal((NUM_ROWS, num_columns))


@functools.cache
def fitted_metalog():
    """The 5-term metalog, fitted and certified.

    Returns:
        Metalog: The fit of the sample's first column.
    """
    data = MetalogInputData.from_values(
        jnp.asarray(sample()[:, 0]), DEFAULT_Y, precomputed_quantiles=False
    )
    return fit(data, METALOG_PARAMS)


@functools.cache
def fitted_spt_metalog():
    """The three-quantile metalog, fitted and certified.

    Returns:
        SPTMetalog: The fit of the sample's first column.
    """
    return fit_spt_metalog(jnp.asarray(sample()[:, 0]), SPT_PARAMS)


# The top-level fields of a saved metalog or three-quantile metalog
TOP_LEVEL_FIELDS = ("a", "metalog_params")
# Each metalog loader, by the name the tests give it
METALOG_LOADERS = {"metalog": Metalog, "three_quantile": SPTMetalog}
FITTED_METALOGS = {"metalog": fitted_metalog, "three_quantile": fitted_spt_metalog}


def saved_text(name):
    """The saved text of one fitted metalog.

    Args:
        name: A key of METALOG_LOADERS.

    Returns:
        str: What ``dumps`` writes for it.
    """
    return FITTED_METALOGS[name]().dumps()


def edited_text(text, edit):
    """Parse a saved text, change the parsed document in place, and dump it.

    Args:
        text: A saved text.
        edit: Called with the parsed document; changes it in place.

    Returns:
        str: The changed document as JSON.
    """
    document = json.loads(text)
    edit(document)
    return json.dumps(document)


def with_num_terms(num_terms):
    """An edit that sets the saved term count.

    Args:
        num_terms: The count to save.

    Returns:
        Callable[[dict], None]: The edit of a parsed metalog file, or of a
            marginal's saved model, which has the same fields.
    """

    def edit(document):
        document["metalog_params"]["num_terms"] = num_terms

    return edit


def with_coefficient_count(count):
    """An edit that cuts or pads the saved coefficients to a count.

    Padding appends zeros, so the coefficients kept are those of the fit.

    Args:
        count: The number of coefficients to save.

    Returns:
        Callable[[dict], None]: The edit of a parsed metalog file, or of a
            marginal's saved model, which has the same fields.
    """

    def edit(document):
        a = document["a"][:count]
        document["a"] = a + [0.0] * (count - len(a))

    return edit


def assert_invalid_file_error(test, load, source):
    """Assert that loading refuses the source with the invalid-file error.

    The invalid-file error is a ``ValueError``. The infeasibility error is one
    too, so it is ruled out: a malformed file is refused by the checks that run
    before the certificate (FR-012a).

    Args:
        test: The running test case.
        load: The loader's ``loads``, or its ``load``.
        source: The saved text for ``loads``, or the file's path for ``load``.
    """
    with test.assertRaises(ValueError) as caught:
        load(source)
    test.assertNotIsInstance(caught.exception, checkify.JaxRuntimeError)


# Arguments to loads that are neither text nor bytes, by label
NOT_TEXT_ARGUMENTS = {"integer": 12, "none": None, "list": ["{}"]}
# No permission at all: a file its owner can't read
UNREADABLE_MODE = 0o000
# A byte that never occurs in UTF-8
NOT_UTF8_BYTE = b"\xff"


def not_utf8(text):
    """A saved text's UTF-8 bytes with a byte that isn't UTF-8 after the first.

    Args:
        text: A saved text.

    Returns:
        bytes: The bytes, which don't decode as UTF-8.
    """
    data = text.encode("utf-8")
    return data[:1] + NOT_UTF8_BYTE + data[1:]


def _labelled(axis):
    """An axis's (label, value) pairs: a dict's items, or values named by label.

    Args:
        axis: A dict from label to value, or a sequence of values, each labelled
            by its enum name or its text, in lower case.

    Returns:
        list[tuple[str, object]]: The axis's labelled values.
    """
    if isinstance(axis, dict):
        return list(axis.items())
    return [(str(getattr(value, "name", value)).lower(), value) for value in axis]


def named_cases(**axes):
    """Named parameters for every combination of the axes' values.

    Each case's name joins its values' labels, so a failing case is named by
    what it holds, as ``parameterized.named_parameters`` reports it.

    Args:
        **axes: Each argument's values: a sequence, or a dict from label to
            value.

    Returns:
        list[dict]: One dict per combination, with ``testcase_name``.
    """
    names = list(axes)
    cases = []
    for combination in itertools.product(*(_labelled(axes[n]) for n in names)):
        case = {
            name: value for name, (_, value) in zip(names, combination, strict=True)
        }
        case["testcase_name"] = "".join(f"_{label}" for label, _ in combination)
        cases.append(case)
    return cases
