# Copyright: Travis Jefferies 2026
"""Joint models and scenarios that the saved-file tests share, fitted once.

For each family there is one two-variable joint model and one scenario of it.
The model is fitted by ``fit_copula`` to two columns of the seeded sample of
tests/unit/base/saved_metalogs.py, with a 5-term metalog marginal at position
0 and a three-quantile marginal at position 1, so a saved file holds both
marginal types. The Student-t model is fitted at a fixed ``df``, which skips
the profile likelihood. The scenario conditions variable 0 to equal 0.5 and
leaves variable 1 free, which both families accept; its file writes the bounds
the modes do not read as ``null``.
"""

import functools
import itertools
import json

import jax.numpy as jnp

from metalog_jax.copula import (
    ConditionalMetalogCopula,
    ConditionMode,
    CopulaFamily,
    MetalogCopula,
)
from metalog_jax.copula.fit import fit_copula
from tests.unit.base import saved_metalogs

FAMILIES = (CopulaFamily.EMPIRICAL_BETA, CopulaFamily.STUDENT_T)
VARIABLE_IDS = (3, 8)
METALOG_POSITION = 0
THREE_QUANTILE_POSITION = 1
STUDENT_T_DF = 5.0
# The scenario: variable 0 equal to this value, variable 1 free
EQUAL_VALUE = 0.5
# Each copula loader, by the kind of file it reads
LOADERS = {"joint": MetalogCopula, "scenario": ConditionalMetalogCopula}


@functools.cache
def fitted_model(family):
    """The family's two-variable joint model.

    Args:
        family: A CopulaFamily from FAMILIES.

    Returns:
        MetalogCopula: The fitted model.
    """
    df = STUDENT_T_DF if family == CopulaFamily.STUDENT_T else None
    return fit_copula(
        jnp.asarray(saved_metalogs.sample(num_columns=len(VARIABLE_IDS))),
        [saved_metalogs.METALOG_PARAMS, saved_metalogs.SPT_PARAMS],
        list(VARIABLE_IDS),
        family=family,
        df=df,
    )


@functools.cache
def conditioned_scenario(family):
    """The family's scenario: variable 0 equal to EQUAL_VALUE, variable 1 free.

    Args:
        family: A CopulaFamily from FAMILIES.

    Returns:
        ConditionalMetalogCopula: The scenario.
    """
    modes = jnp.array([ConditionMode.EQUAL.value, ConditionMode.FREE.value])
    lower = jnp.array([EQUAL_VALUE, jnp.nan])
    upper = jnp.array([jnp.nan, jnp.nan])
    return fitted_model(family).condition(modes, lower, upper)


SAVED_MODELS = {"joint": fitted_model, "scenario": conditioned_scenario}


def saved_text(family, kind):
    """The saved text of a family's joint model or scenario.

    Args:
        family: A CopulaFamily from FAMILIES.
        kind: A key of LOADERS.

    Returns:
        str: What ``dumps`` writes for it.
    """
    return SAVED_MODELS[kind](family).dumps()


def marginal_model(document, kind, position):
    """The saved model of one marginal in a parsed joint-model or scenario file.

    Args:
        document: The parsed file.
        kind: A key of LOADERS.
        position: The marginal's position.

    Returns:
        dict: The marginal's ``model`` object, which a change edits in place.
    """
    joint = document if kind == "joint" else document["parent"]
    return joint["marginals"][position]["model"]


def edited_marginal_text(family, kind, position, edit):
    """A saved text with one marginal's saved model changed.

    Args:
        family: A CopulaFamily from FAMILIES.
        kind: A key of LOADERS.
        position: The marginal's position.
        edit: Called with the marginal's parsed ``model``; changes it in place.

    Returns:
        str: The changed file as JSON.
    """
    document = json.loads(saved_text(family, kind))
    edit(marginal_model(document, kind, position))
    return json.dumps(document)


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
