# Copyright: Travis Jefferies 2026
"""What joint models and conditioned scenarios save, and how each part is checked.

A saved joint model names its format and version, its family and estimator, its
variable IDs, and each marginal as its own metalog JSON with a type tag. A saved
scenario holds its parent model, its modes and its bounds, an infinite bound as
``null``. The functions here write and check the parts every family shares.
``MetalogCopula.loads`` and ``ConditionalMetalogCopula.loads`` call them in order,
and leave certifying the marginals until every other check has passed.

``_FAMILY_LOADERS`` names each family's module, imported only when a file of that
family loads, so this module never imports a family module.

Functions:
    _check_format: Check a file's format name and version (private).
    _load_family: The family's model class, after the estimator check (private).
    _marginal_json: One marginal's saved entry, its type tag and JSON (private).
    _load_marginal: Rebuild one saved marginal, its fields checked (private).
    _certify_marginals: Certify loaded marginals, naming one that fails (private).
    _bounds_json: A scenario's bounds as saved, infinities as null (private).
    _load_conditions: Parse a saved scenario's modes and bounds (private).
    _load_bounds: Parse one saved bound list, null as an infinity (private).

See Also:
    metalog_jax.base._saved_files: The checks every saved file shares.
    metalog_jax.copula.base: The ``dumps`` and ``loads`` methods that call these.
"""

import importlib
import json
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

import jax
import numpy as np
from jax.experimental import checkify

from metalog_jax.base._saved_files import (
    _check_json_keys,
    _finite_real,
    _is_whole,
    _saved_whole,
)
from metalog_jax.base.core import MetalogBase
from metalog_jax.copula.enums import CopulaFamily, DependenceEstimator
from metalog_jax.metalog import Metalog, SPTMetalog

if TYPE_CHECKING:
    from metalog_jax.copula.base import MetalogCopula

# The saved-file format of a joint model
_FORMAT_NAME = "metalog_jax.copula"
# The newest format_version this release writes. It reads every version from 1
# up to this one.
_FORMAT_VERSION = 1
# The saved-file format of a conditioned scenario, and the newest version of it
# this release writes and reads
_CONDITIONAL_FORMAT_NAME = "metalog_jax.copula.conditional"
_CONDITIONAL_FORMAT_VERSION = 1
# The keys a saved joint model holds, in the order dumps writes them
_SERIALIZED_KEYS = (
    "format",
    "format_version",
    "family",
    "estimator",
    "variable_ids",
    "marginals",
    "parameters",
)
# The keys a saved scenario holds, in the order dumps writes them
_CONDITIONAL_SERIALIZED_KEYS = (
    "format",
    "format_version",
    "parent",
    "modes",
    "lower",
    "upper",
)
# The keys of each saved marginal entry
_MARGINAL_ENTRY_KEYS = ("type", "model")
# The keys MetalogBase.dumps writes, so each entry's model holds
_MARGINAL_MODEL_KEYS = ("a", "metalog_params")
# The marginal classes a file may hold, by their type tag, the class name
_MARGINAL_TYPES: dict[str, type[MetalogBase]] = {
    cls.__name__: cls for cls in (Metalog, SPTMetalog)
}


class _FamilyLoader(NamedTuple):
    """Where ``MetalogCopula.loads`` finds a family's model class.

    Attributes:
        module: The module that defines the class, imported on first use.
        name: The class's name in that module.
        estimator: The one dependence estimator the family accepts.
    """

    module: str
    name: str
    estimator: DependenceEstimator


# Each family that loads, by its saved family value. A new family joins with
# one entry here, naming its module, and implements the two parameters hooks of
# MetalogCopula. The module is imported only when a file of that family loads,
# so this module imports no family module, and loads works when only this
# module was imported.
_FAMILY_LOADERS: dict[CopulaFamily, _FamilyLoader] = {
    CopulaFamily.EMPIRICAL_BETA: _FamilyLoader(
        module="metalog_jax.copula.empirical_beta",
        name="EmpiricalBetaMetalogCopula",
        estimator=DependenceEstimator.EMPIRICAL_RANKS,
    ),
    CopulaFamily.STUDENT_T: _FamilyLoader(
        module="metalog_jax.copula.student_t",
        name="StudentTMetalogCopula",
        estimator=DependenceEstimator.KENDALL_TAU_B,
    ),
}


def _check_format(
    name: object,
    version: object,
    *,
    expected_name: str = _FORMAT_NAME,
    newest_version: int = _FORMAT_VERSION,
) -> None:
    """Check a saved file's format name and version.

    Args:
        name: The file's ``format``.
        version: The file's ``format_version``.
        expected_name: The format the reader expects: a joint model's
            ``_FORMAT_NAME`` by default, or ``_CONDITIONAL_FORMAT_NAME``.
        newest_version: The newest version of that format the reader supports.

    Raises:
        ValueError: If the name isn't ``expected_name``, or the version isn't
            an integer from 1 to ``newest_version``.

    Example:
        >>> _check_format("metalog_jax.copula", 1)
        >>> _check_format("metalog_jax.copula", 1, expected_name="other")
        Traceback (most recent call last):
            ...
        ValueError: format must be 'other', got 'metalog_jax.copula'
    """
    if name != expected_name:
        raise ValueError(f"format must be {expected_name!r}, got {name!r}")
    if not (_is_whole(version) and 1 <= version <= newest_version):
        raise ValueError(
            f"format_version must be an integer from 1 to {newest_version}, "
            f"got {version!r}; a newer version needs a newer metalog_jax"
        )


def _load_family(
    family_value: object, estimator_value: object, base: type["MetalogCopula"]
) -> type["MetalogCopula"]:
    """Return the saved family's model class, after checking its estimator.

    The class is found in ``_FAMILY_LOADERS``, and its module is imported here,
    on first use, so ``metalog_jax.copula.base`` imports no family module.

    Args:
        family_value: The file's ``family``, a ``CopulaFamily`` value.
        estimator_value: The file's ``estimator``, a ``DependenceEstimator``
            value.
        base: The class ``loads`` was called on; the family's class must be it
            or a subclass of it.

    Returns:
        type[MetalogCopula]: The family's model class.

    Raises:
        ValueError: If either value isn't a JSON integer, or isn't one of its
            enum's values, the estimator isn't the family's, or the family's
            class isn't a subclass of ``base``.
        NotImplementedError: If the family has no loader yet.
    """
    family = CopulaFamily.from_value(_saved_whole("family", family_value))
    estimator = DependenceEstimator.from_value(
        _saved_whole("estimator", estimator_value)
    )
    loader = _FAMILY_LOADERS.get(family)
    if loader is None:
        raise NotImplementedError(f"loads doesn't read {family.name} models yet")
    if estimator != loader.estimator:
        raise ValueError(
            f"A {family.name} model needs the estimator {loader.estimator.name}, "
            f"got {estimator.name}"
        )
    model_class = getattr(importlib.import_module(loader.module), loader.name)
    if not issubclass(model_class, base):
        raise ValueError(
            f"The file holds a {model_class.__name__}, which {base.__name__}.loads "
            "can't return; load it with MetalogCopula.loads"
        )
    return model_class


def _marginal_json(marginal: MetalogBase) -> dict:
    """Return one marginal's saved entry: its type tag and its own JSON.

    Args:
        marginal: A fitted ``Metalog`` or ``SPTMetalog``.

    Returns:
        dict: ``{"type": class name, "model": json.loads(marginal.dumps())}``.

    Raises:
        ValueError: If the marginal's class isn't one ``loads`` can rebuild.
    """
    name = type(marginal).__name__
    if _MARGINAL_TYPES.get(name) is not type(marginal):
        raise ValueError(
            f"dumps saves only {list(_MARGINAL_TYPES)} marginals, got {name}"
        )
    return {"type": name, "model": json.loads(marginal.dumps())}


def _load_marginal(index: int, entry: object) -> MetalogBase:
    """Rebuild one saved marginal, every field checked but not yet certified.

    The model is rebuilt as ``Metalog.loads`` or ``SPTMetalog.loads`` rebuilds
    one, as its type tag says, with every check of that ``loads`` but the
    certificate: the loaders certify the marginals in ``_certify_marginals``,
    once every other check of the file has passed. A ``ValueError`` of the
    model's fields passes through as it is.

    Args:
        index: The marginal's position, for the messages.
        entry: The saved ``{"type", "model"}`` entry.

    Returns:
        MetalogBase: The marginal, not certified.

    Raises:
        ValueError: If the entry's keys, its type tag or its model's keys are
            wrong, or a field of the model fails its check.
    """
    where = f"marginals[{index}]"
    entry = _check_json_keys(where, entry, _MARGINAL_ENTRY_KEYS)
    type_name = entry["type"]
    if not isinstance(type_name, str) or type_name not in _MARGINAL_TYPES:
        raise ValueError(
            f"{where} type must be one of {list(_MARGINAL_TYPES)}, got {type_name!r}"
        )
    model = _check_json_keys(f"{where} model", entry["model"], _MARGINAL_MODEL_KEYS)
    return _MARGINAL_TYPES[type_name]._from_saved(model)


def _certify_marginals(marginals: Sequence[MetalogBase]) -> None:
    """Certify each loaded marginal, as ``fit_copula`` certifies a supplied one.

    The loaders call this last, after every other check of the file, so the
    infeasibility error is raised only for a file that passes them all. The first
    marginal the certificate rejects raises, its position in the message.

    Args:
        marginals: The model's marginals, in column order.

    Raises:
        checkify.JaxRuntimeError: If a marginal fails its certificate, with
            ``marginal {i}:`` before CERTIFICATE_FAILED_MESSAGE.
    """
    for index, marginal in enumerate(marginals):
        try:
            marginal.assert_certified()
        except checkify.JaxRuntimeError as exc:
            raise checkify.JaxRuntimeError(f"marginal {index}: {exc}") from exc


def _bounds_json(
    where: str, values: jax.Array, ignored: jax.Array, infinity: float
) -> list[float | None]:
    """Return a scenario's bounds as ``dumps`` writes them.

    A finite bound is written as given, never clipped. The bound's own
    infinity (-inf for ``lower``, +inf for ``upper``) is written as ``null``,
    and so is any other non-finite entry a mode ignores, NaN included: JSON
    has no token for it, and the scenario never reads it, so the reloaded
    scenario, whose entry is that infinity, gives the same outputs.

    Args:
        where: ``"lower"`` or ``"upper"``, for the message.
        values: The (d,) bounds.
        ignored: The (d,) booleans: True where the mode ignores the entry.
        infinity: The infinity ``null`` stands for: -inf or +inf.

    Returns:
        list[float | None]: The d entries, ``None`` for ``null``.

    Raises:
        ValueError: If an entry a mode reads is NaN or the other infinity,
            which ``condition`` never accepts.

    Example:
        >>> import jax.numpy as jnp
        >>> values = jnp.array([1.5, jnp.inf, jnp.nan])
        >>> _bounds_json("upper", values, jnp.array([False, False, True]), jnp.inf)
        [1.5, None, None]
    """
    saved: list[float | None] = []
    for index, (value, skip) in enumerate(
        zip(np.asarray(values).tolist(), np.asarray(ignored).tolist(), strict=True)
    ):
        if math.isfinite(value):
            saved.append(value)
        elif value == infinity or skip:
            saved.append(None)
        else:
            raise ValueError(
                f"{where}[{index}] is {value}, which a file can't hold for a "
                "mode that reads it"
            )
    return saved


def _load_conditions(
    payload: dict,
) -> tuple[list[int], list[float], list[float]]:
    """Parse a saved scenario's modes and bounds, ``null`` as an infinity.

    Only the JSON types are checked here; the shapes and the values go through
    the checks ``condition`` runs.

    Args:
        payload: The parsed scenario, its keys already checked.

    Returns:
        tuple[list[int], list[float], list[float]]: The modes, and the lower
        and upper bounds, ``null`` read as -inf in ``lower`` and +inf in
        ``upper``.

    Raises:
        ValueError: If ``modes`` isn't a list of integers, or a bound list
            isn't a list of numbers and nulls.

    Example:
        >>> saved = {"modes": [2, 0], "lower": [1, None], "upper": [None, None]}
        >>> _load_conditions(saved)
        ([2, 0], [1.0, -inf], [inf, inf])
    """
    modes = payload["modes"]
    if not isinstance(modes, list) or not all(_is_whole(m) for m in modes):
        raise ValueError(f"modes must be a list of integers, got {modes!r}")
    lower = _load_bounds("lower", payload["lower"], -math.inf)
    upper = _load_bounds("upper", payload["upper"], math.inf)
    return modes, lower, upper


def _load_bounds(where: str, saved: object, infinity: float) -> list[float]:
    """Parse one saved bound list, ``null`` as the given infinity.

    A scenario's bounds are the one place a saved file may hold ``null`` for a
    number: an open end, or an entry its mode doesn't read, as ``dumps``
    writes them. Every number is finite, as in every other field: a NaN or
    infinity token is refused, and so is an integer too large for a float.

    Args:
        where: ``"lower"`` or ``"upper"``, for the message.
        saved: The file's list.
        infinity: The infinity ``null`` stands for: -inf or +inf.

    Returns:
        list[float]: The bounds.

    Raises:
        ValueError: If ``saved`` isn't a list of finite numbers and nulls.

    Example:
        >>> _load_bounds("upper", [1, None], float("inf"))
        [1.0, inf]
        >>> _load_bounds("upper", [float("nan"), None], float("inf"))
        Traceback (most recent call last):
            ...
        ValueError: upper must be a list of numbers and nulls, each number finite, ...
    """
    if isinstance(saved, list):
        bounds = [infinity if value is None else _finite_real(value) for value in saved]
        finite = [bound for bound in bounds if bound is not None]
        if len(finite) == len(saved):
            return finite
    raise ValueError(
        f"{where} must be a list of numbers and nulls, each number finite, "
        f"got {saved!r}"
    )
