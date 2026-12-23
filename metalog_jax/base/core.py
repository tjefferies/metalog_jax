# Copyright: Travis Jefferies 2026
"""Core MetalogBase class for metalog distributions.

This module contains the MetalogBase class, which is the abstract base class for all
metalog distribution implementations. It provides the common interface and core
functionality shared by Metalog and SPTMetalog classes defined in metalog_jax.metalog.

The MetalogBase class includes:
    - Quantile function (PPF) computation
    - Probability density function (PDF) computation
    - Cumulative distribution function (CDF) computation
    - Derivatives of the CDF, the survival function and the density at a value
    - Statistical moments (mean, median, variance, std, mode)
    - Random variable sampling (rvs)
    - Serialization/deserialization (save, load, dumps, loads)
    - Visualization (plot)
    - Display of the fitted equation (str, repr, _repr_latex_, print)

See Also:
    metalog_jax.base.data: Input data container classes.
    metalog_jax.base.display: Text and LaTeX formatting of the fitted equation.
    metalog_jax.base.enums: Enumeration types for boundedness and fit methods.
    metalog_jax.base.parameters: Parameter configuration classes.
    metalog_jax.metalog: Metalog and SPTMetalog distribution classes.
"""

import contextlib
import errno
import json
import math
import os
import secrets
import stat
from collections import Counter
from collections.abc import Callable
from enum import Enum, unique
from functools import partial
from pathlib import Path
from typing import Any, ClassVar, NamedTuple, TextIO, TypeGuard, TypeVar

import chex
import jax
import jax.numpy as jnp
import numpy as np
import plotly.graph_objects as go
from flax import struct
from jax.custom_batching import custom_vmap
from jax.experimental import checkify
from jax.extend.core import Primitive
from jax.interpreters import ad, batching, mlir
from jax.scipy.special import logit

from metalog_jax.base.data import MetalogInputData
from metalog_jax.base.display import (
    DEFAULT_PRECISION,
    format_block,
    format_latex,
    format_line,
)
from metalog_jax.base.enums import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogPlotOptions,
)
from metalog_jax.base.parameters import (
    _UNSAVED_TERM_ORDER,
    MetalogParameters,
    MetalogRandomVariableParameters,
    SPTMetalogParameters,
)
from metalog_jax.feasibility.analysis import (
    check_feasibility,
    highest_mode,
    mean_and_variance,
    summary_stats,
)
from metalog_jax.feasibility.engine import (
    DEFAULT_TERM_ORDER,
    Engine,
    TermOrder,
    _horner,
    get_engine,
    term_basis,
)
from metalog_jax.utils import (
    DEFAULT_Y,
    DEFAULT_Y_FULL,
    HDRPRNGParameters,
    JaxUniformDistributionParameters,
    NotFittedError,
    assert_float_array,
    assert_probability_range,
    hdrprng,
)

T_MetalogBase = TypeVar("T_MetalogBase", bound="MetalogBase")


# The smallest positive normal float64, the lower end of the uniform draws
_TINY = float(np.finfo(np.float64).tiny)

# What the infeasibility error says: the error a fit, a load, a joint-model fit
# and assert_certified raise for a metalog the feasibility certificate rejects
CERTIFICATE_FAILED_MESSAGE = (
    "The metalog failed the feasibility certificate: its quantile function "
    "decreases somewhere in (0, 1), so it isn't a valid distribution. Fit the data "
    "with MetalogFitMethod.Feasible, which returns the best fit that is valid, or "
    "use fewer terms."
)


def _refuse_repeated_keys(pairs: list[tuple[str, object]]) -> dict:
    """Build a parsed JSON object, refusing a key that appears twice.

    ``json.loads`` keeps the last value of a repeated key and drops the others
    without a word; as its ``object_pairs_hook``, this refuses the object
    instead, so no saved field is silently ignored (FR-012, FR-013).

    Args:
        pairs: The object's (key, value) pairs, in the order of the text.

    Returns:
        dict: The object.

    Raises:
        ValueError: If a key appears more than once.
    """
    document = dict(pairs)
    if len(document) < len(pairs):
        counts = Counter(key for key, _ in pairs)
        repeated = sorted(key for key, count in counts.items() if count > 1)
        raise ValueError(f"A saved file holds each field once, but {repeated} repeat")
    return document


def _parse_saved_json(text: str | bytes | bytearray) -> object:
    """Parse a saved file's text, refusing an object that repeats a key.

    Every loader of a saved metalog, joint model or scenario parses its text
    here. Text and bytes are read as ``json.loads`` reads them, and any other
    argument raises its ``TypeError``.

    Args:
        text: The saved text, or its bytes.

    Returns:
        object: The parsed JSON value.

    Raises:
        ValueError: If the text isn't JSON (``json.JSONDecodeError``) or an
            object in it repeats a key.
    """  # noqa: DOC502 -- json.loads and the hook raise it
    return json.loads(text, object_pairs_hook=_refuse_repeated_keys)


@unique
class _SaveFile(Enum):
    """Settings of the temporary file an atomic save writes, ``_save_text``.

    ``@unique`` stops two members with equal values from becoming aliases of
    each other.

    Attributes:
        TEMPORARY_PREFIX: The start of a temporary file's name. The dot hides
            it in a folder listing, and the library's name says what left it,
            should the process be stopped mid-save.
        TEMPORARY_SUFFIX: The end of a temporary file's name.
        NAME_BYTES: Random bytes in a temporary file's name, written as twice
            as many hex digits, so no one can predict the name.
        NEW_FILE_MODE: The permission bits a new file is created with, before
            the operating system takes off the process's umask: 0o666, as an
            ordinary ``open(path, "w")`` asks for.
    """

    TEMPORARY_PREFIX = ".metalog_jax-"
    TEMPORARY_SUFFIX = ".tmp"
    NAME_BYTES = 16
    NEW_FILE_MODE = 0o666


# How a temporary file is created: for writing, and only if nothing, not even
# a symbolic link, has that name already (O_EXCL); not inherited by a child
# process where the platform can say so
_TEMPORARY_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0)


def _replaceable_mode(path: Path) -> int | None:
    """The permission bits of the file a save replaces, if it may replace it.

    A save replaces the file instead of writing into it, which needs only the
    folder's write permission. Writing into the file needed the file's own,
    so a file whose bits forbid this process to write it is refused, as it
    was: its bits keep their meaning. A loop of symbolic links raises the
    operating system's error here, before anything is created.

    Args:
        path: The path, its symbolic links already resolved.

    Returns:
        int | None: The bits, as ``stat.S_IMODE`` gives them; None if nothing
            is at the path.

    Raises:
        PermissionError: If a file is at the path and this process may not
            write it.
    """
    try:
        mode = stat.S_IMODE(os.stat(path).st_mode)
    except FileNotFoundError:
        return None
    if not os.access(path, os.W_OK):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
    return mode


def _set_mode(file_descriptor: int, path: Path, mode: int) -> None:
    """Give an open file the permission bits of the file it will replace.

    Through the file descriptor where the platform allows it, so the bits go
    to the file just created and not to whatever has its name by then.

    Args:
        file_descriptor: The open file's descriptor.
        path: The open file's path, for a platform that sets bits by path.
        mode: The permission bits.
    """
    if os.chmod in os.supports_fd:
        os.chmod(file_descriptor, mode)
    else:  # Windows, where chmod sets only the read-only flag, by path
        os.chmod(path, mode)


def _save_text(path: Path, text: str) -> None:
    """Replace the file at a path with the text, atomically (FR-014, FR-014a).

    The text is written, as UTF-8, to a new temporary file in the folder of
    the file it replaces, which then replaces that file in one step
    (``os.replace``). A save that raises leaves the earlier file as it was
    and removes the temporary file, and an error of the operating system is
    raised unchanged: ``FileNotFoundError`` for a missing folder, for which
    nothing is created, ``PermissionError`` for a folder that can't be
    written, and an ``OSError`` such as a full disk's. If the process is
    stopped mid-save, the file is the complete earlier one or the complete
    new one, and the temporary file may be left behind.

    A symbolic link, or a chain of them, is resolved first, so its target is
    replaced, or created if it doesn't exist yet, and the link stays. The new
    file keeps the permission bits of the file it replaces, and a file this
    process may not write is refused, as writing into it was; a new file gets
    the bits an ordinary write gives it, 0o666 less the umask. Ownership,
    extended attributes and other hard links to the earlier file are not
    preserved.

    The temporary file's name is random, and it is created only if nothing,
    a symbolic link included, has that name, so the save never writes
    through a link someone else put there.

    Args:
        path: The file to write.
        text: Its new text.

    Raises:
        OSError: If the destination can't be written, unchanged:
            ``FileNotFoundError``, ``PermissionError``, or another, such as
            ``ELOOP`` for a loop of symbolic links.
    """  # noqa: DOC502, DOC503 -- the os calls raise it; the bare raise passes it on
    target = Path(os.path.realpath(path))
    mode = _replaceable_mode(target)
    temporary = target.with_name(
        f"{_SaveFile.TEMPORARY_PREFIX.value}"
        f"{secrets.token_hex(_SaveFile.NAME_BYTES.value)}"
        f"{_SaveFile.TEMPORARY_SUFFIX.value}"
    )
    file_descriptor = os.open(
        temporary, _TEMPORARY_FLAGS, _SaveFile.NEW_FILE_MODE.value
    )
    try:
        with open(file_descriptor, "w", encoding="utf-8") as file:
            if mode is not None:
                _set_mode(file_descriptor, temporary, mode)
            file.write(text)
        os.replace(temporary, target)
    except BaseException:
        # The save's own error is the one to raise, unchanged; a temporary
        # file that can't be removed as well is left, as a stopped save leaves
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise


def _load_text(path: Path) -> str:
    """Read a saved file's text as UTF-8, for every loader's ``load`` (FR-014b).

    The file is read as UTF-8 whatever the platform's default encoding, as
    ``_save_text`` writes it. The operating system's errors are raised
    unchanged.

    Args:
        path: The file to read.

    Returns:
        str: Its text.

    Raises:
        UnicodeDecodeError: If the bytes aren't valid UTF-8; it is a
            ``ValueError``, the invalid-file error.
        OSError: If the file can't be read, unchanged: ``FileNotFoundError``
            for a missing path, ``IsADirectoryError`` for a folder,
            ``PermissionError`` for a file this process may not read.
    """  # noqa: DOC502 -- read_text raises them
    return Path(path).read_text(encoding="utf-8")


# The field-kind helpers of a saved file (FR-013). Every loader, the copula's
# included, reads its fields through these, so each kind's rule is written once:
# a real number is a JSON number, finite, and a whole number is read as that
# real; a whole number is a JSON integer, so 30.0 and the booleans are refused;
# a true-or-false field is true or false, so 0 and 1 are refused; a list has
# the length asked for; an object has exactly its fields. null is refused
# wherever these are used; a scenario's bounds, the one place it stands for a
# number (FR-013a), handle it before calling them.

# The range of a whole number in a saved file. Every whole-number field becomes
# a 64-bit integer (a count, an ID, an enum value), so an integer outside it is
# refused as the wrong kind instead of overflowing when it is converted.
_WHOLE_RANGE = np.iinfo(np.int64)


def _is_number(value: object) -> TypeGuard[int | float]:
    """Whether a parsed JSON value is a number; ``true`` and ``false`` aren't.

    Args:
        value: The value from ``json.loads``.

    Returns:
        bool: True for an int or a float other than a bool, finite or not.
    """
    return isinstance(value, int | float) and not isinstance(value, bool)


def _is_whole(value: object) -> TypeGuard[int]:
    """Whether a parsed JSON value is a whole number a 64-bit integer holds.

    Args:
        value: The value from ``json.loads``.

    Returns:
        bool: True for an int other than a bool, in the int64 range.
    """
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and int(_WHOLE_RANGE.min) <= value <= int(_WHOLE_RANGE.max)
    )


def _finite_real(value: object) -> float | None:
    """A parsed JSON number as a finite float, or None if it isn't one.

    Args:
        value: The value from ``json.loads``.

    Returns:
        float | None: The value as a float; None for anything but a number,
            for a non-finite one, and for an integer too large for a float.
    """
    if not _is_number(value):
        return None
    try:
        real = float(value)
    except OverflowError:
        return None
    return real if math.isfinite(real) else None


def _saved_real(where: str, value: object) -> float:
    """Read a real-number field: a finite JSON number.

    Args:
        where: The field's name in the file, for the message.
        value: The parsed value.

    Returns:
        float: The value as a float.

    Raises:
        ValueError: If the value isn't a finite number: a boolean, text, null,
            a list, an object, NaN or an infinity.

    Example:
        >>> _saved_real("df", 4)
        4.0
        >>> _saved_real("df", True)
        Traceback (most recent call last):
            ...
        ValueError: df must be a number, and finite, got True
    """
    real = _finite_real(value)
    if real is None:
        raise ValueError(f"{where} must be a number, and finite, got {value!r}")
    return real


def _saved_whole(where: str, value: object) -> int:
    """Read a whole-number field: a JSON integer that a 64-bit integer holds.

    Args:
        where: The field's name in the file, for the message.
        value: The parsed value.

    Returns:
        int: The value.

    Raises:
        ValueError: If the value isn't such an integer: a decimal (even 30.0),
            a boolean, or anything else.

    Example:
        >>> _saved_whole("num_terms", 5)
        5
        >>> _saved_whole("num_terms", 5.0)
        Traceback (most recent call last):
            ...
        ValueError: num_terms must be an integer, got 5.0
    """
    if not _is_whole(value):
        raise ValueError(f"{where} must be an integer, got {value!r}")
    return value


def _saved_bool(where: str, value: object) -> bool:
    """Read a true-or-false field: ``true`` or ``false``, never 0 or 1.

    Args:
        where: The field's name in the file, for the message.
        value: The parsed value.

    Returns:
        bool: The value.

    Raises:
        ValueError: If the value isn't a boolean.
    """
    if not isinstance(value, bool):
        raise ValueError(f"{where} must be true or false, got {value!r}")
    return value


def _saved_list(where: str, value: object, length: int | None = None) -> list:
    """Read a list field, of a given length if one is asked for.

    The length is compared before any entry is read, so a list that a count
    describes costs no more than the file's own size to refuse (FR-011b).

    Args:
        where: The field's name in the file, for the message.
        value: The parsed value.
        length: The number of entries the list must have; None for any.

    Returns:
        list: The value.

    Raises:
        ValueError: If the value isn't a list, or has another length.
    """
    if not isinstance(value, list):
        raise ValueError(f"{where} must be a list, got {type(value).__name__}")
    if length is not None and len(value) != length:
        raise ValueError(
            f"{where} must be a list of {length} entries, got {len(value)}"
        )
    return value


def _saved_reals(where: str, value: object, length: int | None = None) -> list[float]:
    """Read a flat list of real numbers, of a given length if one is asked for.

    Args:
        where: The field's name in the file, for the message.
        value: The parsed value.
        length: The number of entries the list must have; None for any.

    Returns:
        list[float]: The entries as floats.

    Raises:
        ValueError: If the value isn't a list of that length, or an entry
            isn't a finite number (a nested list among them).

    Example:
        >>> _saved_reals("a", [0, 1.5], 2)
        [0.0, 1.5]
        >>> _saved_reals("a", [0.0, [1.5]], 2)
        Traceback (most recent call last):
            ...
        ValueError: a must be finite numbers, but entry 1 is [1.5]
    """
    reals = []
    for index, entry in enumerate(_saved_list(where, value, length)):
        real = _finite_real(entry)
        if real is None:
            raise ValueError(
                f"{where} must be finite numbers, but entry {index} is {entry!r}"
            )
        reals.append(real)
    return reals


def _check_json_keys(where: str, found: object, keys: tuple[str, ...]) -> dict:
    """Read an object field: a JSON object with exactly the given keys.

    A missing or unknown key raises ``ValueError``, never ``KeyError``; a key
    the text repeats was refused when it was parsed (``_parse_saved_json``).
    The copula loaders check each object of a saved file with it.

    Args:
        where: The value's place in the file, for the message, such as
            ``"parameters"``.
        found: The parsed value.
        keys: The keys it must hold, no more and no fewer.

    Returns:
        dict: ``found``, once checked.

    Raises:
        ValueError: If ``found`` isn't a dict, or its keys aren't ``keys``.

    Example:
        >>> _check_json_keys("parameters", {"df": 4.0}, ("df",))
        {'df': 4.0}
        >>> _check_json_keys("parameters", {"df": 4.0, "mask": []}, ("df",))
        Traceback (most recent call last):
            ...
        ValueError: parameters expects the keys ['df'], but got ['df', 'mask']
    """
    if not isinstance(found, dict):
        raise ValueError(
            f"{where} expects a JSON object with the keys {list(keys)}, "
            f"but got {type(found).__name__}"
        )
    if set(found) != set(keys):
        raise ValueError(
            f"{where} expects the keys {list(keys)}, but got {sorted(found)}"
        )
    return found


# The top-level fields of a saved metalog, as dumps writes them
_SAVED_FIELDS = ("a", "metalog_params")


def _saved_document(saved: object) -> dict:
    """Check a parsed metalog file's top level: exactly ``a`` and ``metalog_params``.

    A missing field raises ``KeyError``, as ``loads`` has always documented;
    every other fault raises the invalid-file error (FR-012).

    Args:
        saved: The parsed file.

    Returns:
        dict: ``saved``, once checked.

    Raises:
        ValueError: If ``saved`` isn't an object, or holds another field.
        KeyError: If ``a`` or ``metalog_params`` is missing.
    """
    if not isinstance(saved, dict):
        raise ValueError(
            f"A saved metalog is a JSON object with the keys {list(_SAVED_FIELDS)}, "
            f"but got {type(saved).__name__}"
        )
    unknown = sorted(set(saved) - set(_SAVED_FIELDS))
    if unknown:
        raise ValueError(
            f"A saved metalog holds only the keys {list(_SAVED_FIELDS)}, but got "
            f"{unknown} too"
        )
    for key in _SAVED_FIELDS:
        if key not in saved:
            raise KeyError(key)
    return saved


# The kind of each field a saved metalog_params may hold (FR-013). Which keys a
# file may hold, and which it must, is the parameter class's own check.
_PARAMETER_KINDS: dict[str, Callable[[str, object], float | int]] = {
    "boundedness": _saved_whole,
    "method": _saved_whole,
    "num_terms": _saved_whole,
    "term_order": _saved_whole,
    "lower_bound": _saved_real,
    "upper_bound": _saved_real,
    "alpha": _saved_real,
}


def _saved_parameters(saved: object) -> dict:
    """Check the kind of each field of a saved ``metalog_params``.

    Each known field must be of its kind, so a non-finite or wrongly typed
    bound is refused even where the boundedness doesn't read it, and an enum
    value or a term count must be a JSON integer. An unknown field is passed
    on for the parameter class to refuse, with the message that names the
    loader for each kind of file. ``term_order`` is written only for an order
    other than the one a file without it means, so a file that states that
    order is refused: loading it and saving it again would drop the field.

    Args:
        saved: The file's ``metalog_params``, as parsed.

    Returns:
        dict: The fields, numbers as floats and whole numbers as ints, ready
            for ``from_dict``.

    Raises:
        ValueError: If ``saved`` isn't an object, a field isn't of its kind,
            or ``term_order`` states the order its absence means.
    """
    if not isinstance(saved, dict):
        raise ValueError(
            f"metalog_params must be a JSON object, got {type(saved).__name__}"
        )
    checked = {}
    for key, value in saved.items():
        kind = _PARAMETER_KINDS.get(key)
        checked[key] = kind(f"metalog_params.{key}", value) if kind else value
    if checked.get("term_order") == _UNSAVED_TERM_ORDER:
        raise ValueError(
            f"metalog_params.term_order is {_UNSAVED_TERM_ORDER.value} "
            f"({_UNSAVED_TERM_ORDER.name}), which a saved file states by leaving "
            "term_order out"
        )
    return checked


def _assert_certificate_passed(feasible: chex.Array) -> None:
    """Raise the infeasibility error unless the feasibility certificate passed.

    The check goes through ``checkify``, as ``MetalogBase.assert_fit_valid``
    does, so it raises on a direct call and under ``jax.vmap``, and under
    ``jax.jit`` it surfaces through the caller's ``checkify.checkify``.

    Args:
        feasible: The certificate's verdict, ``check_feasibility(...).feasible``:
            a scalar boolean.

    Raises:
        checkify.JaxRuntimeError: If ``feasible`` is false, with
            CERTIFICATE_FAILED_MESSAGE.
    """  # noqa: DOC502 -- checkify.check raises it
    checkify.check(feasible, CERTIFICATE_FAILED_MESSAGE)


# The rvs uniform draws are module level: defined inside rvs, each would be a new
# function on every call, and jax.jit would recompile it every time.
@partial(jax.jit, static_argnames=["size"])
def _hdr_uniforms(prng_params: HDRPRNGParameters, size: int) -> chex.Array:
    """Draw size uniforms in (0, 1) with the HDR PRNG.

    Args:
        prng_params: HDR parameters; draw i uses trial ``prng_params.trial + i``.
        size: Number of draws.

    Returns:
        chex.Array: Uniforms in the open interval (0, 1), shape (size,).
    """
    trials = prng_params.trial + jnp.arange(size, dtype=int)
    return jax.vmap(lambda trial: hdrprng(prng_params.replace(trial=trial)))(trials)


@partial(jax.jit, static_argnames=["size"])
def _jax_uniforms(key: chex.PRNGKey, size: int) -> chex.Array:
    """Draw size uniforms in (0, 1) with jax.random.

    Args:
        key: PRNG key.
        size: Number of draws.

    Returns:
        chex.Array: float64 uniforms in the open interval (0, 1), shape (size,).
    """
    # minval excludes 0, where ppf is undefined; uniform already excludes maxval
    return jax.random.uniform(key, (size,), dtype=jnp.float64, minval=_TINY, maxval=1.0)


@unique
class _LogitScale(Enum):
    """Numerical settings for working on the logit scale, t = logit(y).

    cdf, the bounded moments and mode evaluate the quantile function at logits
    rather than probabilities, which keeps both tails exact. ``@unique`` stops two
    members with equal values from becoming aliases of each other.

    Attributes:
        BOUND: The logit range [-BOUND, BOUND] that cdf's bisection brackets and
            the quadrature nodes stay inside: y from about 1e-304 to 1 - 1e-304,
            above the smallest normal float64.
        BISECTION_STEPS: Halvings of cdf's and mode's brackets. After 80, a
            bracket as wide as [-BOUND, BOUND] is narrower than the float64
            spacing anywhere inside it.
        QUADRATURE_STEP: The trapezoid step of the tanh-sinh rule. 1/16 gives 195
            nodes, and an error far below rounding for integrands analytic inside
            (0, 1).
        MODE_GRID_BOUND: mode searches logits in [-MODE_GRID_BOUND,
            MODE_GRID_BOUND], y within about 4e-18 of 0 and 1, for the highest
            density.
        MODE_GRID_POINTS: Points of that grid: 2 * 40 / 0.01 + 1, so 0.01 apart.
        SCALE_PROBABILITIES: The quartiles. The bounded moments divide X - mean by
            their spread, the interquartile range, before taking powers, so
            (X - mean)^4 doesn't overflow in a heavy tail whatever the units of X.
        LOWER_TAIL_X: x = y - 0.5 as y approaches 0. The scale polynomial there
            sets the power-law lower tail of a STRICTLY_UPPER_BOUND metalog.
        UPPER_TAIL_X: x = y - 0.5 as y approaches 1. The scale polynomial there
            sets the power-law upper tail of a STRICTLY_LOWER_BOUND metalog.
    """

    BOUND = 700.0
    BISECTION_STEPS = 80
    QUADRATURE_STEP = 1 / 16
    MODE_GRID_BOUND = 40.0
    MODE_GRID_POINTS = 8001
    SCALE_PROBABILITIES = (0.25, 0.75)
    LOWER_TAIL_X = -0.5
    UPPER_TAIL_X = 0.5


def _tanh_sinh_rule(step: float) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and weights for integrals over (0, 1) on the logit scale.

    The tanh-sinh (double exponential) substitution y = sigmoid(pi sinh(r)) makes
    logit(y) = pi sinh(r), so the trapezoid rule in r with nodes t = pi sinh(r)
    integrates g(y) dy = g(sigmoid(t)) sigmoid(t) sigmoid(-t) dt. It converges
    exponentially for integrands analytic inside (0, 1), and nodes reach the
    tails without rounding y. The outermost nodes are the last inside
    |t| <= _LogitScale.BOUND, at about 675.

    Args:
        step: The trapezoid step in r.

    Returns:
        tuple[np.ndarray, np.ndarray]: Logit nodes t and weights w, so that
        sum(w * g(sigmoid(t))) approximates the integral of g over (0, 1).
    """
    r_max = np.arcsinh(_LogitScale.BOUND.value / np.pi)
    r = step * np.arange(-np.floor(r_max / step), np.floor(r_max / step) + 1)
    t = np.pi * np.sinh(r)
    # sigmoid(t) sigmoid(-t), computed in logs so it doesn't underflow early
    density = np.exp(-np.logaddexp(0.0, t) - np.logaddexp(0.0, -t))
    return t, step * np.pi * np.cosh(r) * density


_QUADRATURE_NODES, _QUADRATURE_WEIGHTS = _tanh_sinh_rule(
    _LogitScale.QUADRATURE_STEP.value
)

# mode searches this logit grid for the highest density, then refines it
_MODE_GRID = np.linspace(
    -_LogitScale.MODE_GRID_BOUND.value,
    _LogitScale.MODE_GRID_BOUND.value,
    _LogitScale.MODE_GRID_POINTS.value,
)


def _unbounded_ppf_at_logit(
    mu: chex.Array, s: chex.Array, t: chex.Numeric
) -> chex.Numeric:
    """Evaluate M(y) = mu(y - 0.5) + s(y - 0.5) logit(y) at logit(y) = t.

    Using t rather than y keeps full precision in both tails, where y rounds to
    0 or 1; t = -inf and +inf give the limits of M.

    Args:
        mu: Ascending coefficients of the location polynomial (Engine.split).
        s: Ascending coefficients of the scale polynomial (Engine.split).
        t: Logits of the probabilities.

    Returns:
        chex.Numeric: The unbounded quantile function M at sigmoid(t).
    """
    x = 0.5 * jnp.tanh(0.5 * t)  # y - 0.5
    return _horner(mu, x) + _horner(s, x) * t


def _with_derivative_of(value: chex.Array, source: chex.Array) -> chex.Array:
    """Return value, with the derivative of source.

    The derivative is source's alone, everywhere: computed exactly as source's
    own, with no select of tangents around it. A ``jax.jit`` that isn't
    differentiated drops source, and what computes it, so it costs nothing.

    This is a JAX primitive rather than a ``jax.custom_jvp``, because JAX before
    0.12.0 drops a ``jax.custom_jvp`` rule inside a loop and never drops a
    primitive's (``_tied_to_inputs``).

    Args:
        value: The result.
        source: What to differentiate, of the shape and dtype of value.

    Returns:
        chex.Array: value.
    """
    return _WITH_DERIVATIVE_OF.bind(value, source)


def _with_derivative_of_jvp(
    primals: tuple[chex.Array, chex.Array],
    tangents: tuple[chex.Array | ad.Zero, chex.Array | ad.Zero],
) -> tuple[chex.Array, chex.Array | ad.Zero]:
    """Pass source's tangent through unchanged, and drop the value's.

    Args:
        primals: The value and source.
        tangents: Their tangents.

    Returns:
        tuple[chex.Array, chex.Array | ad.Zero]: The value and source's tangent.
    """
    return _with_derivative_of(*primals), tangents[1]


def _with_derivative_of_batched(
    arguments: tuple[chex.Array, chex.Array], axes: tuple[int | None, int | None]
) -> tuple[chex.Array, int]:
    """Batch ``_with_derivative_of``, repeating an argument that isn't batched.

    Args:
        arguments: The value and source.
        axes: The batch axis of each, None where it has none.

    Returns:
        tuple[chex.Array, int]: The values and their batch axis.
    """
    (size,) = {
        argument.shape[axis]
        for argument, axis in zip(arguments, axes, strict=True)
        if axis is not None
    }
    value, source = (
        jnp.broadcast_to(argument, (size, *argument.shape))
        if axis is None
        else jnp.moveaxis(argument, axis, 0)
        for argument, axis in zip(arguments, axes, strict=True)
    )
    return _with_derivative_of(value, source), 0


_WITH_DERIVATIVE_OF = Primitive("metalog_with_derivative_of")
_WITH_DERIVATIVE_OF.def_impl(lambda value, source: value)
_WITH_DERIVATIVE_OF.def_abstract_eval(lambda value, source: value)
mlir.register_lowering(_WITH_DERIVATIVE_OF, lambda context, value, source: [value])
ad.primitive_jvps[_WITH_DERIVATIVE_OF] = _with_derivative_of_jvp
batching.primitive_batchers[_WITH_DERIVATIVE_OF] = _with_derivative_of_batched


def _still_tangent(x: chex.Array) -> chex.Array | np.ndarray:
    """Return a tangent of x that is 0, and whose own derivative is that of x.

    Args:
        x: An input of a derivative rule.

    Returns:
        chex.Array | np.ndarray: Zeros of the shape of x: float0 zeros, which JAX
        takes as the tangent of an integer or a boolean, where x is one.
    """
    if not jnp.issubdtype(x.dtype, jnp.inexact):
        return np.zeros(x.shape, dtype=jax.dtypes.float0)
    return _with_derivative_of(jnp.zeros_like(x), x)


def _tied_to_inputs(
    evaluate: Callable[..., Any], tangent: Callable[..., Any], *inputs: chex.Array
) -> Any:
    """Evaluate a function whose derivative rule JAX may drop, keeping the derivative.

    Before 0.12.0, JAX drops the ``jax.custom_jvp`` rules called inside a
    ``jax.lax.scan``, and so inside ``jax.lax.map`` and a ``jax.lax.fori_loop``
    of a fixed length, forward over reverse (``jax.hessian``) and reverse over
    reverse. To move what doesn't change between steps out of the loop
    (``_scan_known_hoisting``), JAX traces the first derivative's body again,
    and that trace calls each function in place of its rule. The first
    derivative is right, because its rules have run by then. The second
    differentiates the function itself wherever the first reads its result: a
    bisection's derivative is 0, and a second derivative that should come
    through its result is silently lost. JAX 0.12.0 keeps the rules, so this
    can go, and each function can call ``evaluate`` alone, when the oldest JAX
    the library supports is 0.12.0.

    So each function here whose own derivative isn't the right one gives itself
    its rule's: this evaluates the function on inputs held still, and attaches
    the rule's tangent along ``_still_tangent`` of the inputs. That is 0 and its
    derivative is the rule's, to first order, which is all JAX asks of a
    function whose rule it dropped to give a second derivative. Where JAX keeps
    the rule, nothing reads this derivative, and every order is the rule's. The
    result's bits don't change, and an evaluation that isn't differentiated
    doesn't compute the tangent.

    A correction in the rule itself, a step that is 0 and moves with the inputs,
    would not be enough. A mixed derivative, first in one input and then in
    another, calls the function outside its rule where only the second moves.

    Args:
        evaluate: The function without its rule, called as ``evaluate(*inputs)``.
        tangent: The rule's tangent, called as ``tangent(inputs, result,
            tangents)`` with a tangent for every input. It has the structure,
            shapes and dtypes of the result.
        *inputs: The function's inputs.

    Returns:
        Any: ``evaluate(*inputs)``, with the derivative of the rule.
    """
    held = tuple(jax.lax.stop_gradient(x) for x in inputs)
    result = evaluate(*held)
    moves = tangent(held, result, tuple(_still_tangent(x) for x in inputs))
    return jax.tree.map(_with_derivative_of, result, moves)


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def _cdf_logit_from_leaves(
    structure: jax.tree_util.PyTreeDef, q: chex.Numeric, *leaves: chex.Numeric
) -> chex.Numeric:
    """Return logit(cdf(q)) of the metalog that structure and leaves describe.

    A feasible metalog's M is non-decreasing in t = logit(y), so bisection over
    t in [-_LogitScale.BOUND, _LogitScale.BOUND] converges to the t with M(t)
    equal to q on the unbounded scale. Working with t keeps both tails exact.

    The bisection is a loop of comparisons, which JAX differentiates to zero,
    so this function has a derivative rule of its own,
    ``_cdf_logit_from_leaves_jvp``, and keeps its derivative where JAX drops the
    rule (``_tied_to_inputs``).

    Args:
        structure: The metalog's tree structure, from ``jax.tree.flatten``.
        q: Quantile values, in the coefficients' float dtype.
        *leaves: The metalog's leaves, from ``jax.tree.flatten``: its
            coefficients and its parameters' traced fields.

    Returns:
        chex.Numeric: logit(P(X <= q)): -inf at or below the support, +inf at
        or above it, and NaN where q is NaN.
    """
    return _tied_to_inputs(
        partial(_bisected_cdf_logit, structure),
        partial(_cdf_logit_tangent, structure),
        q,
        *leaves,
    )


def _bisected_cdf_logit(
    structure: jax.tree_util.PyTreeDef, q: chex.Numeric, *leaves: chex.Numeric
) -> chex.Numeric:
    """Bisect for ``_cdf_logit_from_leaves``.

    Args:
        structure: The metalog's tree structure.
        q: Quantile values.
        *leaves: The metalog's leaves.

    Returns:
        chex.Numeric: logit(P(X <= q)), with the shape of q.
    """
    model = jax.tree.unflatten(structure, leaves)
    _, mu, s = model._logit_parts()
    z = model.quantile_transform(
        q, model.boundedness, model.lower_bound, model.upper_bound
    )

    def halve(_, bracket):
        lo, hi = bracket
        mid = 0.5 * (lo + hi)
        below = _unbounded_ppf_at_logit(mu, s, mid) < z
        return jnp.where(below, mid, lo), jnp.where(below, hi, mid)

    bound = _LogitScale.BOUND.value
    start = (jnp.full_like(z, -bound), jnp.full_like(z, bound))
    lo, hi = jax.lax.fori_loop(0, _LogitScale.BISECTION_STEPS.value, halve, start)
    t = jnp.where(jnp.isnan(z), jnp.nan, 0.5 * (lo + hi))
    t = jnp.where(z == -jnp.inf, -jnp.inf, jnp.where(z == jnp.inf, jnp.inf, t))
    # Outside the support the transform gives NaN; the CDF is 0 or 1 there
    if model.boundedness in (
        MetalogBoundedness.STRICTLY_LOWER_BOUND,
        MetalogBoundedness.BOUNDED,
    ):
        t = jnp.where(q <= model.lower_bound, -jnp.inf, t)
    if model.boundedness in (
        MetalogBoundedness.STRICTLY_UPPER_BOUND,
        MetalogBoundedness.BOUNDED,
    ):
        t = jnp.where(q >= model.upper_bound, jnp.inf, t)
    return t


@_cdf_logit_from_leaves.defjvp
def _cdf_logit_from_leaves_jvp(
    structure: jax.tree_util.PyTreeDef,
    primals: tuple[chex.Numeric, ...],
    tangents: tuple[chex.Numeric, ...],
) -> tuple[chex.Numeric, chex.Numeric]:
    """Differentiate ``_cdf_logit_from_leaves``; see ``_cdf_logit_tangent``.

    The rule takes t from ``_cdf_logit_from_leaves`` itself, so JAX
    differentiates the rule again for a second derivative.

    Args:
        structure: The metalog's tree structure.
        primals: The value q, then the metalog's leaves.
        tangents: Their tangents, in the same order.

    Returns:
        tuple[chex.Numeric, chex.Numeric]: t and its tangent, with the shape of
        q.
    """
    t = _cdf_logit_from_leaves(structure, *primals)
    return t, _cdf_logit_tangent(structure, primals, t, tangents)


def _cdf_logit_tangent(
    structure: jax.tree_util.PyTreeDef,
    primals: tuple[chex.Numeric, ...],
    t: chex.Numeric,
    tangents: tuple[chex.Numeric, ...],
) -> chex.Numeric:
    """Return the tangent of logit(cdf(q)) by the implicit function theorem.

    The result t solves M(t; leaves) = z(q; leaves), where M is the unbounded
    quantile function at a logit (``_unbounded_ppf_at_logit``) and z is the
    value on the unbounded scale (``quantile_transform``). Differentiating
    that equation gives

        t' = (z' - dM/dleaves . leaves') / (dM/dt),

    which needs only derivatives of M and z, smooth functions, and none of the
    bisection. dM/dt is positive for a feasible metalog.

    z' is taken from q and the bounds, not from the quantile at t. Next to the
    upper bound of a BOUNDED metalog the quantile's derivative in M is
    (U - L) y (1 - y) at y = sigmoid(M), and 1 - y, rounded from y, loses the
    digits of the distance to the bound, while z' reads that distance as U - q,
    which is exact.

    At or below the support, at or above it and at an infinite value, t is
    -inf or +inf and constant, and its tangent is 0, for every boundedness
    type. There dM/dt is 0 or infinite, and so can be the derivative of z.
    Reverse mode sends a cotangent of 0 to the branch not taken and multiplies
    it by that derivative, and 0 times infinity is NaN, so the derivatives are
    taken at the median, t = 0, and at the value there, where they are finite.
    Where q is NaN, t is NaN and so is every derivative of z, which makes the
    tangent NaN in both modes.

    Args:
        structure: The metalog's tree structure.
        primals: The value q, then the metalog's leaves.
        t: logit(cdf(q)).
        tangents: The tangents of primals, in the same order.

    Returns:
        chex.Numeric: The tangent of t, with the shape of q.
    """
    q, *leaves = primals
    q_dot, *leaf_dots = tangents
    constant = jnp.isinf(t)
    at_finite = jnp.where(constant, 0.0, t)
    model = jax.tree.unflatten(structure, leaves)
    inside = jnp.where(constant, model._ppf_logit(at_finite), q)

    def unbounded(at, *own):
        _, mu, s = jax.tree.unflatten(structure, own)._logit_parts()
        return _unbounded_ppf_at_logit(mu, s, at)

    def transformed(value, *own):
        own_model = jax.tree.unflatten(structure, own)
        return own_model.quantile_transform(
            value, own_model.boundedness, own_model.lower_bound, own_model.upper_bound
        )

    _, slope = jax.jvp(
        lambda at: unbounded(at, *leaves), (at_finite,), (jnp.ones_like(t),)
    )
    _, moved = jax.jvp(lambda *own: unbounded(at_finite, *own), leaves, leaf_dots)
    _, z_dot = jax.jvp(transformed, (inside, *leaves), (q_dot, *leaf_dots))
    # Multiplying by 1 / slope, not dividing by slope, keeps a point's
    # derivative alone identical to its derivative in a batch. Under jax.jit a
    # batch of cotangents divided by slope is compiled as this multiplication,
    # and one cotangent alone as a division, and the two round differently.
    return jnp.where(constant, 0.0, (z_dot - moved) * (1.0 / slope))


@unique
class _DensityFlag(Enum):
    """Bits of the one reduction that checks the density formula's values.

    ``@unique`` stops two members with equal values from becoming aliases.

    Attributes:
        INVALID: Some density is negative or -0, the sign of an infeasible fit.
        NAN: Some density is NaN, so the query computes it from its log.
    """

    INVALID = 1
    NAN = 2


def _or_over(bits: chex.Array, axes: tuple[int, ...]) -> chex.Array:
    """Return the bitwise or of bits over the axes.

    Args:
        bits: ``_DensityFlag`` bits, uint8.
        axes: The axes to reduce.

    Returns:
        chex.Array: The flags found, uint8, with the other axes of bits.
    """
    return jax.lax.reduce(bits, np.uint8(0), jax.lax.bitwise_or, axes)


@custom_vmap
def _found_flags(bits: chex.Array) -> tuple[chex.Array, chex.Array]:
    """Return the bitwise or of the ``_DensityFlag`` bits, twice.

    The second copy is the flags found anywhere in a ``jax.vmap`` batch
    (``_found_flags_batched``), so a ``jax.lax.cond`` on it stays a cond under
    ``jax.vmap``, and doesn't become a select that computes both branches.

    Args:
        bits: ``_DensityFlag`` bits, uint8, of any shape.

    Returns:
        tuple[chex.Array, chex.Array]: The flags found, a uint8 scalar, and the
        flags found anywhere, the same scalar outside ``jax.vmap``.
    """
    found = _or_over(bits, tuple(range(jnp.ndim(bits))))
    return found, found


@_found_flags.def_vmap
def _found_flags_batched(
    axis_size: int,
    in_batched: list[bool],
    bits: chex.Array,
) -> tuple[tuple[chex.Array, chex.Array], tuple[bool, bool]]:
    """Batch ``_found_flags``: the flags of each member, and of the whole batch.

    The flags found anywhere come from ``_found_flags`` of the members' flags,
    so under nested ``jax.vmap`` they cover every batch, and stay unbatched.

    Args:
        axis_size: The size of the batch.
        in_batched: Whether bits is batched, on its leading axis.
        bits: ``_DensityFlag`` bits, uint8.

    Returns:
        tuple: The flags of each member and the flags found anywhere, and
        whether each is batched.
    """
    if not in_batched[0]:
        return _found_flags(bits), (False, False)
    found = _or_over(bits, tuple(range(1, jnp.ndim(bits))))
    _, anywhere = _found_flags(found)
    return (found, anywhere), (True, False)


def _flag_bits(m: chex.Numeric) -> chex.Array:
    """Return the ``_DensityFlag`` bits of each density.

    Args:
        m: Densities from the density's formula, of any shape.

    Returns:
        chex.Array: uint8 bits, with the shape of m.
    """
    nan = jnp.isnan(m)
    invalid = ~((m >= 0) & ~jnp.signbit(m)) & ~nan
    bits = invalid.astype(jnp.uint8) * jnp.uint8(_DensityFlag.INVALID.value)
    return bits | nan.astype(jnp.uint8) * jnp.uint8(_DensityFlag.NAN.value)


def _flags_found(
    found: chex.Array, anywhere: chex.Array
) -> tuple[chex.Array, chex.Array]:
    """Return whether the flags found say negative, and say NaN anywhere.

    Args:
        found: The flags found in m.
        anywhere: The flags found anywhere m's NaNs are looked for.

    Returns:
        tuple[chex.Array, chex.Array]: Two booleans.
    """
    return (
        (found & _DensityFlag.INVALID.value) != 0,
        (anywhere & _DensityFlag.NAN.value) != 0,
    )


@jax.custom_jvp
def _density_flags(m: chex.Numeric) -> tuple[chex.Numeric, chex.Numeric]:
    """Return whether any m is negative or -0, and whether any m is NaN.

    One reduction finds both: XLA on CPU makes a pass over m for each
    reduction, and a second pass would cost ``pdf`` several percent. Under
    ``jax.vmap`` whether any m is NaN covers the whole batch
    (``_found_flags``), while whether any m is negative stays per member;
    where m is being differentiated, both stay per member
    (``_density_flags_jvp``).

    Args:
        m: Densities from the density's formula, of any shape.

    Returns:
        tuple[chex.Numeric, chex.Numeric]: Two boolean scalars: whether any m is
        negative or -0, and whether any m is NaN, in the batch under
        ``jax.vmap``.
    """
    return _flags_found(*_found_flags(_flag_bits(m)))


@_density_flags.defjvp
def _density_flags_jvp(
    primals: tuple[chex.Numeric],
    tangents: tuple[chex.Numeric],
) -> tuple[tuple[chex.Numeric, chex.Numeric], tuple[np.ndarray, np.ndarray]]:
    """Find the flags of each member alone where m is being differentiated.

    Under ``jax.vmap`` the cond on them then becomes a select, as it was before
    the whole-batch flags: a cond in a batched derivative changes how XLA
    compiles the formula's derivative, in its last bits.

    Args:
        primals: m.
        tangents: Its tangent, unused: the flags are booleans.

    Returns:
        tuple: The two flags, and their float0 tangents.
    """
    (m,) = primals
    bits = _flag_bits(m)
    found = _or_over(bits, tuple(range(jnp.ndim(bits))))
    flags = _flags_found(found, found)
    no_tangent = np.zeros((), dtype=jax.dtypes.float0)
    return flags, (no_tangent, no_tangent)


def _identity(values: chex.Numeric) -> chex.Numeric:
    """Return values unchanged.

    Args:
        values: Any values.

    Returns:
        chex.Numeric: values.
    """
    return values


def _logit_where_nan(x: chex.Numeric, m: chex.Numeric) -> chex.Numeric:
    """Return logit(x) where m is NaN, and 0, the median's logit, elsewhere.

    Args:
        x: Probability values in (0, 1), in the dtype of m.
        m: The densities ``_unchecked_pdf`` gives at x.

    Returns:
        chex.Numeric: Logits, with the shape of x.
    """
    return jnp.where(jnp.isnan(m), jnp.log(x) - jnp.log1p(-x), 0.0)


def _given_logits(t: chex.Numeric, m: chex.Numeric) -> chex.Numeric:
    """Return the logits t, computed already: ``_logit_where_nan``'s stand-in.

    Args:
        t: Logits.
        m: The densities from the formula, unused.

    Returns:
        chex.Numeric: t.
    """
    return t


class _LogPath(NamedTuple):
    """How a density query computes its values where the density's formula is NaN.

    Attributes:
        logits: From the query's probabilities, or logits, and the formula's
            densities m, the logits at which ``_logpdf_logit`` gives the log
            density where m is NaN.
        from_log: The query's values from log densities: exp, or the identity.
        fill: The query's values from m: the identity, or log.
    """

    logits: Callable[[chex.Numeric, chex.Numeric], chex.Numeric]
    from_log: Callable[[chex.Numeric], chex.Numeric]
    fill: Callable[[chex.Numeric], chex.Numeric]


_PDF_PATH = _LogPath(logits=_logit_where_nan, from_log=jnp.exp, fill=_identity)
_LOGPDF_PATH = _LogPath(logits=_logit_where_nan, from_log=_identity, fill=jnp.log)
# d computes the logits outside the jax.lax.cond, at every point: there they
# leave XLA's compiled arithmetic of d's jitted forward derivatives as it was,
# bit for bit, where computing them inside the cond changed those derivatives in
# their last bits. Two logarithms a point cost d little beside cdf's bisection.
_D_PATH = _LogPath(logits=_given_logits, from_log=jnp.exp, fill=_identity)


@struct.dataclass
class MetalogBase:
    """Base class for metalog distribution implementations.

    This abstract base class provides the common interface and core functionality
    shared by all metalog distribution types (Metalog and SPTMetalog). It implements
    the fundamental metalog distribution operations including quantile function (PPF),
    probability density function (PDF), cumulative distribution function (CDF),
    and statistical moments.

    Subclasses:
        Metalog: Standard metalog fitted via regression (OLS, Ridge, ElasticNet, Lasso).
            Defined in metalog_jax.metalog.
        SPTMetalog: Symmetric Percentile Triplet metalog with closed-form coefficients.
            Defined in metalog_jax.metalog.

    Attributes:
        metalog_params: Configuration parameters defining the distribution type.
            Can be MetalogParameters (for Metalog) or SPTMetalogParameters
            (for SPTMetalog). Defined in metalog_jax.base.parameters.
        a: Coefficient vector defining the metalog quantile function. Shape is
            (num_terms,) where num_terms depends on the configuration. A list or
            tuple is converted to a float JAX array on construction.

    Example:
        MetalogBase is not instantiated directly. Use Metalog or SPTMetalog:

            >>> import jax.numpy as jnp
            >>> from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
            >>> from metalog_jax.base import MetalogInputData, MetalogParameters
            >>> from metalog_jax.metalog import fit
            >>> from metalog_jax.utils import DEFAULT_Y
            >>>
            >>> samples = jnp.array([1.2, 2.3, 2.8, 3.5, 4.1, 5.6, 6.2, 7.8, 9.1, 10.5])
            >>> data = MetalogInputData.from_values(
            ...     samples, DEFAULT_Y, precomputed_quantiles=False
            ... )
            >>> params = MetalogParameters(
            ...     boundedness=MetalogBoundedness.UNBOUNDED,
            ...     method=MetalogFitMethod.Feasible,
            ...     num_terms=5, lower_bound=0.0, upper_bound=0.0
            ... )
            >>> m = fit(data, params)  # Returns a Metalog
            >>> isinstance(m, MetalogBase)
            True

    See Also:
        metalog_jax.metalog.Metalog: Standard metalog distribution class.
        metalog_jax.metalog.SPTMetalog: SPT metalog distribution class.
        metalog_jax.base.parameters.MetalogParameters: Configuration for Metalog.
        metalog_jax.base.parameters.SPTMetalogParameters: Configuration for SPTMetalog.
    """

    metalog_params: SPTMetalogParameters | MetalogParameters
    a: chex.Numeric

    # The parameter class that load and loads rebuild; SPTMetalog overrides it
    _params_type: ClassVar[type[MetalogParameters | SPTMetalogParameters]] = (
        MetalogParameters
    )

    def __post_init__(self) -> None:
        """Coerce a list or tuple of coefficients to a float JAX array.

        Every method assumes ``a`` is an array (``jnp.result_type``, ``.shape``,
        ``.tolist()``, ``@``), so a plain sequence such as hand-copied coefficients
        would otherwise fail deep inside JAX. Only lists and tuples are
        converted: pytree unflattening under ``jit``/``vmap``/``tree.map`` re-runs
        ``__init__`` with tracers, ``ShapeDtypeStruct`` or ``None`` as ``a``, and
        those must pass through untouched.
        """
        if isinstance(self.a, (list, tuple)):
            object.__setattr__(self, "a", jnp.asarray(self.a, dtype=float))

    def __eq__(self, other: object) -> bool:
        """Check equality between two metalog distribution instances.

        Compares the metalog parameters and coefficient arrays to determine
        equality. For JAX arrays, uses `jnp.allclose` for numerical comparison.

        Args:
            other: The object to compare against.

        Returns:
            bool: True if the two instances are equal, False otherwise.
        """
        if not isinstance(other, MetalogBase):
            return False

        # Compare metalog_params attributes
        if self.metalog_params != other.metalog_params:
            return False

        # Compare coefficient arrays using allclose for numerical comparison
        # Check shape first, then values
        if self.a.shape != other.a.shape:
            return False

        return bool(jnp.allclose(self.a, other.a))

    def __str__(self) -> str:
        """Show the model and its quantile function on one line.

        The coefficients and bounds have 6 significant digits. A traced or batched
        model shows a one-line summary instead.

        Returns:
            str: The one-line equation, such as
                ``Metalog(3 terms, OLS, unbounded): Q(y) = 1.5 - 0.25 ln(y/(1-y)) ...``,
                or a one-line summary if the model is traced or batched.
        """
        return format_line(self)

    def __repr__(self) -> str:
        """Show the model and its quantile function on one line, at full precision.

        The same line as ``str``, with each number written as Python's shortest
        ``repr(float)``, so the coefficients parse back to ``a`` exactly. Each
        subclass defines ``__repr__`` to call this one, because
        ``flax.struct.dataclass`` would otherwise generate its own.

        Returns:
            str: The one-line equation, or a one-line summary if the model is traced
                or batched.
        """
        return format_line(self, precision=None)

    def _repr_latex_(self) -> str | None:
        """Show the quantile function as typeset math in Jupyter and the docs.

        Up to four terms stay on one line. Longer models wrap after every four
        terms, because MathJax doesn't break long equations.

        Returns:
            str | None: The LaTeX, or None if the model is traced or batched, which
                tells IPython to show ``repr`` instead.
        """
        return format_latex(self)

    def print(
        self,
        *,
        header: bool = True,
        q: bool = True,
        m: bool = True,
        verbose: bool = False,
        precision: int = DEFAULT_PRECISION,
        file: TextIO | None = None,
    ) -> None:
        """Print the quantile function, one term per line.

        For a bounded or semi-bounded model, Q(y) maps M(y) back to the support,
        and the options choose which lines appear. An unbounded model's Q(y) is
        M(y), so its terms print once, labelled Q(y) (or M(y) when ``q`` is False).
        A traced or batched model prints a one-line summary instead. The builtin
        ``print(m)`` still prints ``str(m)``.

        Args:
            header: Print a first line describing the model, such as ``Metalog: 5
                terms, OLS, bounded on (0, 15)``, and indent the equations under it.
                Without it, the equations start at the left margin.
            q: Print the quantile function Q(y).
            m: Print M(y), one term per line. For an unbounded model, ``m=False``
                keeps the terms on Q(y)'s line.
            verbose: Write Q(y) with M(y)'s terms in place of M(y), so it reads on
                its own. A bounded Q(y) uses M(y) twice, so the terms appear twice.
            precision: Significant digits of the coefficients and bounds.
            file: Where to write, such as an open file or ``io.StringIO``; standard
                output by default.

        Raises:
            ValueError: If ``q`` and ``m`` are both False, ``verbose`` is True while
                ``q`` is False, or ``precision`` isn't a positive integer.
        """  # noqa: DOC502
        text = format_block(
            self, header=header, q=q, m=m, verbose=verbose, precision=precision
        )
        print(text, file=file)

    @property
    def boundedness(self) -> MetalogBoundedness:
        """Get the boundedness type of the metalog distribution.

        Returns:
            MetalogBoundedness: The boundedness type (UNBOUNDED, STRICTLY_LOWER_BOUND,
                STRICTLY_UPPER_BOUND, or BOUNDED).
        """
        return self.metalog_params.boundedness

    @property
    def lower_bound(self) -> chex.Scalar:
        """Get the lower bound of the metalog distribution.

        Returns:
            chex.Scalar: The lower bound value. Only meaningful when boundedness
                is STRICTLY_LOWER_BOUND or BOUNDED.
        """
        return self.metalog_params.lower_bound

    @property
    def upper_bound(self) -> chex.Scalar:
        """Get the upper bound of the metalog distribution.

        Returns:
            chex.Scalar: The upper bound value. Only meaningful when boundedness
                is STRICTLY_UPPER_BOUND or BOUNDED.
        """
        return self.metalog_params.upper_bound

    @property
    def num_terms(self) -> int:
        """Get the number of terms in the metalog expansion.

        Returns:
            int: The number of terms (coefficients) in the metalog quantile function.
        """
        return self.metalog_params.num_terms

    @property
    def method(self) -> MetalogFitMethod:
        """Get the fit method used for the metalog distribution.

        Returns:
            MetalogFitMethod: The regression method (OLS or Lasso).
        """
        return self.metalog_params.method

    @property
    def term_order(self) -> TermOrder:
        """Get the order of the basis terms, and so of the coefficients ``a``.

        Returns:
            TermOrder: The parameters' ``term_order``. An SPT metalog has 3 terms,
                where the orders agree, so it reports the default,
                DEFAULT_TERM_ORDER.
        """
        return getattr(self.metalog_params, "term_order", DEFAULT_TERM_ORDER)

    def _assert_has_coefficients(self) -> None:
        """Check that the distribution has been fitted with coefficients.

        This is a lightweight check used internally by methods like ``pdf`` to
        avoid recursion when ``assert_fitted`` calls ``pdf`` for validation.

        Raises:
            NotFittedError: If the distribution has not been fitted (no coefficients).
        """
        if len(self.a) < 1:
            raise NotFittedError(
                "Metalog has not been fit yet! Distribution must be fit "
                "before you can call methods on the distribution."
            )

    def assert_fitted(self) -> None:
        """Validate that the metalog distribution has been fitted and is feasible.

        Performs two validation checks:

        1. Verifies that coefficients exist (distribution has been fit).
        2. Computes the PDF at standard quantile points and checks it with
           ``assert_fit_valid`` to ensure all PDF values are strictly positive.

        This method is vmap-compatible through the use of ``jax.experimental.checkify``
        in the underlying PDF validation.

        Raises:
            NotFittedError: If the distribution has not been fitted (no coefficients).
            checkify.JaxRuntimeError: If the fitted distribution produces non-positive
                PDF values, indicating an infeasible fit.
        """  # noqa: DOC502
        self._assert_has_coefficients()
        self.assert_fit_valid(m=self._unchecked_pdf(DEFAULT_Y))

    def assert_certified(self) -> None:
        """Certify the metalog: raise unless it is a valid distribution.

        Runs the full feasibility certificate, ``check_feasibility``, on the
        coefficients, and then the grid check of ``assert_fitted``. The
        certificate decides whether the quantile function decreases anywhere in
        (0, 1), both tails included, which the grid check can miss beyond
        DEFAULT_Y or between its points. The certificate runs first, so a metalog
        it rejects raises its error whatever the grid check finds.

        A metalog is certified when it has passed the certificate at one of the
        certifying steps: a fit (``fit`` with any method, or
        ``fit_spt_metalog``), a load (``load`` or ``loads``), entry into a
        joint-model fit (``fit_copula``), or this call. Those steps call it on
        the models they return. Nothing else certifies: a metalog built by hand
        from coefficients, changed by ``replace`` or rebuilt from its flattened
        form is not certified, even when it was made from a certified one, until
        this is called or the metalog passes another certifying step. Saving
        doesn't certify either. Evaluating a metalog (``ppf``, ``pdf``, ``cdf``,
        ``rvs`` and the others) never runs the certificate: it runs the grid
        check alone, so evaluating an uncertified metalog doesn't certify it.

        The method works under ``jax.jit`` and ``jax.vmap`` through
        ``jax.experimental.checkify``, as ``assert_fitted`` does. The first call
        for a number of terms and a term order in a process compiles the
        certificate, and every certifying step shares that compilation: on an
        Apple M3 CPU it adds about 0.6 s at 5 terms, 1.5 s at 9 and 3.2 s at 16
        to the first fit or load. Later calls reuse it whatever the coefficients,
        the data, the number of samples and the bounds.

        Raises:
            NotFittedError: If the distribution has not been fitted (no coefficients).
            checkify.JaxRuntimeError: If the feasibility certificate rejects the
                coefficients, with CERTIFICATE_FAILED_MESSAGE; or if the density
                isn't positive on DEFAULT_Y, as ``assert_fitted`` raises.
        """  # noqa: DOC502 -- the helpers raise them, the second through checkify
        self._assert_has_coefficients()
        engine = get_engine(int(self.num_terms), self.term_order)
        # check_feasibility is called as it is, not inside a larger jitted
        # function, so that every caller shares its one compilation per engine
        report = check_feasibility(engine, jnp.asarray(self.a, jnp.float64))
        _assert_certificate_passed(report.feasible)
        self.assert_fitted()

    @staticmethod
    def assert_fit_valid(m: chex.Numeric) -> None:
        """Validate that PDF values are strictly positive.

        Checks that all probability density values are positive, which is a
        necessary condition for a valid probability distribution. A metalog
        fit that produces non-positive PDF values is theoretically infeasible.

        This method is vmap-compatible by using ``jax.experimental.checkify``
        for runtime error checking inside JAX transforms.

        Args:
            m: Array of PDF values to validate. All elements must be > 0.

        Raises:
            checkify.JaxRuntimeError: If any PDF value is less than or equal
                to zero, indicating an infeasible metalog fit.
        """  # noqa: DOC502
        checkify.check(
            jnp.all(m > 0),
            "Metalog PDF returned a non-positive value! "
            "This is a theoretically invalid PDF.",
        )

    @staticmethod
    def _assert_density_not_negative(valid: chex.Numeric) -> None:
        """Validate that density values are not negative or NaN, as a query needs.

        ``assert_fit_valid`` without its rejection of 0: far in a tail a
        feasible metalog's density can underflow to 0, which ``pdf``, ``logpdf``
        and ``d`` return. A feasible density underflows to +0; -0 is a negative
        density that underflowed, so it is rejected like one. Where the
        formula's density is NaN, the query returns the density's log from the
        logit scale instead, so that log must not be NaN.
        ``_density_where_nan_from_log`` decides this from the formula's values
        and the log path's, not from the replaced values, so that it leaves the
        compiled arithmetic of the densities, and of their derivatives, as it
        was.

        Args:
            valid: A boolean scalar: whether every density from the formula is
                >= 0 and not -0, or NaN with a log density that isn't.

        Raises:
            checkify.JaxRuntimeError: If any density value is negative, -0 or
                NaN, indicating an infeasible metalog fit.
        """  # noqa: DOC502 -- checkify.check raises it once the caller functionalizes it
        checkify.check(
            valid,
            "Metalog PDF returned a negative value! "
            "This is a theoretically invalid PDF.",
        )

    @staticmethod
    @jax.jit
    def strictly_lower_bound_quantile_transform(
        x: chex.Numeric, lower_bound: chex.Scalar
    ) -> chex.Numeric:
        """Apply logarithmic transformation for strictly lower-bounded quantiles.

        Transforms quantiles from (lower_bound, inf) to (-inf, inf) using log(x - L).

        Args:
            x: Quantile values to transform. Must be > lower_bound.
            lower_bound: The strict lower bound of the distribution.

        Returns:
            chex.Numeric: Transformed quantile values on the unbounded scale.
        """
        return jnp.log(x - lower_bound)

    @staticmethod
    @jax.jit
    def strictly_upper_bound_quantile_transform(
        x: chex.Numeric, upper_bound: chex.Scalar
    ) -> chex.Numeric:
        """Apply negative logarithmic transformation for strictly upper-bounded quantiles.

        Transforms quantiles from (-inf, upper_bound) to (-inf, inf) using -log(U - x).

        Args:
            x: Quantile values to transform. Must be < upper_bound.
            upper_bound: The strict upper bound of the distribution.

        Returns:
            chex.Numeric: Transformed quantile values on the unbounded scale.
        """
        return -jnp.log(upper_bound - x)

    @staticmethod
    @jax.jit
    def bounded_quantile_transform(
        x: chex.Numeric,
        lower_bound: chex.Scalar,
        upper_bound: chex.Scalar,
    ) -> chex.Numeric:
        """Apply logit-like transformation for fully bounded quantiles.

        Transforms quantiles from (lower_bound, upper_bound) to (-inf, inf)
        using log((x - L) / (U - x)).

        Args:
            x: Quantile values to transform. Must be in (lower_bound, upper_bound).
            lower_bound: The strict lower bound of the distribution.
            upper_bound: The strict upper bound of the distribution.

        Returns:
            chex.Numeric: Transformed quantile values on the unbounded scale.
        """
        return jnp.log((x - lower_bound) / (upper_bound - x))

    @staticmethod
    def quantile_transform(
        x: chex.Numeric,
        boundedness: MetalogBoundedness,
        lower_bound: chex.Scalar,
        upper_bound: chex.Scalar,
    ) -> chex.Numeric:
        """Transform quantiles to the scale on which the metalog is unbounded.

        Applies the transform that ``boundedness`` selects: none for UNBOUNDED,
        then strictly_lower_bound_quantile_transform,
        strictly_upper_bound_quantile_transform or bounded_quantile_transform.
        ``boundedness`` is a static parameter field, so this dispatches in Python
        and works inside ``jax.jit`` and ``jax.vmap``.

        Args:
            x: Quantile values inside the distribution's support.
            boundedness: Boundedness type of the distribution.
            lower_bound: Lower bound, used by STRICTLY_LOWER_BOUND and BOUNDED.
            upper_bound: Upper bound, used by STRICTLY_UPPER_BOUND and BOUNDED.

        Returns:
            chex.Numeric: Transformed quantile values on the unbounded scale.
        """
        if boundedness == MetalogBoundedness.STRICTLY_LOWER_BOUND:
            return MetalogBase.strictly_lower_bound_quantile_transform(x, lower_bound)
        if boundedness == MetalogBoundedness.STRICTLY_UPPER_BOUND:
            return MetalogBase.strictly_upper_bound_quantile_transform(x, upper_bound)
        if boundedness == MetalogBoundedness.BOUNDED:
            return MetalogBase.bounded_quantile_transform(x, lower_bound, upper_bound)
        return x

    @staticmethod
    def inverse_quantile_transform(
        m: chex.Numeric,
        boundedness: MetalogBoundedness,
        lower_bound: chex.Scalar,
        upper_bound: chex.Scalar,
    ) -> chex.Numeric:
        """Map values of the unbounded metalog back to the distribution's support.

        The inverse of quantile_transform (Keelin 2016, Section 4): ``L + e^M``
        for STRICTLY_LOWER_BOUND, ``U - e^(-M)`` for STRICTLY_UPPER_BOUND and
        ``(L + U e^M) / (1 + e^M)`` for BOUNDED.

        Args:
            m: Values of the unbounded metalog quantile function.
            boundedness: Boundedness type of the distribution.
            lower_bound: Lower bound, used by STRICTLY_LOWER_BOUND and BOUNDED.
            upper_bound: Upper bound, used by STRICTLY_UPPER_BOUND and BOUNDED.

        Returns:
            chex.Numeric: Quantile values in the distribution's support.
        """
        if boundedness == MetalogBoundedness.STRICTLY_LOWER_BOUND:
            return lower_bound + jnp.exp(m)
        if boundedness == MetalogBoundedness.STRICTLY_UPPER_BOUND:
            return upper_bound - jnp.exp(-m)
        if boundedness == MetalogBoundedness.BOUNDED:
            return (lower_bound + upper_bound * jnp.exp(m)) / (1 + jnp.exp(m))
        return m

    @staticmethod
    @jax.jit
    def delta_term(x: chex.Numeric) -> chex.Numeric:
        """Compute the delta term (x - 0.5) used in metalog basis functions.

        Args:
            x: Probability values in (0, 1).

        Returns:
            chex.Numeric: The delta term values (x - 0.5).
        """
        return x - 0.5

    @staticmethod
    @jax.jit
    def log_term(x: chex.Numeric) -> chex.Numeric:
        """Compute the logit transformation log(x / (1 - x)).

        Args:
            x: Probability values in (0, 1).

        Returns:
            chex.Numeric: The logit-transformed values.
        """
        return jnp.log(x / (1 - x))

    @staticmethod
    @jax.jit
    def product_term(x: chex.Numeric) -> chex.Numeric:
        """Compute the product term x * (1 - x).

        This term appears in the derivative of the logit function and is used
        in PDF computation.

        Args:
            x: Probability values in (0, 1).

        Returns:
            chex.Numeric: The product term values x * (1 - x).
        """
        return x * (1 - x)

    @staticmethod
    def get_quantiles(
        data: MetalogInputData,
        metalog_params: MetalogParameters,
    ) -> chex.Numeric:
        """Extract and transform quantiles from validated input data.

        Applies the appropriate boundedness transformation to convert quantiles
        from their natural domain to the unbounded (-inf, inf) scale used
        internally by the metalog.

        Args:
            data: Validated input data containing quantile values (x) and
                probability levels (y).
            metalog_params: Configuration parameters specifying boundedness
                type and bound values.

        Returns:
            chex.Numeric: Transformed quantile values on the unbounded scale.

        Raises:
            chex.AssertionError: If the number of data points is less than num_terms.
        """  # noqa: DOC502
        x = data.x
        chex.assert_axis_dimension_gteq(x, 0, metalog_params.num_terms)
        return MetalogBase.quantile_transform(
            x,
            metalog_params.boundedness,
            metalog_params.lower_bound,
            metalog_params.upper_bound,
        )

    @staticmethod
    @partial(jax.jit, static_argnames=["num_terms", "term_order"])
    def _get_target(
        y: chex.Numeric,
        num_terms: int,
        term_order: TermOrder = DEFAULT_TERM_ORDER,
    ) -> chex.Numeric:
        """Construct the design matrix of metalog basis functions from input data.

        Builds the matrix Y where each column corresponds to a metalog basis function
        evaluated at the probability levels y, in the order ``term_basis`` gives.
        Both orders start 1, L, xL, x, x^2, x^2 L, with x = y - 0.5 and
        L = log(y / (1-y)); later terms are powers of x, with and without L.

        Args:
            y: Probability levels in (0, 1), shape (m,).
            num_terms: Number of metalog terms (basis functions) to include.
            term_order: The order of the basis terms.

        Returns:
            chex.Numeric: Design matrix of shape (m, num_terms).
        """
        delta = y - 0.5
        log = jnp.log(y / (1 - y))
        columns = []
        for power, has_logit in term_basis(num_terms, term_order):
            if power == 0:
                column = log if has_logit else jnp.ones(y.shape[0])
            else:
                column = delta if power == 1 else jnp.power(delta, power)
                if has_logit:
                    column = log * column
            columns.append(column)
        return jnp.stack(columns, axis=1)

    @staticmethod
    def get_target(
        data: MetalogInputData, metalog_params: MetalogParameters
    ) -> chex.Numeric:
        """Construct the design matrix from input data and parameters.

        Convenience wrapper around _get_target that extracts the probability
        levels, num_terms and term_order from the input objects.

        Args:
            data: Validated input data containing probability levels (y).
            metalog_params: Configuration parameters specifying num_terms and
                term_order.

        Returns:
            chex.Numeric: Design matrix of shape (m, num_terms).
        """
        return MetalogBase._get_target(
            y=data.y,
            num_terms=metalog_params.num_terms,
            term_order=metalog_params.term_order,
        )

    @partial(jax.jit, static_argnames=["num_terms"])
    def _ppf(self, x: chex.Numeric, num_terms: int) -> chex.Numeric:
        """Compute the unbounded metalog quantile function (internal PPF computation).

        Evaluates the metalog quantile function on the unbounded scale before
        applying any boundedness transformations. This is the core computation
        M(y) = sum(a_k * basis_k(y)).

        Args:
            x: Probability values in (0, 1) at which to evaluate the quantile function.
            num_terms: Number of terms in the metalog expansion.

        Returns:
            chex.Numeric: Quantile values on the unbounded (-inf, inf) scale.
        """
        delta_term = self.delta_term(x)
        log_term = self.log_term(x)
        # Every order starts with 1 and L, so a[0] + a[1] L, then a_j x^p (times L)
        ppf = self.a[0] + (self.a[1] * log_term)
        for j, (power, has_logit) in enumerate(
            term_basis(num_terms, self.term_order)[2:], start=2
        ):
            term = self.a[j] * (
                delta_term if power == 1 else jnp.power(delta_term, power)
            )
            ppf += term * log_term if has_logit else term
        return ppf

    def ppf(self, x: chex.Numeric) -> chex.Numeric:
        """Compute the percent point function (quantile function) of the distribution.

        The PPF is the inverse of the CDF: for a probability p, ppf(p) returns
        the value x such that P(X <= x) = p.

        Args:
            x: Probability values in (0, 1) at which to evaluate the quantile function.
                Can be a scalar or array.

        Returns:
            chex.Numeric: Quantile values corresponding to the input probabilities.
                Same shape as input.

        Raises:
            ValueError: If x contains values outside (0, 1).
            NotFittedError: If the distribution has not been fitted.
        """  # noqa: DOC502
        assert_float_array(x)
        assert_probability_range(x)
        self.assert_fitted()

        # Evaluate the basis in the coefficients' precision, as pdf() does, so
        # float32 probabilities don't round the basis to float32
        x = jnp.asarray(x, dtype=jnp.result_type(x, self.a))
        ppf = self._ppf(x, self.num_terms)
        return self.inverse_quantile_transform(
            ppf, self.boundedness, self.lower_bound, self.upper_bound
        )

    @partial(jax.jit, static_argnames=["num_terms"])
    def _pdf(self, x: chex.Numeric, num_terms: int) -> chex.Numeric:
        """Compute the unbounded metalog density m(y) = 1 / M'(y) (internal PDF).

        A method compiled once per model structure, like ``_ppf``. Defined inside
        ``pdf``, it would be a new function on every call, so ``jax.jit`` would
        recompile it every time.

        Args:
            x: Probability values in (0, 1) at which to evaluate the density.
            num_terms: Number of terms in the metalog expansion.

        Returns:
            chex.Numeric: Density values on the unbounded scale.
        """
        product_term = self.product_term(x)
        delta_term = self.delta_term(x)
        log_term = self.log_term(x)

        if num_terms == 2:
            return product_term / self.a[1]

        # M'(y): d/dy L = 1 / (y(1-y)), d/dy x^p = p x^(p-1), and
        # d/dy x^p L = x^p / (y(1-y)) + p x^(p-1) L
        m_inv = self.a[1] / product_term
        for j, (power, has_logit) in enumerate(
            term_basis(num_terms, self.term_order)[2:], start=2
        ):
            if has_logit and power == 1:
                m_inv += self.a[j] * ((delta_term / product_term) + log_term)
            elif has_logit:
                m_inv += self.a[j] * (
                    (jnp.power(delta_term, power) / product_term)
                    + power * jnp.power(delta_term, power - 1) * log_term
                )
            elif power == 1:
                m_inv += self.a[j]
            else:
                m_inv += power * self.a[j] * jnp.power(delta_term, power - 1)
        return 1.0 / m_inv

    def pdf(self, x: chex.Numeric) -> chex.Numeric:
        """Compute the probability density function of the metalog distribution.

        The PDF is computed as the reciprocal of the derivative of the quantile
        function (PPF), with appropriate transformations for bounded distributions.

        Args:
            x: Probability values in (0, 1) at which to evaluate the PDF.
                Can be a scalar or array.

        Returns:
            chex.Numeric: Probability density values. Same shape as input. Far in
            a tail the density can underflow, and there it is 0 or the subnormal
            number it rounds to. Where the density's formula overflows, it is
            computed from its log instead, and is inf if it exceeds the largest
            float.

        Raises:
            ValueError: If x contains values outside (0, 1).
            NotFittedError: If the distribution has not been fitted.
            checkify.JaxRuntimeError: If the PDF contains negative or NaN values,
                indicating an infeasible metalog fit.
        """  # noqa: DOC502 -- _checked_density raises them
        return self._checked_density(x, _PDF_PATH)

    def _checked_density(self, x: chex.Numeric, path: _LogPath) -> chex.Numeric:
        """Check x, compute a density query's values and check the density.

        Args:
            x: Probability values in (0, 1) at which to evaluate the PDF.
            path: The query's ``_LogPath``: ``_PDF_PATH`` or ``_LOGPDF_PATH``.

        Returns:
            chex.Numeric: ``path.fill`` of the densities, with the shape of x,
            computed from the log density where the formula fails.

        Raises:
            ValueError: If x contains values outside (0, 1).
            NotFittedError: If the distribution has not been fitted.
            checkify.JaxRuntimeError: If the PDF contains negative or NaN values,
                indicating an infeasible metalog fit.
        """  # noqa: DOC502
        assert_float_array(x)
        assert_probability_range(x)
        self._assert_has_coefficients()
        m = self._unchecked_pdf(x)
        filled = path.fill(m)
        values, valid = self._density_where_nan_from_log(
            jnp.asarray(x, dtype=m.dtype), m, filled, path
        )
        # Not assert_fit_valid, which would also reject a density that
        # underflows to 0 at a valid probability (FR-040)
        self._assert_density_not_negative(valid)
        return _with_derivative_of(values, filled)

    def _unchecked_pdf(self, x: chex.Numeric) -> chex.Numeric:
        """Compute ``pdf`` without checking its argument or its values.

        Args:
            x: Probability values in (0, 1) at which to evaluate the PDF.

        Returns:
            chex.Numeric: Probability density values, with the shape of x; 0
            where the density underflows.
        """
        # Evaluate the basis in the coefficients' precision: float32 rounding of
        # log(y / (1 - y)) times large coefficients can flip the sign of a small but
        # positive density (e.g. float32 probabilities with a float64 fit).
        x = jnp.asarray(x, dtype=jnp.result_type(x, self.a))
        num_terms = self.num_terms
        m = self._pdf(x, num_terms)
        if self.boundedness != MetalogBoundedness.UNBOUNDED:
            M = self._ppf(x, num_terms)
            if self.boundedness == MetalogBoundedness.STRICTLY_LOWER_BOUND:
                m = m * jnp.exp(-M)
            elif self.boundedness == MetalogBoundedness.STRICTLY_UPPER_BOUND:
                m = m * jnp.exp(M)
            elif self.boundedness == MetalogBoundedness.BOUNDED:
                m = (m * (1 + jnp.exp(M)) ** 2) / (
                    (self.upper_bound - self.lower_bound) * jnp.exp(M)
                )
        return m

    @partial(jax.jit, static_argnums=4)
    def _density_where_nan_from_log(
        self, x: chex.Numeric, m: chex.Numeric, filled: chex.Numeric, path: _LogPath
    ) -> tuple[chex.Numeric, chex.Numeric]:
        """Replace filled's NaNs from the log density, and check the densities.

        The density's formula can be NaN where the density is a number. At the
        smallest normal probabilities the slope 1 / M'(y) of a lower-bounded or
        bounded metalog underflows to 0 while the back-transform's factor
        overflows to inf, and next to the upper bound of a steep bounded metalog
        (1 + e^M)^2 and e^M both overflow: 0 times inf and inf over inf are NaN.
        There the log density is ``_logpdf_logit``, which is NaN too only where
        the slope is negative or NaN, as an infeasible fit's is.

        A feasible fit's formula is almost never NaN, so a ``jax.lax.cond``
        evaluates ``_logpdf_logit`` only when some m is, and otherwise returns
        filled itself: the query then costs what the formula alone costs. Under
        ``jax.vmap`` the cond's predicate covers the whole batch
        (``_found_flags``), so the cond stays a cond: it evaluates the log path
        for every member when some member's m is NaN, and for none otherwise.
        Callers take the derivative of filled alone, with
        ``_with_derivative_of``, so every value that isn't NaN, and its
        derivative, is the formula's, bit for bit.

        Args:
            x: The query's probabilities in (0, 1), in the dtype of m, or the
                logits ``path.logits`` takes.
            m: The densities ``_unchecked_pdf`` gives.
            filled: ``path.fill(m)``.
            path: How the query computes its values where m is NaN.

        Returns:
            tuple[chex.Numeric, chex.Numeric]: filled with its NaNs replaced by
            ``path.from_log`` of the log densities, and a boolean scalar:
            whether no m is negative or -0, and no log density is NaN where m
            is.
        """
        invalid, any_nan = _density_flags(m)

        def from_log() -> tuple[chex.Numeric, chex.Numeric]:
            nan = jnp.isnan(m)
            log_density = self._logpdf_logit(path.logits(x, m))
            logs = jnp.all(~nan | ~jnp.isnan(log_density))
            return jnp.where(nan, path.from_log(log_density), filled), logs

        values, logs = jax.lax.cond(
            any_nan, from_log, lambda: (filled, jnp.asarray(True))
        )
        return values, ~invalid & logs

    def _logit_parts(self) -> tuple[Engine, chex.Array, chex.Array]:
        """The engine and the location and scale polynomials of the coefficients.

        Returns:
            tuple[Engine, chex.Array, chex.Array]: ``(engine, mu, s)``, so that
            M(y) = mu(y - 0.5) + s(y - 0.5) logit(y).
        """
        engine = get_engine(int(self.num_terms), self.term_order)
        mu, s = engine.split(jnp.asarray(self.a, jnp.float64))
        return engine, mu, s

    def _from_unbounded(self, m: chex.Numeric) -> chex.Numeric:
        """Map the unbounded metalog M to the support, without overflowing.

        The same back-transform as inverse_quantile_transform, with BOUNDED written
        as L + (U - L) sigmoid(M) so that a large M gives U rather than inf / inf.

        Args:
            m: Values of the unbounded quantile function M.

        Returns:
            chex.Numeric: Quantile values in the distribution's support.
        """
        lower, upper = self.lower_bound, self.upper_bound
        if self.boundedness == MetalogBoundedness.STRICTLY_LOWER_BOUND:
            return lower + jnp.exp(m)
        if self.boundedness == MetalogBoundedness.STRICTLY_UPPER_BOUND:
            return upper - jnp.exp(-m)
        if self.boundedness == MetalogBoundedness.BOUNDED:
            return lower + (upper - lower) * jax.nn.sigmoid(m)
        return m

    def _log_dx_dm(self, m: chex.Numeric) -> chex.Numeric:
        """Log of the back-transform's slope dX/dM at M = m.

        Args:
            m: Values of the unbounded quantile function M.

        Returns:
            chex.Numeric: log(dX/dM), which is 0 for UNBOUNDED.
        """
        if self.boundedness == MetalogBoundedness.STRICTLY_LOWER_BOUND:
            return m
        if self.boundedness == MetalogBoundedness.STRICTLY_UPPER_BOUND:
            return -m
        if self.boundedness == MetalogBoundedness.BOUNDED:
            width = jnp.log(self.upper_bound - self.lower_bound)
            return width + jax.nn.log_sigmoid(m) + jax.nn.log_sigmoid(-m)
        return jnp.zeros_like(m)

    @jax.jit
    def _cdf_logit(self, q: chex.Numeric) -> chex.Numeric:
        """Return logit(cdf(q)), by inverting the quantile function.

        The inversion is ``_cdf_logit_from_leaves``, a bisection with its own
        derivative rule, so the result can be differentiated in q and in the
        coefficients. A derivative rule may not close over traced values, so it
        is given the metalog's leaves as arguments.

        The rule stays removable, so that the tests can check it changes no
        value. This method reads ``_cdf_logit_from_leaves`` from the module each
        time it is traced, and ``_cdf_logit_from_leaves.fun`` is the bisection
        without the rule: a test that sets the module's name to it, and clears
        the compiled copies of this module's functions, evaluates cdf, sf,
        logsf and d with no derivative rule.

        Args:
            q: Quantile values, in the coefficients' float dtype.

        Returns:
            chex.Numeric: logit(P(X <= q)): -inf at or below the support, +inf at
            or above it, and NaN where q is NaN.
        """
        leaves, structure = jax.tree.flatten(self)
        return _cdf_logit_from_leaves(structure, q, *leaves)

    @jax.jit
    def _ppf_logit(self, t: chex.Numeric) -> chex.Numeric:
        """Return the quantile at y = sigmoid(t), evaluated at the logit t.

        The inverse of ``_cdf_logit``. Working with t rather than y keeps both
        tails exact, where y itself rounds to 0 or 1, and the BOUNDED back-transform
        returns a bound rather than NaN where M is large. It doesn't check the fit
        or the range of t.

        Args:
            t: Logits of the probabilities, of any shape, in float64.

        Returns:
            chex.Numeric: Quantile values in the distribution's support, with the
            shape of t.

        References:
            Keelin, T. W. (2016). The Metalog Distributions. Decision Analysis,
            13(4), 243-277. https://doi.org/10.1287/deca.2016.0338

        Example:
            >>> import jax.numpy as jnp
            >>> from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
            >>> from metalog_jax.base import MetalogInputData, MetalogParameters
            >>> from metalog_jax.metalog import fit
            >>> from metalog_jax.utils import DEFAULT_Y
            >>>
            >>> samples = jnp.array([1.2, 2.3, 2.8, 3.5, 4.1, 5.6, 6.2, 7.8, 9.1, 10.5])
            >>> data = MetalogInputData.from_values(
            ...     samples, DEFAULT_Y, precomputed_quantiles=False
            ... )
            >>> params = MetalogParameters(
            ...     boundedness=MetalogBoundedness.STRICTLY_LOWER_BOUND,
            ...     method=MetalogFitMethod.Feasible,
            ...     num_terms=5, lower_bound=0.0, upper_bound=0.0
            ... )
            >>> m = fit(data, params)
            >>> bool(jnp.allclose(m._ppf_logit(jnp.array(0.0)), m.ppf(0.5)))
            True
            >>> # sigmoid(-800) rounds to 0, but the value above the bound doesn't
            >>> bool(m._ppf_logit(jnp.array(-800.0)) > 0.0)
            True
        """
        _, mu, s = self._logit_parts()
        return self._from_unbounded(_unbounded_ppf_at_logit(mu, s, t))

    @jax.jit
    def _logpdf_logit(self, t: chex.Numeric) -> chex.Numeric:
        """Return the log density at the quantile of y = sigmoid(t).

        The density of X at that quantile is y (1 - y) / (dM/dt dX/dM), so its log
        is log_sigmoid(t) + log_sigmoid(-t) - log(dM/dt) - log(dX/dM), each term
        exact in both tails. It doesn't check the fit or the range of t; where the
        fit is infeasible, dM/dt < 0 and the result is NaN.

        Args:
            t: Logits of the probabilities, of any shape, in float64.

        Returns:
            chex.Numeric: Log-density values, with the shape of t.

        References:
            Keelin, T. W. (2016). The Metalog Distributions. Decision Analysis,
            13(4), 243-277. https://doi.org/10.1287/deca.2016.0338

        Example:
            >>> import jax.numpy as jnp
            >>> from metalog_jax.base import MetalogBoundedness, MetalogFitMethod
            >>> from metalog_jax.base import MetalogInputData, MetalogParameters
            >>> from metalog_jax.metalog import fit
            >>> from metalog_jax.utils import DEFAULT_Y
            >>>
            >>> samples = jnp.array([1.2, 2.3, 2.8, 3.5, 4.1, 5.6, 6.2, 7.8, 9.1, 10.5])
            >>> data = MetalogInputData.from_values(
            ...     samples, DEFAULT_Y, precomputed_quantiles=False
            ... )
            >>> params = MetalogParameters(
            ...     boundedness=MetalogBoundedness.UNBOUNDED,
            ...     method=MetalogFitMethod.Feasible,
            ...     num_terms=5, lower_bound=0.0, upper_bound=0.0
            ... )
            >>> m = fit(data, params)
            >>> y = jnp.array([0.1, 0.5, 0.9])
            >>> t = jnp.log(y) - jnp.log1p(-y)
            >>> bool(jnp.allclose(m._logpdf_logit(t), m.logpdf(y)))
            True
        """
        engine, mu, s = self._logit_parts()
        m = _unbounded_ppf_at_logit(mu, s, t)
        log_dy_dt = jax.nn.log_sigmoid(t) + jax.nn.log_sigmoid(-t)
        log_dm_dt = jnp.log(engine.level(1, mu, s, t))
        return log_dy_dt - log_dm_dt - self._log_dx_dm(m)

    def _checked_cdf_logit(self, q: chex.Numeric) -> chex.Numeric:
        """Check the fit, then return _cdf_logit of q as a float array.

        Args:
            q: Quantile values: a Python or NumPy number, or an array of any shape.

        Returns:
            chex.Numeric: logit(P(X <= q)), with the shape of q.

        Raises:
            NotFittedError: If the distribution has not been fitted.
            checkify.JaxRuntimeError: If the fit is infeasible.
        """  # noqa: DOC502
        self.assert_fitted()
        q = jnp.asarray(q, dtype=jnp.result_type(q, self.a, float))
        return self._cdf_logit(q)

    def cdf(self, q: chex.Numeric) -> chex.Numeric:
        """Compute the cumulative distribution function.

        Returns P(X <= q) for the fitted metalog distribution, by inverting the
        quantile function: bisection on the logit scale finds the y with
        ppf(y) = q, so cdf(ppf(y)) = y to rounding over all of (0, 1).

        ``cdf``, its alias ``p``, ``sf``, ``logsf`` and the density at a value,
        ``d``, can be differentiated in the value and in the coefficients ``a``,
        with ``jax.grad``, ``jax.jacfwd``, ``jax.jacrev`` and ``jax.hessian``:

        - The derivative of ``cdf`` in the value is the density, ``d(q)``.
        - Orders: first and second, the mixed second derivative in a value and
          a coefficient included. Second derivatives work as forward over
          forward and as forward over reverse, which ``jax.hessian`` uses.
          Other compositions of modes and higher orders aren't promised.
        - Modes: forward and reverse.
        - Where: at every coefficient vector whose quantile function increases
          everywhere, fitted or not; under ``jax.jit``; for a batch of values;
          and for a batch of models under ``jax.vmap``. At an infeasible
          coefficient vector the derivatives aren't promised.
        - Outside the support, exactly on a bound and at an infinite value,
          ``cdf`` and ``sf`` are constant, and their derivatives in the value
          and in the coefficients are 0, for an unbounded metalog at an
          infinite value too. On a bound this is the derivative from outside
          the support, not the one-sided limit from inside. At a NaN value they
          are NaN. The derivative of ``d`` or ``logsf`` at such a value isn't
          promised, but asking for it doesn't raise.
        - A derivative in a bound isn't promised.
        - Cost: a derivative runs the bisection once, as the value does, and
          then evaluates the derivatives of the quantile function at the
          result. It doesn't differentiate the steps of the bisection, so a
          first derivative costs little more than the value.

        Args:
            q: Quantile values at which to evaluate the CDF: a Python or NumPy
                number, or an array of any shape, including a 0-d array.

        Returns:
            chex.Numeric: Probabilities in [0, 1], with the shape of q: 0 at or
            below the support's lower bound, and 1 at or above its upper bound.

        Raises:
            NotFittedError: If the distribution has not been fitted.
            checkify.JaxRuntimeError: If the fit is infeasible.

        Example:
            >>> import jax
            >>> import jax.numpy as jnp
            >>> from metalog_jax.base import MetalogBoundedness, SPTMetalogParameters
            >>> from metalog_jax.metalog import fit_spt_metalog
            >>>
            >>> params = SPTMetalogParameters(
            ...     boundedness=MetalogBoundedness.STRICTLY_LOWER_BOUND,
            ...     alpha=0.1, lower_bound=0.0, upper_bound=0.0
            ... )
            >>> m = fit_spt_metalog(
            ...     jnp.array([1.0, 1.6, 2.8]), params, precomputed_quantiles=True
            ... )
            >>> round(float(m.cdf(1.6)), 6)
            0.5
            >>> # The derivative in the value is the density
            >>> bool(jnp.allclose(jax.grad(m.cdf)(1.6), m.d(1.6)))
            True
            >>> # Below the support the cdf is constant
            >>> float(jax.grad(m.cdf)(-1.0))
            0.0
        """  # noqa: DOC502
        return jax.nn.sigmoid(self._checked_cdf_logit(q))

    def rvs(self, rv_params: MetalogRandomVariableParameters) -> chex.Numeric:
        """Generate random variates from the fitted metalog distribution.

        Samples are generated by inverse transform sampling: uniform draws u in
        the open interval (0, 1), returned as ppf(u). With HDRPRNGParameters,
        draw i uses HDR trial ``trial + i``, so the default ``trial=1`` draws
        trials 1 to size, and ``trial=size + 1`` continues the same stream.

        Args:
            rv_params: Parameters controlling random variate generation, including
                PRNG configuration (HDR or JAX-based) and sample size.

        Returns:
            chex.Numeric: Random samples from the distribution, shape (size,).

        Raises:
            chex.AssertionError: If size is not positive or exceeds max_draws.
            checkify.JaxRuntimeError: If the PDF is infeasible (non-positive values).
        """  # noqa: DOC502
        prng_params = rv_params.prng_params
        size = rv_params.size
        chex.assert_scalar_positive(size)
        chex.assert_scalar_non_negative(rv_params.max_draws - size)
        if isinstance(prng_params, HDRPRNGParameters):
            u = _hdr_uniforms(prng_params, size)
        elif isinstance(prng_params, JaxUniformDistributionParameters):
            u = _jax_uniforms(jax.random.PRNGKey(prng_params.seed), size)

        self.assert_fit_valid(m=self._unchecked_pdf(DEFAULT_Y_FULL))
        return self.ppf(u)

    def logpdf(self, x: chex.Numeric) -> chex.Numeric:
        """Compute the natural logarithm of the probability density function.

        Args:
            x: Probability values in (0, 1) at which to evaluate log(PDF).

        Returns:
            chex.Numeric: Log-density values. Same shape as input. This is the
            log of ``pdf``, so it is -inf where the density underflows to 0.
            Where the density's formula overflows, it is the log density on the
            logit scale, which is finite even where ``pdf`` is inf.

        Raises:
            ValueError: If x contains values outside (0, 1).
            NotFittedError: If the distribution has not been fitted.
            checkify.JaxRuntimeError: If the PDF contains negative or NaN values,
                indicating an infeasible metalog fit.
        """  # noqa: DOC502 -- _checked_density raises them
        return self._checked_density(x, _LOGPDF_PATH)

    def logppf(self, x: chex.Numeric) -> chex.Numeric:
        """Compute the natural logarithm of the percent point function.

        Args:
            x: Probability values in (0, 1) at which to evaluate log(PPF).

        Returns:
            chex.Numeric: Log-quantile values. Same shape as input.
        """
        return jnp.log(self.ppf(x))

    def sf(self, x: chex.Numeric) -> chex.Numeric:
        """Compute the survival function (complement of CDF).

        The survival function is S(x) = 1 - F(x) = P(X > x).

        It can be differentiated in the value and in the coefficients, as
        ``cdf`` describes: its derivative in the value is minus the density, and
        0 wherever the survival function is constant.

        Args:
            x: Quantile values at which to evaluate the survival function.

        Returns:
            chex.Numeric: Survival probabilities in [0, 1], with the shape of x.
            Computed from the complementary logit, so it stays accurate in the upper
            tail, where 1 - cdf(x) would round to 0.
        """
        return jax.nn.sigmoid(-self._checked_cdf_logit(x))

    def logsf(self, x: chex.Numeric) -> chex.Numeric:
        """Compute the natural logarithm of the survival function.

        It can be differentiated in the value and in the coefficients, as
        ``cdf`` describes. Where the survival function is 0, at or above the
        support's upper bound, the result is -inf and its derivative isn't
        promised.

        Args:
            x: Quantile values at which to evaluate log(SF).

        Returns:
            chex.Numeric: Log-survival probabilities, with the shape of x.
        """
        return jax.nn.log_sigmoid(-self._checked_cdf_logit(x))

    def isf(self, q: chex.Numeric) -> chex.Numeric:
        """Compute the inverse survival function (inverse complementary CDF).

        Returns the value x such that P(X > x) = q, equivalent to ppf(1 - q).

        Args:
            q: Probability values in (0, 1).

        Returns:
            chex.Numeric: Quantile values corresponding to survival probabilities.
        """
        return self.ppf(1 - q)

    def _has_exact_moments(self) -> bool:
        """Whether closed-form moments apply (unbounded metalogs only)."""
        return self.boundedness == MetalogBoundedness.UNBOUNDED

    def _exact_mean_and_variance(self) -> tuple[chex.Scalar, chex.Scalar]:
        """Exact mean and variance of an unbounded metalog."""
        engine = get_engine(int(self.num_terms), self.term_order)
        return mean_and_variance(engine, jnp.asarray(self.a, jnp.float64))

    def _exact_shape(self) -> tuple[chex.Scalar, chex.Scalar]:
        """Exact skewness and (Pearson) kurtosis of an unbounded metalog."""
        engine = get_engine(int(self.num_terms), self.term_order)
        stats = summary_stats(engine, jnp.asarray(self.a, jnp.float64))
        return stats["skewness"], stats["kurtosis"]

    @jax.jit
    def _quadrature_moments(
        self,
    ) -> tuple[chex.Scalar, chex.Scalar, chex.Scalar, chex.Scalar]:
        """Mean, variance, skewness and kurtosis by quadrature on the logit scale.

        E[g(X)] is the integral of g(Q(y)) over (0, 1), here by the tanh-sinh rule
        of _tanh_sinh_rule. A semi-bounded metalog has a power-law tail: as y
        approaches the unbounded end, M(y) grows like s_end logit(y), where s_end is
        the scale polynomial at that end, so X behaves like a Pareto variable with
        index 1 / s_end, and E[|X|^k] is finite only when k s_end < 1. Moments
        that don't exist follow scipy.stats: the mean is -inf or inf, the variance
        inf, and the skewness and kurtosis NaN.

        Returns:
            tuple: ``(mean, variance, skewness, kurtosis)``, kurtosis as Pearson's.
        """
        _, mu, s = self._logit_parts()
        x = self._from_unbounded(_unbounded_ppf_at_logit(mu, s, _QUADRATURE_NODES))
        mean = jnp.sum(_QUADRATURE_WEIGHTS * x)
        # Centre and scale by the interquartile range before taking powers, so
        # (X - mean)^4 doesn't overflow in a heavy tail whatever the units of X
        quartile_logits = logit(jnp.asarray(_LogitScale.SCALE_PROBABILITIES.value))
        quartiles = self._from_unbounded(
            _unbounded_ppf_at_logit(mu, s, quartile_logits)
        )
        scale = quartiles[1] - quartiles[0]
        c = (x - mean) / scale
        m2, m3, m4 = (jnp.sum(_QUADRATURE_WEIGHTS * c**p) for p in (2, 3, 4))

        if self.boundedness == MetalogBoundedness.STRICTLY_LOWER_BOUND:
            upper_end = jnp.asarray(_LogitScale.UPPER_TAIL_X.value)
            tail, infinite_mean = _horner(s, upper_end), jnp.inf
        elif self.boundedness == MetalogBoundedness.STRICTLY_UPPER_BOUND:
            lower_end = jnp.asarray(_LogitScale.LOWER_TAIL_X.value)
            tail, infinite_mean = _horner(s, lower_end), -jnp.inf
        else:  # BOUNDED: every moment is finite
            tail, infinite_mean = jnp.asarray(0.0), jnp.nan

        def exists(order: int) -> chex.Array:
            return order * tail < 1

        return (
            jnp.where(exists(1), mean, infinite_mean),
            jnp.where(exists(2), m2 * scale**2, jnp.inf),
            jnp.where(exists(3), m3 / m2**1.5, jnp.nan),
            jnp.where(exists(4), m4 / m2**2, jnp.nan),
        )

    def _bounded_moments(
        self,
    ) -> tuple[chex.Scalar, chex.Scalar, chex.Scalar, chex.Scalar]:
        """Check the fit, then return _quadrature_moments.

        Returns:
            tuple: ``(mean, variance, skewness, kurtosis)``.

        Raises:
            NotFittedError: If the distribution has not been fitted.
            checkify.JaxRuntimeError: If the fit is infeasible.
        """  # noqa: DOC502
        self.assert_fitted()
        return self._quadrature_moments()

    @property
    def mean(self) -> chex.Scalar:
        """Compute the mean (expected value) of the metalog distribution.

        Exact for unbounded metalogs, via the closed-form integrals of Baucells,
        Chrisman, Keelin and Xu (2025) (Lemma 1, Proposition 3). Bounded and
        semi-bounded metalogs have no closed form after the log/logit
        back-transform, so their mean is the integral of the quantile function,
        by tanh-sinh quadrature on the logit scale. A semi-bounded metalog's mean
        is infinite when its tail is too heavy (see ``var``).

        Returns:
            chex.Scalar: The mean of the distribution.

        References:
            Baucells, M., Chrisman, L., Keelin, T. W., & Xu, Z. S. (2025). On the
            Properties of the Metalog Distribution. Darden Business School Working
            Paper No. 5279416. https://doi.org/10.2139/ssrn.5279416
        """
        if self._has_exact_moments():
            return self._exact_mean_and_variance()[0]
        return self._bounded_moments()[0]

    @property
    def median(self) -> chex.Scalar:
        """Compute the median of the metalog distribution.

        The median is the 50th percentile, computed exactly via ppf(0.5).

        Returns:
            chex.Scalar: The median of the distribution.
        """
        return self.ppf(0.5)

    @property
    def var(self) -> chex.Scalar:
        """Compute the variance of the metalog distribution.

        Exact for unbounded metalogs (see ``mean``), and by quadrature for bounded
        and semi-bounded metalogs. A semi-bounded metalog's open end has a
        power-law tail: its k-th moment is finite only when k times the scale
        polynomial at that end, s(0.5) for STRICTLY_LOWER_BOUND or s(-0.5) for
        STRICTLY_UPPER_BOUND, is below 1. As in scipy.stats, a mean that doesn't
        exist is -inf or inf, a variance inf, and a skewness or kurtosis NaN.

        Returns:
            chex.Scalar: The variance of the distribution.
        """
        if self._has_exact_moments():
            return self._exact_mean_and_variance()[1]
        return self._bounded_moments()[1]

    @property
    def std(self) -> chex.Scalar:
        """Compute the standard deviation of the metalog distribution.

        Exact for unbounded metalogs (see ``mean``), and by quadrature for bounded
        and semi-bounded metalogs (see ``var``).

        Returns:
            chex.Scalar: The standard deviation of the distribution.
        """
        if self._has_exact_moments():
            return jnp.sqrt(self._exact_mean_and_variance()[1])
        return jnp.sqrt(self._bounded_moments()[1])

    @property
    def skewness(self) -> chex.Scalar:
        """Compute the skewness of the metalog distribution.

        Skewness is the third standardized central moment, E[(X - mean)^3] / std^3.
        Exact for unbounded metalogs (see ``mean``), and by quadrature for bounded
        and semi-bounded metalogs (see ``var``).

        Returns:
            chex.Scalar: The skewness of the distribution.
        """
        if self._has_exact_moments():
            return self._exact_shape()[0]
        return self._bounded_moments()[2]

    @property
    def kurtosis(self) -> chex.Scalar:
        """Compute the kurtosis of the metalog distribution.

        Pearson kurtosis, E[(X - mean)^4] / var^2: 3 for a normal distribution and
        4.2 for the logistic. Subtract 3 for excess kurtosis (scipy's default
        convention). Exact for unbounded metalogs (see ``mean``), and by quadrature
        for bounded and semi-bounded metalogs (see ``var``).

        Returns:
            chex.Scalar: The kurtosis of the distribution.
        """
        if self._has_exact_moments():
            return self._exact_shape()[1]
        return self._bounded_moments()[3]

    @jax.jit
    def _density_mode(self) -> chex.Scalar:
        """The quantile with the highest density, found on the logit scale.

        The density of X at y = sigmoid(t) is y (1 - y) / (dM/dt dX/dM). Its log
        is maximized over a grid of t in [-40, 40], then refined to rounding by
        bisection on the sign of its derivative between the neighbouring grid
        points. A mode at an edge of the grid is where the density keeps rising
        toward a bound of the support, so it returns that bound, to rounding.

        Returns:
            chex.Scalar: The mode of the distribution.
        """
        engine, mu, s = self._logit_parts()

        def log_density(t: chex.Numeric) -> chex.Numeric:
            m = _unbounded_ppf_at_logit(mu, s, t)
            # dM/dt is 0 at a binding mode of a feasible fit: infinite density
            slope = jnp.maximum(engine.level(1, mu, s, t), 0.0)
            logw = jax.nn.log_sigmoid(t) + jax.nn.log_sigmoid(-t)
            return logw - jnp.log(slope) - self._log_dx_dm(m)

        grid = jnp.asarray(_MODE_GRID)
        i = jnp.argmax(jax.vmap(log_density)(grid))
        rising = jax.grad(log_density)

        def halve(_, bracket):
            lo, hi = bracket
            mid = 0.5 * (lo + hi)
            up = rising(mid) > 0
            return jnp.where(up, mid, lo), jnp.where(up, hi, mid)

        start = (grid[jnp.maximum(i - 1, 0)], grid[jnp.minimum(i + 1, grid.size - 1)])
        lo, hi = jax.lax.fori_loop(0, _LogitScale.BISECTION_STEPS.value, halve, start)
        return self._from_unbounded(_unbounded_ppf_at_logit(mu, s, 0.5 * (lo + hi)))

    @property
    def mode(self) -> chex.Scalar:
        """Compute the mode (most likely value) of the fitted metalog distribution.

        For unbounded metalogs the mode is exact: the highest-density root of
        ``M''``, found by Algorithm 1 of Baucells, Chrisman, Keelin and Xu (2025).
        This also finds binding modes of a Feasible fit, which can sit at
        y < 0.001. Bounded and semi-bounded metalogs, whose back-transform moves
        the modes, and metalogs without an interior mode maximize the density on
        the logit scale, refined to rounding. Where the density rises all the way
        to a bound, the mode is that bound, to rounding.

        Returns:
            chex.Scalar: The mode of the distribution.

        Raises:
            NotFittedError: If the distribution has not been fitted.
            checkify.JaxRuntimeError: If the fit is infeasible.
        """  # noqa: DOC502
        self.assert_fitted()
        if not self._has_exact_moments():
            return self._density_mode()
        engine = get_engine(int(self.num_terms), self.term_order)
        value, _, found = highest_mode(engine, jnp.asarray(self.a, jnp.float64))
        return jnp.where(found, value, self._density_mode())

    def plot(self, plot_option: MetalogPlotOptions) -> go.Figure:
        """Visualize the fitted metalog distribution using interactive Plotly plots.

        Creates an interactive Plotly figure showing the selected distribution
        function (PDF, CDF, or survival function).

        Args:
            plot_option: Which function to plot. One of MetalogPlotOptions.PDF,
                MetalogPlotOptions.CDF, or MetalogPlotOptions.SF.

        Returns:
            go.Figure: The Plotly figure object.

        Raises:
            NotFittedError: If the distribution has not been fitted.
        """  # noqa: DOC502
        self.assert_fitted()
        x = DEFAULT_Y_FULL
        ppf = self.ppf(x)
        fig = go.Figure()
        if plot_option == MetalogPlotOptions.PDF:
            pdf = self.pdf(x)
            fig.add_trace(go.Scatter(x=ppf, y=pdf, mode="markers", name="Metalog Fit"))
            fig.update_layout(
                xaxis_title="X",
                yaxis_title="Density",
                title="Probability Density Function",
            )
        elif plot_option == MetalogPlotOptions.CDF:
            fig.add_trace(go.Scatter(x=ppf, y=x, mode="lines", name="Metalog Fit"))
            fig.update_layout(
                xaxis_title="X",
                yaxis_title="Probability",
                title="Cumulative Density Function",
            )
        elif plot_option == MetalogPlotOptions.SF:
            fig.add_trace(go.Scatter(x=ppf, y=1 - x, mode="lines", name="Metalog Fit"))
            fig.update_layout(
                xaxis_title="X",
                yaxis_title="Probability",
                title="Survival Function",
            )
        fig.show()
        return fig

    def save(self, path: Path) -> None:
        """Save the fitted metalog distribution to a JSON file.

        Writes the JSON that ``dumps`` returns, as UTF-8. Read it back with
        ``load`` on the same class: ``Metalog.load`` or ``SPTMetalog.load``.
        Saving doesn't certify the metalog; loading does.

        A save replaces the file instead of writing into it: the text goes to
        a temporary file with a random name in the file's own folder, which
        then replaces the file in one step. So:

        - A save that raises leaves the file at the path byte-for-byte as it
          was, and no temporary file. If the process is stopped mid-save, the
          file is the complete earlier one or the complete new one, and a
          temporary file named ``.metalog_jax-*.tmp`` may be left behind.
          Surviving a power failure isn't promised.
        - The new file keeps the permission bits of the file it replaces, and
          a file whose bits forbid this process to write it is refused, as
          writing into it was. A new file gets the bits an ordinary write
          gives it: 0o666 less the umask.
        - When the path is a symbolic link, or a chain of them, the link's
          target is replaced, and the link stays.
        - Ownership, extended attributes and other hard links to the earlier
          file are not preserved: the file at the path is a new file, owned
          by this process's user, and another hard link still holds the
          earlier text.

        Args:
            path: File path where the JSON file will be written.

        Raises:
            NotFittedError: As ``dumps`` does, if the metalog has no
                coefficients, before the path is touched.
            FileNotFoundError: If the folder doesn't exist; nothing is created.
            PermissionError: If this process may not write the folder, or the
                file already at the path.
            OSError: If the write fails otherwise, such as on a full disk: the
                operating system's error, unchanged.
        """  # noqa: DOC502 -- dumps and the helpers raise them
        # dumps runs first, so a metalog it refuses never touches the path
        _save_text(path, self.dumps())

    def dumps(self) -> str:
        """Serialize the fitted metalog distribution to a JSON string.

        The JSON holds the coefficients ``a`` and the parameters' ``to_dict()``:
        boundedness, fit method, bounds and number of terms for a Metalog;
        boundedness, bounds and alpha for an SPTMetalog.

        A metalog without coefficients is refused, as ``save`` refuses it,
        because its text, ``"a": []``, is one ``loads`` refuses with the
        invalid-file error.

        Returns:
            str: JSON string representation of the distribution.

        Raises:
            NotFittedError: If the metalog has no coefficients.
        """  # noqa: DOC502 -- _assert_has_coefficients raises it
        self._assert_has_coefficients()
        return json.dumps(
            {"a": self.a.tolist(), "metalog_params": self.metalog_params.to_dict()}
        )

    @classmethod
    def load(cls: type[T_MetalogBase], path: Path) -> T_MetalogBase:
        """Load a fitted metalog distribution from a JSON file.

        Reads the file as UTF-8, whatever the platform's default encoding, and
        loads its text as ``loads`` does, so the loaded metalog is certified.
        The operating system's errors are raised unchanged.

        Args:
            path: File path to the JSON file containing the serialized distribution.

        Returns:
            T_MetalogBase: A new instance of the metalog class with loaded
                coefficients and parameters.

        Raises:
            KeyError: As ``loads`` does: the file has no ``a`` or
                ``metalog_params``.
            ValueError: As ``loads`` does, and for bytes that aren't valid
                UTF-8 (``UnicodeDecodeError``): the invalid-file error.
            checkify.JaxRuntimeError: As ``loads`` does: the file holds a
                metalog the feasibility certificate rejects.
            FileNotFoundError: If nothing is at the path.
            IsADirectoryError: If the path is a folder.
            PermissionError: If this process may not read the file.
        """  # noqa: DOC502 -- loads and _load_text raise them
        return cls.loads(_load_text(path))

    @classmethod
    def loads(cls: type[T_MetalogBase], json_string: str) -> T_MetalogBase:
        """Load a fitted metalog distribution from a JSON string.

        The text is checked before anything is built from it: that it is
        JSON; that each object holds exactly its fields, each once; that the
        term count is an integer from 2 to 30 and equals the number of
        coefficients, before the coefficients are read (an SPTMetalog's file
        states no count and holds exactly 3); that the coefficients, the
        bounds and an SPTMetalog's ``alpha`` are finite numbers, a bound even
        where the boundedness doesn't read it; and that each enum value is
        known. The order of these checks isn't part of the contract, nor which
        error a text with several faults gets.

        The loaded metalog is then certified with ``assert_certified`` before
        it is returned, whichever release wrote the text and however the
        metalog was made: saving doesn't certify, so the text can hold a
        metalog built by hand, or a fit an earlier release accepted on the
        grid check alone. There is no option to load one unchecked. Only a
        text that passes every other check reaches the certificate, so its
        error is never raised for a malformed text. The first load or fit at
        a number of terms and term order in a process compiles the
        certificate (see ``assert_certified``).

        What counts as each kind of field (FR-013): a number is a JSON
        number, and a whole number is read as that number; a field that holds
        an integer (a term count, an enum value) holds a JSON integer that a
        64-bit integer holds, so ``30.0`` and ``true`` are refused; a list is
        flat and of the required length. ``NaN``, ``Infinity`` and ``null``
        are refused in every field. A file whose ``term_order`` is 1
        (``KEELIN_2016``) is refused too: ``dumps`` writes that order by
        leaving ``term_order`` out, so loading and saving the file again would
        drop the field. A text without coefficients, ``"a": []``, is the
        invalid-file error, not ``NotFittedError``.

        Args:
            json_string: JSON string containing the serialized distribution,
                or its UTF-8 bytes.

        Returns:
            T_MetalogBase: A new instance of the metalog class with loaded
                coefficients and parameters.

        Raises:
            KeyError: If the JSON has no ``a`` or ``metalog_params``, its
                top-level fields; a missing field inside them is a
                ``ValueError``.
            ValueError: The invalid-file error, for a malformed text: the text
                isn't JSON (``json.JSONDecodeError``) or the bytes aren't
                UTF-8; a field is unknown, repeated, or missing below the top
                level; a value is of the wrong kind, an unknown enum value, or
                not finite; a count disagrees with its list, or the term count
                is outside 2 to 30; or the parameters were saved by the other
                metalog class (for example, an SPTMetalog's JSON loaded with
                Metalog.loads).
            TypeError: If ``json_string`` is neither text nor bytes.
            checkify.JaxRuntimeError: The infeasibility error, if the text
                holds a metalog the feasibility certificate rejects, with
                CERTIFICATE_FAILED_MESSAGE.
        """  # noqa: DOC502 -- the helpers and the parameter class raise them
        metalog = cls._from_saved(_parse_saved_json(json_string))
        metalog.assert_certified()
        return metalog

    @classmethod
    def _from_saved(cls: type[T_MetalogBase], saved: object) -> T_MetalogBase:
        """Build the metalog a parsed saved file holds, once every field is checked.

        These are steps 2 to 6 of a load, cheapest first: the top-level keys;
        the parameters' keys, the kind of each of their fields (FR-013), the
        enum values and the term count; then ``a``, whose length is compared
        with the term count before any entry is read (FR-011b), and whose
        entries must be finite numbers. A bound is a finite number whether or
        not the boundedness reads it, and so is an SPTMetalog's ``alpha``. The
        metalog returned is not certified: ``loads`` certifies it, and a
        joint-model loader certifies each marginal once every other check of
        its file has passed (FR-012a).

        Args:
            saved: The parsed file: what ``dumps`` wrote, or a marginal's
                ``model`` in a joint-model file.

        Returns:
            T_MetalogBase: The metalog, its coefficients a float64 array.

        Raises:
            KeyError: If the file has no ``a`` or ``metalog_params``.
            ValueError: If any other check fails.
        """  # noqa: DOC502 -- the helpers and the parameter class raise them
        document = _saved_document(saved)
        metalog_params = cls._params_type.from_dict(
            _saved_parameters(document["metalog_params"])
        )
        # A metalog without coefficients is enough to ask how many terms its
        # parameters give it: num_terms reads the parameters, or is fixed
        num_terms = cls(metalog_params=metalog_params, a=None).num_terms
        a = _saved_reals("a", document["a"], num_terms)
        return cls(metalog_params=metalog_params, a=jnp.asarray(a, dtype=jnp.float64))

    def q(self, x: chex.Numeric) -> chex.Numeric:
        """Quantile function alias for R metalog package compatibility.

        This method provides compatibility with the R metalog package's `qmetalog`
        function naming convention. Equivalent to ppf().

        Args:
            x: Probability values in (0, 1) at which to evaluate the quantile function.

        Returns:
            chex.Numeric: Quantile values corresponding to the input probabilities.

        Raises:
            ValueError: If x contains values outside (0, 1).
            NotFittedError: If the distribution has not been fitted.
        """  # noqa: DOC502
        return self.ppf(x)

    def p(self, q: chex.Numeric) -> chex.Numeric:
        """Probability function alias for R metalog package compatibility.

        This method provides compatibility with the R metalog package's `pmetalog`
        function naming convention. Equivalent to cdf(), its derivatives
        included.

        Args:
            q: Quantile values at which to evaluate the CDF.

        Returns:
            chex.Numeric: Probability values in (0, 1).
        """
        return self.cdf(q)

    def d(self, q: chex.Numeric) -> chex.Numeric:
        """Density function alias for R metalog package compatibility.

        This method provides compatibility with the R metalog package's `dmetalog`
        function naming convention. Computes pdf(cdf(q)).

        It can be differentiated in the value and in the coefficients, as
        ``cdf`` describes. The derivative in the coefficients includes how
        cdf(q) moves with them. Outside the support, where the density is 0, its
        derivative isn't promised. At a NaN value the density and its
        derivatives are NaN.

        Args:
            q: Quantile values at which to evaluate the density.

        Returns:
            chex.Numeric: Probability density values; 0 outside the support,
            where the CDF is 0 or 1, and NaN where q is NaN. Far in a tail the
            density can underflow where the CDF is still inside (0, 1), and
            there it is 0 or the subnormal number it rounds to. Where the
            density's formula overflows, as ``pdf`` describes, it is computed
            from its log instead, and its derivative there isn't promised.
        """
        y = self.cdf(q)
        inside = (y > 0) & (y < 1)
        x = jnp.where(inside, y, 0.5)
        m = self._unchecked_pdf(x)
        t = _logit_where_nan(jnp.asarray(x, dtype=m.dtype), m)
        values, valid = self._density_where_nan_from_log(t, m, m, _D_PATH)
        # cdf has checked the fit; this is pdf's check of the density, which
        # rejects a negative or NaN one but not one that underflows to 0
        self._assert_density_not_negative(valid)
        density = _with_derivative_of(values, m)
        # y itself where it is NaN, so that the NaN and its tangent pass through
        outside = jnp.where(jnp.isnan(y), y, 0.0)
        return jnp.where(inside, density, outside)
