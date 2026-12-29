# Copyright: Travis Jefferies 2026
"""Writing and reading saved files, for every ``save``, ``dumps``, ``load`` and ``loads``.

A save replaces its file in one step, so a save that fails leaves the old file as
it was. A load checks a file from the outside in: the text's encoding, its JSON,
its keys, then the kind of each field, and only then builds anything from it. The
loaders of joint models and scenarios use the same helpers, so a rule about a
saved field is written once, here.

Functions:
    _parse_saved_json: Parse a saved text, refusing a repeated key (private).
    _save_text: Replace the file at a path with a text, atomically (private).
    _load_text: Read a saved file's text as UTF-8 (private).
    _is_number, _is_whole: Whether a value is a JSON number or integer (private).
    _finite_real, _saved_real, _saved_whole, _saved_bool: Read one field of a kind
    (private).
    _saved_list, _saved_reals: Read a list, or a list of numbers (private).
    _check_json_keys: Check an object's keys (private).
    _saved_document: Check a saved metalog's top level (private).
    _saved_parameters: Check a saved metalog's parameters (private).

See Also:
    metalog_jax.base.core: ``MetalogBase``, whose loaders certify what they read.
    metalog_jax.copula._saved_files: What only joint models and scenarios save.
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
from pathlib import Path
from typing import TypeGuard

import numpy as np

from metalog_jax.base.parameters import _UNSAVED_TERM_ORDER


def _refuse_repeated_keys(pairs: list[tuple[str, object]]) -> dict:
    """Build a parsed JSON object, refusing a key that appears twice.

    ``json.loads`` keeps the last value of a repeated key and drops the others
    without a word; as its ``object_pairs_hook``, this refuses the object
    instead, so no saved field is silently ignored.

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
    """Replace the file at a path with the text, atomically.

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
    """Read a saved file's text as UTF-8, for every loader's ``load``.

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


# The field-kind helpers of a saved file. Every loader, the copula's included,
# reads its fields through these, so each kind's rule is written once: a real
# number is a JSON number, finite, and a whole number is read as that real; a
# whole number is a JSON integer, so 30.0 and the booleans are refused; a
# true-or-false field is true or false, so 0 and 1 are refused; a list has the
# length asked for; an object has exactly its fields. null is refused wherever
# these are used; a scenario's bounds, the one place it stands for a number,
# handle it before calling them.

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
    describes costs no more than the file's own size to refuse.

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
    every other fault raises the invalid-file error.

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


# The kind of each field a saved metalog_params may hold. Which keys a file
# may hold, and which it must, is the parameter class's own check.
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
