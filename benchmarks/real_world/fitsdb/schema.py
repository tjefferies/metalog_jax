"""The fits database's layout: keys, values and metadata, encoded with numpy.

**Keys** are 7 bytes, big-endian, so that byte order is time order::

    variable u8 | location u32 | month u16

A ``variable + location`` prefix gives one location's months in order: a drift
series. Variable codes are small (below ``ord("m")``), so every fit key sorts before
the metadata keys, which start ``meta|``.

**Values** are little-endian: a fixed header, then only the fit's own coefficients::

    num_terms u8 | method u8 | boundedness u8 | feasible u8 | lower f64 | upper f64 |
    ks f32 | n u32 | ks_by_terms f16[T] | ols_feasible_bits u8 | a f64[num_terms]

T is the run's number of term counts, recorded in the layout; bit t of
``ols_feasible_bits`` is set when the t-th term count's OLS fit was kept.

**Metadata** keys hold everything a reader needs to translate a query, so the
database stands alone without its zarr store: the layout, the variables and their
codes, the month origin, each variable's location coordinates and stations, and the
digests of the plan, the store and the image.

The database and every SST written for it use RocksDB's raw mode (bytes in, bytes
out), as ``options()`` sets.
"""

import json
import struct
from typing import Any

import numpy as np

KEY = struct.Struct(">BIH")
KEY_SIZE = KEY.size
KEY_DTYPE = np.dtype([("variable", ">u1"), ("location", ">u4"), ("month", ">u2")])
META = b"meta|"
LAYOUT_VERSION = 1
BOUNDEDNESS = ("UNBOUNDED", "STRICTLY_LOWER_BOUND", "STRICTLY_UPPER_BOUND", "BOUNDED")
METHODS = ("ols", "fallback")


def options():
    """RocksDB options for the database and its SSTs: raw bytes, zstd compression."""
    from rocksdict import DBCompressionType, Options

    opts = Options(raw_mode=True)
    opts.set_compression_type(DBCompressionType.zstd())
    return opts


def encode_key(variable: int, location: int, month: int) -> bytes:
    """One fit's key."""
    return KEY.pack(variable, location, month)


def decode_key(key: bytes) -> tuple[int, int, int]:
    """A fit key's (variable, location, month).

    Raises:
        ValueError: If the key is a metadata key or the wrong length.
    """
    if key.startswith(META) or len(key) != KEY_SIZE:
        raise ValueError(f"{key!r} isn't a fit key")
    return KEY.unpack(key)


def prefix(variable: int, location: int | None = None) -> bytes:
    """The key prefix of a variable, or of one location's months."""
    if location is None:
        return struct.pack(">B", variable)
    return struct.pack(">BI", variable, location)


def encode_keys(variable: int, location: np.ndarray, month: np.ndarray) -> list[bytes]:
    """Many keys at once, in input order.

    Args:
        variable: The variable's code.
        location: Each fit's location.
        month: Each fit's month index.

    Returns:
        list[bytes]: One 7-byte key per fit.
    """
    keys = np.empty(len(location), dtype=KEY_DTYPE)
    keys["variable"], keys["location"], keys["month"] = variable, location, month
    raw = keys.tobytes()
    return [raw[i : i + KEY_SIZE] for i in range(0, len(raw), KEY_SIZE)]


def header_dtype(n_terms: int) -> np.dtype:
    """The packed value header, for a run with ``n_terms`` term counts."""
    return np.dtype(
        [
            ("num_terms", "<u1"),
            ("method", "<u1"),
            ("boundedness", "<u1"),
            ("feasible", "<u1"),
            ("lower", "<f8"),
            ("upper", "<f8"),
            ("ks", "<f4"),
            ("n", "<u4"),
            ("ks_by_terms", "<f2", (n_terms,)),
            ("ols_feasible_bits", "<u1"),
        ]
    )


def layout(term_counts: tuple[int, ...]) -> dict:
    """The layout, as stored under ``meta|layout``."""
    header = header_dtype(len(term_counts))
    return {
        "version": LAYOUT_VERSION,
        "key": "variable u8 | location u32 | month u16, big-endian",
        "value": "header, then num_terms coefficients (<f8), little-endian",
        "header": [
            [name, header.fields[name][0].str, list(header.fields[name][0].shape)]
            for name in header.names
        ],
        "header_bytes": header.itemsize,
        "term_counts": list(term_counts),
        "boundedness": list(BOUNDEDNESS),
        "methods": list(METHODS),
    }


def encode_values(
    *,
    num_terms: np.ndarray,
    method: np.ndarray,
    boundedness: str,
    lower: float,
    upper: float,
    ks: np.ndarray,
    n: np.ndarray,
    ks_by_terms: np.ndarray,
    ols_feasible: np.ndarray,
    coefficients: np.ndarray,
) -> list[bytes]:
    """Many fits' values at once, in input order.

    Args:
        num_terms: Each fit's term count.
        method: Each fit's method code (0 OLS, 1 fallback).
        boundedness: The variable's boundedness name.
        lower: The variable's lower bound (0 if it has none).
        upper: The variable's upper bound (0 if it has none).
        ks: Each fit's KS distance.
        n: Each group's value count.
        ks_by_terms: (G, T), the KS at each term count.
        ols_feasible: (G, T) bool, the term counts whose OLS fit was kept.
        coefficients: (G, >= max term count), zero-padded.

    Returns:
        list[bytes]: One value per fit.
    """
    count, n_terms = ks_by_terms.shape
    header = np.zeros(count, dtype=header_dtype(n_terms))
    header["num_terms"] = num_terms
    header["method"] = method
    header["boundedness"] = BOUNDEDNESS.index(boundedness)
    header["feasible"] = 1
    header["lower"], header["upper"] = lower, upper
    header["ks"], header["n"] = ks, n
    header["ks_by_terms"] = ks_by_terms
    header["ols_feasible_bits"] = (
        ols_feasible.astype(np.uint8) << np.arange(n_terms, dtype=np.uint8)
    ).sum(axis=1)
    out: list[bytes | None] = [None] * count
    num_terms = np.asarray(num_terms)
    for k in np.unique(num_terms):
        rows = np.flatnonzero(num_terms == k)
        record = np.zeros(
            len(rows), dtype=[("h", header.dtype), ("a", "<f8", (int(k),))]
        )
        record["h"], record["a"] = header[rows], coefficients[rows, : int(k)]
        raw, size = record.tobytes(), record.dtype.itemsize
        for j, row in enumerate(rows):
            out[row] = raw[j * size : (j + 1) * size]
    return out


def decode_value(value: bytes, layout_: dict) -> dict[str, Any]:
    """One value as a dict, using the database's layout.

    Args:
        value: A fit's stored value.
        layout_: The database's ``meta|layout``.

    Returns:
        dict: Every header field, ``method`` and ``boundedness`` by name,
        ``ols_feasible`` per term count, and the ``coefficients``.
    """
    term_counts = layout_["term_counts"]
    header = np.frombuffer(value, dtype=header_dtype(len(term_counts)), count=1)[0]
    k = int(header["num_terms"])
    start = header.dtype.itemsize
    coefficients = np.frombuffer(value, dtype="<f8", count=k, offset=start)
    bits = int(header["ols_feasible_bits"])
    return {
        "num_terms": k,
        "method": METHODS[int(header["method"])],
        "boundedness": BOUNDEDNESS[int(header["boundedness"])],
        "feasible": bool(header["feasible"]),
        "lower": float(header["lower"]),
        "upper": float(header["upper"]),
        "ks": float(header["ks"]),
        "n": int(header["n"]),
        "ks_by_terms": {
            str(t): float(v)
            for t, v in zip(term_counts, header["ks_by_terms"], strict=True)
        },
        "ols_feasible": {
            str(t): bool(bits >> i & 1) for i, t in enumerate(term_counts)
        },
        "coefficients": coefficients.tolist(),
    }


def _json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True).encode()


def meta_key(name: str, variable: int | None = None) -> bytes:
    """A metadata key: ``meta|<name>``, or ``meta|<name>|<variable code>``."""
    return META + (name if variable is None else f"{name}|{variable}").encode()


def meta_entries(
    *,
    dataset: str,
    term_counts: tuple[int, ...],
    variables: dict[int, dict],
    first_year: int,
    n_months: int,
    coordinates: dict[int, tuple[np.ndarray, np.ndarray]],
    stations: dict[int, dict[str, int]],
    digests: dict[str, str],
    created: str,
) -> dict[bytes, bytes]:
    """Every metadata key and value, for the merge to write.

    Args:
        dataset: The dataset's name.
        term_counts: The run's term counts.
        variables: Each variable code's description: name, units, boundedness,
            bounds and resolution.
        first_year: The year of month index 0.
        n_months: The months the store spans.
        coordinates: Each variable code's location latitudes and longitudes.
        stations: Each variable code's station (or monitor) IDs and locations.
        digests: ``plan_sha256``, ``inputs_digest`` and ``image``.
        created: When the database was written (ISO 8601).

    Returns:
        dict: Keys to values, all bytes.
    """
    entries = {
        meta_key("layout"): _json(layout(term_counts)),
        meta_key("dataset"): dataset.encode(),
        meta_key("variables"): _json(
            {str(code): spec for code, spec in variables.items()}
        ),
        meta_key("first_year"): str(first_year).encode(),
        meta_key("n_months"): str(n_months).encode(),
        meta_key("created"): created.encode(),
    }
    entries |= {meta_key(name): value.encode() for name, value in digests.items()}
    for code, (latitude, longitude) in coordinates.items():
        entries[meta_key("locations", code)] = (
            np.stack([latitude, longitude], axis=1).astype("<f8").tobytes()
        )
    for code, table in stations.items():
        entries[meta_key("stations", code)] = _json(table)
    return entries


def read_meta(db) -> dict[str, Any]:
    """The database's metadata, decoded: everything ``query`` needs.

    Args:
        db: An open database (raw mode).

    Returns:
        dict: ``layout``, ``dataset``, ``variables`` (code to description, with
        ``code``), ``by_name`` (name to code), ``first_year``, ``n_months``,
        ``created``, the digests, and per code ``locations`` (an (L, 2) array) and
        ``stations``.
    """
    meta: dict[str, Any] = {"locations": {}, "stations": {}}
    it = db.iter()
    it.seek(META)
    while it.valid() and it.key().startswith(META):
        name, value = it.key()[len(META) :].decode(), it.value()
        if name.startswith("locations|"):
            meta["locations"][int(name.split("|")[1])] = np.frombuffer(
                value, dtype="<f8"
            ).reshape(-1, 2)
        elif name.startswith("stations|"):
            meta["stations"][int(name.split("|")[1])] = json.loads(value)
        elif name in ("layout", "variables"):
            meta[name] = json.loads(value)
        elif name in ("first_year", "n_months"):
            meta[name] = int(value)
        else:
            meta[name] = value.decode()
        it.next()
    if "layout" not in meta:
        raise ValueError("the database has no metadata; its merge hasn't finished")
    meta["variables"] = {
        int(code): {**spec, "code": int(code)}
        for code, spec in meta["variables"].items()
    }
    meta["by_name"] = {spec["name"]: code for code, spec in meta["variables"].items()}
    return meta
