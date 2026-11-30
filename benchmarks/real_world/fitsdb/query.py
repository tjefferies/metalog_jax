"""Plaintext queries, translated to the binary key schema.

A query names a variable, a place, and optionally a time::

    ozone 34.0522,-118.2437 2024-03          one month, at the nearest location
    ozone 34.05,-118.24 2020-01..2024-12     a range of months
    ozone 34.05,-118.24                      every month there: a drift series
    ozone station:06-037-1103-1 2024         a year, by station or monitor ID

Coordinates resolve to the nearest stored location, by great-circle distance, and
the match's own coordinates and distance come back with it, so a near miss shows.
Everything needed is in the database's metadata; the zarr store isn't read.
"""

import dataclasses
import re
from collections.abc import Iterator
from typing import Any

import numpy as np

from . import schema

EARTH_RADIUS_KM = 6371.0088
MONTH = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])$")
YEAR = re.compile(r"^\d{4}$")


@dataclasses.dataclass(frozen=True)
class Query:
    """A parsed query: one variable at one location, over a month range.

    Attributes:
        variable: The variable's name.
        code: Its code in the database.
        location: The matched location's index.
        latitude: The matched location's latitude.
        longitude: The matched location's longitude.
        distance_km: How far the match is from the query's coordinates (0 for a
            station).
        first_month: The first month index, inclusive.
        last_month: The last month index, inclusive.
        start: The range's first key.
        stop: The range's last key, inclusive.
    """

    variable: str
    code: int
    location: int
    latitude: float
    longitude: float
    distance_km: float
    first_month: int
    last_month: int
    start: bytes
    stop: bytes


def open_fits(path: str, read_only: bool = True):
    """Open a fits database (raw mode), read-only unless asked."""
    from rocksdict import AccessType, Rdict

    access = AccessType.read_only() if read_only else AccessType.read_write()
    return Rdict(str(path), options=schema.options(), access_type=access)


def month_index(text: str, first_year: int) -> int:
    """A YYYY-MM month's index, counting from January of ``first_year``.

    Raises:
        ValueError: If the text isn't YYYY-MM.
    """
    match = MONTH.match(text)
    if not match:
        raise ValueError(f"{text!r} isn't a month (YYYY-MM)")
    return (int(match.group(1)) - first_year) * 12 + int(match.group(2)) - 1


def month_text(index: int, first_year: int) -> str:
    """A month index as YYYY-MM."""
    return f"{first_year + index // 12:04d}-{index % 12 + 1:02d}"


def nearest(
    locations: np.ndarray, latitude: float, longitude: float
) -> tuple[int, float]:
    """The stored location nearest a point, and its distance in km (haversine).

    Args:
        locations: (L, 2) latitudes and longitudes, in degrees.
        latitude: The point's latitude.
        longitude: The point's longitude.

    Returns:
        tuple: The location's index, and the distance.
    """
    lat1, lon1 = np.radians(latitude), np.radians(longitude)
    lat2, lon2 = np.radians(locations[:, 0]), np.radians(locations[:, 1])
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    distance = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    best = int(np.argmin(distance))
    return best, float(distance[best])


def _months(token: str | None, meta: dict) -> tuple[int, int]:
    first_year, last = meta["first_year"], meta["n_months"] - 1
    if token is None:
        return 0, last
    if YEAR.match(token):
        lo = (int(token) - first_year) * 12
        span = (lo, lo + 11)
    elif ".." in token:
        a, b = token.split("..", 1)
        span = (month_index(a, first_year), month_index(b, first_year))
    else:
        index = month_index(token, first_year)
        span = (index, index)
    if span[0] > span[1]:
        raise ValueError(f"{token!r}: the range ends before it starts")
    if span[1] < 0 or span[0] > last:
        covered = f"{month_text(0, first_year)}..{month_text(last, first_year)}"
        raise ValueError(f"{token!r} is outside the store's months, {covered}")
    return max(span[0], 0), min(span[1], last)


def parse(meta: dict, query: str) -> Query:
    """Translate a plaintext query into a key range.

    Args:
        meta: The database's metadata, from ``schema.read_meta``.
        query: ``<variable> <lat>,<lon> [time]`` or ``<variable> station:<id> [time]``,
            where time is YYYY, YYYY-MM or YYYY-MM..YYYY-MM.

    Returns:
        Query: The variable, the matched location, and the range of keys.

    Raises:
        ValueError: For an unknown variable or station, a malformed place or time,
            or a time outside the store.
    """
    tokens = query.split()
    if len(tokens) not in (2, 3):
        raise ValueError(
            f"{query!r}: expected '<variable> <lat>,<lon> [time]' or '<variable> station:<id> [time]'"
        )
    name, place, time = tokens[0], tokens[1], tokens[2] if len(tokens) == 3 else None
    if name not in meta["by_name"]:
        raise ValueError(
            f"no variable {name!r}; this database has {', '.join(sorted(meta['by_name']))}"
        )
    code = meta["by_name"][name]
    locations = meta["locations"][code]
    if place.startswith("station:"):
        station = place.split(":", 1)[1]
        table = meta["stations"].get(code, {})
        if station not in table:
            raise ValueError(f"no station {station!r} for {name}")
        location, distance = int(table[station]), 0.0
    else:
        try:
            latitude, longitude = (float(v) for v in place.split(","))
        except ValueError:
            raise ValueError(
                f"{place!r} isn't '<lat>,<lon>' or 'station:<id>'"
            ) from None
        location, distance = nearest(locations, latitude, longitude)
    first, last = _months(time, meta)
    return Query(
        variable=name,
        code=code,
        location=location,
        latitude=float(locations[location, 0]),
        longitude=float(locations[location, 1]),
        distance_km=distance,
        first_month=first,
        last_month=last,
        start=schema.encode_key(code, location, first),
        stop=schema.encode_key(code, location, last),
    )


def describe(meta: dict, key: bytes) -> str:
    """A fit key as text, such as ``ozone 34.0522,-118.2437 2024-03 (location 1234)``."""
    code, location, month = schema.decode_key(key)
    latitude, longitude = meta["locations"][code][location]
    name = meta["variables"][code]["name"]
    return f"{name} {latitude:.4f},{longitude:.4f} {month_text(month, meta['first_year'])} (location {location})"


def scan(
    db, meta: dict, query: Query, limit: int | None = None
) -> Iterator[tuple[bytes, dict[str, Any]]]:
    """The fits in a query's range, in month order, decoded.

    Args:
        db: An open database.
        meta: Its metadata.
        query: A parsed query.
        limit: The most fits to return.

    Yields:
        tuple: Each key and its decoded value.
    """
    it = db.iter()
    it.seek(query.start)
    found = 0
    while it.valid() and it.key() <= query.stop and (limit is None or found < limit):
        yield it.key(), schema.decode_value(it.value(), meta["layout"])
        found += 1
        it.next()


def metalog(record: dict[str, Any]):
    """A stored fit, rebuilt as a Metalog, ready for ppf, cdf and pdf."""
    from metalog_jax.base import MetalogBoundedness, MetalogFitMethod, MetalogParameters
    from metalog_jax.metalog import Metalog

    params = MetalogParameters(
        boundedness=MetalogBoundedness[record["boundedness"]],
        lower_bound=record["lower"],
        upper_bound=record["upper"],
        method=MetalogFitMethod.Feasible,
        num_terms=record["num_terms"],
    )
    return Metalog(metalog_params=params, a=np.asarray(record["coefficients"]))


def iter_location(
    db, meta: dict, query: str
) -> Iterator[tuple[str, dict[str, Any], Any]]:
    """Each month's fit at a location, in time order, with its rebuilt Metalog.

    Args:
        db: An open database.
        meta: Its metadata.
        query: A plaintext query that ``parse`` accepts, such as
            ``ozone 34.05,-118.24 2020-01..2024-12``.

    Yields:
        tuple: The month (YYYY-MM), the decoded fit, and its Metalog.
    """
    parsed = parse(meta, query)
    for key, record in scan(db, meta, parsed):
        month = month_text(schema.decode_key(key)[2], meta["first_year"])
        yield month, record, metalog(record)
