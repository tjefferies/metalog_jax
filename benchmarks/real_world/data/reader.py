"""Reading the transformed zarr stores, batch by batch, for fitting.

A store holds one dataset, grouped by location and month. Its variables come in two
layouts:

- **Dense:** an array of shape (location, month, slot), packed as integers with CF
  ``scale_factor``, ``add_offset`` and ``_FillValue`` attributes. A slot is a day of
  the month (31) or an hour of the month (744). The location and station tables are
  at the store's root.
- **Ragged** (EPA): a group per variable holding CSR ``values`` and ``offsets``, one
  entry per group in ``group/{location,year,month}``, and the variable's own
  ``location`` and ``monitors`` tables.

Values come back unpacked to float32 in the store's canonical units, with fill as
NaN and each variable's ``read_filter`` (such as precipitation > 0) applied. Every
batch also carries each group's count before the filter, so that the share of
values on a bound (dry days, for example) can be reported.

Month indexes count from January of the store's first year,
``(year - first_year) * 12 + (month - 1)``, which is also each dense array's month
axis.
"""

import dataclasses
import operator
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import zarr

# The comparisons a read_filter attribute may name
FILTERS = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le}
# Dense values are unpacked in this precision unless the array names its own
# (OISST asks for float32, the arithmetic its source used), then stored as float32
UNPACK = np.float64


@dataclasses.dataclass(frozen=True)
class DenseBatch:
    """A run of locations with every month: values[location, month, slot].

    Attributes:
        values: float32 (L, M, S), unpacked; NaN where there's no value, or the
            read filter removed it.
        raw_counts: int32 (L, M), each group's values before the read filter.
        first_location: The index of the batch's first location.
    """

    values: np.ndarray
    raw_counts: np.ndarray
    first_location: int


@dataclasses.dataclass(frozen=True)
class RaggedBatch:
    """Whole groups of a ragged variable, as CSR.

    Attributes:
        values: float32, the groups' values one after another, after the read filter.
        offsets: int64 (G + 1,): group g's values are ``values[offsets[g]:offsets[g + 1]]``.
        location: int64 (G,), each group's location.
        month: int64 (G,), each group's month index.
        raw_counts: int32 (G,), each group's values before the read filter.
    """

    values: np.ndarray
    offsets: np.ndarray
    location: np.ndarray
    month: np.ndarray
    raw_counts: np.ndarray


def open_store(path: str | Path) -> zarr.Group:
    """Open a store for reading, refusing one that isn't complete.

    Args:
        path: The store's directory, such as ``/data/zarr/epa.zarr``.

    Returns:
        zarr.Group: The store's root.

    Raises:
        ValueError: If the root isn't marked complete, so its transform or copy
            hasn't finished.
    """
    root = zarr.open_group(str(path), mode="r")
    if root.attrs.get("complete") is not True:
        raise ValueError(
            f"{path} isn't complete; its transform or copy hasn't finished"
        )
    return root


def layout(store: zarr.Group, variable: str) -> str:
    """A variable's layout: "dense" or "ragged".

    Args:
        store: An open store.
        variable: A member of the store.

    Returns:
        str: "dense" or "ragged".

    Raises:
        ValueError: If the member is neither, such as a table group.
    """
    node = store[variable]
    if isinstance(node, zarr.Group):
        if "offsets" in node and "values" in node:
            return "ragged"
        raise ValueError(f"{variable} is a group of tables, not a variable")
    if tuple(node.metadata.dimension_names or ()) == ("location", "month", "slot"):
        return "dense"
    raise ValueError(
        f"{variable} is neither a dense (location, month, slot) array nor a ragged group"
    )


def variables(store: zarr.Group) -> dict[str, str]:
    """The store's variables, each with its layout, in name order."""
    found = {}
    for name, _ in sorted(store.members()):
        try:
            found[name] = layout(store, name)
        except (ValueError, KeyError):
            continue
    return found


def attributes(store: zarr.Group, variable: str) -> dict:
    """A variable's attributes: units, packing and read filter (for ragged, its values')."""
    node = store[variable]
    return dict(node["values"].attrs if isinstance(node, zarr.Group) else node.attrs)


def first_year(store: zarr.Group) -> int:
    """The year of month index 0."""
    return int(store["months/year"][0])


def n_months(store: zarr.Group) -> int:
    """How many months the store spans, from January of its first year."""
    return int(store["months/year"].shape[0])


def _table_root(store: zarr.Group, variable: str) -> zarr.Group:
    """Where a variable's location table is: its own group if ragged, else the root."""
    return store[variable] if layout(store, variable) == "ragged" else store


def n_locations(store: zarr.Group, variable: str) -> int:
    """How many locations a variable's table has."""
    return int(_table_root(store, variable)["location/latitude"].shape[0])


def coordinates(store: zarr.Group, variable: str) -> tuple[np.ndarray, np.ndarray]:
    """Every location's latitude and longitude, in degrees (float64)."""
    table = _table_root(store, variable)
    return table["location/latitude"][:], table["location/longitude"][:]


def stations(store: zarr.Group, variable: str) -> tuple[np.ndarray, np.ndarray]:
    """Each station's (or EPA monitor's) ID and location; empty for gridded stores.

    Args:
        store: An open store.
        variable: A variable, whose table this is (EPA's are per variable).

    Returns:
        tuple: The IDs (an object array of str) and their location indexes (int64).
    """
    root = _table_root(store, variable)
    name = "monitors" if layout(store, variable) == "ragged" else "station"
    if name not in root:
        return np.array([], dtype=object), np.array([], dtype=np.int64)
    ids = np.array([str(i) for i in root[f"{name}/id"][:]], dtype=object)
    return ids, root[f"{name}/location"][:].astype(np.int64)


def _keep(values: np.ndarray, rule: dict | None) -> np.ndarray:
    """Which values are present and pass the read filter."""
    keep = ~np.isnan(values)
    if rule:
        with np.errstate(invalid="ignore"):
            keep &= FILTERS[rule["op"]](values, rule["value"])
    return keep


def chunk_locations(store: zarr.Group, variable: str) -> int:
    """A dense variable's locations per chunk, the unit its reads are aligned to."""
    return int(store[variable].chunks[0])


def dense_batches(
    store: zarr.Group, variable: str, lo: int, hi: int, apply_filter: bool = True
) -> Iterator[DenseBatch]:
    """A dense variable's locations [lo, hi), one chunk of locations at a time.

    Args:
        store: An open store.
        variable: A dense variable.
        lo: The first location.
        hi: One past the last location.
        apply_filter: Apply the variable's ``read_filter``, if it has one.

    Yields:
        DenseBatch: Each run of locations, aligned to the array's chunks.
    """
    array = store[variable]
    attrs = dict(array.attrs)
    kind = np.dtype(attrs.get("unpack_dtype", UNPACK)).type
    scale, offset = (
        kind(attrs.get("scale_factor", 1.0)),
        kind(attrs.get("add_offset", 0.0)),
    )
    rule = attrs.get("read_filter") if apply_filter else None
    step = int(array.chunks[0])
    for first in range(lo - lo % step, hi, step):
        a, b = max(first, lo), min(first + step, hi)
        raw = array[a:b]
        present = raw != array.fill_value
        values = (raw.astype(kind) * scale + offset).astype(np.float32)
        values[~present] = np.nan
        values[~_keep(values, rule)] = np.nan
        yield DenseBatch(values, present.sum(axis=2, dtype=np.int32), a)


def ragged_groups(store: zarr.Group, variable: str) -> dict[str, np.ndarray]:
    """A ragged variable's group table, with month indexes and CSR offsets.

    Args:
        store: An open store.
        variable: A ragged variable.

    Returns:
        dict: ``location`` and ``month`` (one per group), and ``offsets`` (one more).
    """
    g = store[variable]
    year = g["group/year"][:].astype(np.int64)
    month = g["group/month"][:].astype(np.int64)
    return {
        "location": g["group/location"][:].astype(np.int64),
        "month": (year - first_year(store)) * 12 + month - 1,
        "offsets": g["offsets"][:].astype(np.int64),
    }


def location_groups(store: zarr.Group, variable: str) -> tuple[np.ndarray, np.ndarray]:
    """For a ragged variable, each location's first group and number of groups."""
    g = store[variable]
    return g["location/first_group"][:].astype(np.int64), g["location/groups"][
        :
    ].astype(np.int64)


def ragged_batches(
    store: zarr.Group,
    variable: str,
    lo: int,
    hi: int,
    value_budget: int,
    apply_filter: bool = True,
    groups: dict[str, np.ndarray] | None = None,
) -> Iterator[RaggedBatch]:
    """A ragged variable's groups at locations [lo, hi), cut into batches by values.

    A batch holds whole groups, up to ``value_budget`` values; a single group larger
    than the budget is a batch of its own.

    Args:
        store: An open store.
        variable: A ragged variable.
        lo: The first location.
        hi: One past the last location.
        value_budget: The most values in a batch (unless one group has more).
        apply_filter: Apply the values' ``read_filter``, if they have one.
        groups: The variable's ``ragged_groups``, if already read.

    Yields:
        RaggedBatch: Each batch, in (location, month) order.
    """
    if hi <= lo:
        return
    g = store[variable]
    table = groups if groups is not None else ragged_groups(store, variable)
    first, count = location_groups(store, variable)
    g0, g1 = int(first[lo]), int(first[hi - 1] + count[hi - 1])
    rule = dict(g["values"].attrs).get("read_filter") if apply_filter else None
    offsets = table["offsets"]
    start = g0
    while start < g1:
        stop = (
            int(np.searchsorted(offsets, offsets[start] + value_budget, side="right"))
            - 1
        )
        stop = min(max(stop, start + 1), g1)
        raw = g["values"][int(offsets[start]) : int(offsets[stop])].astype(np.float32)
        sizes = np.diff(offsets[start : stop + 1])
        keep = _keep(raw, rule)
        # Each group's kept values: a cumulative sum read at the group boundaries,
        # which handles empty groups (reduceat doesn't)
        cumulative = np.concatenate([[0], np.cumsum(keep, dtype=np.int64)])
        bounds = offsets[start : stop + 1] - offsets[start]
        yield RaggedBatch(
            values=raw[keep],
            offsets=cumulative[bounds],
            location=table["location"][start:stop],
            month=table["month"][start:stop],
            raw_counts=sizes.astype(np.int32),
        )
        start = stop
