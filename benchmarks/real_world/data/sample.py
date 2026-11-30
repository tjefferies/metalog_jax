"""Small synthetic stores in the real stores' layout, for tests and the Docker run.

Two datasets, written as ``<root>/zarr/<name>.zarr`` the way the transformed volume
holds them:

- **dense_sample:** two daily variables on 10 locations over 2 years (2023 and 2024).
  - ``temp``: normal(10 + location, 2) °C, at 0.1 °C.
  - ``rain``: gamma(2, 3) mm on about 40% of days and 0 on the rest, at 0.1 mm,
    with a ``> 0`` read filter.
  - **Special groups,** for the edge cases: location 0's first month of ``temp`` is
    one repeated value (-1.8, like sea ice); location 1's second month has only 5
    days; location 2's third month is all fill. Locations 8 and 9 sit either side
    of the date line, and two stations share location 3.
- **ragged_sample:** hourly ``ozone`` (ppb) as CSR, on 5 locations over 2 years.
  Group sizes run from 1 value up to 3,000, from several monitors at location 4,
  so that one group is larger than a small width bucket.

Everything is drawn from ``numpy.random.default_rng(seed)``, so a store can be
rebuilt exactly, and ``dense_truth`` gives back the values a reader should return.

Usage:
    python -m benchmarks.real_world.data.sample OUT_DIR
"""

import argparse
import calendar
import datetime as dt
from pathlib import Path

import numpy as np
import zarr

FIRST_YEAR, YEARS = 2023, 2
MONTHS = 12 * YEARS
DAYS = 31
DENSE_LOCATIONS, DENSE_CHUNK = 10, 4
RAGGED_LOCATIONS = 5
FILL = -32768
ICE_FLOOR = -1.8
# Which groups the edge cases are in: (location, month index)
CONSTANT_GROUP, SHORT_GROUP, EMPTY_GROUP = (0, 0), (1, 1), (2, 2)
SHORT_DAYS = 5
LARGEST_GROUP = 3000


def _days_in(month_index: int) -> int:
    year, month = FIRST_YEAR + month_index // 12, month_index % 12 + 1
    return calendar.monthrange(year, month)[1]


def _array(
    group: zarr.Group,
    name: str,
    values: np.ndarray,
    dims: tuple,
    fill,
    chunks=None,
    attributes=None,
):
    values = np.asarray(values)
    is_text = values.dtype.kind in "UOS"
    array = group.create_array(
        name,
        shape=values.shape,
        chunks=chunks or values.shape,
        dtype=str if is_text else values.dtype,
        fill_value="" if is_text else fill,
        dimension_names=dims,
        attributes=attributes or {},
        overwrite=True,
    )
    if values.size:
        array[:] = values.astype(str) if is_text else values
    return array


def _months(root: zarr.Group) -> None:
    index = np.arange(MONTHS)
    _array(
        root, "months/year", (FIRST_YEAR + index // 12).astype(np.int16), ("month",), 0
    )
    _array(root, "months/month", (index % 12 + 1).astype(np.uint8), ("month",), 0)


def _provenance(name: str, layout: str, grouping: str) -> dict:
    return {
        "dataset": name,
        "title": f"Synthetic {layout} store for tests",
        "source": "benchmarks/real_world/data/sample.py",
        "citation": "Synthetic data; no citation.",
        "terms": "Public domain",
        "inputs_digest": f"synthetic-{name}",
        "first_year": FIRST_YEAR,
        "last_year": FIRST_YEAR + YEARS - 1,
        "grouping": grouping,
        "layout": layout,
        "created": dt.datetime(2026, 11, 29, tzinfo=dt.UTC).isoformat(),
    }


def dense_truth(seed: int = 0) -> dict[str, np.ndarray]:
    """The dense store's values, in degrees and mm, with NaN where there's no value.

    Args:
        seed: The generator's seed.

    Returns:
        dict: ``temp`` and ``rain`` (location, month, slot) float64, rounded to
        0.1, before any read filter; ``rain`` keeps its zeros.
    """
    rng = np.random.default_rng(seed)
    shape = (DENSE_LOCATIONS, MONTHS, DAYS)
    temp = rng.normal(10 + np.arange(DENSE_LOCATIONS)[:, None, None], 2, size=shape)
    rain = np.where(rng.random(shape) < 0.4, rng.gamma(2, 3, size=shape), 0.0)
    temp, rain = np.round(temp, 1), np.round(rain, 1)
    valid = (
        np.arange(DAYS)[None, :]
        < np.array([_days_in(m) for m in range(MONTHS)])[:, None]
    )
    for values in (temp, rain):
        values[:, ~valid] = np.nan
        values[SHORT_GROUP[0], SHORT_GROUP[1], SHORT_DAYS:] = np.nan
        values[EMPTY_GROUP] = np.nan
    temp[CONSTANT_GROUP][valid[CONSTANT_GROUP[1]]] = ICE_FLOOR
    return {"temp": temp, "rain": rain}


def write_dense_sample(root_dir: str | Path, seed: int = 0) -> Path:
    """Write ``dense_sample.zarr`` under ``root_dir/zarr``.

    Args:
        root_dir: The directory standing in for the transformed volume.
        seed: The generator's seed.

    Returns:
        Path: The store's path.
    """
    path = Path(root_dir) / "zarr" / "dense_sample.zarr"
    root = zarr.open_group(str(path), mode="w", zarr_format=3)
    truth = dense_truth(seed)
    common = {
        "scale_factor": 0.1,
        "add_offset": 0.0,
        "_FillValue": FILL,
        "slots": "day of the month, 1-31 as 0-30",
    }
    described = {
        "temp": {
            "long_name": "synthetic temperature",
            "units": "degC",
            "source_units": "degC",
        },
        "rain": {
            "long_name": "synthetic precipitation",
            "units": "mm",
            "source_units": "mm",
            "read_filter": {"op": ">", "value": 0},
        },
    }
    for name, values in truth.items():
        packed = np.where(np.isnan(values), FILL, np.round(values / 0.1)).astype(
            np.int16
        )
        _array(
            root,
            name,
            packed,
            ("location", "month", "slot"),
            FILL,
            chunks=(DENSE_CHUNK, MONTHS, DAYS),
            attributes={**common, **described[name], "complete": True},
        )
    latitude = np.linspace(-60, 60, DENSE_LOCATIONS)
    longitude = np.linspace(-120, 120, DENSE_LOCATIONS)
    longitude[-2:] = [179.95, -179.95]
    _array(root, "location/latitude", latitude, ("location",), np.nan)
    _array(root, "location/longitude", longitude, ("location",), np.nan)
    station_location = np.concatenate([np.arange(DENSE_LOCATIONS), [3]]).astype(
        np.int32
    )
    _array(
        root,
        "station/id",
        np.array([f"ST{i:03d}" for i in range(len(station_location))]),
        ("station",),
        "",
    )
    _array(root, "station/location", station_location, ("station",), 0)
    _months(root)
    root.attrs.update(
        {
            **_provenance("dense_sample", "dense", "variable x location x month"),
            "filter": "rain > 0, applied by the reader",
            "complete": True,
        }
    )
    return path


def ragged_truth(seed: int = 0) -> dict[str, np.ndarray]:
    """The ragged store's groups and values, sorted by (location, month).

    Args:
        seed: The generator's seed.

    Returns:
        dict: ``location``, ``month`` (index), ``count`` per group, and ``values``
        (float32, every group's in order).
    """
    rng = np.random.default_rng(seed + 1)
    locations, months, counts, values = [], [], [], []
    for loc in range(RAGGED_LOCATIONS):
        for m in range(MONTHS):
            if rng.random() < 0.15:  # months without data
                continue
            hours = _days_in(m) * 24
            n = (
                int(rng.integers(1, hours))
                if loc < RAGGED_LOCATIONS - 1
                else int(rng.integers(hours, LARGEST_GROUP))
            )
            locations.append(loc)
            months.append(m)
            counts.append(n)
            values.append(
                np.round(rng.lognormal(np.log(30 + 5 * loc), 0.4, size=n))
                .clip(1)
                .astype(np.float32)
            )
    return {
        "location": np.array(locations, dtype=np.int64),
        "month": np.array(months, dtype=np.int64),
        "count": np.array(counts, dtype=np.int64),
        "values": np.concatenate(values),
    }


def write_ragged_sample(root_dir: str | Path, seed: int = 0) -> Path:
    """Write ``ragged_sample.zarr`` under ``root_dir/zarr``.

    Args:
        root_dir: The directory standing in for the transformed volume.
        seed: The generator's seed.

    Returns:
        Path: The store's path.
    """
    path = Path(root_dir) / "zarr" / "ragged_sample.zarr"
    root = zarr.open_group(str(path), mode="w", zarr_format=3)
    truth = ragged_truth(seed)
    n = len(truth["values"])
    g = "ozone"
    _array(
        root,
        f"{g}/values",
        truth["values"],
        ("value",),
        0,
        chunks=(4096,),
        attributes={
            "units": "ppb",
            "source_units": "Parts per million",
            "factor": 1000.0,
        },
    )
    _array(
        root, f"{g}/time", np.zeros(n, dtype=np.int32), ("value",), 0, chunks=(4096,)
    )
    _array(
        root, f"{g}/monitor", np.zeros(n, dtype=np.int32), ("value",), 0, chunks=(4096,)
    )
    offsets = np.concatenate([[0], np.cumsum(truth["count"])]).astype(np.int64)
    _array(root, f"{g}/offsets", offsets, ("group_edge",), 0)
    _array(
        root, f"{g}/group/location", truth["location"].astype(np.int32), ("group",), 0
    )
    _array(
        root,
        f"{g}/group/year",
        (FIRST_YEAR + truth["month"] // 12).astype(np.int16),
        ("group",),
        0,
    )
    _array(
        root,
        f"{g}/group/month",
        (truth["month"] % 12 + 1).astype(np.uint8),
        ("group",),
        0,
    )
    _array(root, f"{g}/group/count", truth["count"].astype(np.int32), ("group",), 0)
    _array(
        root,
        f"{g}/group/dropped",
        np.zeros(len(truth["count"]), dtype=np.int32),
        ("group",),
        0,
    )
    first = np.searchsorted(truth["location"], np.arange(RAGGED_LOCATIONS), side="left")
    last = np.searchsorted(truth["location"], np.arange(RAGGED_LOCATIONS), side="right")
    _array(
        root,
        f"{g}/location/latitude",
        np.linspace(30, 45, RAGGED_LOCATIONS),
        ("location",),
        np.nan,
    )
    _array(
        root,
        f"{g}/location/longitude",
        np.linspace(-120, -75, RAGGED_LOCATIONS),
        ("location",),
        np.nan,
    )
    _array(root, f"{g}/location/first_group", first.astype(np.int64), ("location",), 0)
    _array(
        root, f"{g}/location/groups", (last - first).astype(np.int32), ("location",), 0
    )
    monitor_location = np.array([0, 1, 2, 3, 4, 4, 4], dtype=np.int32)
    _array(
        root,
        f"{g}/location/monitors",
        np.bincount(monitor_location).astype(np.int16),
        ("location",),
        0,
    )
    _array(
        root,
        f"{g}/monitors/id",
        np.array([f"06-037-{i:04d}-1" for i in range(len(monitor_location))]),
        ("monitor",),
        "",
    )
    _array(root, f"{g}/monitors/location", monitor_location, ("monitor",), 0)
    _array(
        root,
        f"{g}/monitors/method",
        np.array(["synthetic"] * len(monitor_location)),
        ("monitor",),
        "",
    )
    _array(
        root,
        f"{g}/monitors/datum",
        np.array(["WGS84"] * len(monitor_location)),
        ("monitor",),
        "",
    )
    _months(root)
    root.attrs.update(
        {
            **_provenance("ragged_sample", "ragged", "parameter x location x month"),
            "filter": "values <= 0 dropped when writing",
            "complete": True,
        }
    )
    return path


def main(argv: list[str] | None = None) -> int:
    """Write both sample stores under OUT_DIR/zarr."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("out_dir")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    for path in (
        write_dense_sample(args.out_dir, args.seed),
        write_ragged_sample(args.out_dir, args.seed),
    ):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
