"""Work units: a dataset cut into location ranges, shared out across pods.

A unit is one variable and a contiguous range of locations, sized to about
``unit_target_s`` of fitting on the fastest GPU in the plan's estimates:

- **Dense variables:** units are whole chunks of locations, so no chunk is read by
  two units; a chunk holds (locations per chunk times months) groups.
- **Ragged variables:** units are cut where the cumulative group count crosses each
  target, from each location's group count. Fitting cost follows groups, not values.

Pod k of N takes units k, k + N, k + 2N, ... Interleaving spreads dense and sparse
parts of the location range across pods. Each finished unit leaves a done marker,
so a rerun, with any number of pods, does only the units that aren't done.

Files, under ``<fits>/<run>/``::

    units.json          the unit plan, written once (identical from every pod)
    sst/<unit>.sst      the unit's fits, sorted
    done/<unit>.json    the unit's aggregates; present only once its SST is in place
"""

import json
import os
from pathlib import Path

import numpy as np

from ..data import reader


def variable_codes(dataset_plan) -> dict[str, int]:
    """Each variable's code: its index among the dataset's variables, by name."""
    return {name: code for code, name in enumerate(sorted(dataset_plan.variables))}


def groups_per_unit(plan) -> int:
    """How many groups make about ``unit_target_s`` of fitting on the fastest GPU."""
    fastest = min(plan.estimates["us_per_group"].values())
    return max(1, int(plan.unit_target_s / (fastest * 1e-6)))


def _dense_units(store, name: str, code: int, target: int) -> list[dict]:
    chunk = reader.chunk_locations(store, name)
    total = reader.n_locations(store, name)
    per_chunk = chunk * reader.n_months(store)
    step = chunk * max(1, round(target / per_chunk))
    units = []
    for lo in range(0, total, step):
        hi = min(lo + step, total)
        units.append(
            {
                "variable": name,
                "code": code,
                "lo": lo,
                "hi": hi,
                "groups": (hi - lo) * reader.n_months(store),
            }
        )
    return units


def _ragged_units(store, name: str, code: int, target: int) -> list[dict]:
    _, counts = reader.location_groups(store, name)
    cumulative = np.cumsum(counts)
    units, lo = [], 0
    while lo < len(counts):
        before = cumulative[lo - 1] if lo else 0
        hi = int(np.searchsorted(cumulative, before + target, side="left")) + 1
        hi = min(max(hi, lo + 1), len(counts))
        units.append(
            {
                "variable": name,
                "code": code,
                "lo": lo,
                "hi": hi,
                "groups": int(cumulative[hi - 1] - before),
            }
        )
        lo = hi
    return units


def plan_units(store, dataset_plan, plan) -> list[dict]:
    """Cut a dataset into units, in key order (variable code, then location).

    Args:
        store: The dataset's open store.
        dataset_plan: Its DatasetPlan.
        plan: The run's Plan.

    Returns:
        list[dict]: Each unit's ``id``, ``variable``, ``code``, ``lo``, ``hi`` and
        ``groups`` (the location-months it covers, for ragged only those with data).
    """
    target = groups_per_unit(plan)
    units = []
    for name, code in sorted(
        variable_codes(dataset_plan).items(), key=lambda item: item[1]
    ):
        cut = _dense_units if reader.layout(store, name) == "dense" else _ragged_units
        units += cut(store, name, code, target)
    for unit in units:
        unit["id"] = f"{unit['variable']}-{unit['lo']:07d}-{unit['hi']:07d}"
    return units


def run_dir(fits_root: str | Path, run: str) -> Path:
    """The run's directory on the fits volume."""
    return Path(fits_root) / run


def _write_atomic(path: Path, text: str) -> None:
    """Write by a temporary name, then rename: readers never see a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def write_units(fits_root: str | Path, run: str, document: dict) -> dict:
    """Write the run's unit plan once; a second writer must agree with the first.

    Args:
        fits_root: The fits volume's mount.
        run: The run's ID.
        document: ``dataset``, ``plan_sha256``, ``variables`` and ``units``.

    Returns:
        dict: The unit plan on the volume.

    Raises:
        ValueError: If the run already has a different plan or set of units.
    """
    path = run_dir(fits_root, run) / "units.json"
    if not path.is_file():
        _write_atomic(path, json.dumps(document, indent=1, sort_keys=True))
    existing = json.loads(path.read_text())
    for key in ("dataset", "plan_sha256", "units"):
        if existing.get(key) != document.get(key):
            raise ValueError(
                f"run {run} already has a different {key}; start a new run, or rerun with the same plan"
            )
    return existing


def assigned(units: list[dict], pod: int, pods: int) -> list[dict]:
    """Pod ``pod`` of ``pods``' share of the units: every pods-th, from ``pod``."""
    if not 0 <= pod < pods:
        raise ValueError(f"pod {pod} isn't in 0..{pods - 1}")
    return units[pod::pods]


def done_path(fits_root: str | Path, run: str, unit_id: str) -> Path:
    """A unit's done marker."""
    return run_dir(fits_root, run) / "done" / f"{unit_id}.json"


def sst_path(fits_root: str | Path, run: str, unit_id: str) -> Path:
    """A unit's SST on the fits volume."""
    return run_dir(fits_root, run) / "sst" / f"{unit_id}.sst"


def is_done(fits_root: str | Path, run: str, unit_id: str) -> bool:
    """Whether a unit has finished."""
    return done_path(fits_root, run, unit_id).is_file()


def write_done(fits_root: str | Path, run: str, unit_id: str, document: dict) -> None:
    """Mark a unit done, with its aggregates; written last, after its SST."""
    _write_atomic(
        done_path(fits_root, run, unit_id), json.dumps(document, sort_keys=True)
    )


def read_done(fits_root: str | Path, run: str) -> dict[str, dict]:
    """Every done unit's aggregates, by unit ID."""
    folder = run_dir(fits_root, run) / "done"
    if not folder.is_dir():
        return {}
    return {
        p.stem: json.loads(p.read_text())
        for p in sorted(folder.glob("*.json"))
        if not p.name.startswith(".")
    }
