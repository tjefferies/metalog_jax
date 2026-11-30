"""The merge: every unit's SST into one database, with its metadata and results.

Runs once, after every unit is done, on a pod that mounts the fits volume (and the
transformed volume, for the store's tables):

1. **Check:** every unit in ``units.json`` has a done marker; if not, it lists the
   missing units and stops.
2. **Ingest:** every SST goes into a new database in one ``ingest_external_file``
   call. Units cover disjoint key ranges, so the files go straight to the bottom
   level, without rewriting.
3. **Metadata:** everything a query needs (``fitsdb.schema.meta_entries``).
4. **Check again:** the database's fit count equals the fitted groups in the
   aggregates.
5. **Finish:** the database is renamed into place as ``<fits>/<dataset>.rocksdb``,
   and ``results.jsonl``, ``merge.json`` and the report bundle,
   ``report-<dataset>.json`` (see report/collect.py), are written to the run's
   directory and the results directory.
"""

import json
import os
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmarks.gpu.common import utc_now

from ..data import reader
from ..fitsdb import query, schema
from ..report import collect
from . import stats as stats_
from . import units as units_
from .worker import Config

# Above this many fits, the database's keys aren't recounted one by one
RECOUNT_LIMIT = 5_000_000
KS_PERCENTILES = (50, 90, 95, 99)


class Incomplete(RuntimeError):
    """Some units aren't done yet."""


def database_path(config: Config) -> Path:
    """Where the dataset's database ends up."""
    return config.fits / f"{config.dataset}.rocksdb"


def _summary(
    dataset: str,
    variable: str,
    gpu: str,
    total: stats_.VariableStats,
    records: list[dict],
    filtered: bool,
) -> dict:
    """One results.jsonl line: a variable's totals on one GPU type (or "all")."""
    seconds = {step: sum(r["seconds"][step] for r in records) for step in stats_.STEPS}
    wall = sum(r["wall_s"] for r in records)
    fitted = max(total.fitted, 1)
    peaks = [r["peak_gpu_bytes"] for r in records if r.get("peak_gpu_bytes")]
    return {
        "dataset": dataset,
        "variable": variable,
        "gpu": gpu,
        "units": len(records),
        "pods": len({r["pod"] for r in records}),
        "groups": total.groups,
        "fitted": total.fitted,
        "skipped": total.skipped,
        "fallback_rate": total.fallback_chosen / fitted,
        "no_ols_eligible_rate": total.no_ols_eligible / fitted,
        "fallback_by_terms": [n / fitted for n in total.fallback_by_terms],
        "terms": total.terms,
        "ks": {f"p{q}": stats_.percentile(total.ks, q) for q in KS_PERCENTILES},
        "iterations": {
            f"p{q}": stats_.percentile(
                total.iterations, q, 0, stats_.ITERATION_BINS + 1
            )
            for q in (50, 95, 99)
        },
        "values": total.values,
        "mass_on_bound": (1 - total.kept / total.raw_values)
        if filtered and total.raw_values
        else 0.0,
        "seconds": seconds,
        "wall_s": wall,
        "groups_per_s": total.groups / wall if wall else None,
        "fits_per_s": total.fitted / wall if wall else None,
        "peak_gpu_bytes": max(peaks) if peaks else None,
    }


def results(config: Config, store, done: dict[str, dict]) -> list[dict]:
    """The run's results.jsonl lines: per variable and GPU type, then per variable."""
    by_variable: dict[str, list[dict]] = defaultdict(list)
    for record in done.values():
        by_variable[record["variable"]].append(record)
    lines = []
    for variable, records in sorted(by_variable.items()):
        filtered = bool(reader.attributes(store, variable).get("read_filter"))
        by_gpu: dict[str, list[dict]] = defaultdict(list)
        for record in records:
            by_gpu[record["gpu"]].append(record)
        groups = list(sorted(by_gpu.items())) + (
            [("all", records)] if len(by_gpu) > 1 else []
        )
        for gpu, chosen in groups:
            total = stats_.merge_all([r["variables"] for r in chosen])[variable]
            lines.append(
                _summary(config.dataset, variable, gpu, total, chosen, filtered)
            )
    return lines


def _metadata(config: Config, store, document: dict) -> dict[bytes, bytes]:
    codes = document["variables"]
    variables, coordinates, stations = {}, {}, {}
    for name, code in codes.items():
        variable = config.plan.datasets[config.dataset].variables[name]
        attrs = reader.attributes(store, name)
        variables[code] = {
            "name": name,
            "units": attrs.get("units"),
            "boundedness": variable.boundedness,
            "lower_bound": variable.lower_bound if variable.lower_bounded else None,
            "upper_bound": variable.upper_bound if variable.upper_bounded else None,
            "resolution": variable.resolution,
            "min_count": variable.min_count,
            "read_filter": attrs.get("read_filter"),
            "n_locations": reader.n_locations(store, name),
        }
        coordinates[code] = reader.coordinates(store, name)
        ids, location = reader.stations(store, name)
        stations[code] = {
            str(i): int(loc) for i, loc in zip(ids, location, strict=True)
        }
    return schema.meta_entries(
        dataset=config.dataset,
        term_counts=config.plan.term_counts,
        variables=variables,
        first_year=reader.first_year(store),
        n_months=reader.n_months(store),
        coordinates=coordinates,
        stations=stations,
        digests={
            "plan_sha256": config.plan.sha256,
            "inputs_digest": str(store.attrs.get("inputs_digest")),
            "image": os.environ.get("BENCH_IMAGE", ""),
            "run": config.run,
        },
        created=utc_now(),
    )


def merge(config: Config, replace: bool = False) -> dict:
    """Merge a finished run into the dataset's database.

    Args:
        config: The run's settings (its pod index doesn't matter).
        replace: Replace an existing database for the dataset.

    Returns:
        dict: A summary: the database's path, its fits and SSTs, and the results.

    Raises:
        Incomplete: If any unit isn't done.
        FileExistsError: If the dataset already has a database and ``replace`` is False.
        RuntimeError: If the database's fit count doesn't match the aggregates.
    """
    from rocksdict import IngestExternalFileOptions, Rdict

    run_dir = units_.run_dir(config.fits, config.run)
    document = json.loads((run_dir / "units.json").read_text())
    done = units_.read_done(config.fits, config.run)
    missing = [u["id"] for u in document["units"] if u["id"] not in done]
    if missing:
        raise Incomplete(
            f"{len(missing)} of {len(document['units'])} units aren't done: {', '.join(missing[:10])}"
        )
    target = database_path(config)
    if target.exists() and not replace:
        raise FileExistsError(f"{target} exists; remove it, or merge with replace")
    store = reader.open_store(config.data / config.plan.datasets[config.dataset].store)
    building = config.fits / f".{config.dataset}.rocksdb.{config.run}.tmp"
    shutil.rmtree(building, ignore_errors=True)
    ssts = [
        str(units_.sst_path(config.fits, config.run, u["id"]))
        for u in document["units"]
        if done[u["id"]]["sst"]
    ]
    expected = sum(done[u["id"]]["entries"] for u in document["units"])
    fitted = sum(
        sum(v["fitted"] for v in r["variables"].values()) for r in done.values()
    )
    if expected != fitted:
        raise RuntimeError(
            f"the SSTs hold {expected:,} fits, but the aggregates count {fitted:,}"
        )
    db = Rdict(str(building), options=schema.options())
    try:
        if ssts:
            ingest = IngestExternalFileOptions()
            ingest.set_move_files(False)
            db.ingest_external_file(ssts, ingest)
        for key, value in _metadata(config, store, document).items():
            db[key] = value
        if expected <= RECOUNT_LIMIT:
            counted = sum(1 for key in db.keys() if not key.startswith(schema.META))
            if counted != expected:
                raise RuntimeError(
                    f"the database has {counted:,} fits; the units wrote {expected:,}"
                )
    finally:
        db.close()
    if target.exists():
        shutil.rmtree(target)
    os.replace(building, target)
    lines = results(config, store, done)
    text = "".join(json.dumps(line, sort_keys=True) + "\n" for line in lines)
    (run_dir / "results.jsonl").write_text(text)
    config.results.mkdir(parents=True, exist_ok=True)
    (config.results / "results.jsonl").write_text(text)
    summary = {
        "run": config.run,
        "dataset": config.dataset,
        "database": str(target),
        "fits": expected,
        "ssts": len(ssts),
        "units": len(document["units"]),
        "merged": utc_now(),
        "fits_per_unit_p50": float(np.median([r["entries"] for r in done.values()]))
        if done
        else 0,
    }
    (run_dir / "merge.json").write_text(json.dumps(summary, indent=1))
    (config.results / "merge.json").write_text(json.dumps(summary, indent=1))
    db = query.open_fits(target)
    try:
        bundle = collect.collect(
            store,
            db,
            config.dataset,
            config.plan.datasets[config.dataset],
            config.plan,
            done,
            lines,
        )
    finally:
        db.close()
    text = json.dumps(bundle, sort_keys=True, default=float)
    name = f"report-{config.dataset}.json"
    (run_dir / name).write_text(text)
    (config.results / name).write_text(text)
    return summary
