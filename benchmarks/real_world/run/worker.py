"""One pod's work: fit its share of a dataset's units, one unit at a time.

For each assigned unit without a done marker:

1. **Read:** a prefetch thread reads the unit's batches from the zarr store and pads
   them to fixed-shape rows, keeping up to PREFETCH batches ahead of the device.
2. **Fit:** each row batch is prepared and fit on the device (``fit/``).
3. **Write:** each reader batch's fits are sorted by key and appended to the unit's
   SST, on local disk. Reader batches come in key order, so the SST's keys always
   increase.
4. **Finish:** the SST is copied to ``<fits>/<run>/sst/`` by a temporary name, then
   renamed, and only then is the unit's done marker written.

A pod stops between units once the next one might not finish before its deadline,
and a pod that has started MAX_STARTS times for one run (Runpod restarts a container
that exits or runs out of memory) reports why and waits instead of looping.

Settings come from the environment; see Config.
"""

import dataclasses
import json
import os
import queue
import shutil
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import jax
import numpy as np

from benchmarks.gpu.common import utc_now

from .. import plan as plans
from ..data import reader
from ..fit import fallback, prepare
from ..fitsdb import schema
from . import stats as stats_
from . import units as units_

# Row batches the reader may get ahead of the device
PREFETCH = 2
# A pod that has started this many times for one run stops instead of looping
MAX_STARTS = 3
# The next unit runs only if this multiple of the mean unit time is left
DEADLINE_MARGIN = 1.5


@dataclasses.dataclass(frozen=True)
class Config:
    """A worker's settings, from the environment.

    Attributes:
        data: The transformed volume's mount (BENCH_DATA).
        fits: The fits volume's mount (BENCH_FITS).
        results: Where this pod's status and manifest go (BENCH_RESULTS).
        scratch: Local disk for SSTs being written (BENCH_SCRATCH).
        run: The run's ID (BENCH_RUN_ID).
        dataset: The dataset to fit (BENCH_DATASET).
        pod: This pod's index, from 0 (BENCH_POD).
        pods: How many pods share the run (BENCH_PODS).
        plan: The run's plan, as JSON (BENCH_PLAN_JSON) or a file (BENCH_PLAN).
        deadline: When this pod must stop, in epoch seconds (BENCH_DEADLINE), or None.
        gpu: The GPU type's slug, for the results (BENCH_GPU).
    """

    data: Path
    fits: Path
    results: Path
    scratch: Path
    run: str
    dataset: str
    pod: int
    pods: int
    plan: plans.Plan
    deadline: float | None
    gpu: str

    @classmethod
    def from_environment(cls, environ: dict[str, str] | None = None) -> "Config":
        """Read the settings.

        Raises:
            ValueError: If BENCH_RUN_ID or BENCH_DATASET is missing, or the dataset
                isn't in the plan.
        """
        env = os.environ if environ is None else environ
        for name in ("BENCH_RUN_ID", "BENCH_DATASET"):
            if not env.get(name):
                raise ValueError(f"{name} is required")
        if env.get("BENCH_PLAN_JSON"):
            plan = plans.loads(env["BENCH_PLAN_JSON"])
        else:
            plan = plans.load(env.get("BENCH_PLAN", plans.DEFAULT_PLAN))
        if env["BENCH_DATASET"] not in plan.datasets:
            raise ValueError(f"the plan has no dataset {env['BENCH_DATASET']!r}")
        return cls(
            data=Path(env.get("BENCH_DATA", "/data")),
            fits=Path(env.get("BENCH_FITS", "/fits")),
            results=Path(env.get("BENCH_RESULTS", "/results")),
            scratch=Path(env.get("BENCH_SCRATCH", "/tmp/real-world-sst")),
            run=env["BENCH_RUN_ID"],
            dataset=env["BENCH_DATASET"],
            pod=int(env.get("BENCH_POD", "0")),
            pods=int(env.get("BENCH_PODS", "1")),
            plan=plan,
            deadline=float(env["BENCH_DEADLINE"])
            if env.get("BENCH_DEADLINE")
            else None,
            gpu=env.get("BENCH_GPU", jax.devices()[0].device_kind),
        )


def unit_document(config: Config, store) -> dict:
    """The run's unit plan for this dataset, as ``units.json`` holds it."""
    dataset = config.plan.datasets[config.dataset]
    return {
        "run": config.run,
        "dataset": config.dataset,
        "plan_sha256": config.plan.sha256,
        "inputs_digest": store.attrs.get("inputs_digest"),
        "variables": units_.variable_codes(dataset),
        "units": units_.plan_units(store, dataset, config.plan),
    }


def count_start(config: Config) -> str | None:
    """Count this start; past MAX_STARTS, the reason to stop.

    Returns:
        str | None: Why the pod should stop, or None to carry on.
    """
    path = units_.run_dir(config.fits, config.run) / f"starts-{config.pod}.json"
    starts = json.loads(path.read_text())["starts"] if path.is_file() else []
    starts.append(utc_now())
    units_._write_atomic(path, json.dumps({"starts": starts}))
    if len(starts) > MAX_STARTS:
        return (
            f"this pod has started {len(starts)} times for run {config.run}; the earlier "
            "starts most likely ran out of memory (see the container log)"
        )
    return None


def _batches(
    store, unit: dict, variable_code: int, plan: plans.Plan, groups: dict | None
):
    """A unit's row batches, one list per reader batch, in key order."""
    name, lo, hi = unit["variable"], unit["lo"], unit["hi"]
    if reader.layout(store, name) == "dense":
        for b in reader.dense_batches(store, name, lo, hi):
            yield list(
                prepare.dense_rows(
                    b.values,
                    b.raw_counts,
                    b.first_location,
                    variable_code,
                    plan.batch_groups,
                )
            )
    else:
        for b in reader.ragged_batches(
            store, name, lo, hi, plan.value_budget, groups=groups
        ):
            rows = prepare.ragged_rows(
                b.values,
                b.offsets,
                b.location,
                b.month,
                b.raw_counts,
                variable_code,
                plan.value_budget,
            )
            yield [r for _, r in rows]


def _prefetch(source: Iterator, seconds: dict) -> Iterator:
    """Run a generator in a thread, PREFETCH items ahead, timing it as "read"."""
    items: queue.Queue = queue.Queue(maxsize=PREFETCH)
    done = object()

    def produce():
        try:
            while True:
                began = time.perf_counter()
                try:
                    item = next(source)
                except StopIteration:
                    break
                seconds["read"] += time.perf_counter() - began
                items.put(item)
        except BaseException as error:  # handed to the consumer
            items.put(error)
        items.put(done)

    threading.Thread(target=produce, daemon=True).start()
    while (item := items.get()) is not done:
        if isinstance(item, BaseException):
            raise item
        yield item


def _peak_bytes() -> int | None:
    stats = jax.devices()[0].memory_stats() or {}
    return stats.get("peak_bytes_in_use")


def fit_unit(
    config: Config, store, unit: dict, codes: dict[str, int], groups: dict | None
) -> dict:
    """Fit one unit, write its SST to the fits volume, and return its done record.

    Args:
        config: The worker's settings.
        store: The dataset's open store.
        unit: The unit, from ``units.json``.
        codes: Each variable's code.
        groups: A ragged variable's group table, read once per variable.

    Returns:
        dict: The unit's done record: its aggregates, timings and GPU.
    """
    from rocksdict import SstFileWriter

    plan, name = config.plan, unit["variable"]
    variable = plan.datasets[config.dataset].variables[name]
    settings = prepare.settings_for(variable, plan)
    params = variable.params(plan.term_counts[0])
    dummy = prepare.dummy_quantiles(settings)
    first_year = reader.first_year(store)
    stats = stats_.VariableStats()
    seconds = dict.fromkeys(stats_.STEPS, 0.0)
    config.scratch.mkdir(parents=True, exist_ok=True)
    local = config.scratch / f"{unit['id']}.sst"
    writer, entries, began = None, 0, time.time()
    for batch in _prefetch(_batches(store, unit, codes[name], plan, groups), seconds):
        records: list[tuple[bytes, bytes]] = []
        for rows in batch:
            t = time.perf_counter()
            prepared = jax.block_until_ready(
                prepare.prepare(rows.values, rows.group_id, settings)
            )
            seconds["prepare"] += time.perf_counter() - t
            t = time.perf_counter()
            fits = fallback.fit_batch(prepared, params, plan.term_counts, dummy)
            seconds["fit"] += time.perf_counter() - t
            t = time.perf_counter()
            fitted = stats.add_batch(rows, prepared, fits, plan.term_counts, first_year)
            if fitted.any():
                keys = schema.encode_keys(
                    codes[name], rows.location[fitted], rows.month[fitted]
                )
                values = schema.encode_values(
                    num_terms=fits.num_terms[fitted],
                    method=fits.method[fitted],
                    boundedness=variable.boundedness,
                    lower=variable.lower_bound,
                    upper=variable.upper_bound,
                    ks=fits.ks[fitted],
                    n=np.asarray(prepared.n)[fitted],
                    ks_by_terms=fits.ks_by_terms[fitted],
                    ols_feasible=fits.ols_feasible[fitted],
                    coefficients=fits.coefficients[fitted],
                )
                records += zip(keys, values, strict=True)
            seconds["write"] += time.perf_counter() - t
        t = time.perf_counter()
        records.sort()
        if records and writer is None:
            writer = SstFileWriter(options=schema.options())
            writer.open(str(local))
        for key, value in records:
            writer[key] = value
        entries += len(records)
        seconds["write"] += time.perf_counter() - t
    if writer is not None:
        writer.finish()
        target = units_.sst_path(config.fits, config.run, unit["id"])
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f".{target.name}.tmp")
        shutil.copyfile(local, partial)
        os.replace(partial, target)
        local.unlink()
    return {
        "unit": unit["id"],
        "variable": name,
        "entries": entries,
        "sst": writer is not None,
        "variables": {name: stats.to_json()},
        "seconds": seconds,
        "wall_s": time.time() - began,
        "gpu": config.gpu,
        "pod": config.pod,
        "peak_gpu_bytes": _peak_bytes(),
        "started": began,
        "finished": time.time(),
    }


def write_status(config: Config, status: dict) -> None:
    """This pod's status, for the launcher to read through the results server."""
    config.results.mkdir(parents=True, exist_ok=True)
    units_._write_atomic(
        config.results / "status.json", json.dumps({**status, "updated": utc_now()})
    )


def run(config: Config) -> dict:
    """Fit this pod's undone units, until they're done or the deadline is near.

    Args:
        config: The worker's settings.

    Returns:
        dict: The final status: ``state`` is "done", "deadline" or "stopped".
    """
    status = {
        "run": config.run,
        "dataset": config.dataset,
        "pod": config.pod,
        "pods": config.pods,
        "gpu": config.gpu,
        "state": "starting",
    }
    reason = count_start(config)
    if reason:
        status |= {"state": "stopped", "reason": reason}
        write_status(config, status)
        return status
    store = reader.open_store(config.data / config.plan.datasets[config.dataset].store)
    document = units_.write_units(config.fits, config.run, unit_document(config, store))
    mine = units_.assigned(document["units"], config.pod, config.pods)
    status |= {"state": "fitting", "assigned": len(mine), "done_here": 0}
    durations, groups_cache = [], {}
    for unit in mine:
        if units_.is_done(config.fits, config.run, unit["id"]):
            status["done_here"] += 1
            continue
        if config.deadline is not None and durations:
            if (
                time.time() + DEADLINE_MARGIN * float(np.mean(durations))
                > config.deadline
            ):
                status["state"] = "deadline"
                break
        status["current"] = unit["id"]
        write_status(config, status)
        name = unit["variable"]
        if reader.layout(store, name) == "ragged" and name not in groups_cache:
            groups_cache[name] = reader.ragged_groups(store, name)
        record = fit_unit(
            config, store, unit, document["variables"], groups_cache.get(name)
        )
        units_.write_done(config.fits, config.run, unit["id"], record)
        durations.append(record["wall_s"])
        status["done_here"] += 1
        status["groups_per_s"] = unit["groups"] / max(record["wall_s"], 1e-9)
    else:
        status["state"] = "done"
    status.pop("current", None)
    status["done_total"] = len(units_.read_done(config.fits, config.run))
    status["units_total"] = len(document["units"])
    write_status(config, status)
    return status
