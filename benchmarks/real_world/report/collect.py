"""The report's data, gathered on the merge pod: ``report-<dataset>.json``.

The merge pod has the zarr store and the new database side by side, so it gathers
everything ``render`` needs, and the laptop renders REPORT.md from this bundle
alone:

- **The store:** its provenance (source, citation, terms, inputs digest) and each
  variable's units, read filter, shape, chunks and locations.
- **A preview:** each variable's first PREVIEW_GROUPS groups, as the reader loads
  them from the zarr.
- **Coverage and data facts:** from the run's aggregates: usable groups by year,
  group sizes, the share of values on the bound, and values at a floor.
- **A sample group:** the plan's ``report.sample`` for the dataset. Its location is
  the one nearest the sample's coordinates. If its month has no fit, the
  location's latest month that does is used, with a note. The bundle holds every
  raw value, the decoded fit, fitted and empirical quantiles, and the fitted CDF and
  PDF.
- **A sample series:** the same location's fit in every month: its 10th, 50th and
  90th percentiles, term count, method and KS.
"""

from typing import Any

import numpy as np

from ..data import reader
from ..fitsdb import query, schema
from ..run import stats as stats_

PREVIEW_GROUPS = 10
PREVIEW_VALUES = 12
QUANTILE_LEVELS = (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
CURVE_POINTS = 200
CURVE_TAIL = 0.001
SERIES_LEVELS = (0.1, 0.5, 0.9)


def _store_description(store, dataset_plan) -> dict[str, Any]:
    attrs = {k: v for k, v in store.attrs.items() if k not in ("complete",)}
    variables = {}
    for name in dataset_plan.variables:
        node = store[name]
        kind = reader.layout(store, name)
        array = node["values"] if kind == "ragged" else node
        variables[name] = {
            "layout": kind,
            "units": reader.attributes(store, name).get("units"),
            "source_units": reader.attributes(store, name).get("source_units"),
            "read_filter": reader.attributes(store, name).get("read_filter"),
            "shape": list(array.shape),
            "chunks": list(array.chunks),
            "dtype": str(array.dtype),
            "locations": reader.n_locations(store, name),
        }
    first = reader.first_year(store)
    return {
        "provenance": {
            k: attrs.get(k)
            for k in (
                "title",
                "source",
                "citation",
                "terms",
                "inputs_digest",
                "grouping",
                "filter",
                "created",
            )
            if k in attrs
        },
        "months": {
            "first": f"{first}-01",
            "last": query.month_text(reader.n_months(store) - 1, first),
            "count": reader.n_months(store),
        },
        "variables": variables,
    }


def _groups(store, name: str, lo: int, hi: int):
    """Each group's (location, month, values) at locations [lo, hi), in key order."""
    if reader.layout(store, name) == "dense":
        for b in reader.dense_batches(store, name, lo, hi):
            for i in range(b.values.shape[0]):
                for m in range(b.values.shape[1]):
                    if b.raw_counts[i, m]:
                        row = b.values[i, m]
                        yield b.first_location + i, m, row[np.isfinite(row)]
    else:
        for b in reader.ragged_batches(store, name, lo, hi, value_budget=1 << 22):
            for g in range(len(b.location)):
                yield (
                    int(b.location[g]),
                    int(b.month[g]),
                    b.values[b.offsets[g] : b.offsets[g + 1]],
                )


def _station_names(store, name: str) -> dict[int, list[str]]:
    ids, location = reader.stations(store, name)
    names: dict[int, list[str]] = {}
    for i, loc in zip(ids, location, strict=True):
        names.setdefault(int(loc), []).append(str(i))
    return names


def _preview(store, name: str, coordinates, stations) -> list[dict]:
    rows, first_year = [], reader.first_year(store)
    latitude, longitude = coordinates
    for location, month, values in _groups(
        store, name, 0, reader.n_locations(store, name)
    ):
        rows.append(
            {
                "location": location,
                "latitude": float(latitude[location]),
                "longitude": float(longitude[location]),
                "stations": stations.get(location, [])[:3],
                "month": query.month_text(month, first_year),
                "count": len(values),
                "values": [float(v) for v in values[:PREVIEW_VALUES]],
            }
        )
        if len(rows) == PREVIEW_GROUPS:
            break
    return rows


def _facts(total: stats_.VariableStats, filtered: bool) -> dict[str, Any]:
    return {
        "groups": total.groups,
        "fitted": total.fitted,
        "skipped": total.skipped,
        "usable_by_year": total.usable,
        "seen_by_year": total.seen,
        "size_percentiles": {
            f"p{q}": stats_.percentile(total.sizes, q, 0, stats_.SIZE_BINS)
            for q in (5, 50, 95)
        },
        "sizes": total.sizes,
        "mass_on_bound": (1 - total.kept / total.raw_values)
        if filtered and total.raw_values
        else 0.0,
        "at_floor_by_year": total.at_floor,
        "terms": total.terms,
        "ks": total.ks,
        "fallback_chosen": total.fallback_chosen,
        "fallback_by_terms": total.fallback_by_terms,
        "iterations": total.iterations,
    }


def _curves(metalog, values: np.ndarray) -> dict[str, Any]:
    levels = np.asarray(QUANTILE_LEVELS)
    y = np.linspace(CURVE_TAIL, 1 - CURVE_TAIL, CURVE_POINTS)
    return {
        "levels": levels.tolist(),
        "fitted": np.asarray(metalog.ppf(levels)).tolist(),
        "empirical": np.quantile(values, levels).tolist(),
        "curve": {
            "x": np.asarray(metalog.ppf(y)).tolist(),
            "cdf": y.tolist(),
            "pdf": np.asarray(metalog.pdf(y)).tolist(),
        },
    }


def _sample(store, db, meta, sample: dict, coordinates, stations) -> dict[str, Any]:
    name = sample["variable"]
    parsed = query.parse(meta, f"{name} {sample['latitude']},{sample['longitude']}")
    location, first_year = parsed.location, meta["first_year"]
    fits = list(query.scan(db, meta, parsed))
    by_month = {schema.decode_key(key)[2]: record for key, record in fits}
    wanted = query.month_index(sample["month"], first_year)
    note = None
    month = wanted
    if wanted not in by_month:
        earlier = [m for m in by_month if m <= wanted] or list(by_month)
        if not earlier:
            return {
                "variable": name,
                "location": location,
                "note": "this location has no fits",
            }
        month = max(earlier)
        note = f"{sample['month']} has no fit here; the latest month with one, {query.month_text(month, first_year)}, is shown"
    values = next(
        v for loc, m, v in _groups(store, name, location, location + 1) if m == month
    )
    record = by_month[month]
    model = query.metalog(record)
    series = []
    for m, rec in sorted(by_month.items()):
        series.append(
            {
                "month": query.month_text(m, first_year),
                "quantiles": np.asarray(
                    query.metalog(rec).ppf(np.asarray(SERIES_LEVELS))
                ).tolist(),
                "num_terms": rec["num_terms"],
                "method": rec["method"],
                "ks": rec["ks"],
                "n": rec["n"],
            }
        )
    latitude, longitude = coordinates
    return {
        "variable": name,
        "requested": sample,
        "location": location,
        "latitude": float(latitude[location]),
        "longitude": float(longitude[location]),
        "distance_km": parsed.distance_km,
        "stations": stations.get(location, []),
        "month": query.month_text(month, first_year),
        "note": note,
        "values": [float(v) for v in values],
        "fit": record,
        **_curves(model, np.asarray(values, dtype=np.float64)),
        "series": series,
        "series_levels": list(SERIES_LEVELS),
    }


def collect(
    store,
    db,
    dataset: str,
    dataset_plan,
    plan,
    done: dict[str, dict],
    results: list[dict],
) -> dict:
    """Everything the report needs about one merged dataset.

    Args:
        store: The dataset's open zarr store.
        db: Its merged fits database, open.
        dataset: The dataset's name.
        dataset_plan: Its DatasetPlan.
        plan: The run's Plan.
        done: Every unit's done record.
        results: The run's results.jsonl lines.

    Returns:
        dict: The report bundle, ready for ``json.dumps``.
    """
    meta = schema.read_meta(db)
    totals = stats_.merge_all([r["variables"] for r in done.values()])
    variables = {}
    for name in sorted(dataset_plan.variables):
        coordinates = reader.coordinates(store, name)
        stations = _station_names(store, name)
        filtered = bool(reader.attributes(store, name).get("read_filter"))
        variables[name] = {
            "preview": _preview(store, name, coordinates, stations),
            "facts": _facts(totals[name], filtered) if name in totals else None,
            "plan": {
                k: getattr(dataset_plan.variables[name], k)
                for k in (
                    "boundedness",
                    "lower_bound",
                    "upper_bound",
                    "resolution",
                    "min_count",
                    "floor",
                )
            },
        }
    sample = plan.report_sample.get(dataset)
    sample_block = None
    if sample:
        name = sample["variable"]
        sample_block = _sample(
            store,
            db,
            meta,
            sample,
            reader.coordinates(store, name),
            _station_names(store, name),
        )
    return {
        "dataset": dataset,
        "store": _store_description(store, dataset_plan),
        "variables": variables,
        "sample": sample_block,
        "results": results,
        "timing": {
            "units": len(done),
            "pods": len({r["pod"] for r in done.values()}),
            "gpus": sorted({r["gpu"] for r in done.values()}),
            "wall_s": sum(r["wall_s"] for r in done.values()),
            "started": min((r["started"] for r in done.values()), default=None),
            "finished": max((r["finished"] for r in done.values()), default=None),
        },
        "meta": {
            k: meta.get(k)
            for k in ("plan_sha256", "inputs_digest", "image", "run", "created")
        },
        "term_counts": list(plan.term_counts),
        "estimates": {
            "groups": plan.estimates.get("groups", {}).get(dataset),
            "us_per_group": plan.estimates.get("us_per_group", {}),
            "pod_overhead_s": plan.estimates.get("pod_overhead_s", 0),
        },
    }
