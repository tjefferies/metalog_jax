"""Render REPORT.md and its charts from the fetched report bundles.

Usage:
    uv run --with matplotlib python -m benchmarks.real_world.report.render [RESULTS_DIR] [--out DIR]

Reads every ``<RESULTS_DIR>/<run>/report-<dataset>.json`` (with the run's
``launcher.json``, for costs), keeps the latest run of each dataset, and writes
``<out>/REPORT.md`` and its charts in ``<out>/report/charts/``: SVG and PNG, light
and dark, in the theme of benchmarks/report/charts.py. RESULTS_DIR defaults to
benchmarks/real_world/results, and --out to benchmarks/real_world. The same bundles
always give the same files, and datasets accumulate: each fetched run adds its
dataset's section.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmarks.report.charts import SERIES_COLORS, THEMES, style_axes

from ..run import stats as stats_

PACKAGE = Path(__file__).resolve().parents[1]
CHARTS = Path("report") / "charts"
ORDER = ("epa", "oisst", "isd", "ghcn", "gridmet")
KIND = {
    "temperature": ("tmmx", "tmmn", "TMAX", "TMIN", "air_temperature", "temp"),
    "precipitation and snow": ("pr", "PRCP", "SNOW", "SNWD", "rain"),
    "sea-surface temperature": ("sst",),
    "air quality": ("ozone", "pm25"),
}
DPI = 110
WIDE, TALL = (8.0, 3.6), (8.0, 4.2)


def load_bundles(results_dir: Path) -> dict[str, dict]:
    """The latest bundle of each dataset, with its run's launcher record.

    Args:
        results_dir: The directory of fetched runs.

    Returns:
        dict: Per dataset, the bundle, with ``run`` and ``launcher`` added.
    """
    found: dict[str, dict] = {}
    for path in sorted(results_dir.glob("*/report-*.json")):
        bundle = json.loads(path.read_text())
        launcher = path.with_name("launcher.json")
        bundle["launcher"] = (
            json.loads(launcher.read_text()) if launcher.is_file() else {}
        )
        bundle["run"] = path.parent.name
        current = found.get(bundle["dataset"])
        if current is None or (bundle["timing"]["finished"] or 0) >= (
            current["timing"]["finished"] or 0
        ):
            found[bundle["dataset"]] = bundle
    return dict(
        sorted(
            found.items(),
            key=lambda kv: ORDER.index(kv[0]) if kv[0] in ORDER else len(ORDER),
        )
    )


def _save(fig, out_dir: Path, name: str, theme: str, c: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_dir / f"{name}_{theme}.svg", facecolor=c["surface"], metadata={"Date": None}
    )
    fig.savefig(
        out_dir / f"{name}_{theme}.png",
        facecolor=c["surface"],
        dpi=DPI,
        metadata={"Software": None},
    )
    plt.close(fig)


def _figure(size, c):
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "svg.fonttype": "none",
            "svg.hashsalt": "real-world",
        }
    )
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    fig.set_facecolor(c["surface"])
    style_axes(ax, c)
    return fig, ax


def _title(ax, c, text: str, unit: str | None = None) -> None:
    ax.set_title(text, loc="left", color=c["ink"], fontsize=11, pad=10)
    if unit:
        ax.set_ylabel(unit, color=c["ink2"], fontsize=9)


def chart_coverage(bundle: dict, out_dir: Path, theme: str) -> str:
    """Fitted groups per year, one line per variable."""
    c = THEMES[theme]
    fig, ax = _figure(WIDE, c)
    for i, (name, block) in enumerate(bundle["variables"].items()):
        facts = block.get("facts") or {}
        years = sorted(int(y) for y in facts.get("usable_by_year", {}))
        if years:
            values = [facts["usable_by_year"][str(y)] for y in years]
            ax.plot(
                years,
                values,
                color=SERIES_COLORS[i % len(SERIES_COLORS)],
                linewidth=1.6,
                label=name,
            )
    _title(ax, c, f"{bundle['dataset']}: location-months fit, by year", "groups")
    ax.legend(frameon=False, labelcolor=c["ink2"], fontsize=9)
    name = f"{bundle['dataset']}_coverage"
    _save(fig, out_dir, name, theme, c)
    return name


def chart_sample_cdf(bundle: dict, out_dir: Path, theme: str) -> str:
    """The sample group's empirical CDF against the fitted CDF."""
    c, s = THEMES[theme], bundle["sample"]
    fig, ax = _figure(WIDE, c)
    values = np.sort(np.asarray(s["values"]))
    ax.step(
        values,
        np.arange(1, len(values) + 1) / len(values),
        where="post",
        color=c["ols"],
        linewidth=1.4,
        label="empirical",
    )
    ax.plot(
        s["curve"]["x"],
        s["curve"]["cdf"],
        color=c["feasible"],
        linewidth=1.8,
        label=f"metalog, {s['fit']['num_terms']} terms ({s['fit']['method']})",
    )
    _title(
        ax,
        c,
        f"{bundle['dataset']} {s['variable']} at {s['latitude']:.2f}, {s['longitude']:.2f}, {s['month']}",
        "probability",
    )
    ax.set_xlabel(_unit(bundle, s["variable"]), color=c["ink2"], fontsize=9)
    ax.legend(frameon=False, labelcolor=c["ink2"], fontsize=9)
    name = f"{bundle['dataset']}_sample_cdf"
    _save(fig, out_dir, name, theme, c)
    return name


def chart_sample_pdf(bundle: dict, out_dir: Path, theme: str) -> str:
    """The sample group's histogram against the fitted PDF."""
    c, s = THEMES[theme], bundle["sample"]
    fig, ax = _figure(WIDE, c)
    values = np.asarray(s["values"])
    bins = max(8, min(40, int(np.sqrt(len(values)) * 2)))
    ax.hist(
        values,
        bins=bins,
        density=True,
        color=c["grid"],
        edgecolor=c["axis"],
        linewidth=0.6,
        label="values",
    )
    ax.plot(
        s["curve"]["x"],
        s["curve"]["pdf"],
        color=c["feasible"],
        linewidth=1.8,
        label="metalog density",
    )
    _title(
        ax,
        c,
        f"{bundle['dataset']} {s['variable']}: values and the fitted density",
        "density",
    )
    ax.set_xlabel(_unit(bundle, s["variable"]), color=c["ink2"], fontsize=9)
    ax.legend(frameon=False, labelcolor=c["ink2"], fontsize=9)
    name = f"{bundle['dataset']}_sample_pdf"
    _save(fig, out_dir, name, theme, c)
    return name


def chart_drift(bundle: dict, out_dir: Path, theme: str) -> str:
    """The sample location's fitted 10th, 50th and 90th percentiles, month by month."""
    c, s = THEMES[theme], bundle["sample"]
    fig, ax = _figure(TALL, c)
    months = [
        int(m["month"][:4]) + (int(m["month"][5:]) - 0.5) / 12 for m in s["series"]
    ]
    q = np.asarray([m["quantiles"] for m in s["series"]])
    ax.fill_between(
        months,
        q[:, 0],
        q[:, 2],
        color=c["feasible"],
        alpha=0.18,
        linewidth=0,
        label="10th to 90th",
    )
    ax.plot(months, q[:, 1], color=c["feasible"], linewidth=1.2, label="median")
    _title(
        ax,
        c,
        f"{bundle['dataset']} {s['variable']} at {s['latitude']:.2f}, {s['longitude']:.2f}: each month's fit",
        _unit(bundle, s["variable"]),
    )
    years = range(int(np.floor(min(months))), int(np.ceil(max(months))) + 1)
    step = max(1, len(years) // 12)
    ax.set_xticks([y for y in years if y % step == 0])
    ax.xaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _pos: f"{v:.0f}")
    )
    ax.legend(frameon=False, labelcolor=c["ink2"], fontsize=9, loc="upper left")
    name = f"{bundle['dataset']}_drift"
    _save(fig, out_dir, name, theme, c)
    return name


def _unit(bundle: dict, variable: str) -> str:
    return bundle["store"]["variables"].get(variable, {}).get("units") or ""


def _picture(name: str, alt: str) -> str:
    light, dark = CHARTS / f"{name}_light.svg", CHARTS / f"{name}_dark.svg"
    return (
        f'<picture>\n  <source media="(prefers-color-scheme: dark)" srcset="{dark.as_posix()}">\n'
        f'  <img alt="{alt}" src="{light.as_posix()}">\n</picture>'
    )


def _table(header: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def _pct(v: float | None) -> str:
    return "—" if v is None else f"{100 * v:.1f}%"


def _num(v: float | int | None, digits: int = 0) -> str:
    if v is None:
        return "—"
    return f"{v:,.{digits}f}"


def _duration(seconds: float | None) -> str:
    if not seconds:
        return "—"
    if seconds < 120:
        return f"{seconds:.0f} s"
    if seconds < 7200:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def _cost(bundle: dict) -> float | None:
    charges = bundle["launcher"].get("charges_usd")
    return sum(charges.values()) if charges else None


def _overall(line: list[dict]) -> list[dict]:
    """The results lines to summarize: per variable, "all" GPUs where there are several."""
    by_variable: dict[str, dict] = {}
    for result in line:
        if result["variable"] not in by_variable or result["gpu"] == "all":
            by_variable[result["variable"]] = result
    return list(by_variable.values())


def _summary(bundles: dict[str, dict]) -> list[str]:
    rows, groups, fitted, wall, costs, fallback = [], 0, 0, 0.0, [], 0.0
    for name, b in bundles.items():
        results = _overall(b["results"])
        g, f = sum(r["groups"] for r in results), sum(r["fitted"] for r in results)
        fb = sum(r["fallback_rate"] * r["fitted"] for r in results)
        ks50 = np.average(
            [r["ks"]["p50"] or 0 for r in results],
            weights=[max(r["fitted"], 1) for r in results],
        )
        ks95 = max((r["ks"]["p95"] or 0) for r in results)
        terms: dict[str, int] = {}
        for r in results:
            for k, v in r["terms"].items():
                terms[k] = terms.get(k, 0) + v
        median_terms = _median_terms(terms)
        rate = f / b["timing"]["wall_s"] if b["timing"]["wall_s"] else None
        cost = _cost(b)
        rows.append(
            [
                name,
                _num(g),
                _num(g - f),
                _pct(fb / f if f else None),
                median_terms,
                f"{ks50:.3f} / {ks95:.3f}",
                _num(rate),
                _duration(b["timing"]["wall_s"]),
                b["timing"]["pods"],
                ", ".join(b["timing"]["gpus"]),
                "—" if cost is None else f"${cost:.2f}",
            ]
        )
        groups, fitted, wall, fallback = (
            groups + g,
            fitted + f,
            wall + b["timing"]["wall_s"],
            fallback + fb,
        )
        if cost is not None:
            costs.append(cost)
    lines = [
        "## Summary",
        "",
        f"- **Datasets:** {len(bundles)} of 5 fit so far: {', '.join(bundles)}.",
        f"- **Groups:** {_num(fitted)} location-months fit, of {_num(groups)} with data.",
        f"- **The fallback:** {_pct(fallback / fitted if fitted else None)} of chosen fits came from Feasible's "
        "exchange method; the rest were OLS fits it kept.",
        f"- **Compute:** {_duration(wall)} of pod time; "
        + (
            f"about ${sum(costs):.2f} in Runpod charges."
            if costs
            else "no Runpod charges recorded (a local run)."
        ),
        "",
        _table(
            [
                "Dataset",
                "Groups",
                "Skipped",
                "Fallback",
                "Median terms",
                "KS p50 / p95",
                "Fits/s (pod)",
                "Pod time",
                "Pods",
                "GPUs",
                "Cost",
            ],
            rows,
        ),
        "",
    ]
    return lines


def _median_terms(terms: dict[str, int]) -> str:
    if not terms:
        return "—"
    keys = sorted(terms, key=int)
    cumulative = np.cumsum([terms[k] for k in keys])
    return keys[int(np.searchsorted(cumulative, cumulative[-1] / 2))]


def _setup(bundles: dict[str, dict]) -> list[str]:
    rows = []
    for name, b in bundles.items():
        rows.append(
            [
                name,
                f"`{b['run']}`",
                f"`{(b['meta'].get('image') or '—').split('@')[-1][:19]}`",
                f"`{(b['meta'].get('plan_sha256') or '')[:12]}`",
                f"`{(b['meta'].get('inputs_digest') or '')[:12]}`",
                b["timing"]["pods"],
                ", ".join(b["timing"]["gpus"]),
                (b["meta"].get("created") or "")[:10],
            ]
        )
    return [
        "## Setup and reproducibility",
        "",
        "Each run is pinned: the image by digest, the plan by its SHA-256, and the data by its store's inputs "
        "digest (the SHA-256 of every raw file it was made from).",
        "",
        _table(
            ["Dataset", "Run", "Image", "Plan", "Inputs", "Pods", "GPUs", "Merged"],
            rows,
        ),
        "",
        "To rerun a dataset, with RUNPOD_API_KEY set:",
        "",
        "```sh",
        "python -m benchmarks.real_world.launch run --dataset <dataset> --pods <n> --image <image digest> --run",
        "python -m benchmarks.real_world.launch status <run>",
        "python -m benchmarks.real_world.launch merge <run> --run",
        "python -m benchmarks.real_world.launch fetch <run>",
        "benchmarks/real_world/scripts/report.sh",
        "```",
        "",
    ]


def _dataset(bundle: dict, charts: dict[str, str]) -> list[str]:
    name, store = bundle["dataset"], bundle["store"]
    prov = store["provenance"]
    lines = [f"## {name}", ""]
    lines += [
        "### Data",
        "",
        f"- **Source:** {prov.get('title', name)} ({prov.get('source', '—')}).",
        f"- **Citation:** {prov.get('citation', '—')}",
        f"- **Terms:** {prov.get('terms', '—')}",
        f"- **Months:** {store['months']['first']} to {store['months']['last']} ({store['months']['count']}).",
        f"- **Grouping:** {prov.get('grouping', '—')}.",
        "",
    ]
    rows = []
    for var, block in bundle["variables"].items():
        v, plan, facts = (
            store["variables"][var],
            block["plan"],
            block.get("facts") or {},
        )
        bound = plan["boundedness"].replace("_", " ").lower()
        if plan["boundedness"] != "UNBOUNDED":
            bound += f" at {plan['lower_bound']:g}"
        rule = v.get("read_filter")
        rows.append(
            [
                var,
                v.get("units") or "—",
                bound,
                f"{plan['resolution']:g}",
                plan["min_count"],
                f"{rule['op']} {rule['value']}" if rule else "—",
                _num(v["locations"]),
                " x ".join(str(d) for d in v["shape"]),
                _pct(facts.get("mass_on_bound")) if rule else "—",
            ]
        )
    lines += [
        _table(
            [
                "Variable",
                "Units",
                "Boundedness",
                "Resolution",
                "Min values",
                "Read filter",
                "Locations",
                "Shape",
                "On the bound",
            ],
            rows,
        ),
        "",
        _picture(charts["coverage"], f"{name} coverage by year"),
        "",
    ]
    lines += [
        "### Data preview",
        "",
        "The first groups of each variable, as the reader loads them from the zarr:",
        "",
    ]
    for var, block in bundle["variables"].items():
        rows = [
            [
                p["month"],
                f"{p['latitude']:.4f}, {p['longitude']:.4f}",
                ", ".join(p["stations"]) or "—",
                p["count"],
                ", ".join(f"{x:g}" for x in p["values"])
                + (" …" if p["count"] > len(p["values"]) else ""),
            ]
            for p in block["preview"]
        ]
        lines += [
            f"**{var}**",
            "",
            _table(["Month", "Location", "Stations", "Values", "First values"], rows),
            "",
        ]
    s = bundle.get("sample")
    if s and "fit" in s:
        lines += _sample(bundle, s, charts)
    lines += _results(bundle)
    return lines


def _sample(bundle: dict, s: dict, charts: dict[str, str]) -> list[str]:
    unit = _unit(bundle, s["variable"])
    shown = s["values"] if len(s["values"]) <= 62 else s["values"][:48]
    fit = s["fit"]
    lines = [
        "### Sample group",
        "",
        f"- **Where:** location {s['location']}, at {s['latitude']:.4f}, {s['longitude']:.4f}, "
        f"{s['distance_km']:.1f} km from the plan's point ({s['requested']['latitude']}, "
        f"{s['requested']['longitude']})"
        + (f"; stations {', '.join(s['stations'][:5])}" if s["stations"] else "")
        + ".",
        f"- **When:** {s['month']}." + (f" {s['note']}." if s.get("note") else ""),
        f"- **Values:** {len(s['values'])} {unit}"
        + (", the first 48 shown" if len(shown) < len(s["values"]) else "")
        + ":",
        "",
        "  " + ", ".join(f"{x:g}" for x in shown),
        "",
        f"- **The fit:** {fit['num_terms']} terms, from {'OLS' if fit['method'] == 'ols' else 'the Feasible fallback'}, "
        f"{fit['boundedness'].replace('_', ' ').lower()}, KS {fit['ks']:.4f}.",
        f"- **Coefficients:** {', '.join(f'{a:.6g}' for a in fit['coefficients'])}.",
        "- **KS by term count:** "
        + ", ".join(
            f"{k} terms {v:.3f}" + ("" if fit["ols_feasible"][k] else " (fallback)")
            for k, v in fit["ks_by_terms"].items()
        )
        + ".",
        "",
        _table(
            ["Level"] + [f"{q:g}" for q in s["levels"]],
            [
                ["Fitted"] + [f"{v:.3g}" for v in s["fitted"]],
                ["Empirical"] + [f"{v:.3g}" for v in s["empirical"]],
            ],
        ),
        "",
        _picture(charts["sample_cdf"], "empirical and fitted CDF"),
        "",
        _picture(charts["sample_pdf"], "values and fitted density"),
        "",
        "### Sample series (drift)",
        "",
        f"The same location's fit in each of its {len(s['series'])} months with one:",
        "",
        _picture(charts["drift"], "monthly fitted percentiles"),
        "",
    ]
    month = s["month"][5:]
    same = [m for m in s["series"] if m["month"].endswith(f"-{month}")]
    rows = [
        [
            m["month"][:4],
            f"{m['quantiles'][1]:.3g}",
            f"{m['quantiles'][2] - m['quantiles'][0]:.3g}",
            m["num_terms"],
            m["method"],
            f"{m['ks']:.3f}",
            m["n"],
        ]
        for m in same
    ]
    lines += [
        f"Each year's month {month}:",
        "",
        _table(
            ["Year", "Median", "10th to 90th", "Terms", "Method", "KS", "Values"], rows
        ),
        "",
    ]
    return lines


def _results(bundle: dict) -> list[str]:
    terms_counts = bundle["term_counts"]
    rows = []
    for r in bundle["results"]:
        skipped = (
            ", ".join(
                f"{k.replace('_', ' ')} {_num(v)}" for k, v in r["skipped"].items() if v
            )
            or "none"
        )
        fallback_terms = ", ".join(
            f"{t}: {_pct(v)}"
            for t, v in zip(terms_counts, r["fallback_by_terms"], strict=False)
        )
        rows.append(
            [
                r["variable"],
                r["gpu"],
                _num(r["fitted"]),
                skipped,
                _pct(r["fallback_rate"]),
                _pct(r["no_ols_eligible_rate"]),
                fallback_terms,
                ", ".join(
                    f"{k}: {_num(v)}"
                    for k, v in sorted(r["terms"].items(), key=lambda kv: int(kv[0]))
                ),
                " / ".join(_num(r["ks"][f"p{q}"], 3) for q in (50, 90, 99)),
                _num(r["iterations"]["p95"]),
                _num(r["fits_per_s"]),
                _duration(r["wall_s"]),
                _num((r["peak_gpu_bytes"] or 0) / 2**30, 1) + " GiB"
                if r["peak_gpu_bytes"]
                else "—",
            ]
        )
    steps = {
        step: sum(r["seconds"][step] for r in _overall(bundle["results"]))
        for step in stats_.STEPS
    }
    total = sum(steps.values()) or 1
    return [
        "### Fit results",
        "",
        _table(
            [
                "Variable",
                "GPU",
                "Fitted",
                "Skipped",
                "Fallback chosen",
                "No OLS fit eligible",
                "Needed the fallback, by terms",
                "Chosen terms",
                "KS p50 / p90 / p99",
                "Iterations p95",
                "Fits/s",
                "Pod time",
                "Peak GPU memory",
            ],
            rows,
        ),
        "",
        "- **Where the time went:** "
        + ", ".join(f"{k} {100 * v / total:.0f}%" for k, v in steps.items())
        + ".",
        "",
    ]


def _comparison(bundles: dict[str, dict]) -> list[str]:
    rows = []
    for kind, names in KIND.items():
        results = [
            r
            for b in bundles.values()
            for r in _overall(b["results"])
            if r["variable"] in names
        ]
        fitted = sum(r["fitted"] for r in results)
        if not fitted:
            continue
        fallback = sum(r["fallback_rate"] * r["fitted"] for r in results) / fitted
        ks = np.average(
            [r["ks"]["p50"] or 0 for r in results],
            weights=[r["fitted"] or 1 for r in results],
        )
        rows.append(
            [
                kind,
                ", ".join(sorted({r["variable"] for r in results})),
                _num(fitted),
                _pct(fallback),
                f"{ks:.3f}",
            ]
        )
    gpu_rows = []
    for gpu in sorted(
        {r["gpu"] for b in bundles.values() for r in b["results"] if r["gpu"] != "all"}
    ):
        results = [r for b in bundles.values() for r in b["results"] if r["gpu"] == gpu]
        fits, wall = (
            sum(r["fitted"] for r in results),
            sum(r["wall_s"] for r in results),
        )
        gpu_rows.append(
            [gpu, _num(fits), _duration(wall), _num(fits / wall if wall else None)]
        )
    return [
        "## Across datasets",
        "",
        _table(
            ["Kind", "Variables", "Fitted", "Fallback chosen", "KS p50 (weighted)"],
            rows,
        ),
        "",
        _table(["GPU", "Fits", "Pod time", "Fits/s per pod"], gpu_rows),
        "",
    ]


def _estimated_s(bundle: dict) -> float | None:
    """The plan's estimate of the dataset's pod time, on the GPU type it ran on."""
    est = bundle.get("estimates") or {}
    gpus = [g for g in bundle["timing"]["gpus"] if g in est.get("us_per_group", {})]
    if not est.get("groups") or not gpus:
        return None
    return (
        est["groups"] * est["us_per_group"][gpus[0]] * 1e-6
        + est.get("pod_overhead_s", 0) * bundle["timing"]["pods"]
    )


def _caveats(bundles: dict[str, dict]) -> list[str]:
    rows = [
        [
            name,
            _num((b.get("estimates") or {}).get("groups")),
            _num(sum(r["groups"] for r in _overall(b["results"]))),
            _duration(_estimated_s(b)),
            _duration(b["timing"]["wall_s"]),
            "—" if _cost(b) is None else f"${_cost(b):.2f}",
        ]
        for name, b in bundles.items()
    ]
    return [
        "## Caveats and next steps",
        "",
        "- **KS is in-sample:** each group's KS compares its fit with the 105 quantiles it was fit to. Choosing the "
        "lowest KS favors more terms; held-out scoring is the next step.",
        "- **Rounded values:** every value got uniform noise within half its storage step before fitting, so tied "
        "values don't repeat quantiles. Groups with fewer than 6 distinct values (such as sea-ice months at "
        "-1.8 °C) were skipped.",
        "- **Short groups:** term counts were limited to half a group's distinct values, so short groups were fit "
        "with few terms.",
        "- **Next:** held-out scoring, Lasso, SPT and the scipy baselines, and the remaining datasets.",
        "",
        "Estimated against actual:",
        "",
        _table(
            [
                "Dataset",
                "Groups (estimated)",
                "Groups (actual)",
                "Pod time (estimated)",
                "Pod time (actual)",
                "Cost",
            ],
            rows,
        ),
        "",
    ]


def render(results_dir: Path, out: Path) -> Path:
    """Write REPORT.md and its charts.

    Args:
        results_dir: The fetched runs.
        out: The directory REPORT.md goes in; charts go in ``out/report/charts``.

    Returns:
        Path: REPORT.md's path.

    Raises:
        SystemExit: If there are no bundles.
    """
    bundles = load_bundles(results_dir)
    if not bundles:
        raise SystemExit(
            f"no report bundles in {results_dir}: fetch a merged run first"
        )
    chart_dir = out / CHARTS
    lines = [
        "# Real-world benchmark",
        "",
        "Metalogs fit to every location-month of real datasets, with the library's OLS-first, Feasible-fallback "
        "grid at 3, 5, 7, 9 and 12 terms, on Runpod GPUs. Generated by `benchmarks/real_world/report/render.py` "
        "from each run's fetched results; don't edit it by hand.",
        "",
    ]
    lines += _summary(bundles)
    lines += _setup(bundles)
    for bundle in bundles.values():
        charts = {}
        for key, draw in (
            ("coverage", chart_coverage),
            ("sample_cdf", chart_sample_cdf),
            ("sample_pdf", chart_sample_pdf),
            ("drift", chart_drift),
        ):
            if key != "coverage" and not (
                bundle.get("sample") and "fit" in bundle["sample"]
            ):
                continue
            for theme in THEMES:
                charts[key] = draw(bundle, chart_dir, theme)
        lines += _dataset(bundle, charts)
    lines += _comparison(bundles)
    lines += _caveats(bundles)
    path = out / "REPORT.md"
    path.write_text("\n".join(lines).rstrip() + "\n")
    return path


def main(argv: list[str] | None = None) -> int:
    """Render the report; see the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("results_dir", nargs="?", default=str(PACKAGE / "results"))
    parser.add_argument("--out", default=str(PACKAGE))
    args = parser.parse_args(argv)
    print(render(Path(args.results_dir), Path(args.out)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
