"""Print the README's benchmark tables, in Markdown, from run results.

Usage: uv run python benchmarks/report/tables.py RESULTS_DIR [RESULTS_DIR ...]

Each RESULTS_DIR is a pod's (or a local run's) directory from benchmarks/gpu/run.py,
such as ``benchmarks/gpu/results/<run id>/h100-sxm``. A ``launcher.json`` beside it
gives the pod's billed hourly price. Prints, per device, the tables the README has
for the M3 (by batch size and by term count) and a table of each copula operation's
time; then the tables across devices. A table prints only when a run has records of
its phases, so a run of the copula phase alone prints the copula table alone.
"""

import json
import sys
from pathlib import Path

GIB = 2**30
MISSING = "\N{EN DASH}"  # a table cell without a result
# The copula phase's families and operations, as the copula table lists them
COPULA_FAMILIES = {"empirical_beta": "Empirical beta", "student_t": "Student-t"}
COPULA_OPERATIONS = (
    "fit",
    "fit_batched",
    "rvs",
    "logpdf",
    "cdf",
    "condition",
    "conditional_rvs",
    "conditional_ppf",
)


def load(directory: Path) -> dict:
    """A run's manifest, records and hourly price."""
    manifest = json.loads((directory / "manifest.json").read_text())
    records = [
        json.loads(line)
        for line in (directory / "results.jsonl").read_text().splitlines()
    ]
    price = None
    launcher = directory.parent / "launcher.json"
    if launcher.exists():
        for pod in json.loads(launcher.read_text())["pods"]:
            if pod["gpu"] == manifest.get("gpu_type"):
                price = (pod.get("pod") or {}).get("cost") or pod.get("list_price")
    gpus = manifest.get("gpu", {}).get("gpus")
    name = gpus[0]["name"] if gpus else f"{manifest['host']['cpu_model']} (CPU)"
    return {"name": name, "on_gpu": bool(gpus), "records": records, "price": price}


def seconds(s: float) -> str:
    """A duration with sensible precision."""
    return f"{s:.2f} s" if s < 10 else f"{s:.1f} s" if s < 100 else f"{s:.0f} s"


def per_dataset(ms: float) -> str:
    """A time per dataset in ms or µs."""
    return f"{ms:.2f} ms" if ms >= 0.1 else f"{1e3 * ms:.1f} µs"


def short(s: float) -> str:
    """A duration of any length: under a second, in ms or µs as seconds() rounds."""
    if s >= 1:
        return seconds(s)
    v, unit = (1e3 * s, "ms") if s >= 1e-3 else (1e6 * s, "µs")
    return (
        f"{v:.2f} {unit}"
        if v < 10
        else f"{v:.1f} {unit}"
        if v < 100
        else f"{v:.0f} {unit}"
    )


def memory(record: dict, on_gpu: bool) -> str:
    """A record's peak memory, the device's on a GPU and the host's on a CPU."""
    value = record.get("peak_gpu_bytes" if on_gpu else "host_peak_bytes")
    return MISSING if value is None else f"{value / GIB:.2f} GB"


def has_phase(records: list[dict], *phases: str) -> bool:
    """Whether any record, whatever its status, is from one of the phases."""
    return any(r.get("phase") in phases for r in records)


def ok(records: list[dict], **match) -> list[dict]:
    """The successful records matching every key."""
    return [
        r
        for r in records
        if r["status"] == "ok" and all(r.get(k) == v for k, v in match.items())
    ]


def batch_table(run: dict) -> str:
    """Datasets, time, time per dataset and peak memory: single batches, then chunked.

    Empty without a batches or chunked phase.
    """
    if not has_phase(run["records"], "batches", "chunked"):
        return ""
    rows = [
        "| Datasets (10 terms) | Time | Per dataset | Peak memory |",
        "|---|---|---|---|",
    ]
    for r in sorted(
        ok(run["records"], phase="batches", mode="feasible"), key=lambda r: r["N"]
    ):
        rows.append(
            f"| {r['N']:,} | {seconds(r['steady_s'])} | {per_dataset(r['per_dataset_ms'])} "
            f"| {memory(r, run['on_gpu'])} |"
        )
    for r in ok(run["records"], mode="feasible_chunked"):
        rows.append(
            f"| {r['N']:,} ({r['N'] // r['chunk']} chunks of {r['chunk']:,}) "
            f"| {seconds(r['fit_s_excl_compile'])} | {per_dataset(r['per_dataset_ms'])} "
            f"| {memory(r, run['on_gpu'])} |"
        )
    skipped = [
        r for r in run["records"] if r.get("phase") == "batches" and r["status"] != "ok"
    ]
    note = "".join(
        f"\n\n{r['N']:,} datasets ({r.get('method')}): {r['status']}" for r in skipped
    )
    return "\n".join(rows) + note


def terms_table(run: dict) -> str:
    """Time per dataset at each term count, and for one grid over all of them.

    Empty without a terms phase.
    """
    if not has_phase(run["records"], "terms"):
        return ""
    fits = sorted(
        ok(run["records"], phase="terms", mode="feasible"), key=lambda r: r["K"]
    )
    if not fits:
        return "(no term-count results)"
    n = fits[0]["N"]
    header = "| Terms | " + " | ".join(str(r["K"]) for r in fits) + " |"
    rule = "|---|" + "---|" * len(fits)
    row = (
        "| Per dataset | "
        + " | ".join(per_dataset(r["per_dataset_ms"]) for r in fits)
        + " |"
    )
    lines = [f"At {n:,} datasets:", "", header, rule, row]
    for r in ok(run["records"], phase="terms", mode="feasible_terms"):
        lines += [
            "",
            f"All {len(r['num_terms'])} term counts in one grid: {per_dataset(r['per_dataset_ms'])} per dataset.",
        ]
    return "\n".join(lines)


def copula_cell(record: dict | None) -> str:
    """A measurement's steady time, its status if it didn't succeed, or MISSING."""
    if record is None:
        return MISSING
    return short(record["steady_s"]) if record["status"] == "ok" else record["status"]


def copula_row(line: list[dict], rows: list[int], d: int, on_gpu: bool) -> str:
    """One family's operation: its steady time at each rows count, at d variables.

    MISSING marks a size the line stopped before. The first run and the peak memory
    are the most rows'.
    """
    at_d = {r["N"]: r for r in line if r["D"] == d}
    largest = at_d.get(rows[-1])
    done = largest if largest and largest["status"] == "ok" else None
    first = line[0]
    cells = [
        COPULA_FAMILIES[first["method"]],
        f"`{first['operation']}`",
        str(first["B"]),
        f"{first['points']:,}" if first.get("points") else MISSING,
    ]
    cells += [copula_cell(at_d.get(n)) for n in rows]
    cells.append(short(done["first_s"]) if done else MISSING)
    cells.append(memory(done, on_gpu) if done else MISSING)
    return "| " + " | ".join(cells) + " |"


def copula_table(run: dict) -> str:
    """Each copula operation's steady time by rows, at the most variables measured.

    The last rows column at the most variables is the design scale the copula's time
    limits are for: an operation whose cell there has no time wasn't measured at it.
    Below the table, each measurement that didn't succeed. Empty without a copula
    phase.
    """
    records = [r for r in run["records"] if r.get("phase") == "copula"]
    if not records:
        return ""
    rows = sorted({r["N"] for r in records})
    d = max(r["D"] for r in records)
    header = ["Family", "Operation", "B", "Points"]
    header += [f"{n:,} rows" for n in rows] + ["First run", "Peak memory"]
    lines = [
        f"Copula, at {d} variables. Steady time (the fastest timed run after the "
        f"first, which compiles); first run and peak memory at {rows[-1]:,} rows. "
        "B is the datasets in one fit.",
        "",
        "| " + " | ".join(header) + " |",
        "|---|" + "---|" * (len(header) - 1),
    ]
    for method in COPULA_FAMILIES:
        for operation in COPULA_OPERATIONS:
            line = [
                r
                for r in records
                if r["method"] == method and r["operation"] == operation
            ]
            if line:
                lines.append(copula_row(line, rows, d, run["on_gpu"]))
    note = "".join(
        f"\n\n{COPULA_FAMILIES[r['method']]} `{r['operation']}` at {r['N']:,} rows "
        f"and {r['D']} variables: {r['status']}"
        for r in records
        if r["status"] != "ok"
    )
    return "\n".join(lines) + note


def throughput(records: list[dict], method: str) -> dict | None:
    """The best sustained record of a method: the chunked run, else the best batch."""
    chunked = ok(records, mode=f"{method}_chunked")
    if chunked:
        return chunked[0]
    mode = "feasible" if method == "feasible" else "ols_grid"
    batches = ok(records, phase="batches", mode=mode)
    return min(batches, key=lambda r: r["per_dataset_ms"]) if batches else None


def summary_table(runs: list[dict]) -> str:
    """Fits per hour, the largest batch, and the cost per million fits, by device.

    Lists the devices with a batches or chunked phase; empty if none has one.
    """
    runs = [r for r in runs if has_phase(r["records"], "batches", "chunked")]
    if not runs:
        return ""
    rows = [
        "| Device | Feasible fits per hour | OLS fits per hour | Largest Feasible batch | Cost per million Feasible fits |",
        "|---|---|---|---|---|",
    ]
    for run in runs:
        cells = [run["name"]]
        for method in ("feasible", "ols"):
            best = throughput(run["records"], method)
            cells.append(
                f"{3.6e6 / best['per_dataset_ms'] / 1e6:,.1f} million"
                if best
                else MISSING
            )
        largest = ok(run["records"], phase="batches", mode="feasible")
        cells.append(f"{max(r['N'] for r in largest):,}" if largest else MISSING)
        best = throughput(run["records"], "feasible")
        if best and run["price"]:
            cells.append(f"${run['price'] * best['per_dataset_ms'] * 1e6 / 3.6e6:.2f}")
        else:
            cells.append(MISSING)
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def sampling_table(runs: list[dict]) -> str:
    """Millions of points per second at each kind's largest successful size.

    Lists the devices with a sampling phase; empty if none has one.
    """
    runs = [r for r in runs if has_phase(r["records"], "sampling")]
    if not runs:
        return ""
    kinds = ("ppf_jit", "rvs_jax", "rvs_hdr", "cdf", "pdf_cdf")
    names = ("Jitted ppf(u)", "rvs, jax.random", "rvs, HDR", "cdf", "pdf(cdf(x))")
    rows = ["| Device | " + " | ".join(names) + " |", "|---|" + "---|" * len(kinds)]
    for run in runs:
        cells = [run["name"]]
        for kind in kinds:
            done = ok(run["records"], kind="sampling", mode=kind)
            best = max(done, key=lambda r: r["N"]) if done else None
            cells.append(
                f"{best['points_per_s'] / 1e6:,.1f}M/s at {best['N']:.0e}"
                if best
                else MISSING
            )
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def main(argv: list[str]) -> int:
    """Print every table that has records, each device's then those across devices."""
    runs = [load(Path(a)) for a in argv[1:]]
    sections = []
    for run in runs:
        tables = (batch_table(run), terms_table(run), copula_table(run))
        sections += [f"## {run['name']}", *(t for t in tables if t)]
    across = [t for t in (summary_table(runs), sampling_table(runs)) if t]
    if across:
        sections += ["## Across devices", *across]
    print("\n\n".join(sections))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
