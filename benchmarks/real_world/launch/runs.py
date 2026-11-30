"""Runpod, from the laptop: the fits volume, worker pods, their status, and the merge.

Every command that creates or changes something is a dry run unless ``--run``. The
API key comes from RUNPOD_API_KEY and is never printed; neither are the pods'
tokens, which are the secret paths their results are served under.

Records kept on the laptop, under ~/.cache/metalog_jax/real_world/:

- ``fits.json``: the fits volume's ID, data center and size.
- ``bench-runs/<run>.json``: a run's pods, tokens, GPU types and deadline.

Results land in ``benchmarks/real_world/results/<run>/``.
"""

import json
import os
import secrets
import time
from pathlib import Path

from benchmarks.gpu.common import GPU_TYPES, utc_now
from benchmarks.gpu.launch import (
    RunpodClient,
    RunpodError,
    check_image,
    cuda_runtime,
    fetch,
    proxy_url,
)

from .. import plan as plans

CACHE = Path.home() / ".cache" / "metalog_jax" / "real_world"
VOLUME_RECORD = CACHE / "fits.json"
RUNS = CACHE / "bench-runs"
RESULTS = Path(__file__).resolve().parents[1] / "results"
POD_PREFIX = "metalog-realworld-"
FITS_VOLUME_NAME = "metalog-fits"
PORT = 8000
WORKER_DISK_GB = 40
MERGE_DISK_GB = 20
MERGE_VCPUS, MERGE_RAM_GB = 4, 16
RANK = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}
PREFERRED_REGION = "NORTH_AMERICA"
# Words in Runpod's refusal when it has no capacity for a pod right now
NO_CAPACITY = (
    "no longer any instances",
    "not available",
    "no instances",
    "insufficient",
    "capacity",
    "unavailable",
)
# Files a finished merge pod serves
MERGE_FILES = ("status.json", "results.jsonl", "merge.json", "manifest.json")


def _listed(response, *keys: str) -> list[dict]:
    if isinstance(response, list):
        return response
    for key in keys:
        if isinstance(response, dict) and isinstance(response.get(key), list):
            return response[key]
    return []


def load_volume() -> dict | None:
    """The fits volume's record, if one has been created."""
    return json.loads(VOLUME_RECORD.read_text()) if VOLUME_RECORD.is_file() else None


def _save(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1))


def pick_data_center(client: RunpodClient, gpus: list[str]) -> str:
    """The data center with STANDARD network volumes where the wanted GPUs are most available.

    Args:
        client: A Runpod client.
        gpus: GPU slugs, such as ``h200-sxm``.

    Returns:
        str: The data center's ID; North America first, then by summed availability.

    Raises:
        SystemExit: If no data center with network volumes has any of the GPUs.
    """
    wanted = {GPU_TYPES[g] for g in gpus}
    centers = _listed(
        client.request(
            "GET", "/catalog/datacenters", query={"include": "GPU_AVAILABILITY"}
        ),
        "dataCenters",
    )
    scored = []
    for center in centers:
        if "STANDARD" not in (center.get("networkVolumeTypes") or []):
            continue
        score = sum(
            RANK.get(g.get("availability"), 0)
            for g in center.get("gpuAvailability") or []
            if (g.get("id") or g.get("gpuTypeId")) in wanted
        )
        if score:
            scored.append(
                (center.get("region") == PREFERRED_REGION, score, center["id"])
            )
    if not scored:
        raise SystemExit(
            f"no data center with network volumes has {', '.join(gpus)} available now"
        )
    return max(scored)[2]


def volume_body(size_gb: int, data_center: str) -> dict:
    """The POST /network-volumes body for the fits volume."""
    return {
        "name": FITS_VOLUME_NAME,
        "size": size_gb,
        "dataCenter": data_center,
        "type": "STANDARD",
    }


def estimate(
    plan: plans.Plan, dataset: str, pods: int, prices: dict[str, float]
) -> dict[str, dict]:
    """Each GPU type's estimated wall time and cost for a dataset on ``pods`` pods.

    Args:
        plan: The run's plan, with its ``estimates``.
        dataset: The dataset.
        pods: How many pods share it.
        prices: Each GPU slug's price per hour.

    Returns:
        dict: Per GPU slug, ``hours`` (wall, per pod) and ``usd`` (all pods).
    """
    groups = plan.estimates.get("groups", {}).get(dataset, 0)
    overhead_h = plan.estimates.get("pod_overhead_s", 0) / 3600
    out = {}
    for slug, us in plan.estimates["us_per_group"].items():
        if slug not in prices:
            continue
        hours = groups * us * 1e-6 / 3600 / pods + overhead_h
        out[slug] = {"hours": hours, "usd": hours * prices[slug] * pods}
    return out


def prices(client: RunpodClient) -> dict[str, float]:
    """Secure Cloud prices per hour, by GPU slug (network volumes need Secure Cloud)."""
    by_id = {g.get("id"): g for g in client.gpu_catalog("SECURE", None)}
    return {
        slug: float((by_id.get(gid) or {}).get("price", {}).get("secure") or 0)
        for slug, gid in GPU_TYPES.items()
        if (by_id.get(gid) or {}).get("price", {}).get("secure")
    }


def worker_body(
    *,
    run: str,
    dataset: str,
    pod: int,
    pods: int,
    gpu: str,
    image: str,
    plan: plans.Plan,
    deadline: float,
    token: str,
    data_center: str,
    fits_volume: str,
    data_volume: str,
) -> dict:
    """The POST /pods body for one worker."""
    return {
        "name": f"{POD_PREFIX}{run}-{pod}".lower(),
        "image": image,
        "gpu": {"id": GPU_TYPES[gpu], "count": 1, "minCudaVersion": cuda_runtime()},
        "cloud": "SECURE",
        "dataCenterIds": [data_center],
        "disk": WORKER_DISK_GB,
        "ports": [f"{PORT}/http"],
        "mounts": {
            "global": [{"volumeId": data_volume, "path": "/data"}],
            "network": [{"volumeId": fits_volume, "path": "/fits"}],
        },
        "env": {
            "BENCH_ROLE": "worker",
            "BENCH_RUN_ID": run,
            "BENCH_DATASET": dataset,
            "BENCH_POD": str(pod),
            "BENCH_PODS": str(pods),
            "BENCH_PLAN_JSON": plan.canonical(),
            "BENCH_DEADLINE": str(int(deadline)),
            "BENCH_TOKEN": token,
            "BENCH_IMAGE": image,
            "BENCH_GPU": gpu,
            "BENCH_DATA": "/data",
            "BENCH_FITS": "/fits",
            "BENCH_RESULTS": "/results",
        },
    }


def merge_body(
    *,
    run: str,
    dataset: str,
    image: str,
    plan: plans.Plan,
    deadline: float,
    token: str,
    data_center: str,
    fits_volume: str,
    data_volume: str,
    cpu: dict,
) -> dict:
    """The POST /pods body for the merge: a CPU pod with both volumes."""
    body = worker_body(
        run=run,
        dataset=dataset,
        pod=0,
        pods=1,
        gpu=next(iter(GPU_TYPES)),
        image=image,
        plan=plan,
        deadline=deadline,
        token=token,
        data_center=data_center,
        fits_volume=fits_volume,
        data_volume=data_volume,
    )
    body.pop("gpu")
    body["cpu"] = cpu
    body["name"] = f"{POD_PREFIX}{run}-merge".lower()
    body["disk"] = MERGE_DISK_GB
    body["env"] |= {"BENCH_ROLE": "merge", "BENCH_GPU": "cpu", "JAX_PLATFORMS": "cpu"}
    return body


def shown(body: dict) -> dict:
    """A pod body without its secrets, for printing: no token, the plan by digest."""
    env = dict(body.get("env", {}))
    if "BENCH_TOKEN" in env:
        env["BENCH_TOKEN"] = "<secret>"
    if "BENCH_PLAN_JSON" in env:
        env["BENCH_PLAN_JSON"] = f"<plan, {len(env['BENCH_PLAN_JSON'])} characters>"
    return {**body, "env": env}


def create(
    client: RunpodClient, bodies: list[dict], wait_minutes: float, sleep=time.sleep
) -> dict:
    """Create the first pod Runpod has capacity for, trying the bodies in order.

    Each body is the same pod on a different GPU type, most preferred first. While
    none has capacity, it tries again each minute for up to ``wait_minutes``.

    Args:
        client: A Runpod client.
        bodies: The pod, once per acceptable GPU type.
        wait_minutes: How long to keep trying.
        sleep: How to wait (for tests).

    Returns:
        dict: The created pod's record, with ``body`` set to the body that was used.

    Raises:
        RunpodError: For a refusal that isn't about capacity, or once the wait is over.
    """
    waited = 0.0
    while True:
        last = None
        for body in bodies:
            try:
                return {**client.create_pod(body), "body": body}
            except RunpodError as error:
                if not any(word in str(error).lower() for word in NO_CAPACITY):
                    raise
                last = error
        if waited + 60 > wait_minutes * 60:
            raise last
        print(
            f"no capacity for any of the GPU types yet ({str(last)[:100]}); trying again in a minute",
            flush=True,
        )
        sleep(60)
        waited += 60


def cheapest_cpu(client: RunpodClient, data_center: str) -> dict:
    """The cheapest CPU flavor in a data center with MERGE_VCPUS and MERGE_RAM_GB.

    Raises:
        SystemExit: If none is available there.
    """
    query = {"include": "AVAILABILITY", "product": "POD", "vcpuCount": MERGE_VCPUS}
    choices = []
    for cpu in _listed(client.request("GET", "/catalog/cpus", query=query), "cpus"):
        here = [d for d in cpu.get("dataCenters", []) if d.get("id") == data_center]
        available = here and here[0].get("availability") not in (None, "NONE")
        per_vcpu = (cpu.get("price") or {}).get("securePerVcpu")
        if (
            available
            and per_vcpu
            and float(cpu.get("ramGbPerVcpu") or 0) * MERGE_VCPUS >= MERGE_RAM_GB
        ):
            choices.append((float(per_vcpu) * MERGE_VCPUS, cpu["id"]))
    if not choices:
        raise SystemExit(
            f"no {MERGE_VCPUS}-vCPU, {MERGE_RAM_GB} GB CPU pod is available in {data_center} now"
        )
    return {"id": min(choices)[1], "vcpuCount": MERGE_VCPUS}


def run_record(run: str) -> dict:
    """A run's record from the laptop's cache.

    Raises:
        SystemExit: If there's no such run.
    """
    path = RUNS / f"{run}.json"
    if not path.is_file():
        known = ", ".join(sorted(p.stem for p in RUNS.glob("*.json"))) or "none"
        raise SystemExit(f"no run {run!r} was started here; runs: {known}")
    return json.loads(path.read_text())


def save_run(record: dict) -> None:
    """Save a run's record."""
    _save(RUNS / f"{record['run']}.json", record)


def pod_status(pod: dict, timeout: float = 30) -> dict | None:
    """A pod's status.json, through Runpod's proxy, or None if it isn't serving yet."""
    try:
        return json.loads(
            fetch(
                f"{proxy_url(pod['pod_id'])}/{pod['token']}/status.json",
                timeout=timeout,
            )
        )
    except (OSError, ValueError):
        return None


def download(pod: dict, names: tuple[str, ...], out: Path) -> list[str]:
    """Download a pod's served files into ``out``; the names that were there."""
    out.mkdir(parents=True, exist_ok=True)
    got = []
    for name in names:
        try:
            (out / name).write_bytes(
                fetch(f"{proxy_url(pod['pod_id'])}/{pod['token']}/{name}")
            )
            got.append(name)
        except OSError:
            continue
    return got


def acknowledge(pod: dict) -> None:
    """Tell a pod its results are in, so it may stop serving."""
    try:
        fetch(f"{proxy_url(pod['pod_id'])}/{pod['token']}/ack", timeout=30)
    except OSError:
        pass


def charges(client: RunpodClient, pods: list[dict]) -> dict[str, float]:
    """Each pod's charges so far, in dollars, from Runpod's billing records."""
    out = {}
    for pod in pods:
        try:
            records = client.pod_billing(pod["pod_id"], pod["created"], utc_now())
        except RunpodError:
            continue
        rows = _listed(records, "billing", "data", "records")
        out[pod["pod_id"]] = sum(
            float(r.get("amount") or r.get("cost") or 0) for r in rows
        )
    return out


def new_run_id(dataset: str) -> str:
    """A run ID: the dataset and the UTC time."""
    return f"{dataset}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"


def new_token() -> str:
    """A pod's secret results path."""
    return secrets.token_urlsafe(24)


def data_volume(explicit: str | None) -> str:
    """The transformed volume's ID: ``--data-volume``, or REAL_WORLD_DATA_VOLUME.

    Raises:
        SystemExit: If neither is set.
    """
    volume = explicit or os.environ.get("REAL_WORLD_DATA_VOLUME")
    if not volume:
        raise SystemExit(
            "pass --data-volume, or set REAL_WORLD_DATA_VOLUME, to the transformed volume's ID"
        )
    return volume


def check(image: str) -> None:
    """The image must be pinned by digest (see benchmarks/gpu/launch.check_image).

    Raises:
        SystemExit: If it isn't.
    """
    try:
        check_image(image)
    except ValueError as error:
        raise SystemExit(str(error)) from None
