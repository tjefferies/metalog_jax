"""Run the real-world benchmark on Runpod, one dataset at a time.

Usage (RUNPOD_API_KEY in the environment; every command is a dry run without --run)::

    python -m benchmarks.real_world.launch volume create [--size 10] [--gpus ...] [--data-center DC] [--run]
    python -m benchmarks.real_world.launch volume show
    python -m benchmarks.real_world.launch volume grow --size 60 [--run]
    python -m benchmarks.real_world.launch run --dataset epa --pods 2 --image IMAGE@sha256:...
        [--gpus h200-sxm,h100-sxm,a100-sxm] [--hours 4] [--wait 60] [--data-volume ID] [--run-id ID] [--run]
    python -m benchmarks.real_world.launch status RUN [--terminate-finished]
    python -m benchmarks.real_world.launch merge RUN [--replace] [--run]
    python -m benchmarks.real_world.launch fetch RUN
    python -m benchmarks.real_world.launch cleanup [--run]

``run`` starts the workers and returns; ``status`` follows them. Once every unit is
done, ``merge`` starts a CPU pod that builds the database, and ``fetch`` downloads
its results and the run's charges into benchmarks/real_world/results/<run>/, then
terminates it. Rerunning ``run`` with the same ``--run-id`` does only the units that
aren't done.
"""

import argparse
import json
import sys
import time

from benchmarks.gpu.common import GPU_TYPES, utc_now
from benchmarks.gpu.launch import _client

from .. import plan as plans
from . import runs

FINISHED = ("done", "deadline", "stopped", "merged", "incomplete")


def _gpus(text: str) -> list[str]:
    gpus = [g.strip() for g in text.split(",") if g.strip()]
    unknown = [g for g in gpus if g not in GPU_TYPES]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown GPU {', '.join(unknown)}; choose from {', '.join(GPU_TYPES)}"
        )
    return gpus


def cmd_volume(args, client) -> int:
    """Create, show or grow the fits volume."""
    record = runs.load_volume()
    if args.action == "show":
        if not record:
            print("no fits volume yet: run `volume create --run`")
            return 1
        print(
            json.dumps(
                client.request("GET", f"/network-volumes/{record['id']}"), indent=1
            )
        )
        return 0
    if args.action == "create":
        if record:
            print(
                f"a fits volume is already recorded: {record['id']} in {record['dataCenter']}"
            )
            return 0
        data_center = args.data_center or runs.pick_data_center(client, args.gpus)
        body = runs.volume_body(args.size, data_center)
        print(f"{'creating' if args.run else 'would create'} {json.dumps(body)}")
        if not args.run:
            return 0
        volume = client.request("POST", "/network-volumes", body=body)
        runs._save(
            runs.VOLUME_RECORD,
            {"id": volume["id"], "dataCenter": data_center, "size": args.size},
        )
        print(f"created {volume['id']} in {data_center}")
        return 0
    if not record:
        print("no fits volume yet: run `volume create --run`")
        return 1
    if args.size <= record["size"]:
        raise SystemExit(f"a network volume can only grow: it's {record['size']} GB")
    print(
        f"{'growing' if args.run else 'would grow'} {record['id']} from {record['size']} to {args.size} GB"
    )
    if args.run:
        client.request(
            "PATCH", f"/network-volumes/{record['id']}", body={"size": args.size}
        )
        runs._save(runs.VOLUME_RECORD, {**record, "size": args.size})
    return 0


def cmd_run(args, client) -> int:
    """Start (or resume) a dataset's workers."""
    plan = plans.load(args.plan)
    if args.dataset not in plan.datasets:
        raise SystemExit(f"the plan has no dataset {args.dataset!r}")
    runs.check(args.image)
    volume = runs.load_volume()
    if not volume:
        raise SystemExit("no fits volume yet: run `volume create --run` first")
    data_volume = runs.data_volume(args.data_volume)
    run = args.run_id or runs.new_run_id(args.dataset)
    price = runs.prices(client)
    print(
        f"run {run}: {args.dataset} on {args.pods} pod(s) in {volume['dataCenter']}, GPUs {', '.join(args.gpus)}"
    )
    for slug, e in runs.estimate(plan, args.dataset, args.pods, price).items():
        if slug in args.gpus:
            print(
                f"  {slug}: about {e['hours'] * 60:.0f} min per pod, ${e['usd']:.2f} for all pods "
                f"(${price[slug]:.2f}/h each)"
            )
    deadline = time.time() + args.hours * 3600
    pods = []
    for k in range(args.pods):
        token = runs.new_token()
        bodies = [
            runs.worker_body(
                run=run,
                dataset=args.dataset,
                pod=k,
                pods=args.pods,
                gpu=g,
                image=args.image,
                plan=plan,
                deadline=deadline,
                token=token,
                data_center=volume["dataCenter"],
                fits_volume=volume["id"],
                data_volume=data_volume,
            )
            for g in args.gpus
        ]
        if not args.run:
            if k == 0:
                print(json.dumps(runs.shown(bodies[0]), indent=1))
            continue
        created = runs.create(client, bodies, args.wait)
        gpu = created["body"]["env"]["BENCH_GPU"]
        pods.append(
            {
                "pod": k,
                "pod_id": created["id"],
                "gpu": gpu,
                "token": token,
                "created": utc_now(),
            }
        )
        print(f"  pod {k}: {created['id']} on {gpu}")
    if not args.run:
        print("dry run: pass --run to create the pods")
        return 0
    runs.save_run(
        {
            "run": run,
            "dataset": args.dataset,
            "pods": pods,
            "deadline": deadline,
            "image": args.image,
            "plan_sha256": plan.sha256,
            "volume": volume,
            "data_volume": data_volume,
            "created": utc_now(),
        }
    )
    print(f"follow it: python -m benchmarks.real_world.launch status {run}")
    return 0


def cmd_status(args, client) -> int:
    """Each pod's state and progress; optionally terminate finished pods."""
    record = runs.run_record(args.run)
    every = record["pods"] + ([record["merge"]] if record.get("merge") else [])
    saved = record.setdefault("last_status", {})
    for pod in every:
        live = runs.pod_status(pod)
        if live:
            saved[pod["pod_id"]] = live
        status = live or saved.get(pod["pod_id"], {})
        state = status.get("state", "not serving yet") + (
            "" if live or not status else " (last seen)"
        )
        line = (
            f"  {pod.get('pod', 'merge')}: {pod['pod_id']} {pod['gpu']:<9} {state:<16}"
        )
        if "assigned" in status:
            line += f" {status.get('done_here', 0)}/{status['assigned']} units here"
        if "done_total" in status:
            line += f", {status['done_total']}/{status['units_total']} in all"
        if status.get("groups_per_s"):
            line += f", {status['groups_per_s']:,.0f} groups/s"
        print(line)
        if (
            args.terminate_finished
            and state in FINISHED
            and pod.get("pod", "merge") != "merge"
        ):
            runs.acknowledge(pod)
            client.delete_pod(pod["pod_id"])
            print(f"    terminated {pod['pod_id']}")
    runs.save_run(record)
    return 0


def cmd_merge(args, client) -> int:
    """Start the merge pod for a run whose units are all done."""
    record = runs.run_record(args.run)
    plan = plans.load(args.plan)
    token = runs.new_token()
    cpu = runs.cheapest_cpu(client, record["volume"]["dataCenter"])
    body = runs.merge_body(
        run=record["run"],
        dataset=record["dataset"],
        image=record["image"],
        plan=plan,
        deadline=time.time() + args.hours * 3600,
        token=token,
        data_center=record["volume"]["dataCenter"],
        fits_volume=record["volume"]["id"],
        data_volume=record["data_volume"],
        cpu=cpu,
    )
    if args.replace:
        body["env"]["BENCH_REPLACE"] = "1"
    if not args.run:
        print(json.dumps(runs.shown(body), indent=1))
        print("dry run: pass --run to create the merge pod")
        return 0
    created = runs.create(client, [body], args.wait)
    record["merge"] = {
        "pod_id": created["id"],
        "gpu": "cpu",
        "token": token,
        "created": utc_now(),
    }
    runs.save_run(record)
    print(
        f"merge pod {created['id']}; then: python -m benchmarks.real_world.launch fetch {record['run']}"
    )
    return 0


def cmd_fetch(args, client) -> int:
    """Download the merge's results and the run's charges, then end the merge pod."""
    record = runs.run_record(args.run)
    merge = record.get("merge")
    if not merge:
        raise SystemExit("no merge pod for this run: run `merge RUN --run` first")
    status = runs.pod_status(merge) or {}
    if status.get("state") not in ("merged", "incomplete"):
        print(f"the merge isn't finished: {status.get('state', 'not serving yet')}")
        return 1
    out = runs.RESULTS / record["run"]
    got = runs.download(
        merge, (*runs.MERGE_FILES, f"report-{record['dataset']}.json"), out
    )
    costs = runs.charges(client, record["pods"] + [merge])
    launcher = {k: v for k, v in record.items() if k not in ("pods", "merge")}
    launcher["pods"] = [
        {k: v for k, v in p.items() if k != "token"} for p in record["pods"] + [merge]
    ]
    launcher["charges_usd"] = costs
    launcher["fetched"] = utc_now()
    (out / "launcher.json").write_text(json.dumps(launcher, indent=1))
    runs.acknowledge(merge)
    client.delete_pod(merge["pod_id"])
    print(
        f"downloaded {', '.join(got)} to {out}; charges ${sum(costs.values()):.2f}; terminated the merge pod"
    )
    return 0 if status.get("state") == "merged" else 1


def cmd_cleanup(args, client) -> int:
    """List, or terminate, every pod this benchmark started."""
    pods = [
        p
        for p in client.list_pods()
        if str(p.get("name", "")).startswith(runs.POD_PREFIX)
    ]
    for pod in pods:
        print(f"  {pod['id']} {pod.get('name')} {pod.get('desiredStatus', '')}")
        if args.run:
            client.delete_pod(pod["id"])
    print(f"{len(pods)} pod(s)" + (" terminated" if args.run and pods else ""))
    return 0


def parser() -> argparse.ArgumentParser:
    """The CLI's parser."""
    p = argparse.ArgumentParser(
        prog="python -m benchmarks.real_world.launch",
        description=__doc__.split("\n")[0],
    )
    sub = p.add_subparsers(dest="command", required=True)
    gpus = "h200-sxm,h100-sxm,a100-sxm"
    v = sub.add_parser("volume", help="the fits network volume")
    v.add_argument("action", choices=("create", "show", "grow"))
    v.add_argument("--size", type=int, default=10, help="its size in GB")
    v.add_argument(
        "--data-center",
        help="where to create it (default: where the GPUs are most available)",
    )
    v.add_argument(
        "--gpus",
        type=_gpus,
        default=_gpus(gpus),
        help=f"GPUs to look for (default {gpus})",
    )
    v.add_argument("--run", action="store_true")
    r = sub.add_parser("run", help="start (or resume) a dataset's workers")
    r.add_argument("--dataset", required=True)
    r.add_argument("--pods", type=int, default=1)
    r.add_argument(
        "--image", required=True, help="the real-world-bench image, by digest"
    )
    r.add_argument(
        "--gpus",
        type=_gpus,
        default=_gpus(gpus),
        help=f"acceptable GPUs, most preferred first ({gpus})",
    )
    r.add_argument("--hours", type=float, default=4.0, help="each pod's time cap")
    r.add_argument(
        "--wait",
        type=float,
        default=0,
        metavar="MINUTES",
        help="keep trying while there's no capacity",
    )
    r.add_argument(
        "--data-volume", help="the transformed volume (default: REAL_WORLD_DATA_VOLUME)"
    )
    r.add_argument("--run-id", help="resume this run instead of starting a new one")
    r.add_argument("--plan", default=str(plans.DEFAULT_PLAN))
    r.add_argument("--run", action="store_true")
    s = sub.add_parser("status", help="a run's pods and progress")
    s.add_argument("run")
    s.add_argument(
        "--terminate-finished",
        action="store_true",
        help="terminate worker pods that have finished",
    )
    m = sub.add_parser("merge", help="build the database once every unit is done")
    m.add_argument("run")
    m.add_argument(
        "--replace", action="store_true", help="replace the dataset's existing database"
    )
    m.add_argument("--hours", type=float, default=2.0)
    m.add_argument("--wait", type=float, default=0, metavar="MINUTES")
    m.add_argument("--plan", default=str(plans.DEFAULT_PLAN))
    m.add_argument("--run", action="store_true")
    f = sub.add_parser(
        "fetch", help="download a merged run's results, then end its merge pod"
    )
    f.add_argument("run")
    c = sub.add_parser("cleanup", help="list or terminate this benchmark's pods")
    c.add_argument("--run", action="store_true")
    return p


COMMANDS = {
    "volume": cmd_volume,
    "run": cmd_run,
    "status": cmd_status,
    "merge": cmd_merge,
    "fetch": cmd_fetch,
    "cleanup": cmd_cleanup,
}


def main(argv: list[str] | None = None, client=None) -> int:
    """Run one command."""
    args = parser().parse_args(argv)
    return COMMANDS[args.command](args, client or _client())


if __name__ == "__main__":
    sys.exit(main())
