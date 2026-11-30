"""The pod entrypoint: a worker that fits units, or the merge.

Usage (settings come from the environment; see run/worker.py's Config)::

    python -m benchmarks.real_world            # BENCH_ROLE, or "worker"
    python -m benchmarks.real_world worker
    python -m benchmarks.real_world merge      # BENCH_REPLACE=1 replaces a database

With BENCH_TOKEN set, the pod serves its results directory (status.json, and after
the merge results.jsonl, merge.json and the report bundle) through
benchmarks/gpu/serve.py, and keeps serving after it finishes, until the launcher
acknowledges or the deadline passes. Without it (a local or Docker run), it exits
when done.
"""

import json
import os
import sys
import time

import jax

from benchmarks.gpu import environment
from benchmarks.gpu.serve import ResultsServer

from .run import merge, worker

# How often a finished pod checks for the launcher's acknowledgement
ACK_POLL_S = 30
# Exit codes
INCOMPLETE, STOPPED = 3, 4


def _manifest(config: worker.Config, role: str) -> None:
    config.results.mkdir(parents=True, exist_ok=True)
    manifest = environment.capture(config.results, config.plan.raw, config.plan.sha256)
    manifest |= {
        "role": role,
        "run": config.run,
        "dataset": config.dataset,
        "pod": config.pod,
        "pods": config.pods,
    }
    (config.results / "manifest.json").write_text(
        json.dumps(manifest, indent=1, default=str)
    )


def _serve_until_acknowledged(server: ResultsServer, deadline: float | None) -> None:
    while not server.acknowledged.wait(ACK_POLL_S):
        if deadline is not None and time.time() > deadline:
            return


def main(argv: list[str] | None = None) -> int:
    """Run the role named on the command line or in BENCH_ROLE."""
    args = sys.argv[1:] if argv is None else argv
    role = args[0] if args else os.environ.get("BENCH_ROLE", "worker")
    if role not in ("worker", "merge"):
        print(f"unknown role {role!r}: expected worker or merge", file=sys.stderr)
        return 2
    config = worker.Config.from_environment()
    # Pods share one compilation cache on the fits volume, so a later pod (or a
    # restarted one) reuses the first one's compilations. Set here, not in the
    # worker, so that tests calling the worker leave JAX's settings alone.
    jax.config.update("jax_compilation_cache_dir", str(config.fits / "jax-cache"))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    _manifest(config, role)
    token = os.environ.get("BENCH_TOKEN")
    server = (
        ResultsServer(
            config.results, token, int(os.environ.get("BENCH_PORT", "8000"))
        ).start()
        if token
        else None
    )
    code = 0
    try:
        if role == "worker":
            status = worker.run(config)
            print(json.dumps(status), flush=True)
            code = STOPPED if status["state"] == "stopped" else 0
        else:
            try:
                summary = merge.merge(
                    config, replace=os.environ.get("BENCH_REPLACE") == "1"
                )
                worker.write_status(config, {"state": "merged", **summary})
                print(json.dumps(summary), flush=True)
            except merge.Incomplete as error:
                worker.write_status(
                    config, {"state": "incomplete", "reason": str(error)}
                )
                print(f"merge: {error}", file=sys.stderr, flush=True)
                code = INCOMPLETE
        if server is not None:
            _serve_until_acknowledged(server, config.deadline)
    finally:
        if server is not None:
            server.stop()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
