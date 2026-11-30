# Copyright: Travis Jefferies 2026
"""Tests for the Runpod launcher, against a fake Runpod client: nothing reaches Runpod."""

import contextlib
import io
import json
import tempfile
from pathlib import Path
from unittest import mock

from absl.testing import absltest

from benchmarks.gpu.common import GPU_TYPES
from benchmarks.gpu.launch import RunpodError
from benchmarks.real_world import plan as plans
from benchmarks.real_world.launch import __main__ as cli
from benchmarks.real_world.launch import runs

IMAGE = "ghcr.io/example/real-world-bench@sha256:" + "0" * 64
PLAN = plans.load()


class FakeClient:
    """Records requests, and answers from canned catalogs."""

    def __init__(self, capacity: set[str] | None = None):
        """Pods can be created only on the GPU IDs in ``capacity`` (all if None)."""
        self.capacity, self.requests, self.created, self.deleted = capacity, [], [], []

    def request(self, method, path, body=None, query=None):
        """Answer the catalog and volume requests the launcher makes."""
        self.requests.append((method, path, body))
        if path == "/catalog/datacenters":
            return {
                "dataCenters": [
                    {
                        "id": "EU-X-1",
                        "region": "EUROPE",
                        "networkVolumeTypes": ["STANDARD"],
                        "gpuAvailability": [
                            {"id": GPU_TYPES["h200-sxm"], "availability": "HIGH"}
                        ],
                    },
                    {
                        "id": "US-A-1",
                        "region": "NORTH_AMERICA",
                        "networkVolumeTypes": ["STANDARD"],
                        "gpuAvailability": [
                            {"id": GPU_TYPES["h100-sxm"], "availability": "LOW"}
                        ],
                    },
                    {
                        "id": "US-B-1",
                        "region": "NORTH_AMERICA",
                        "networkVolumeTypes": [],
                        "gpuAvailability": [
                            {"id": GPU_TYPES["h200-sxm"], "availability": "HIGH"}
                        ],
                    },
                ]
            }
        if path == "/catalog/cpus":
            return {
                "cpus": [
                    {
                        "id": "cpu3c",
                        "ramGbPerVcpu": 2,
                        "price": {"securePerVcpu": 0.02},
                        "dataCenters": [{"id": "US-A-1", "availability": "HIGH"}],
                    },
                    {
                        "id": "cpu3g",
                        "ramGbPerVcpu": 4,
                        "price": {"securePerVcpu": 0.04},
                        "dataCenters": [{"id": "US-A-1", "availability": "HIGH"}],
                    },
                    {
                        "id": "cpu3m",
                        "ramGbPerVcpu": 8,
                        "price": {"securePerVcpu": 0.08},
                        "dataCenters": [{"id": "US-A-1", "availability": "HIGH"}],
                    },
                ]
            }
        if path == "/network-volumes" and method == "POST":
            return {"id": "vol123"}
        return {}

    def gpu_catalog(self, cloud, min_cuda):
        """Secure prices for every GPU type."""
        return [
            {"id": gid, "price": {"secure": 2.0 + i}}
            for i, gid in enumerate(GPU_TYPES.values())
        ]

    def create_pod(self, body):
        """Create a pod, or refuse for lack of capacity."""
        gpu = body.get("gpu", {}).get("id")
        if self.capacity is not None and gpu and gpu not in self.capacity:
            raise RunpodError(
                400,
                "There are no longer any instances available with the requested specifications.",
            )
        self.created.append(body)
        return {"id": f"pod{len(self.created)}"}

    def delete_pod(self, pod_id):
        """Record a termination."""
        self.deleted.append(pod_id)
        return True

    def list_pods(self):
        """Two of this benchmark's pods and one other."""
        return [
            {"id": "a", "name": f"{runs.POD_PREFIX}x-0"},
            {"id": "b", "name": "metalog-bench-y"},
            {"id": "c", "name": f"{runs.POD_PREFIX}x-merge"},
        ]


class LaunchTest(absltest.TestCase):
    """Pod bodies, choices and commands."""

    def setUp(self):
        """Keep the launcher's laptop records in a temporary directory."""
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory()
        cache = Path(self._tmp.name)
        for name, value in (
            ("CACHE", cache),
            ("VOLUME_RECORD", cache / "fits.json"),
            ("RUNS", cache / "runs"),
            ("RESULTS", cache / "results"),
        ):
            patcher = mock.patch.object(runs, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(self._tmp.cleanup)

    def _cli(self, argv, client):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main(argv, client)
        return code, out.getvalue()

    def test_data_center_prefers_north_america_with_volumes(self):
        """Only data centers with network volumes count; North America comes first."""
        client = FakeClient()
        self.assertEqual(
            runs.pick_data_center(client, ["h200-sxm", "h100-sxm"]), "US-A-1"
        )
        self.assertEqual(runs.pick_data_center(client, ["h200-sxm"]), "EU-X-1")
        with self.assertRaises(SystemExit):
            runs.pick_data_center(client, ["a100-sxm"])

    def test_worker_body(self):
        """A worker mounts both volumes, in the volume's data center, with its settings."""
        body = runs.worker_body(
            run="r",
            dataset="epa",
            pod=1,
            pods=2,
            gpu="h100-sxm",
            image=IMAGE,
            plan=PLAN,
            deadline=1e9,
            token="t",
            data_center="US-A-1",
            fits_volume="f",
            data_volume="d",
        )
        self.assertEqual(body["gpu"]["id"], GPU_TYPES["h100-sxm"])
        self.assertEqual(body["dataCenterIds"], ["US-A-1"])
        self.assertEqual(
            body["mounts"],
            {
                "global": [{"volumeId": "d", "path": "/data"}],
                "network": [{"volumeId": "f", "path": "/fits"}],
            },
        )
        self.assertEqual(
            (body["env"]["BENCH_POD"], body["env"]["BENCH_PODS"]), ("1", "2")
        )
        self.assertEqual(
            plans.loads(body["env"]["BENCH_PLAN_JSON"]).sha256, PLAN.sha256
        )
        shown = runs.shown(body)
        self.assertEqual(shown["env"]["BENCH_TOKEN"], "<secret>")
        self.assertNotIn("datasets", shown["env"]["BENCH_PLAN_JSON"])

    def test_merge_body_is_a_cpu_pod(self):
        """The merge has no GPU, runs JAX on the CPU, and mounts both volumes."""
        body = runs.merge_body(
            run="r",
            dataset="epa",
            image=IMAGE,
            plan=PLAN,
            deadline=1e9,
            token="t",
            data_center="US-A-1",
            fits_volume="f",
            data_volume="d",
            cpu=runs.cheapest_cpu(FakeClient(), "US-A-1"),
        )
        self.assertNotIn("gpu", body)
        self.assertEqual(body["cpu"], {"id": "cpu3g", "vcpuCount": runs.MERGE_VCPUS})
        self.assertEqual(
            (body["env"]["BENCH_ROLE"], body["env"]["JAX_PLATFORMS"]), ("merge", "cpu")
        )
        self.assertIn("network", body["mounts"])

    def test_estimate(self):
        """More pods: less wall time, about the same cost plus each pod's start-up."""
        price = {"h200-sxm": 5.29}
        one = runs.estimate(PLAN, "oisst", 1, price)["h200-sxm"]
        eight = runs.estimate(PLAN, "oisst", 8, price)["h200-sxm"]
        overhead = PLAN.estimates["pod_overhead_s"] / 3600
        self.assertAlmostEqual(eight["hours"] - overhead, (one["hours"] - overhead) / 8)
        self.assertAlmostEqual(eight["usd"] - one["usd"], 7 * overhead * 5.29)

    def test_create_falls_back_through_gpu_types(self):
        """With no capacity for one GPU type, the next is tried, then it waits."""
        client = FakeClient(capacity={GPU_TYPES["a100-sxm"]})
        bodies = [
            {"gpu": {"id": GPU_TYPES[g]}} for g in ("h200-sxm", "h100-sxm", "a100-sxm")
        ]
        created = runs.create(client, bodies, wait_minutes=0)
        self.assertEqual(created["body"]["gpu"]["id"], GPU_TYPES["a100-sxm"])
        nothing = FakeClient(capacity=set())
        with self.assertRaisesRegex(RunpodError, "no longer any instances"):
            runs.create(nothing, bodies, wait_minutes=0)
        waits = []
        with self.assertRaises(RunpodError):
            runs.create(nothing, bodies, wait_minutes=1.5, sleep=waits.append)
        self.assertNotEmpty(waits)

    def test_volume_and_run_commands(self):
        """A dry run creates nothing; --run creates the volume, then the pods."""
        client = FakeClient()
        code, out = self._cli(["volume", "create"], client)
        self.assertEqual(code, 0)
        self.assertIn("would create", out)
        self.assertFalse(runs.VOLUME_RECORD.exists())
        self._cli(["volume", "create", "--run"], client)
        self.assertEqual(runs.load_volume()["id"], "vol123")
        args = [
            "run",
            "--dataset",
            "epa",
            "--pods",
            "2",
            "--image",
            IMAGE,
            "--data-volume",
            "d",
            "--run-id",
            "r1",
        ]
        code, out = self._cli(args, client)
        self.assertIn("dry run", out)
        self.assertNotIn('"t', out.split("BENCH_TOKEN")[1][:12])
        self.assertEqual(client.created, [])
        code, _ = self._cli([*args, "--run"], client)
        self.assertEqual(code, 0)
        self.assertLen(client.created, 2)
        record = runs.run_record("r1")
        self.assertEqual([p["pod"] for p in record["pods"]], [0, 1])
        self.assertNotEqual(record["pods"][0]["token"], record["pods"][1]["token"])

    def test_run_needs_a_pinned_image_and_a_volume(self):
        """A tag instead of a digest, or no fits volume, stops the run."""
        client = FakeClient()
        with self.assertRaises(SystemExit):
            self._cli(
                [
                    "run",
                    "--dataset",
                    "epa",
                    "--image",
                    "ghcr.io/x:latest",
                    "--data-volume",
                    "d",
                ],
                client,
            )
        with self.assertRaisesRegex(SystemExit, "no fits volume"):
            self._cli(
                ["run", "--dataset", "epa", "--image", IMAGE, "--data-volume", "d"],
                client,
            )

    def test_status_falls_back_to_the_last_seen(self):
        """A pod that isn't serving shows its last status; finished workers can be ended."""
        client = FakeClient()
        runs.save_run(
            {
                "run": "r3",
                "dataset": "epa",
                "pods": [
                    {"pod": 0, "pod_id": "p0", "gpu": "h200-sxm", "token": "t0"},
                    {"pod": 1, "pod_id": "p1", "gpu": "h100-sxm", "token": "t1"},
                ],
            }
        )
        live = {
            "p0": {
                "state": "done",
                "assigned": 2,
                "done_here": 2,
                "done_total": 3,
                "units_total": 4,
            },
            "p1": {"state": "fitting", "assigned": 2, "done_here": 1},
        }
        with (
            mock.patch.object(runs, "pod_status", lambda pod: live.get(pod["pod_id"])),
            mock.patch.object(runs, "acknowledge"),
        ):
            _, out = self._cli(["status", "r3", "--terminate-finished"], client)
        self.assertIn("2/2 units here, 3/4 in all", out)
        self.assertEqual(client.deleted, ["p0"])
        with mock.patch.object(runs, "pod_status", return_value=None):
            _, out = self._cli(["status", "r3"], client)
        self.assertIn("fitting (last seen)", out)

    def test_cleanup_only_touches_this_benchmarks_pods(self):
        """Cleanup lists this benchmark's pods, and terminates them only with --run."""
        client = FakeClient()
        _, out = self._cli(["cleanup"], client)
        self.assertIn("2 pod(s)", out)
        self.assertEqual(client.deleted, [])
        self._cli(["cleanup", "--run"], client)
        self.assertEqual(client.deleted, ["a", "c"])

    def test_fetch_downloads_and_records_charges(self):
        """Fetch saves the merge's files and launcher.json without tokens, then ends the pod."""
        client = FakeClient()
        runs.save_run(
            {
                "run": "r2",
                "dataset": "epa",
                "pods": [
                    {
                        "pod": 0,
                        "pod_id": "p0",
                        "gpu": "h200-sxm",
                        "token": "secret0",
                        "created": "2026-11-29T00:00:00Z",
                    }
                ],
                "merge": {
                    "pod_id": "m",
                    "gpu": "cpu",
                    "token": "secret1",
                    "created": "2026-11-29T01:00:00Z",
                },
                "volume": {"id": "f", "dataCenter": "US-A-1"},
                "data_volume": "d",
                "image": IMAGE,
            }
        )
        files = {
            "status.json": json.dumps({"state": "merged"}).encode(),
            "results.jsonl": b"{}\n",
        }

        def fetch(url, timeout=90.0):
            name = url.rsplit("/", 1)[1]
            if name in files:
                return files[name]
            if name == "ack":
                return b"ok"
            raise OSError("404")

        with (
            mock.patch.object(runs, "fetch", fetch),
            mock.patch.object(runs, "charges", return_value={"p0": 1.5}),
        ):
            code, _ = self._cli(["fetch", "r2"], client)
        self.assertEqual(code, 0)
        out_dir = runs.RESULTS / "r2"
        self.assertEqual((out_dir / "results.jsonl").read_bytes(), b"{}\n")
        launcher = (out_dir / "launcher.json").read_text()
        self.assertNotIn("secret", launcher)
        self.assertEqual(json.loads(launcher)["charges_usd"], {"p0": 1.5})
        self.assertEqual(client.deleted, ["m"])


if __name__ == "__main__":
    absltest.main()
