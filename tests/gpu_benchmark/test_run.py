# Copyright: Travis Jefferies 2026
"""Tests for the benchmark that runs in each pod: settings, scheduling and data."""

import json
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import ClassVar
from unittest import mock

import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized

from benchmarks.gpu import environment, measure, run
from benchmarks.gpu.common import home_as_tilde, knee, sha256_file
from benchmarks.gpu.data import correlated, quantiles
from benchmarks.gpu.serve import ResultsServer
from metalog_jax.base import MetalogBoundedness, MetalogFitMethod, MetalogParameters
from metalog_jax.copula.enums import CopulaFamily
from metalog_jax.copula.fit import fit_copula

PLAN = json.loads(run.PACKAGE_DIR.joinpath("plan.json").read_text())
CPU_PLAN = json.loads((run.REPO_DIR / "benchmarks/cpu/plan.json").read_text())
# The copula tests' marginal entry: unbounded, Feasible, 5 terms
_MARGINAL = MetalogParameters(
    boundedness=MetalogBoundedness.UNBOUNDED,
    lower_bound=0.0,
    upper_bound=0.0,
    method=MetalogFitMethod.Feasible,
    num_terms=5,
)


class ConfigTest(absltest.TestCase):
    """Settings come from the environment, and a served run needs its token."""

    def test_served_runs_need_a_token(self):
        """Without BENCH_LOCAL, results are served, so the path secret is required."""
        with self.assertRaisesRegex(ValueError, "BENCH_TOKEN"):
            run.Config.from_environment({})
        config = run.Config.from_environment(
            {"BENCH_TOKEN": "t", "BENCH_DEADLINE": "100"}
        )
        self.assertEqual(
            (config.token, config.deadline, config.port), ("t", 100.0, 8000)
        )

    def test_local_runs(self):
        """A local run needs no token and defaults to a time budget."""
        config = run.Config.from_environment(
            {"BENCH_LOCAL": "1", "BENCH_TIME_BUDGET_S": "60"}
        )
        self.assertTrue(config.local)
        self.assertAlmostEqual(config.deadline, time.time() + 60, delta=5)
        self.assertIsNone(config.plan_json)

    def test_the_launchers_plan_is_saved_with_the_results(self):
        """BENCH_PLAN_JSON replaces the image's plan, and is kept as plan.json."""
        directory = Path(self.enter_context(tempfile.TemporaryDirectory()))
        text = json.dumps({**PLAN, "seed": 60}, separators=(",", ":"))
        config = run.Config.from_environment(
            {
                "BENCH_LOCAL": "1",
                "BENCH_RESULTS": str(directory),
                "BENCH_PLAN_JSON": text,
            }
        )
        plan, digest = run.load_plan(config)
        self.assertEqual(plan["seed"], 60)
        self.assertEqual(config.plan, directory / "plan.json")
        self.assertEqual((directory / "plan.json").read_text(), text)
        self.assertEqual(digest, sha256_file(directory / "plan.json"))

    def test_the_images_plan_by_default(self):
        """Without BENCH_PLAN_JSON, the plan beside run.py is saved as it is."""
        directory = Path(self.enter_context(tempfile.TemporaryDirectory()))
        config = run.Config.from_environment(
            {"BENCH_LOCAL": "1", "BENCH_RESULTS": str(directory)}
        )
        plan, digest = run.load_plan(config)
        self.assertEqual(plan, PLAN)
        self.assertEqual(digest, sha256_file(run.PACKAGE_DIR / "plan.json"))
        self.assertEqual(config.plan, directory / "plan.json")


class SecretsTest(absltest.TestCase):
    """The manifest never records a credential."""

    def test_secrets_are_dropped(self):
        """Keys, tokens and passwords go; the setup's variables stay."""
        kept = environment.safe_environment(
            {
                "RUNPOD_API_KEY": "secret",
                "BENCH_TOKEN": "secret",
                "PUBLIC_KEY": "ssh-ed25519 ...",
                "JUPYTER_PASSWORD": "secret",
                "RUNPOD_PUBLIC_IP": "1.2.3.4",
                "RUNPOD_POD_ID": "pod1",
                "RUNPOD_DC_ID": "US-TX-3",
                "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
                "JAX_PLATFORMS": "cuda,cpu",
                "HOME": "/root",
            }
        )
        self.assertEqual(
            sorted(kept),
            [
                "JAX_PLATFORMS",
                "RUNPOD_DC_ID",
                "RUNPOD_POD_ID",
                "XLA_PYTHON_CLIENT_PREALLOCATE",
            ],
        )


class HomeTest(absltest.TestCase):
    """Results write the home directory as ~, so that a local run doesn't name the user."""

    HOME = "/home/tester"

    def test_paths_in_home(self):
        """A path in the home directory starts ~, wherever it starts in the text."""
        for text, expected in (
            ("/home/tester", "~"),
            ("/home/tester/code/x", "~/code/x"),
            ("PATH=/home/tester/bin:/usr/bin", "PATH=~/bin:/usr/bin"),
            ('{"plan": "/home/tester/p.json"}', '{"plan": "~/p.json"}'),
            ("in /home/tester/a and /home/tester/b", "in ~/a and ~/b"),
        ):
            with self.subTest(text=text):
                self.assertEqual(home_as_tilde(text, self.HOME), expected)

    def test_other_paths_stay(self):
        """Paths that only contain or extend the home directory's are left alone."""
        for text in ("/home/testers/x", "/data/home/tester/x", "/opt/venv/bin/python"):
            with self.subTest(text=text):
                self.assertEqual(home_as_tilde(text, self.HOME), text)
        self.assertEqual(home_as_tilde("/x/y", "/"), "/x/y")

    def test_the_manifest_writes_home_as_tilde(self):
        """The recorded environment and executable don't contain the home directory."""
        home = str(Path.home())
        kept = environment.safe_environment({"BENCH_RESULTS": f"{home}/out"})
        self.assertEqual(kept, {"BENCH_RESULTS": "~/out"})
        self.assertFalse(environment.software()["executable"].startswith(home + "/"))


class ResultsServerTest(absltest.TestCase):
    """Results are served only under the token, only by name; ack is recorded."""

    def setUp(self):
        """Serve a results directory with one file."""
        super().setUp()
        self.dir = Path(self.enter_context(tempfile.TemporaryDirectory()))
        (self.dir / "results.jsonl").write_text("{}\n")
        self.server = ResultsServer(self.dir, "tok", 0).start()
        self.addCleanup(self.server.stop)
        self.base = f"http://127.0.0.1:{self.server.httpd.server_port}"

    def get(self, path):
        """GET a path; return the status and body."""
        try:
            with urllib.request.urlopen(self.base + path, timeout=10) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as error:
            return error.code, b""

    def test_files_need_the_token(self):
        """The file is served under the token, and nowhere else."""
        self.assertEqual(self.get("/tok/results.jsonl"), (200, b"{}\n"))
        self.assertEqual(self.get("/results.jsonl")[0], 404)
        self.assertEqual(self.get("/other/results.jsonl")[0], 404)
        self.assertEqual(self.get("/tok/../run.py")[0], 404)
        self.assertEqual(self.get("/tok/missing.json")[0], 404)

    def test_ack(self):
        """The launcher's ack tells the pod it may leave."""
        self.assertFalse(self.server.acknowledged.is_set())
        self.assertEqual(self.get("/tok/ack")[0], 200)
        self.assertTrue(self.server.acknowledged.is_set())


class SchedulingTest(absltest.TestCase):
    """Phases share the time, batch sizes stop in time, and chunks use the knee."""

    def runner(self, seconds=1000.0):
        """A runner whose measurements are recorded, not run."""
        directory = Path(self.enter_context(tempfile.TemporaryDirectory()))
        config = run.Config.from_environment(
            {
                "BENCH_LOCAL": "1",
                "BENCH_RESULTS": str(directory),
                "BENCH_TIME_BUDGET_S": str(seconds),
            }
        )
        runner = run.Runner(config, PLAN)
        runner.specs = []
        return runner

    def test_phase_shares_add_up(self):
        """The phases' shares divide the time until the deadline, less the reserve."""
        self.assertAlmostEqual(sum(p["share"] for p in PLAN["phases"]), 1.0)
        runner = self.runner()
        last = PLAN["phases"][-1]["name"]
        self.assertAlmostEqual(runner.phase_end[last], runner.end, delta=1e-6)

    def test_min_s(self):
        """A phase gets at least its min_s, within the overall end."""
        runner = self.runner(seconds=200)
        check = PLAN["phases"][0]
        self.assertGreaterEqual(runner.until(check), time.time() + check["min_s"] - 1)

    def test_plan_reuses_compilations(self):
        """Correctness and term counts use batch sizes, sharing their compilations."""
        phases = {p["name"]: p for p in PLAN["phases"]}
        sizes = phases["batches"]["sizes"]
        self.assertEqual(sizes, sorted(sizes))
        self.assertIn(phases["correctness"]["datasets"], sizes)
        self.assertIn(phases["terms"]["datasets"], sizes)
        self.assertIn(PLAN["num_terms"], phases["terms"]["num_terms"])

    def test_cpu_plan(self):
        """The CPU plan's phases share all the time, and the runner knows each one."""
        plan = CPU_PLAN
        self.assertAlmostEqual(sum(p["share"] for p in plan["phases"]), 1.0)
        phases = {p["name"]: p for p in plan["phases"]}
        self.assertNotIn("correctness", phases)  # it compares a GPU with the CPU
        self.assertLessEqual(set(phases), set(p["name"] for p in PLAN["phases"]))
        self.assertIn(phases["terms"]["datasets"], phases["batches"]["sizes"])
        self.assertEqual(
            {k: v for k, v in plan.items() if k not in ("description", "phases")},
            {k: v for k, v in PLAN.items() if k not in ("description", "phases")},
        )

    def test_predicted_wall(self):
        """The overhead stays, and the steady calls grow with the batch."""
        record = {"steady_s": 2.0, "wall_s": 30.0, "repetitions": 3}
        # 30 - 2 * 4 = 22 s of overhead, then a first call and 3 steady calls of 8 s
        self.assertAlmostEqual(run.predicted_wall(record, 4, 3, 30), 22 + 4 * 8)
        # 20-s calls leave room for one steady call in the 30-s budget
        self.assertAlmostEqual(run.predicted_wall(record, 10, 3, 30), 22 + 2 * 20)

    def test_predicted_wall_grows_the_confirmation(self):
        """A record's untimed confirming call grows with the batch, as its calls do."""
        record = {"steady_s": 2.0, "wall_s": 30.0, "repetitions": 3, "confirm_s": 2.5}
        # 30 - 2 * 4 - 2.5 = 19.5 s of overhead, 4 calls of 8 s, a confirmation of 10 s
        self.assertAlmostEqual(run.predicted_wall(record, 4, 3, 30), 19.5 + 4 * 8 + 10)

    def test_sizes_stop_before_running_out_of_time(self):
        """A batch whose predicted time doesn't fit is recorded as skipped."""
        runner = self.runner()
        now = [1000.0]
        self.enter_context(mock.patch.object(run.time, "time", lambda: now[0]))

        def measure(spec, until):
            runner.specs.append(spec)
            steady = spec["N"] / 1024
            repetitions = min(3, max(1, int(30 // steady)))
            wall = 20 + (repetitions + 1) * steady
            now[0] += wall
            return runner.record(
                {
                    **spec,
                    "status": "ok",
                    "wall_s": wall,
                    "steady_s": steady,
                    "repetitions": repetitions,
                    "mode": "feasible",
                }
            )

        runner.measure = measure
        phase = {
            "name": "batches",
            "methods": {"feasible": 1.0},
            "sizes": [1024, 4096, 16384, 65536],
        }
        runner.phase_end["batches"] = now[0] + 300
        runner.run_batches(phase)
        # 65,536 datasets would take 1.5 * (20 + 2 * 64) s, and only 188 s are left
        self.assertEqual([s["N"] for s in runner.specs], [1024, 4096, 16384])
        self.assertEqual(
            (runner.records[-1]["N"], runner.records[-1]["status"]), (65536, "skipped")
        )

    def test_correctness_runs_each_method_alone(self):
        """One measurement per method, so that a timeout loses only one."""
        runner = self.runner()
        specs = []
        runner.measure = lambda spec, until: specs.append(spec) or {"status": "ok"}
        phase = next(p for p in PLAN["phases"] if p["name"] == "correctness")
        runner.run_correctness(phase)
        self.assertEqual(
            [(s["method"], s["methods"]) for s in specs],
            [(m, [m]) for m in phase["methods"]],
        )

    def test_knee(self):
        """The knee is the smallest batch within the tolerance of the best time."""
        records = [
            {"N": 1024, "per_dataset_ms": 2.0},
            {"N": 2048, "per_dataset_ms": 1.04},
        ]
        records += [
            {"N": 4096, "per_dataset_ms": 1.0},
            {"N": 8192, "per_dataset_ms": 1.01},
        ]
        self.assertEqual(knee(records, 0.05)["N"], 2048)
        self.assertEqual(knee(records, 0.01)["N"], 4096)
        self.assertIsNone(knee([], 0.05))

    def test_chunks_use_the_knee(self):
        """The chunked run fits chunks of the knee's size for about phase['seconds']."""
        runner = self.runner()
        for n, ms in ((1024, 2.0), (2048, 1.0), (4096, 1.0)):
            steady = n * ms / 1e3
            runner.record(
                {
                    "phase": "batches",
                    "mode": "feasible",
                    "status": "ok",
                    "N": n,
                    "per_dataset_ms": ms,
                    "steady_s": steady,
                    "repetitions": 3,
                    "wall_s": 10 + 4 * steady,
                }
            )
        specs = []
        runner.measure = lambda spec, until: specs.append(spec) or {"status": "ok"}
        phase = {"name": "chunked", "methods": {"feasible": 1.0}, "seconds": 20}
        phase |= {"min_chunks": 2, "knee_tolerance": 0.05}
        runner.phase_end["chunked"] = time.time() + 600
        runner.run_chunked(phase)
        self.assertEqual((specs[0]["chunk"], specs[0]["N"]), (2048, 2048 * 9))
        self.assertAlmostEqual(specs[0]["time_s"], 20)


class CopulaPhaseTest(absltest.TestCase):
    """The copula phase times each operation over the rows-by-variables grid."""

    def runner(self, seconds=1000.0):
        """A runner whose measurements are recorded, not run."""
        directory = Path(self.enter_context(tempfile.TemporaryDirectory()))
        config = run.Config.from_environment(
            {
                "BENCH_LOCAL": "1",
                "BENCH_RESULTS": str(directory),
                "BENCH_TIME_BUDGET_S": str(seconds),
            }
        )
        return run.Runner(config, PLAN)

    def test_both_plans_hold_the_same_copula_phase(self):
        """The grid and lines of SC-011, the same on a CPU and a GPU but for the share."""
        gpu, cpu = (
            next(p for p in plan["phases"] if p["name"] == "copula")
            for plan in (PLAN, CPU_PLAN)
        )
        self.assertEqual(
            {k: v for k, v in gpu.items() if k != "share"},
            {k: v for k, v in cpu.items() if k != "share"},
        )
        self.assertEqual(gpu["rows"], [1000, 10000, 100000])
        self.assertEqual(gpu["dims"], [2, 5, 20])
        self.assertEqual(list(gpu["methods"]), ["empirical_beta", "student_t"])
        self.assertAlmostEqual(sum(gpu["methods"].values()), 1.0)
        self.assertEqual(list(gpu["operations"]), list(gpu["methods"]))
        self.assertEqual(
            list(gpu["operations"]["empirical_beta"]),
            [
                "fit",
                "rvs",
                "logpdf",
                "cdf",
                "condition",
                "conditional_rvs",
                "conditional_ppf",
                "fit_batched",
            ],
        )
        self.assertEqual(
            list(gpu["operations"]["student_t"]),
            [
                "fit",
                "rvs",
                "logpdf",
                "cdf",
                "condition",
                "conditional_rvs",
                "conditional_ppf",
                "fit_batched",
            ],
        )
        for shares in gpu["operations"].values():
            self.assertAlmostEqual(sum(shares.values()), 1.0)
        # One batched fit per family, reported with no limit (spec.md SC-011)
        self.assertEqual(gpu["batch_sizes"], {"fit_batched": 8})
        self.assertEqual(
            gpu["points"],
            {
                "rvs": 10000,
                "logpdf": 10000,
                "cdf": 1000,
                "conditional_rvs": 10000,
                "conditional_ppf": 1000,
            },
        )

    def test_the_runner_dispatches_the_copula_phase(self):
        """run() hands the copula phase to run_copula."""
        runner = self.runner()
        runner.plan = {**PLAN, "phases": [{"name": "copula", "share": 1.0}]}
        handler = self.enter_context(mock.patch.object(runner, "run_copula"))
        self.assertEqual(runner.run(), "done")
        handler.assert_called_once_with(runner.plan["phases"][0])

    def test_each_operation_grows_by_rows_then_variables(self):
        """Every line runs once, with its points and its batch size."""
        runner = self.runner()
        specs = []

        def measure_line(spec, until):
            specs.append(spec)
            return {**spec, "status": "ok", "wall_s": 20.0, "steady_s": 0.1} | {
                "repetitions": 3
            }

        runner.measure = measure_line
        phase = next(p for p in PLAN["phases"] if p["name"] == "copula")
        runner.run_copula(phase)
        grid = [(n, d) for n in phase["rows"] for d in phase["dims"]]
        expected = [
            (family, operation, n, d)
            for family in phase["methods"]
            for operation in phase["operations"][family]
            for n, d in grid
        ]
        self.assertEqual(
            [(s["method"], s["operation"], s["N"], s["D"]) for s in specs], expected
        )
        for spec in specs:
            self.assertEqual((spec["phase"], spec["kind"]), ("copula", "copula"))
            self.assertEqual(spec["B"], phase["batch_sizes"].get(spec["operation"], 1))
            self.assertEqual(spec["K"], phase["num_terms"])
            self.assertEqual(spec.get("points"), phase["points"].get(spec["operation"]))

    def test_a_line_that_does_not_fit_is_skipped(self):
        """A size whose predicted time doesn't fit is skipped, with the rest of its line."""
        runner = self.runner()
        now = [1000.0]
        self.enter_context(mock.patch.object(run.time, "time", lambda: now[0]))
        specs = []

        def measure_line(spec, until):
            specs.append(spec)
            steady = spec["N"] * spec["D"] / 1000
            wall = 20 + 4 * steady
            now[0] += wall
            return runner.record(
                {**spec, "status": "ok", "wall_s": wall, "steady_s": steady}
                | {"repetitions": 3}
            )

        runner.measure = measure_line
        phase = {
            "name": "copula",
            "methods": {"empirical_beta": 1.0},
            "operations": {"empirical_beta": {"fit": 1.0}},
            "points": {},
            "batch_sizes": {},
            "rows": [1000, 100000],
            "dims": [2, 5],
            "num_terms": 5,
            "correlation": 0.5,
        }
        runner.phase_end["copula"] = now[0] + 300
        runner.run_copula(phase)
        # (100,000, 2) would take 1.5 * (20 + 2 * 200) s, and only 232 s are left
        self.assertEqual([(s["N"], s["D"]) for s in specs], [(1000, 2), (1000, 5)])
        skipped = runner.records[-1]
        self.assertEqual(
            (skipped["N"], skipped["D"], skipped["operation"], skipped["status"]),
            (100000, 2, "fit", "skipped"),
        )
        self.assertEqual(len(runner.records), 3)

    def test_a_skipped_record_keeps_the_line(self):
        """Out of time, the record still names the operation and the variables."""
        runner = self.runner(seconds=0)
        spec = {"phase": "copula", "kind": "copula", "method": "empirical_beta"}
        spec |= {"operation": "cdf", "N": 1000, "D": 2, "K": 5, "B": 1}
        record = runner.measure(spec, time.time())
        self.assertEqual(record, {**spec, "status": "skipped", "reason": "time budget"})

    def test_the_batched_fit_carries_its_batch_size(self):
        """The fit_batched line's specs, and its skipped records, name B."""
        runner = self.runner(seconds=0)
        phase = {
            "name": "copula",
            "methods": {"student_t": 1.0},
            "operations": {"student_t": {"fit_batched": 1.0}},
            "points": {},
            "batch_sizes": {"fit_batched": 8},
            "rows": [1000],
            "dims": [2],
            "num_terms": 5,
            "correlation": 0.5,
        }
        runner.run_copula(phase)
        (record,) = runner.records
        self.assertEqual(
            (record["operation"], record["B"], record["status"]),
            ("fit_batched", 8, "skipped"),
        )

    def test_describe_a_copula_line(self):
        """The progress line names the operation and the variables."""
        record = {"kind": "copula", "method": "empirical_beta", "operation": "rvs"}
        record |= {"N": 1000, "D": 5, "K": 5, "status": "ok", "wall_s": 12.3}
        self.assertEqual(
            run.describe(record), "copula empirical_beta rvs N=1000 D=5 K=5: ok in 12 s"
        )


class CopulaMeasurementTest(parameterized.TestCase):
    """measure.py times each copula operation by the harness's protocol."""

    @parameterized.named_parameters(
        ("fit", "empirical_beta", "fit", None),
        ("rvs", "empirical_beta", "rvs", 64),
        ("logpdf", "empirical_beta", "logpdf", 64),
        ("cdf", "empirical_beta", "cdf", 8),
        ("condition", "empirical_beta", "condition", None),
        ("conditional_rvs", "empirical_beta", "conditional_rvs", 64),
        ("conditional_ppf", "empirical_beta", "conditional_ppf", 8),
        ("t_fit", "student_t", "fit", None),
        ("t_rvs", "student_t", "rvs", 64),
        ("t_logpdf", "student_t", "logpdf", 64),
        ("t_cdf", "student_t", "cdf", 8),
        ("t_condition", "student_t", "condition", None),
        ("t_conditional_rvs", "student_t", "conditional_rvs", 64),
        ("t_conditional_ppf", "student_t", "conditional_ppf", 8),
    )
    def test_each_operation_is_timed(self, method, operation, points):
        """Every operation gives a first time and the fastest steady time."""
        plan = {**PLAN, "repetitions": 2, "repetition_budget_s": 30}
        spec = {"phase": "copula", "kind": "copula", "method": method}
        spec |= {"operation": operation, "N": 200, "D": 2, "K": 5, "B": 1}
        spec |= {"points": points, "correlation": 0.5}
        clock = measure.CompileClock()
        record = measure.MEASUREMENTS["copula"](spec, plan, clock)
        self.assertEqual(
            (record["mode"], record["operation"], record["method"]),
            (operation, operation, method),
        )
        self.assertEqual(
            (record["N"], record["D"], record["K"], record["B"]), (200, 2, 5, 1)
        )
        self.assertEqual(record["points"], points)
        self.assertEqual(record["repetitions"], 2)
        self.assertGreater(record["steady_s"], 0)
        self.assertGreater(record["first_s"], 0)

    @parameterized.named_parameters(
        ("empirical_beta", "empirical_beta"), ("student_t", "student_t")
    )
    def test_the_batched_fit_is_timed(self, method):
        """The fit_batched line fits B datasets in one call, and its record names B."""
        plan = {**PLAN, "repetitions": 1, "repetition_budget_s": 30}
        spec = {"phase": "copula", "kind": "copula", "method": method}
        spec |= {"operation": "fit_batched", "N": 200, "D": 2, "K": 5, "B": 3}
        spec |= {"correlation": 0.5}
        record = measure.MEASUREMENTS["copula"](spec, plan, measure.CompileClock())
        self.assertEqual(
            (record["mode"], record["operation"], record["method"]),
            ("fit_batched", "fit_batched", method),
        )
        self.assertEqual(
            (record["N"], record["D"], record["K"], record["B"]), (200, 2, 5, 3)
        )
        self.assertIsNone(record["points"])
        self.assertGreater(record["steady_s"], 0)

    def test_a_batch_draws_each_dataset_from_its_own_stream(self):
        """Dataset b of a batch is stream 2 + b, apart from the fit and query streams."""
        spec = {"N": 50, "D": 3, "B": 3, "correlation": 0.5}
        batch = np.asarray(measure.copula_data(spec, PLAN))
        self.assertEqual(batch.shape, (3, 50, 3))
        for b in range(3):
            np.testing.assert_array_equal(
                batch[b], np.asarray(correlated(PLAN["seed"], 2 + b, 50, 3, 0.5))
            )
        np.testing.assert_array_equal(
            measure.copula_data({**spec, "B": 1}, PLAN),
            correlated(PLAN["seed"], 0, 50, 3, 0.5),
        )

    def test_the_student_t_cdf_confirms_its_error_estimates(self):
        """The record holds the largest estimate of cdf_with_error at the same points."""
        spec = {"phase": "copula", "kind": "copula", "method": "student_t"}
        spec |= {"operation": "cdf", "N": 200, "D": 2, "K": 5, "B": 1}
        spec |= {"points": 8, "correlation": 0.5}
        plan = {**PLAN, "repetitions": 1}
        record = measure.MEASUREMENTS["copula"](spec, plan, measure.CompileClock())
        model = fit_copula(
            correlated(PLAN["seed"], 0, 200, 2, 0.5),
            _MARGINAL,
            jnp.arange(2),
            family=CopulaFamily.STUDENT_T,
        )
        _, error = model.cdf_with_error(correlated(PLAN["seed"], 1, 8, 2, 0.5))
        self.assertEqual(record["max_error_estimate"], float(np.max(error)))
        self.assertEqual(record["error_tolerance"], 1e-4)
        self.assertIs(record["error_within_tolerance"], True)
        self.assertGreater(record["confirm_s"], 0)

    def test_the_empirical_beta_cdf_has_no_error_estimate(self):
        """The empirical beta CDF is exact, so its record has no error fields."""
        spec = {"phase": "copula", "kind": "copula", "method": "empirical_beta"}
        spec |= {"operation": "cdf", "N": 200, "D": 2, "K": 5, "B": 1}
        spec |= {"points": 8, "correlation": 0.5}
        plan = {**PLAN, "repetitions": 1}
        record = measure.MEASUREMENTS["copula"](spec, plan, measure.CompileClock())
        for field in ("max_error_estimate", "error_tolerance", "confirm_s"):
            self.assertNotIn(field, record)
        self.assertNotIn("error_within_tolerance", record)

    @parameterized.named_parameters(
        ("at_the_tolerance", [0.0, 1e-4, 2e-5], 1e-4, True),
        ("over_the_tolerance", [0.0, 1.1e-4, 2e-5], 1.1e-4, False),
    )
    def test_the_error_summary(self, error, largest, within):
        """The largest estimate, the tolerance, and whether the one is within the other."""
        self.assertEqual(
            measure.cdf_error_summary(np.asarray(error)),
            {
                "max_error_estimate": largest,
                "error_tolerance": 1e-4,
                "error_within_tolerance": within,
            },
        )

    def test_an_error_estimate_of_nan_is_not_within_the_tolerance(self):
        """A NaN among the estimates is the largest, and fails the confirmation."""
        summary = measure.cdf_error_summary(np.asarray([0.0, np.nan]))
        self.assertTrue(np.isnan(summary["max_error_estimate"]))
        self.assertIs(summary["error_within_tolerance"], False)

    def test_the_condition_of_the_conditional_lines(self):
        """Variable 0 EQUAL at its median, 1 above its 90th percentile, the rest FREE."""
        data = correlated(59, 0, 500, 4, 0.5)
        model = fit_copula(
            data, _MARGINAL, jnp.arange(4), family=CopulaFamily.EMPIRICAL_BETA
        )
        marginals = model.marginals
        modes, lower, upper = measure.copula_condition(
            marginals, family=CopulaFamily.EMPIRICAL_BETA
        )
        np.testing.assert_array_equal(modes, [1, 2, 0, 0])
        np.testing.assert_allclose(
            lower[:2],
            [marginals[0].ppf(jnp.asarray(0.5)), marginals[1].ppf(jnp.asarray(0.9))],
        )
        np.testing.assert_array_equal(lower[2:], -np.inf)
        np.testing.assert_array_equal(upper[1:], np.inf)

    def test_the_student_t_condition_has_no_interval(self):
        """Variable 0 EQUAL at its median and the rest FREE: the t takes no INTERVAL."""
        data = correlated(59, 0, 500, 4, 0.5)
        model = fit_copula(
            data, _MARGINAL, jnp.arange(4), family=CopulaFamily.STUDENT_T, df=5.0
        )
        marginals = model.marginals
        modes, lower, upper = measure.copula_condition(
            marginals, family=CopulaFamily.STUDENT_T
        )
        np.testing.assert_array_equal(modes, [1, 0, 0, 0])
        np.testing.assert_allclose(lower[0], marginals[0].ppf(jnp.asarray(0.5)))
        np.testing.assert_array_equal(lower[1:], -np.inf)
        np.testing.assert_array_equal(upper, np.inf)


class DataTest(absltest.TestCase):
    """Datasets don't depend on the chunk they're drawn in, and stay above 0."""

    def test_chunks_draw_the_same_datasets(self):
        """Datasets 4 to 7 are the same drawn alone or with 0 to 3."""
        whole = quantiles(59, 0, 8)
        np.testing.assert_array_equal(quantiles(59, 4, 4), whole[4:])

    def test_quantiles_are_positive_and_increasing(self):
        """Every family is positive, and quantiles increase with the level."""
        x = np.asarray(quantiles(59, 0, 20))
        self.assertEqual(x.shape, (20, 105))
        self.assertTrue((x > 0).all())
        self.assertTrue((np.diff(x, axis=1) >= 0).all())

    def test_seed_matters(self):
        """A different seed draws different datasets."""
        self.assertFalse(jnp.allclose(quantiles(59, 0, 2), quantiles(60, 0, 2)))

    def test_correlated_data(self):
        """The copula's data: fixed by seed and stream, dependent, with lognormal columns."""
        x = np.asarray(correlated(59, 0, 2000, 3, 0.5))
        self.assertEqual(x.shape, (2000, 3))
        np.testing.assert_array_equal(x, np.asarray(correlated(59, 0, 2000, 3, 0.5)))
        self.assertFalse(np.allclose(x, np.asarray(correlated(59, 1, 2000, 3, 0.5))))
        self.assertTrue((x[:, 1] > 0).all())
        z = np.column_stack([x[:, 0], np.log(x[:, 1]), x[:, 2]])
        np.testing.assert_allclose(
            np.corrcoef(z.T)[np.triu_indices(3, 1)], 0.5, atol=0.06
        )


class FinishTest(absltest.TestCase):
    """The checksums cover every result file."""

    def test_checksums(self):
        """checksums.sha256 lists each file's digest, and status gets them all."""
        directory = Path(self.enter_context(tempfile.TemporaryDirectory()))
        (directory / "results.jsonl").write_text("{}\n")
        config = run.Config.from_environment(
            {"BENCH_LOCAL": "1", "BENCH_RESULTS": str(directory)}
        )
        files = run.finish(config, {"plan": {}}, "done")
        self.assertEqual(
            sorted(files), ["checksums.sha256", "manifest.json", "results.jsonl"]
        )
        for name, digest in files.items():
            self.assertEqual(sha256_file(directory / name), digest)
        listed = (directory / "checksums.sha256").read_text().splitlines()
        self.assertEqual(len(listed), 2)


class ProgressTest(absltest.TestCase):
    """status.json tells the launcher the phase and the latest measurement."""

    def test_each_record_updates_the_status(self):
        """Recording a measurement rewrites status.json with it."""
        directory = Path(self.enter_context(tempfile.TemporaryDirectory()))
        config = run.Config.from_environment(
            {"BENCH_LOCAL": "1", "BENCH_RESULTS": str(directory)}
        )
        runner = run.Runner(config, PLAN)
        runner.phase = "batches"
        runner.record(
            {
                "phase": "batches",
                "kind": "fit",
                "method": "feasible",
                "N": 1024,
                "K": 10,
                "status": "ok",
                "wall_s": 29.1,
            }
        )
        status = json.loads((directory / "status.json").read_text())
        self.assertEqual(
            (status["state"], status["phase"], status["measurements"]),
            ("running", "batches", 1),
        )
        self.assertEqual(status["last"], "fit feasible N=1024 K=10: ok in 29 s")

    def test_describe_a_skipped_sampling(self):
        """A record without a method or wall time still reads."""
        record = {"kind": "sampling", "mode": "cdf", "N": 10**7, "status": "skipped"}
        self.assertEqual(run.describe(record), "sampling cdf N=10000000: skipped")


class SamplingRecordTest(absltest.TestCase):
    """A sampling record names its kind as its mode, whether or not it ran."""

    SPEC: ClassVar[dict] = {
        "phase": "sampling",
        "kind": "sampling",
        "sampling": "rvs_hdr",
        "N": 10**6,
    }

    def runner(self, seconds):
        """A runner with ``seconds`` until its deadline."""
        directory = Path(self.enter_context(tempfile.TemporaryDirectory()))
        config = run.Config.from_environment(
            {
                "BENCH_LOCAL": "1",
                "BENCH_RESULTS": str(directory),
                "BENCH_TIME_BUDGET_S": str(seconds),
            }
        )
        return run.Runner(config, PLAN)

    def test_a_skipped_sampling_keeps_its_kind(self):
        """Out of time, the record's mode is the kind, as a measured record's is."""
        record = self.runner(seconds=0).measure(self.SPEC, time.time())
        self.assertEqual(
            (record["mode"], record["N"], record["status"]),
            ("rvs_hdr", 10**6, "skipped"),
        )

    def test_a_timed_out_sampling_keeps_its_kind(self):
        """A measurement that runs out its time still names the kind it measured."""
        runner = self.runner(seconds=1000)
        timeout = run.subprocess.TimeoutExpired(cmd="measure", timeout=1)
        self.enter_context(
            mock.patch.object(run.subprocess, "run", side_effect=timeout)
        )
        record = runner.measure(self.SPEC, time.time() + 1000)
        self.assertEqual((record["mode"], record["status"]), ("rvs_hdr", "timeout"))


if __name__ == "__main__":
    absltest.main()
