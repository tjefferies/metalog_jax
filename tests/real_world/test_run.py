# Copyright: Travis Jefferies 2026
"""Tests for work units, aggregates, the worker loop and the merge."""

import contextlib
import io
import itertools
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from unittest import mock

from absl.testing import absltest

from benchmarks.real_world import __main__ as entry
from benchmarks.real_world import plan as plans
from benchmarks.real_world.data import reader, sample
from benchmarks.real_world.fitsdb import query, schema
from benchmarks.real_world.run import merge, stats, units, worker
from tests.real_world.stores import SampleStores

LOCAL_PLAN = plans.DEFAULT_PLAN.with_name("plan.local.json")
LOCAL = plans.load(LOCAL_PLAN)


def _env(
    root: Path, run: str, dataset: str, pod: int, pods: int, **extra
) -> dict[str, str]:
    return {
        "BENCH_RUN_ID": run,
        "BENCH_DATASET": dataset,
        "BENCH_POD": str(pod),
        "BENCH_PODS": str(pods),
        "BENCH_PLAN": str(LOCAL_PLAN),
        "BENCH_DATA": str(root),
        "BENCH_FITS": str(root / "fits"),
        "BENCH_RESULTS": str(root / "results" / f"{run}-{pod}"),
        "BENCH_SCRATCH": str(root / "scratch" / f"{run}-{pod}"),
        "BENCH_GPU": "cpu",
        **extra,
    }


def _contents(path: Path) -> dict[bytes, bytes]:
    db = query.open_fits(path)
    try:
        return {k: v for k, v in db.items() if not k.startswith(schema.META)}
    finally:
        db.close()


class UnitsTest(SampleStores):
    """Unit plans cover every location once, the same way every time."""

    def test_units_cover_every_location_once(self):
        """Dense units are whole chunks; ragged units split by group count."""
        for store, name in (
            (self.dense, "dense_sample"),
            (self.ragged, "ragged_sample"),
        ):
            planned = units.plan_units(store, LOCAL.datasets[name], LOCAL)
            self.assertEqual(
                planned, units.plan_units(store, LOCAL.datasets[name], LOCAL)
            )
            for variable in LOCAL.datasets[name].variables:
                ranges = [
                    (u["lo"], u["hi"]) for u in planned if u["variable"] == variable
                ]
                self.assertEqual(ranges[0][0], 0)
                self.assertEqual(ranges[-1][1], reader.n_locations(store, variable))
                self.assertTrue(
                    all(a[1] == b[0] for a, b in itertools.pairwise(ranges))
                )
            self.assertLen({u["id"] for u in planned}, len(planned))
        dense = units.plan_units(self.dense, LOCAL.datasets["dense_sample"], LOCAL)
        self.assertTrue(all(u["lo"] % sample.DENSE_CHUNK == 0 for u in dense))

    def test_assignment_interleaves(self):
        """Pod k takes every N-th unit from k, and the pods' shares cover all."""
        planned = units.plan_units(self.dense, LOCAL.datasets["dense_sample"], LOCAL)
        shares = [units.assigned(planned, k, 3) for k in range(3)]
        self.assertEqual(
            sorted(u["id"] for s in shares for u in s), sorted(u["id"] for u in planned)
        )
        self.assertEqual(shares[1], planned[1::3])
        with self.assertRaisesRegex(ValueError, "isn't in"):
            units.assigned(planned, 3, 3)

    def test_a_second_plan_must_agree(self):
        """units.json is written once; a different plan for the same run is refused."""
        with tempfile.TemporaryDirectory() as fits:
            doc = {"dataset": "d", "plan_sha256": "a", "units": [{"id": "x"}]}
            self.assertEqual(units.write_units(fits, "r", doc), doc)
            self.assertEqual(units.write_units(fits, "r", dict(doc)), doc)
            with self.assertRaisesRegex(ValueError, "different plan_sha256"):
                units.write_units(fits, "r", {**doc, "plan_sha256": "b"})


class StatsTest(absltest.TestCase):
    """Aggregates add, and percentiles read from histograms."""

    def test_merge_adds_every_field(self):
        """Two stats merge field by field, lists and dicts included."""
        a, b = stats.VariableStats(), stats.VariableStats()
        a.groups, b.groups = 3, 4
        a.terms, b.terms = {"3": 1}, {"3": 2, "5": 1}
        a.fallback_by_terms = [1, 2]
        a.ks[10], b.ks[10], b.ks[20] = 1, 2, 3
        a.usable, b.usable = {"2023": 1}, {"2024": 2}
        merged = a.merge(b)
        self.assertEqual(merged.groups, 7)
        self.assertEqual(merged.terms, {"3": 3, "5": 1})
        self.assertEqual(merged.fallback_by_terms, [1, 2])
        self.assertEqual((merged.ks[10], merged.ks[20]), (3, 3))
        self.assertEqual(merged.usable, {"2023": 1, "2024": 2})
        again = stats.VariableStats.from_json(json.loads(json.dumps(merged.to_json())))
        self.assertEqual(again, merged)

    def test_percentile(self):
        """A percentile is its bin's upper edge; an empty histogram has none."""
        histogram = [0] * 10
        histogram[2], histogram[7] = 5, 5
        self.assertAlmostEqual(stats.percentile(histogram, 50), 0.3)
        self.assertAlmostEqual(stats.percentile(histogram, 90), 0.8)
        self.assertIsNone(stats.percentile([0] * 10, 50))


class ShardingTest(absltest.TestCase):
    """Two pods and a merge give the same database as one pod and a merge."""

    @classmethod
    def setUpClass(cls):
        """Fit dense_sample with one pod, and again with two, and merge both."""
        super().setUpClass()
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        sample.write_dense_sample(cls.root)
        cls.statuses = {}
        for run, pods in (("one", 1), ("two", 2)):
            for pod in range(pods):
                config = worker.Config.from_environment(
                    _env(cls.root, run, "dense_sample", pod, pods)
                )
                cls.statuses[run, pod] = worker.run(config)
            summary = merge.merge(config)
            shutil.move(summary["database"], cls.root / f"{run}.rocksdb")
            cls.statuses[run, "merge"] = summary

    @classmethod
    def tearDownClass(cls):
        """Remove everything the runs wrote."""
        cls._tmp.cleanup()
        super().tearDownClass()

    def test_same_fits_however_many_pods(self):
        """The two databases hold exactly the same keys and values."""
        one, two = (
            _contents(self.root / "one.rocksdb"),
            _contents(self.root / "two.rocksdb"),
        )
        self.assertGreater(len(one), 0)
        self.assertEqual(one, two)

    def test_pods_split_the_units(self):
        """Each of two pods did its own half; together they did every unit."""
        for pod in (0, 1):
            status = self.statuses["two", pod]
            self.assertEqual(status["state"], "done")
            self.assertEqual(status["done_here"], status["assigned"])
        self.assertEqual(
            self.statuses["two", 1]["done_total"],
            self.statuses["two", 1]["units_total"],
        )

    def test_results_match_the_database(self):
        """results.jsonl's fitted groups equal the database's fits."""
        lines = [
            json.loads(line)
            for line in (self.root / "fits" / "two" / "results.jsonl")
            .read_text()
            .splitlines()
        ]
        self.assertEqual(
            sum(line["fitted"] for line in lines),
            len(_contents(self.root / "two.rocksdb")),
        )
        self.assertEqual({line["variable"] for line in lines}, {"rain", "temp"})

    def test_aggregates_dont_depend_on_the_split(self):
        """Every count and histogram is the same from one pod as from two."""
        timing = {
            "seconds",
            "wall_s",
            "groups_per_s",
            "fits_per_s",
            "pods",
            "peak_gpu_bytes",
        }

        def read(run):
            path = self.root / "fits" / run / "results.jsonl"
            lines = [json.loads(line) for line in path.read_text().splitlines()]
            return [
                {k: v for k, v in line.items() if k not in timing} for line in lines
            ]

        self.assertEqual(read("one"), read("two"))

    def test_a_rerun_does_only_what_isnt_done(self):
        """A rerun does nothing; deleting one done marker redoes only that unit."""
        config = worker.Config.from_environment(
            _env(self.root, "one", "dense_sample", 0, 1)
        )
        with mock.patch.object(worker, "fit_unit", wraps=worker.fit_unit) as fitted:
            worker.run(config)
            self.assertEqual(fitted.call_count, 0)
            first = json.loads((self.root / "fits" / "one" / "units.json").read_text())[
                "units"
            ][0]["id"]
            os.remove(units.done_path(config.fits, "one", first))
            worker.run(config)
            self.assertEqual([c.args[2]["id"] for c in fitted.call_args_list], [first])

    def test_merge_refuses_an_incomplete_run(self):
        """A run with a unit not done can't be merged."""
        config = worker.Config.from_environment(
            _env(self.root, "one", "dense_sample", 0, 1)
        )
        done = units.done_path(config.fits, "one", "temp-0000000-0000004")
        saved = done.read_text()
        done.unlink()
        try:
            with self.assertRaisesRegex(merge.Incomplete, "1 of 6 units"):
                merge.merge(config)
        finally:
            done.write_text(saved)

    def test_restart_guard_and_deadline(self):
        """Past MAX_STARTS a pod stops; near its deadline it doesn't start a unit."""
        env = _env(self.root, "guarded", "dense_sample", 0, 1)
        config = worker.Config.from_environment(env)
        for _ in range(worker.MAX_STARTS):
            self.assertIsNone(worker.count_start(config))
        status = worker.run(config)
        self.assertEqual(status["state"], "stopped")
        self.assertIn("started 4 times", status["reason"])
        # With the deadline already here, the first unit still runs (no unit time is
        # known yet), and the pod stops before the second
        late = worker.Config.from_environment(
            _env(
                self.root, "late", "dense_sample", 0, 1, BENCH_DEADLINE=str(time.time())
            )
        )
        status = worker.run(late)
        self.assertEqual((status["state"], status["done_here"]), ("deadline", 1))


class EntryTest(absltest.TestCase):
    """The entrypoint's roles and exit codes."""

    def test_unknown_role(self):
        """An unknown role is refused."""
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(entry.main(["fit"]), 2)

    def test_incomplete_merge_exit_code(self):
        """Merging a run with a unit not done exits INCOMPLETE and says so in status.json."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample.write_dense_sample(root)
            env = _env(root, "r", "dense_sample", 0, 1)
            units.write_units(
                root / "fits",
                "r",
                {
                    "dataset": "dense_sample",
                    "plan_sha256": LOCAL.sha256,
                    "units": [{"id": "temp-0000000-0000004"}],
                    "variables": {},
                },
            )
            with (
                mock.patch.dict(os.environ, env, clear=False),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(entry.main(["merge"]), entry.INCOMPLETE)
            status = json.loads((root / "results" / "r-0" / "status.json").read_text())
            self.assertEqual(status["state"], "incomplete")
            self.assertTrue((root / "results" / "r-0" / "manifest.json").is_file())


if __name__ == "__main__":
    absltest.main()
