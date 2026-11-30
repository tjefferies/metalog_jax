# Copyright: Travis Jefferies 2026
"""Tests for loading and checking the run plan."""

import copy
import json

from absl.testing import absltest

from benchmarks.real_world import plan


class PlanTest(absltest.TestCase):
    """The shipped plans load, and bad plans fail with a clear message."""

    def setUp(self):
        """Keep a copy of the shipped plan to break."""
        super().setUp()
        self.raw = json.loads(plan.DEFAULT_PLAN.read_text())

    def _fails(self, change, message: str):
        raw = copy.deepcopy(self.raw)
        change(raw)
        with self.assertRaisesRegex(ValueError, message):
            plan.from_dict(raw)

    def test_shipped_plan(self):
        """plan.json covers every dataset, with Feasible parameters per variable."""
        loaded = plan.load()
        self.assertEqual(
            set(loaded.datasets), {"epa", "gridmet", "oisst", "ghcn", "isd"}
        )
        self.assertEqual(loaded.term_counts, (3, 5, 7, 9, 12))
        ozone = loaded.datasets["epa"].variables["ozone"]
        self.assertTrue(ozone.lower_bounded)
        params = ozone.params(5)
        self.assertEqual(params.boundedness.name, "STRICTLY_LOWER_BOUND")
        self.assertEqual(params.method.name, "Feasible")
        self.assertEqual(loaded.datasets["oisst"].variables["sst"].floor, -1.8)

    def test_local_plan(self):
        """plan.local.json points at the sample stores."""
        loaded = plan.load(plan.DEFAULT_PLAN.with_name("plan.local.json"))
        self.assertEqual(set(loaded.datasets), {"dense_sample", "ragged_sample"})

    def test_digest_is_canonical(self):
        """The digest doesn't depend on key order or spacing."""
        shuffled = json.loads(
            json.dumps(self.raw, indent=4),
            object_pairs_hook=lambda p: dict(reversed(p)),
        )
        self.assertEqual(
            plan.from_dict(shuffled).sha256, plan.from_dict(self.raw).sha256
        )
        self.assertEqual(plan.loads(plan.load().canonical()).sha256, plan.load().sha256)

    def test_bad_plans(self):
        """Each mistake is named."""
        self._fails(lambda r: r.update(term_counts=[5, 3]), "ascending")
        self._fails(lambda r: r.update(term_counts=[2, 3]), "start at 3")
        self._fails(lambda r: r.update(min_distinct=4), "smallest term count")
        self._fails(
            lambda r: r["datasets"]["epa"]["variables"]["ozone"].update(
                boundedness="LOW"
            ),
            "boundedness",
        )
        self._fails(
            lambda r: r["datasets"]["epa"]["variables"]["ozone"].pop("lower_bound"),
            "needs a lower_bound",
        )
        self._fails(
            lambda r: r["datasets"]["isd"]["variables"]["air_temperature"].update(
                resolution=0
            ),
            "resolution",
        )
        self._fails(
            lambda r: r["datasets"]["gridmet"]["variables"]["pr"].update(min_count=2),
            "below min_distinct",
        )
        self._fails(
            lambda r: r["report"]["sample"]["isd"].update(month="2023-7"), "YYYY-MM"
        )
        self._fails(
            lambda r: r["report"]["sample"]["isd"].update(variable="tmax"),
            "no such variable",
        )
        self._fails(lambda r: r.pop("batch_groups"), "batch_groups is missing")


if __name__ == "__main__":
    absltest.main()
