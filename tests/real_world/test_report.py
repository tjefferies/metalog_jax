# Copyright: Travis Jefferies 2026
"""Tests for the report: collecting on the merge pod, and rendering REPORT.md."""

import importlib.util
import json
import re
import tempfile
from pathlib import Path

import numpy as np
from absl.testing import absltest

from benchmarks.real_world import plan as plans
from benchmarks.real_world.data import reader, sample
from benchmarks.real_world.fitsdb import query, schema
from benchmarks.real_world.report import collect
from benchmarks.real_world.run import merge, units, worker

LOCAL_PLAN = plans.DEFAULT_PLAN.with_name("plan.local.json")
HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None


class ReportTest(absltest.TestCase):
    """Both sample datasets fit, merged, collected and rendered."""

    @classmethod
    def setUpClass(cls):
        """Fit and merge both sample stores, as fetched runs would be laid out."""
        super().setUpClass()
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        sample.write_dense_sample(cls.root)
        sample.write_ragged_sample(cls.root)
        cls.bundles, cls.configs = {}, {}
        for dataset in ("dense_sample", "ragged_sample"):
            run = f"r-{dataset}"
            config = worker.Config.from_environment(
                {
                    "BENCH_RUN_ID": run,
                    "BENCH_DATASET": dataset,
                    "BENCH_PLAN": str(LOCAL_PLAN),
                    "BENCH_DATA": str(cls.root),
                    "BENCH_FITS": str(cls.root / "fits"),
                    "BENCH_RESULTS": str(cls.root / "fetched" / run),
                    "BENCH_SCRATCH": str(cls.root / "scratch"),
                    "BENCH_GPU": "cpu",
                }
            )
            worker.run(config)
            merge.merge(config)
            cls.configs[dataset] = config
            cls.bundles[dataset] = json.loads(
                (config.results / f"report-{dataset}.json").read_text()
            )

    @classmethod
    def tearDownClass(cls):
        """Remove the stores, fits and report."""
        cls._tmp.cleanup()
        super().tearDownClass()

    def test_preview_is_what_the_reader_loads(self):
        """The preview's groups are the store's first groups, values and all."""
        store = reader.open_store(self.root / "zarr" / "dense_sample.zarr")
        preview = self.bundles["dense_sample"]["variables"]["rain"]["preview"]
        expected = list(collect._groups(store, "rain", 0, sample.DENSE_LOCATIONS))[
            : collect.PREVIEW_GROUPS
        ]
        self.assertLen(preview, collect.PREVIEW_GROUPS)
        for row, (location, month, values) in zip(preview, expected, strict=True):
            self.assertEqual(
                (row["location"], row["month"]),
                (location, query.month_text(month, 2023)),
            )
            np.testing.assert_allclose(row["values"], values[: collect.PREVIEW_VALUES])
            self.assertEqual(row["count"], len(values))
        self.assertEqual(preview[0]["stations"], ["ST000"])

    def test_sample_group_is_that_groups_values(self):
        """The sample's raw values are exactly its group's, and its fit is the database's."""
        s = self.bundles["ragged_sample"]["sample"]
        truth = sample.ragged_truth()
        month = query.month_index(s["month"], 2023)
        g = np.flatnonzero(
            (truth["location"] == s["location"]) & (truth["month"] == month)
        )[0]
        offsets = np.concatenate([[0], np.cumsum(truth["count"])])
        np.testing.assert_array_equal(
            s["values"], truth["values"][offsets[g] : offsets[g + 1]]
        )
        self.assertEqual(s["fit"]["n"], len(s["values"]))
        self.assertLen(s["fitted"], len(collect.QUANTILE_LEVELS))
        self.assertTrue(np.all(np.diff(s["curve"]["x"]) > 0))

    def test_series_is_in_time_order(self):
        """The sample series runs month by month, each with three percentiles."""
        series = self.bundles["dense_sample"]["sample"]["series"]
        months = [m["month"] for m in series]
        self.assertEqual(months, sorted(months))
        self.assertTrue(
            all(
                m["quantiles"][0] < m["quantiles"][1] < m["quantiles"][2]
                for m in series
            )
        )

    def test_a_month_without_a_fit_falls_back_and_says_so(self):
        """A sample month with no fit uses the location's latest earlier fit, with a note."""
        db = query.open_fits(merge.database_path(self.configs["dense_sample"]))
        try:
            meta = schema.read_meta(db)
            store = reader.open_store(self.root / "zarr" / "dense_sample.zarr")
            empty_location, empty_month = sample.EMPTY_GROUP
            latitude, longitude = reader.coordinates(store, "temp")
            requested = {
                "variable": "temp",
                "latitude": float(latitude[empty_location]),
                "longitude": float(longitude[empty_location]),
                "month": query.month_text(empty_month, 2023),
            }
            block = collect._sample(
                store,
                db,
                meta,
                requested,
                (latitude, longitude),
                collect._station_names(store, "temp"),
            )
        finally:
            db.close()
        self.assertIn("has no fit here", block["note"])
        self.assertEqual(block["month"], query.month_text(empty_month - 1, 2023))

    def test_bundle_matches_the_run(self):
        """The bundle's totals and timing agree with the run's results."""
        bundle = self.bundles["dense_sample"]
        fitted = sum(r["fitted"] for r in bundle["results"])
        facts = sum(v["facts"]["fitted"] for v in bundle["variables"].values())
        self.assertEqual(fitted, facts)
        done = units.read_done(self.root / "fits", "r-dense_sample")
        self.assertEqual(bundle["timing"]["units"], len(done))

    @absltest.skipUnless(
        HAS_MATPLOTLIB, "rendering needs matplotlib (make test-real-world adds it)"
    )
    def test_render_writes_every_section_and_chart(self):
        """REPORT.md has every section, its charts exist, and it names no issues or home paths."""
        from benchmarks.real_world.report import render

        out = self.root / "out"
        path = render.render(self.root / "fetched", out)
        text = path.read_text()
        for heading in (
            "## Summary",
            "## Setup and reproducibility",
            "## dense_sample",
            "## ragged_sample",
            "### Data preview",
            "### Sample group",
            "### Sample series (drift)",
            "### Fit results",
            "## Across datasets",
            "## Caveats and next steps",
        ):
            self.assertIn(heading, text)
        for chart in re.findall(r'src(?:set)?="([^"]+)"', text):
            self.assertTrue((out / chart).is_file(), chart)
        self.assertIsNone(re.search(r"#\d", text))
        self.assertNotIn(str(Path.home()), text)
        again = render.render(self.root / "fetched", self.root / "out2")
        self.assertEqual(again.read_text(), text)


if __name__ == "__main__":
    absltest.main()
