# Copyright: Travis Jefferies 2026
"""Tests for the Feasible grid, per-group selection, and isolating uncertified fits."""

import numpy as np
from absl.testing import absltest
from jax.experimental import checkify

from benchmarks.real_world import plan as plans
from benchmarks.real_world.data import reader, sample
from benchmarks.real_world.fit import fallback, prepare
from metalog_jax.metalog import Metalog
from metalog_jax.utils import DEFAULT_Y
from tests.real_world.stores import SampleStores

LOCAL = plans.load(plans.DEFAULT_PLAN.with_name("plan.local.json"))
RAIN = LOCAL.datasets["dense_sample"].variables["rain"]
SETTINGS = prepare.settings_for(RAIN, LOCAL)


class FitBatchTest(SampleStores):
    """One real batch of wet-day rain: few values, so the fallback runs often."""

    @classmethod
    def setUpClass(cls):
        """Prepare and fit the first batch once, for every test."""
        super().setUpClass()
        b = next(reader.dense_batches(cls.dense, "rain", 0, sample.DENSE_CHUNK))
        rows = next(
            prepare.dense_rows(
                b.values, b.raw_counts, b.first_location, 1, LOCAL.batch_groups
            )
        )
        cls.prepared = prepare.prepare(rows.values, rows.group_id, SETTINGS)
        cls.fits = fallback.fit_batch(
            cls.prepared,
            RAIN.params(5),
            LOCAL.term_counts,
            prepare.dummy_quantiles(SETTINGS),
        )
        cls.fitted = cls.fits.skip == prepare.Skip.FITTED

    def test_chosen_fit_is_the_best_eligible(self):
        """Each group's term count is eligible, with the lowest KS among those."""
        f, eligible = self.fits, np.asarray(self.prepared.eligible)
        index = np.searchsorted(LOCAL.term_counts, f.num_terms)
        rows = np.arange(len(index))
        self.assertTrue(np.all(eligible[rows, index]))
        best = np.where(eligible, f.ks_by_terms, np.inf).min(axis=1)
        np.testing.assert_array_equal(f.ks, best)

    def test_method_matches_iterations(self):
        """A fit is the fallback's exactly where the exchange method ran for it."""
        f = self.fits
        index = np.searchsorted(LOCAL.term_counts, f.num_terms)
        ran = f.iterations[np.arange(len(index)), index] > 0
        np.testing.assert_array_equal(f.method == fallback.METHOD_FALLBACK, ran)
        np.testing.assert_array_equal(f.ols_feasible, f.iterations == 0)
        self.assertGreater(
            int((f.method[self.fitted] == fallback.METHOD_FALLBACK).sum()), 0
        )

    def test_chosen_fits_are_valid_and_zero_padded(self):
        """A rebuilt fit is increasing at DEFAULT_Y, and its padding is zero."""
        f = self.fits
        for i in np.flatnonzero(self.fitted)[:8]:
            k = int(f.num_terms[i])
            metalog = Metalog(metalog_params=RAIN.params(k), a=f.coefficients[i, :k])
            q = np.asarray(metalog.ppf(np.asarray(DEFAULT_Y)))
            self.assertTrue(np.all(np.diff(q) > 0))
            self.assertTrue(np.all(np.abs(f.coefficients[i, k:]) == 0))

    def test_skips_pass_through(self):
        """Rows prepare skipped keep their reason; nothing is marked uncertified."""
        np.testing.assert_array_equal(self.fits.skip, np.asarray(self.prepared.skip))


class BisectionTest(absltest.TestCase):
    """Uncertified rows are found by bisection, at the batch's shape."""

    def test_finds_exactly_the_failing_rows(self):
        """Only rows carrying the marker are reported, and shapes never change."""
        rows, width, bad = 64, 4, {5, 6, 41}
        x = (
            np.tile(np.arange(width, dtype=np.float64), (rows, 1))
            + np.arange(rows)[:, None]
        )
        marker = -1.0
        x[list(bad), 0] = marker
        dummy = np.zeros(width)
        shapes = set()

        def fit(batch):
            batch = np.asarray(batch)
            shapes.add(batch.shape)
            if np.any(batch[:, 0] == marker):
                raise checkify.JaxRuntimeError("not certified")

        found = fallback._uncertified(
            x, np.arange(rows), np.array([], dtype=np.int64), dummy, fit
        )
        self.assertEqual(set(found), bad)
        self.assertEqual(shapes, {(rows, width)})


if __name__ == "__main__":
    absltest.main()
