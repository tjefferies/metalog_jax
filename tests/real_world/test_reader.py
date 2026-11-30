# Copyright: Travis Jefferies 2026
"""Tests for reading the zarr stores: dense and ragged batches, filters and tables."""

from unittest import mock

import numpy as np
import zarr
from absl.testing import absltest

from benchmarks.real_world.data import reader, sample
from tests.real_world.stores import SampleStores


class DenseTest(SampleStores):
    """Dense batches match the generator's values."""

    def _read(self, variable: str, apply_filter: bool = True) -> np.ndarray:
        batches = list(
            reader.dense_batches(
                self.dense, variable, 0, sample.DENSE_LOCATIONS, apply_filter
            )
        )
        self.assertEqual([b.first_location for b in batches], [0, 4, 8])
        return np.concatenate([b.values for b in batches])

    def test_values_unpack_to_the_truth(self):
        """Unpacked values equal the generator's, to the 0.1 resolution."""
        truth = sample.dense_truth()
        np.testing.assert_allclose(self._read("temp"), truth["temp"], atol=1e-4)
        np.testing.assert_allclose(
            self._read("rain", apply_filter=False), truth["rain"], atol=1e-4
        )

    def test_read_filter_removes_zeros(self):
        """The > 0 read filter on rain leaves only wet days."""
        rain, truth = self._read("rain"), sample.dense_truth()["rain"]
        self.assertFalse(np.any(rain[np.isfinite(rain)] <= 0))
        np.testing.assert_array_equal(np.isfinite(rain), truth > 0)

    def test_raw_counts_are_before_the_filter(self):
        """raw_counts counts every present value, zeros included."""
        batches = list(
            reader.dense_batches(self.dense, "rain", 0, sample.DENSE_LOCATIONS)
        )
        counts = np.concatenate([b.raw_counts for b in batches])
        np.testing.assert_array_equal(
            counts, np.isfinite(sample.dense_truth()["rain"]).sum(axis=2)
        )

    def test_fill_and_edge_groups(self):
        """Fill, short, constant and short-month groups come back as written."""
        temp = self._read("temp")
        self.assertTrue(np.all(np.isnan(temp[sample.EMPTY_GROUP])))
        self.assertEqual(
            int(np.isfinite(temp[sample.SHORT_GROUP]).sum()), sample.SHORT_DAYS
        )
        constant = temp[sample.CONSTANT_GROUP]
        np.testing.assert_allclose(
            np.unique(constant[np.isfinite(constant)]), [sample.ICE_FLOOR], atol=1e-4
        )
        # 2023-02 has 28 days, so its last three slots are fill
        self.assertTrue(np.all(np.isnan(temp[3, 1, 28:])))

    def test_a_range_inside_a_chunk(self):
        """A location range inside one chunk reads just that range."""
        batches = list(reader.dense_batches(self.dense, "temp", 5, 7))
        self.assertEqual(
            [(b.first_location, b.values.shape[0]) for b in batches], [(5, 2)]
        )

    def test_tables(self):
        """Variables, months, coordinates and stations are read from the store."""
        self.assertEqual(
            reader.variables(self.dense), {"rain": "dense", "temp": "dense"}
        )
        self.assertEqual(
            (reader.first_year(self.dense), reader.n_months(self.dense)), (2023, 24)
        )
        self.assertEqual(reader.n_locations(self.dense, "temp"), sample.DENSE_LOCATIONS)
        _, longitude = reader.coordinates(self.dense, "temp")
        self.assertEqual(longitude[-1], -179.95)
        ids, location = reader.stations(self.dense, "temp")
        self.assertEqual((ids[-1], location[-1]), ("ST010", 3))
        self.assertEqual(
            reader.attributes(self.dense, "rain")["read_filter"],
            {"op": ">", "value": 0},
        )


class RaggedTest(SampleStores):
    """Ragged batches cover every group once, within the value budget."""

    BUDGET = 2000

    def test_every_group_once_in_order(self):
        """Batches hold every group once, in (location, month) order."""
        truth = sample.ragged_truth()
        batches = list(
            reader.ragged_batches(
                self.ragged, "ozone", 0, sample.RAGGED_LOCATIONS, self.BUDGET
            )
        )
        location = np.concatenate([b.location for b in batches])
        month = np.concatenate([b.month for b in batches])
        np.testing.assert_array_equal(location, truth["location"])
        np.testing.assert_array_equal(month, truth["month"])
        values = np.concatenate([b.values for b in batches])
        np.testing.assert_array_equal(values, truth["values"])
        for b in batches:
            self.assertEqual(b.offsets[-1], len(b.values))
            np.testing.assert_array_equal(np.diff(b.offsets), b.raw_counts)

    def test_value_budget(self):
        """A batch stays within the budget unless it's a single larger group."""
        for b in reader.ragged_batches(
            self.ragged, "ozone", 0, sample.RAGGED_LOCATIONS, self.BUDGET
        ):
            self.assertTrue(len(b.values) <= self.BUDGET or len(b.location) == 1)

    def test_a_location_range(self):
        """A location range reads only its groups; an empty range reads none."""
        truth = sample.ragged_truth()
        batches = list(reader.ragged_batches(self.ragged, "ozone", 2, 4, self.BUDGET))
        location = np.concatenate([b.location for b in batches])
        np.testing.assert_array_equal(
            location,
            truth["location"][(truth["location"] >= 2) & (truth["location"] < 4)],
        )
        self.assertEqual(
            list(reader.ragged_batches(self.ragged, "ozone", 3, 3, self.BUDGET)), []
        )

    def test_read_filter_compacts_groups(self):
        """A read filter drops values and shrinks each group's offsets."""
        store = zarr.open_group(
            str(self.root / "zarr" / "ragged_sample.zarr"), mode="r+"
        )
        store["ozone/values"].attrs["read_filter"] = {"op": ">", "value": 40}
        try:
            batches = list(
                reader.ragged_batches(
                    store, "ozone", 0, sample.RAGGED_LOCATIONS, self.BUDGET
                )
            )
        finally:
            del store["ozone/values"].attrs["read_filter"]
        values = np.concatenate([b.values for b in batches])
        truth = sample.ragged_truth()["values"]
        np.testing.assert_array_equal(values, truth[truth > 40])
        for b in batches:
            self.assertEqual(b.offsets[-1], len(b.values))
            self.assertTrue(np.all(np.diff(b.offsets) <= b.raw_counts))

    def test_tables(self):
        """A ragged variable's own location and monitor tables are read."""
        self.assertEqual(reader.variables(self.ragged), {"ozone": "ragged"})
        self.assertEqual(
            reader.n_locations(self.ragged, "ozone"), sample.RAGGED_LOCATIONS
        )
        ids, location = reader.stations(self.ragged, "ozone")
        self.assertEqual(list(location), [0, 1, 2, 3, 4, 4, 4])
        self.assertTrue(ids[0].startswith("06-037-"))


class OpenTest(absltest.TestCase):
    """An incomplete store is refused."""

    def test_incomplete_store(self):
        """A store whose root isn't marked complete raises."""
        with mock.patch.object(zarr, "open_group") as opened:
            opened.return_value.attrs = {"complete": False}
            with self.assertRaisesRegex(ValueError, "isn't complete"):
                reader.open_store("/nowhere.zarr")


if __name__ == "__main__":
    absltest.main()
