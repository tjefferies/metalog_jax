# Copyright: Travis Jefferies 2026
"""Tests for the fits database: keys, values, metadata, queries and the CLI."""

import contextlib
import io
import json
import tempfile
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from absl.testing import absltest
from rocksdict import Rdict
from scipy.stats import norm

from benchmarks.real_world.fitsdb import __main__ as cli
from benchmarks.real_world.fitsdb import query, schema
from metalog_jax.base import MetalogBoundedness, MetalogFitMethod, MetalogParameters
from metalog_jax.grid_search import fit_grid
from metalog_jax.utils import DEFAULT_Y

TERMS = (3, 5, 7, 9, 12)
FIRST_YEAR, MONTHS = 1980, 552
# Location 3 and 4 sit either side of the date line
LOCATIONS = np.array(
    [[34.05, -118.24], [40.71, -74.0], [0.0, 0.0], [0.0, 179.95], [0.0, -179.95]]
)
STATIONS = {"06-037-1103-1": 0, "36-061-0135-1": 1, "USW00023174": 0}


def _normal_fit() -> np.ndarray:
    """A 5-term OLS fit to normal(10, 2)'s quantiles at DEFAULT_Y."""
    y = np.asarray(DEFAULT_Y)
    x = jnp.asarray(norm.ppf(y, loc=10, scale=2))
    params = MetalogParameters(
        boundedness=MetalogBoundedness.UNBOUNDED,
        lower_bound=0.0,
        upper_bound=0.0,
        method=MetalogFitMethod.OLS,
        num_terms=5,
    )
    return np.asarray(fit_grid(x, jnp.asarray(y), params).metalog.a)


class FitsDbTest(absltest.TestCase):
    """A small database: two variables, five locations, a few months each."""

    @classmethod
    def setUpClass(cls):
        """Write the metadata and some fits, out of key order, then reopen read-only."""
        super().setUpClass()
        cls._tmp = tempfile.TemporaryDirectory()
        cls.path = Path(cls._tmp.name) / "test.rocksdb"
        cls.coefficients = np.zeros(12)
        cls.coefficients[:5] = _normal_fit()
        db = Rdict(str(cls.path), options=schema.options())
        variables = {
            0: {"name": "ozone", "units": "ppb", "boundedness": "UNBOUNDED"},
            1: {"name": "pm25", "units": "ug/m3", "boundedness": "UNBOUNDED"},
        }
        entries = schema.meta_entries(
            dataset="test",
            term_counts=TERMS,
            variables=variables,
            first_year=FIRST_YEAR,
            n_months=MONTHS,
            coordinates={c: (LOCATIONS[:, 0], LOCATIONS[:, 1]) for c in variables},
            stations={0: STATIONS},
            digests={"plan_sha256": "p", "inputs_digest": "i", "image": "img"},
            created="2026-11-29T00:00:00+00:00",
        )
        for key, value in entries.items():
            db[key] = value
        cls.months = [530, 2, 531, 0, 551]
        for variable in (1, 0):
            for location in (4, 0, 3):
                locs = np.full(len(cls.months), location)
                keys = schema.encode_keys(variable, locs, np.array(cls.months))
                values = schema.encode_values(
                    num_terms=np.full(len(keys), 5),
                    method=np.array([0, 1, 0, 1, 0]),
                    boundedness="UNBOUNDED",
                    lower=0.0,
                    upper=0.0,
                    ks=np.linspace(0.01, 0.05, len(keys)),
                    n=np.full(len(keys), 31),
                    ks_by_terms=np.full((len(keys), len(TERMS)), 0.1),
                    ols_feasible=np.ones((len(keys), len(TERMS)), bool),
                    coefficients=np.tile(cls.coefficients, (len(keys), 1)),
                )
                for key, value in zip(keys, values, strict=True):
                    db[key] = value
        db.close()
        cls.db = query.open_fits(cls.path)
        cls.meta = schema.read_meta(cls.db)

    @classmethod
    def tearDownClass(cls):
        """Close and remove the database."""
        cls.db.close()
        cls._tmp.cleanup()
        super().tearDownClass()

    def test_keys_iterate_in_time_order(self):
        """Keys come back sorted by variable, location, then month; metadata last."""
        decoded = []
        for key in self.db.keys():
            if key.startswith(schema.META):
                break
            decoded.append(schema.decode_key(key))
        self.assertEqual(decoded, sorted(decoded))
        self.assertEqual(len(decoded), 2 * 3 * len(self.months))
        self.assertTrue(
            all(k.startswith(schema.META) for k in list(self.db.keys())[len(decoded) :])
        )

    def test_metadata_round_trips(self):
        """read_meta gives back what meta_entries wrote."""
        meta = self.meta
        self.assertEqual(
            (meta["dataset"], meta["first_year"], meta["n_months"]),
            ("test", FIRST_YEAR, MONTHS),
        )
        self.assertEqual(meta["by_name"], {"ozone": 0, "pm25": 1})
        np.testing.assert_array_equal(meta["locations"][0], LOCATIONS)
        self.assertEqual(meta["stations"][0], STATIONS)
        self.assertEqual(meta["layout"]["term_counts"], list(TERMS))
        self.assertEqual(meta["plan_sha256"], "p")

    def test_parse_forms(self):
        """Coordinates, stations, years, months, ranges and no time all parse."""
        q = query.parse(self.meta, "ozone 34.05,-118.24 2024-03")
        self.assertEqual((q.location, q.first_month, q.last_month), (0, 530, 530))
        self.assertLess(q.distance_km, 0.01)
        q = query.parse(self.meta, "ozone station:36-061-0135-1 2024")
        self.assertEqual(
            (q.location, q.first_month, q.last_month, q.distance_km), (1, 528, 539, 0.0)
        )
        q = query.parse(self.meta, "pm25 0.1,0.1 1980-01..1980-03")
        self.assertEqual(
            (q.code, q.location, q.first_month, q.last_month), (1, 2, 0, 2)
        )
        q = query.parse(self.meta, "ozone 34,-118")
        self.assertEqual((q.first_month, q.last_month), (0, MONTHS - 1))

    def test_nearest_across_the_date_line(self):
        """The nearest location is found by great-circle distance, across 180°."""
        self.assertEqual(query.parse(self.meta, "ozone 0,179.999").location, 3)
        self.assertEqual(query.parse(self.meta, "ozone 0,-179.999").location, 4)
        self.assertEqual(query.parse(self.meta, "ozone 0.5,180").location, 3)

    def test_bad_queries(self):
        """Mistakes are named."""
        for text, message in [
            ("so2 34,-118", "no variable"),
            ("ozone station:nope", "no station"),
            ("ozone 34;-118", "isn't '<lat>,<lon>'"),
            ("ozone 34,-118 2030-01", "outside the store"),
            ("ozone 34,-118 2024-13", "isn't a month"),
            ("ozone 34,-118 2024-05..2024-01", "ends before it starts"),
            ("ozone", "expected"),
        ]:
            with self.subTest(text), self.assertRaisesRegex(ValueError, message):
                query.parse(self.meta, text)

    def test_describe_and_scan(self):
        """A range scan returns its months in order, described in plain text."""
        q = query.parse(self.meta, "ozone 34.05,-118.24 2024-01..2025-12")
        found = list(query.scan(self.db, self.meta, q))
        texts = [query.describe(self.meta, key) for key, _ in found]
        self.assertEqual(
            texts,
            [
                "ozone 34.0500,-118.2400 2024-03 (location 0)",
                "ozone 34.0500,-118.2400 2024-04 (location 0)",
                "ozone 34.0500,-118.2400 2025-12 (location 0)",
            ],
        )
        self.assertEqual([r["method"] for _, r in found], ["ols", "ols", "ols"])
        self.assertLen(list(query.scan(self.db, self.meta, q, limit=2)), 2)

    def test_iter_location_rebuilds_the_fit(self):
        """Each month's Metalog has the stored fit's quantiles."""
        months = []
        for month, record, metalog in query.iter_location(
            self.db, self.meta, "ozone 0,180"
        ):
            months.append(month)
            ppf = np.asarray(metalog.ppf(jnp.asarray([0.1, 0.5, 0.9])))
            np.testing.assert_allclose(
                ppf, norm.ppf([0.1, 0.5, 0.9], loc=10, scale=2), atol=0.02
            )
            self.assertEqual(record["coefficients"], self.coefficients[:5].tolist())
        self.assertEqual(
            months, ["1980-01", "1980-03", "2024-03", "2024-04", "2025-12"]
        )

    def test_cli(self):
        """The CLI prints one JSON line per fit, and --info describes the database."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main([str(self.path), "pm25 station:x"]), 2)
        self.db.close()
        try:
            out = io.StringIO()
            with (
                contextlib.redirect_stdout(out),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(
                    cli.main([str(self.path), "ozone 0,-179.95 1980", "--limit", "2"]),
                    0,
                )
            lines = [json.loads(line) for line in out.getvalue().splitlines()]
            self.assertEqual(
                [line["key"] for line in lines],
                [
                    "ozone 0.0000,-179.9500 1980-01 (location 4)",
                    "ozone 0.0000,-179.9500 1980-03 (location 4)",
                ],
            )
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(cli.main([str(self.path), "--info"]), 0)
            self.assertEqual(json.loads(out.getvalue())["months"], "1980-01..2025-12")
        finally:
            type(self).db = query.open_fits(self.path)


if __name__ == "__main__":
    absltest.main()
