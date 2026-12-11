# Copyright: Travis Jefferies 2026
"""Tests for saving and loading empirical beta copula models.

A fitted model serializes with ``model.dumps()`` and ``model.save(path)``, and
loads with the classmethods ``MetalogCopula.loads(s)`` and
``MetalogCopula.load(path)``, which dispatch on the saved ``family``
(contracts/python-api.md § MetalogCopula). The file is the joint model object
of contracts/json-format.md § Joint model:

- ``format`` ``"metalog_jax.copula"``, ``format_version`` 1, and the enums
  ``family`` and ``estimator`` by integer value;
- ``variable_ids``, and one ``{"type", "model"}`` entry per marginal, where
  ``model`` is ``json.loads(marginal.dumps())``;
- for ``EMPIRICAL_BETA``, ``parameters`` holding exactly ``num_rows``, the
  unpadded ``ranks`` in row order, and ``row_stream_id``.

The tests cover the round trip (FR-007, FR-026), what the file holds and
leaves out (SC-005), reloading after ``_RankPadding.MIN_ROWS`` changes
(FR-028), the loading rules of contracts/json-format.md § Loading rules (key
checks, re-certified marginals, stream IDs checked as the fit checks them
(FR-018), and ranks checked by the model's constructor), and the batched-model
rejection.

Tuning Enums are patched by setting a member's ``_value_``, which is what
``.value`` reads, with JAX's caches cleared around each patch.

"Identical" means bit-for-bit, asserted with ``numpy.testing.assert_array_equal``
(research.md R22). A reload under a new padding is held to the tolerances table
instead, because a new padding changes the shapes that sums reduce over.
"""

import contextlib
import json
import tempfile
from pathlib import Path
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from jax.experimental import checkify
from scipy import stats

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogParameters,
    MetalogRandomVariableParameters,
    SPTMetalogParameters,
)
from metalog_jax.copula.base import MetalogCopula
from metalog_jax.copula.empirical_beta import EmpiricalBetaMetalogCopula
from metalog_jax.copula.enums import CopulaFamily, DependenceEstimator, _RankPadding
from metalog_jax.copula.fit import fit_copula
from metalog_jax.utils import JaxUniformDistributionParameters

_SEED = 20261211
_SAMPLE_SEED = 7
_NUM_ROWS = 200
_IDS = (101, 205, 330)
_ROW_STREAM_ID = 331
_NUM_TERMS = 5
_SPT_ALPHA = 0.1
_NUM_POINTS = 25
_SAMPLE_SIZE = 50

_FORMAT = "metalog_jax.copula"
_FORMAT_VERSION = 1
_TOP_LEVEL_KEYS = (
    "format",
    "format_version",
    "family",
    "estimator",
    "variable_ids",
    "marginals",
    "parameters",
)
_PARAMETER_KEYS = ("num_rows", "ranks", "row_stream_id")
_MARGINAL_ENTRY_KEYS = ("type", "model")

# n = 200 pads to 256 by default and to 1,024 under this minimum.
_LARGE_MIN_ROWS = 1024

_COPULA_METHODS = ("copula_logpdf", "copula_pdf", "copula_cdf")
_JOINT_METHODS = ("logpdf", "pdf", "cdf")
_EVALUATORS = _COPULA_METHODS + _JOINT_METHODS
_SAMPLERS = ("rvs", "copula_rvs")

# contracts/python-api.md § Tolerances, for a reload after a tuning Enum
# changed (FR-028), which isn't bit-for-bit (research.md R22):
# - "Empirical beta copula_logpdf and logpdf": absolute 1e-8 on the log density;
# - densities: a relative 1e-8, what an absolute 1e-8 on the log means;
# - "Empirical beta copula_cdf and cdf": absolute 1e-10.
_TOLERANCES = {
    "copula_logpdf": {"atol": 1e-8, "rtol": 0.0},
    "logpdf": {"atol": 1e-8, "rtol": 0.0},
    "copula_pdf": {"atol": 0.0, "rtol": 1e-8},
    "pdf": {"atol": 0.0, "rtol": 1e-8},
    "copula_cdf": {"atol": 1e-10, "rtol": 0.0},
    "cdf": {"atol": 1e-10, "rtol": 0.0},
}

_UNBOUNDED = MetalogParameters(
    boundedness=MetalogBoundedness.UNBOUNDED,
    method=MetalogFitMethod.Feasible,
    lower_bound=0.0,
    upper_bound=0.0,
    num_terms=_NUM_TERMS,
)
_SPT = SPTMetalogParameters(
    boundedness=MetalogBoundedness.UNBOUNDED,
    alpha=_SPT_ALPHA,
    lower_bound=0.0,
    upper_bound=0.0,
)
# One Metalog and one SPTMetalog marginal type, so both tags are written
_ENTRIES = (_UNBOUNDED, _SPT, _UNBOUNDED)


def _correlated_data(rng, num_rows):
    """Three dependent columns: normal, lognormal (positive) and normal."""
    correlation = np.array([[1.0, 0.6, -0.3], [0.6, 1.0, 0.2], [-0.3, 0.2, 1.0]])
    z = rng.standard_normal((num_rows, 3)) @ np.linalg.cholesky(correlation).T
    return np.column_stack([z[:, 0], np.exp(z[:, 1]), z[:, 2]])


def _sampling_params():
    """jax.random sampling parameters with the fixed sample seed."""
    return MetalogRandomVariableParameters(
        prng_params=JaxUniformDistributionParameters(seed=_SAMPLE_SEED),
        size=_SAMPLE_SIZE,
    )


def _outputs(model, data):
    """Every evaluator at fixed points, and every sampler with a fixed seed.

    Args:
        model: The copula model.
        data: The (n, d) data the model was fitted to; its first rows are the
            joint evaluators' points, inside every marginal's support.

    Returns:
        dict: Each method's name mapped to its result as a NumPy array.
    """
    rng = np.random.default_rng(_SEED + 1)
    uniforms = jnp.asarray(rng.uniform(0.01, 0.99, (_NUM_POINTS, len(_IDS))))
    points = jnp.asarray(data[:_NUM_POINTS])
    results = {name: getattr(model, name)(uniforms) for name in _COPULA_METHODS}
    results.update({name: getattr(model, name)(points) for name in _JOINT_METHODS})
    results.update(
        {name: getattr(model, name)(_sampling_params()) for name in _SAMPLERS}
    )
    return {name: np.asarray(value) for name, value in results.items()}


def _assert_outputs_identical(actual, expected):
    """Assert every output bit for bit (research.md R22)."""
    for name, value in expected.items():
        np.testing.assert_array_equal(actual[name], value, err_msg=name)


def _numbers(node):
    """Every number in a parsed JSON value, recursively, as floats."""
    if isinstance(node, dict):
        return [x for value in node.values() for x in _numbers(value)]
    if isinstance(node, list):
        return [x for value in node for x in _numbers(value)]
    if isinstance(node, (int, float)) and not isinstance(node, bool):
        return [float(node)]
    return []


@contextlib.contextmanager
def _temporary_path():
    """A pathlib.Path for a model file in a new temporary directory.

    Yields:
        Path: The file's path; the directory is removed on exit.
    """
    with tempfile.TemporaryDirectory() as directory:
        yield Path(directory) / "model.json"


@contextlib.contextmanager
def _patched_value(member, value):
    """Patch a tuning Enum member's value, with JAX's caches cleared around it.

    Args:
        member: The Enum member.
        value: The value ``.value`` returns while patched.

    Yields:
        None: While the patch is in place.
    """
    with contextlib.ExitStack() as stack:
        stack.callback(jax.clear_caches)
        stack.enter_context(mock.patch.object(member, "_value_", value))
        jax.clear_caches()
        yield


class _FittedModelTestCase(parameterized.TestCase):
    """Fits the shared model once, and saves its JSON."""

    @classmethod
    def setUpClass(cls):
        """Fit a three-variable model with Metalog and SPTMetalog marginals."""
        super().setUpClass()
        cls.data = _correlated_data(np.random.default_rng(_SEED), _NUM_ROWS)
        cls.model = fit_copula(cls.data, list(_ENTRIES), list(_IDS))

    def setUp(self):
        """Save the shared model, so each test fails on its own without dumps."""
        super().setUp()
        self.text = self.model.dumps()

    def _edited(self, edit):
        """The saved JSON after ``edit`` changes its parsed object in place.

        Args:
            edit: A function that takes the parsed object and edits it.

        Returns:
            str: The edited JSON.
        """
        payload = json.loads(self.text)
        edit(payload)
        return json.dumps(payload)


class RoundTripTest(_FittedModelTestCase):
    """A reloaded model gives identical outputs (FR-007, FR-026, SC-005)."""

    @classmethod
    def setUpClass(cls):
        """Evaluate the fitted model once."""
        super().setUpClass()
        cls.expected = _outputs(cls.model, cls.data)

    def test_dumps_then_loads_gives_identical_outputs(self):
        """Every evaluator and sampler is bit-for-bit after dumps and loads."""
        loaded = MetalogCopula.loads(self.text)
        self.assertIsInstance(loaded, EmpiricalBetaMetalogCopula)
        _assert_outputs_identical(_outputs(loaded, self.data), self.expected)

    def test_save_then_load_gives_identical_outputs(self):
        """Every evaluator and sampler is bit-for-bit after save and load."""
        with _temporary_path() as path:
            self.model.save(path)
            loaded = MetalogCopula.load(path)
        self.assertIsInstance(loaded, EmpiricalBetaMetalogCopula)
        _assert_outputs_identical(_outputs(loaded, self.data), self.expected)

    def test_saved_file_holds_the_dumps_text(self):
        """The saved file holds the JSON that dumps returns."""
        with _temporary_path() as path:
            self.model.save(path)
            saved = json.loads(path.read_text())
        self.assertEqual(saved, json.loads(self.text))

    def test_reloaded_model_keeps_its_identifiers_and_ranks(self):
        """IDs, the row stream ID and the padded ranks are identical on reload."""
        loaded = MetalogCopula.loads(self.text)
        for name in ("ranks", "mask", "num_rows", "variable_ids", "row_stream_id"):
            np.testing.assert_array_equal(
                getattr(loaded, name), getattr(self.model, name), err_msg=name
            )
        for name in ("dim", "family", "estimator", "num_padded_rows"):
            self.assertEqual(getattr(loaded, name), getattr(self.model, name))
        self.assertEqual(
            [type(m) for m in loaded.marginals], [type(m) for m in self.model.marginals]
        )


class FileContentsTest(_FittedModelTestCase):
    """What the file holds, and what it leaves out (contracts/json-format.md)."""

    def setUp(self):
        """Parse the saved JSON."""
        super().setUp()
        self.payload = json.loads(self.text)

    def test_envelope_holds_exactly_the_joint_model_keys(self):
        """The top level holds the format, version, enums, IDs, marginals, block."""
        self.assertCountEqual(self.payload, _TOP_LEVEL_KEYS)
        self.assertEqual(self.payload["format"], _FORMAT)
        self.assertEqual(self.payload["format_version"], _FORMAT_VERSION)
        self.assertEqual(self.payload["variable_ids"], list(_IDS))

    @parameterized.named_parameters(
        ("family", "family", CopulaFamily.EMPIRICAL_BETA),
        ("estimator", "estimator", DependenceEstimator.EMPIRICAL_RANKS),
    )
    def test_enums_are_stored_by_integer_value(self, key, member):
        """The family and estimator are written as their Enum's integer value."""
        self.assertIs(type(self.payload[key]), int)
        self.assertEqual(self.payload[key], member.value)

    def test_each_marginal_is_its_own_json_with_a_type_tag(self):
        """Each marginal is {"type": class name, "model": its dumps() parsed}."""
        expected = [
            {"type": type(m).__name__, "model": json.loads(m.dumps())}
            for m in self.model.marginals
        ]
        self.assertEqual(self.payload["marginals"], expected)
        self.assertEqual(
            [entry["type"] for entry in expected], ["Metalog", "SPTMetalog", "Metalog"]
        )

    def test_parameters_hold_only_rows_ranks_and_row_stream(self):
        """No mask, log_beta_norm, lattice_log_norm or padding in the block."""
        parameters = self.payload["parameters"]
        self.assertCountEqual(parameters, _PARAMETER_KEYS)
        self.assertEqual(parameters["num_rows"], _NUM_ROWS)
        self.assertEqual(parameters["row_stream_id"], _ROW_STREAM_ID)
        for name in ("mask", "log_beta_norm", "lattice_log_norm", "num_padded_rows"):
            self.assertNotIn(name, self.text)

    def test_ranks_are_unpadded_average_ranks_in_row_order(self):
        """The ranks are n rows of d average ranks, in the data's row order."""
        expected = stats.rankdata(self.data, method="average", axis=0)
        np.testing.assert_array_equal(self.payload["parameters"]["ranks"], expected)

    def test_no_data_value_is_stored(self):
        """No number in the file equals any of the continuous data's values."""
        stored = set(_numbers(self.payload))
        self.assertEmpty(stored & set(self.data.ravel().tolist()))


class TuningChangeTest(_FittedModelTestCase):
    """A file still loads after _RankPadding changes (FR-028, research.md R22)."""

    @parameterized.named_parameters(*((name, name) for name in _EVALUATORS))
    def test_reload_under_a_new_padding_matches(self, method):
        """Loading under a larger MIN_ROWS repads, within the tolerances table."""
        expected = _outputs(self.model, self.data)[method]
        with _patched_value(_RankPadding.MIN_ROWS, _LARGE_MIN_ROWS):
            loaded = MetalogCopula.loads(self.text)
            actual = _outputs(loaded, self.data)[method]
        self.assertEqual(loaded.num_padded_rows, _LARGE_MIN_ROWS)
        np.testing.assert_allclose(actual, expected, **_TOLERANCES[method])


class EnvelopeErrorsTest(_FittedModelTestCase):
    """Unknown formats, future versions and bad keys raise ValueError."""

    def test_unknown_format_raises_value_error(self):
        """A format other than metalog_jax.copula is rejected."""
        text = self._edited(lambda p: p.update(format="metalog_jax.other"))
        with self.assertRaises(ValueError):
            MetalogCopula.loads(text)

    def test_format_version_above_one_raises_value_error(self):
        """A format_version newer than this reader supports is rejected."""
        text = self._edited(lambda p: p.update(format_version=_FORMAT_VERSION + 1))
        with self.assertRaises(ValueError):
            MetalogCopula.loads(text)

    @parameterized.named_parameters(*((key, key) for key in _TOP_LEVEL_KEYS))
    def test_missing_top_level_key_raises_value_error(self, key):
        """Each joint model key is required."""
        text = self._edited(lambda p: p.pop(key))
        with self.assertRaises(ValueError):
            MetalogCopula.loads(text)

    def test_unknown_top_level_key_raises_value_error(self):
        """A key the format doesn't define is rejected."""
        text = self._edited(lambda p: p.update(data=[[1.0, 2.0, 3.0]]))
        with self.assertRaises(ValueError):
            MetalogCopula.loads(text)

    @parameterized.named_parameters(*((key, key) for key in _PARAMETER_KEYS))
    def test_missing_parameter_key_raises_value_error(self, key):
        """Each empirical beta parameter is required."""
        text = self._edited(lambda p: p["parameters"].pop(key))
        with self.assertRaises(ValueError):
            MetalogCopula.loads(text)

    @parameterized.named_parameters(
        ("mask", "mask", [True] * _NUM_ROWS),
        ("unknown", "df", 4.0),
    )
    def test_unknown_parameter_key_raises_value_error(self, key, value):
        """A key the empirical beta block doesn't define is rejected."""
        text = self._edited(lambda p: p["parameters"].update({key: value}))
        with self.assertRaises(ValueError):
            MetalogCopula.loads(text)

    @parameterized.named_parameters(*((key, key) for key in _MARGINAL_ENTRY_KEYS))
    def test_missing_marginal_entry_key_raises_value_error(self, key):
        """Each marginal entry needs its type and model."""
        text = self._edited(lambda p: p["marginals"][1].pop(key))
        with self.assertRaises(ValueError):
            MetalogCopula.loads(text)

    def test_unknown_marginal_entry_key_raises_value_error(self):
        """A marginal entry key other than type and model is rejected."""
        text = self._edited(lambda p: p["marginals"][1].update(name="schedule"))
        with self.assertRaises(ValueError):
            MetalogCopula.loads(text)


class MarginalCertificationTest(_FittedModelTestCase):
    """Loaded marginals are re-certified (contracts/json-format.md)."""

    def test_infeasible_marginal_fails_its_certificate_on_load(self):
        """A marginal edited to a decreasing quantile fails as the fit fails."""

        def make_infeasible(payload):
            # A negative logit coefficient makes the quantile function decrease
            payload["marginals"][0]["model"]["a"] = [0.0, -1.0, 0.0, 0.0, 0.0]

        with self.assertRaises(checkify.JaxRuntimeError):
            MetalogCopula.loads(self._edited(make_infeasible))


class StreamIdErrorsTest(_FittedModelTestCase):
    """Bad stream IDs fail to load with the fit's ValueError (FR-018, FR-026)."""

    @parameterized.named_parameters(
        ("repeated_id", {"variable_ids": [101, 205, 101]}),
        ("negative_id", {"variable_ids": [101, -1, 330]}),
        ("negative_row_stream_id", {"row_stream_id": -1}),
        ("row_stream_id_equal_to_an_id", {"row_stream_id": 205}),
    )
    def test_bad_stream_ids_raise_the_fits_value_error(self, overrides):
        """The load error is the one fit_copula raises for the same IDs."""
        variable_ids = overrides.get("variable_ids", list(_IDS))
        row_stream_id = overrides.get("row_stream_id", _ROW_STREAM_ID)
        with self.assertRaises(ValueError) as fit_error:
            fit_copula(
                self.data, list(_ENTRIES), variable_ids, row_stream_id=row_stream_id
            )

        def edit(payload):
            payload["variable_ids"] = variable_ids
            payload["parameters"]["row_stream_id"] = row_stream_id

        with self.assertRaisesWithLiteralMatch(ValueError, str(fit_error.exception)):
            MetalogCopula.loads(self._edited(edit))


def _rank_rows(ranks, column):
    """The rows holding rank 1, rank 2, rank n - 1 and rank n in a column.

    Args:
        ranks: The saved (n, d) ranks, as nested lists.
        column: The column, chosen without ties.

    Returns:
        dict: Each of the four ranks mapped to its row.
    """
    values = [row[column] for row in ranks]
    n = len(values)
    return {rank: values.index(float(rank)) for rank in (1, 2, n - 1, n)}


# Rank edits in a tie-free column. Each keeps the column sum unless the case is
# the column sum, so only the check named in the expected message can fail.
_RANK_EDITS = (
    ("nan", {1: float("nan")}, r"ranks must be finite"),
    ("positive_infinity", {1: float("inf")}, r"ranks must be finite"),
    ("below_one", {1: 0.0, 2: 3.0}, r"multiples of 1/2 from 1 to n"),
    ("above_n", {"n": _NUM_ROWS + 1.0, "n-1": _NUM_ROWS - 2.0}, r"from 1 to n"),
    ("not_a_half", {1: 1.25, 2: 1.75}, r"multiples of 1/2"),
    ("column_sum", {1: 1.5}, r"sum to n\(n \+ 1\)/2"),
)


class RankErrorsTest(_FittedModelTestCase):
    """Edited ranks fail to load with ValueError (FR-026)."""

    @parameterized.named_parameters(*_RANK_EDITS)
    def test_invalid_rank_raises_value_error(self, changes, message):
        """A rank off the average-rank lattice, or a bad column sum, is rejected."""
        column = 0  # Continuous normal data: no ties

        def edit(payload):
            ranks = payload["parameters"]["ranks"]
            rows = _rank_rows(ranks, column)
            n = len(ranks)
            names = {1: 1, 2: 2, "n-1": n - 1, "n": n}
            for name, value in changes.items():
                ranks[rows[names[name]]][column] = value

        with self.assertRaisesRegex(ValueError, message):
            MetalogCopula.loads(self._edited(edit))

    @parameterized.named_parameters(
        ("one_row_fewer", lambda ranks: ranks.pop()),
        ("one_row_more", lambda ranks: ranks.append(list(ranks[-1]))),
        ("one_value_fewer_per_row", lambda ranks: [row.pop() for row in ranks]),
        ("one_value_more_per_row", lambda ranks: [row.append(1.0) for row in ranks]),
        ("ragged_row", lambda ranks: ranks[3].pop()),
    )
    def test_ranks_of_the_wrong_shape_raise_value_error(self, reshape):
        """The ranks must be num_rows rows of d values."""
        text = self._edited(lambda p: reshape(p["parameters"]["ranks"]))
        with self.assertRaises(ValueError):
            MetalogCopula.loads(text)


class BatchedModelTest(parameterized.TestCase):
    """A batched model can't be serialized (contracts/json-format.md)."""

    def test_dumps_on_a_vmapped_fit_raises_value_error(self):
        """Saving a model from jax.vmap(fit_copula) raises ValueError."""
        rng = np.random.default_rng(_SEED + 2)
        datasets = np.stack([_correlated_data(rng, _NUM_ROWS) for _ in range(2)])
        batched = jax.vmap(lambda data: fit_copula(data, _UNBOUNDED, list(_IDS)))(
            jnp.asarray(datasets)
        )
        with self.assertRaises(ValueError):
            batched.dumps()


if __name__ == "__main__":
    absltest.main()
