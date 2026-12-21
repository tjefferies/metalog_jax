# Copyright: Travis Jefferies 2026
"""Tests for saving and loading copula models and scenarios of both families.

A fitted model serializes with ``model.dumps()`` and ``model.save(path)``, and
loads with the classmethods ``MetalogCopula.loads(s)`` and
``MetalogCopula.load(path)``, which dispatch on the saved ``family``. The file
is the joint model object:

- ``format`` ``"metalog_jax.copula"``, ``format_version`` 1, and the enums
  ``family`` and ``estimator`` by integer value;
- ``variable_ids``, and one ``{"type", "model"}`` entry per marginal, where
  ``model`` is ``json.loads(marginal.dumps())``;
- for ``EMPIRICAL_BETA``, ``parameters`` holding exactly ``num_rows``, the
  unpadded ``ranks`` in row order, and ``row_stream_id``.

The tests cover the round trip, what the file holds and leaves out, reloading
after ``_RankPadding.MIN_ROWS`` changes, the loading rules (key checks,
re-certified marginals, stream IDs checked as the fit checks them, and ranks
checked by the model's constructor), and the batched-model rejection.

A conditioned scenario serializes with ``scenario.dumps()`` and
``scenario.save(path)``, and loads with ``ConditionalMetalogCopula.loads(s)``
and ``ConditionalMetalogCopula.load(path)``, which dispatch on the saved
``parent.family``. The file holds ``format``
``"metalog_jax.copula.conditional"``, ``format_version`` 1, the ``parent``
joint model object, the ``modes`` by integer value, and ``lower`` and ``upper``
as given, with ``null`` for an infinite bound. The scenario tests cover the
round trip, what the file holds and leaves out (no cached leaf, no NaN), the
dispatch, conditions edited in the file failing with the error ``condition``
raises, the reload after ``_RankPadding.MIN_ROWS`` and ``_RankLattice.WINDOW``
change, and the batched-scenario rejection. The conditional classes are looked
up on their modules when a test runs, so this module imports without them.

The Student-t cases mirror these. The model's ``parameters`` block holds
exactly ``correlation``, ``df``, ``df_method`` and ``projected``; the Cholesky
factor is left out and recomputed on load. They cover the round trip of a
profile-likelihood fit, a fixed-``df`` fit and a fit whose correlation was
projected; a ``correlation`` that isn't a positive definite correlation matrix
against the eigenvalue floor, or a ``df`` of 0 or less, rejected on load;
stream IDs checked as the fit checks them; ``EQUAL`` scenarios round-tripped,
with their cached leaves recomputed; an ``INTERVAL`` mode in a file rejected
with ``condition()``'s error; and the reload after ``_Higham.ITERATIONS``,
``_DfGrid.VALUES`` and ``_Blocks.QUERY`` change, and after
``_Floors.EIGENVALUE`` goes down, the only way it may move. The Student-t
module is imported when a test runs, so these cases fail on their own while it
is missing.

The Student-t joint CDFs (``cdf``, ``copula_cdf`` and the two ``_with_error``
methods) are numerical: a lattice integration with a fixed seed, of the model's
``df`` and ``correlation``. A reloaded model holds both bit for bit, so its
CDFs and their error estimates are identical too, and the round trips assert
that. A reload after the integration's own settings change (``_MvtCdf`` and
``_Blocks.LATTICE_QUERIES``) integrates on another lattice, and is held to the
CDF's accuracy, an absolute 1e-4.

Tuning Enums are patched by setting a member's ``_value_``, which is what
``.value`` reads, with JAX's caches cleared around each patch.

"Identical" means bit-for-bit, asserted with
``numpy.testing.assert_array_equal``. A reload under a new padding is held to
tolerances instead, because a new padding changes the shapes that sums reduce
over.
"""

import contextlib
import functools
import importlib
import json
import math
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
from metalog_jax.copula import base as copula_base
from metalog_jax.copula import empirical_beta
from metalog_jax.copula.base import MetalogCopula
from metalog_jax.copula.empirical_beta import EmpiricalBetaMetalogCopula
from metalog_jax.copula.enums import (
    ConditionMode,
    CopulaFamily,
    DegreesOfFreedomMethod,
    DependenceEstimator,
    _Blocks,
    _DfGrid,
    _Floors,
    _Higham,
    _MvtCdf,
    _RankLattice,
    _RankPadding,
)
from metalog_jax.copula.fit import fit_copula
from metalog_jax.utils import JaxUniformDistributionParameters
from tests.unit.copula import reference

_SEED = 20261211
_SAMPLE_SEED = 7
_NUM_ROWS = 200
_IDS = (101, 205, 330)
_ROW_STREAM_ID = 331
# The largest stream ID a stream's draws are documented for, and one above it
_LARGEST_STREAM_ID = 2**31 - 1
_ABOVE_STREAM_RANGE = 2**31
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

# Tolerances, for a reload after a tuning Enum changed, which isn't
# bit-for-bit:
# - empirical beta copula_logpdf and logpdf: absolute 1e-8 on the log density;
# - densities: a relative 1e-8, what an absolute 1e-8 on the log means;
# - empirical beta copula_cdf and cdf: absolute 1e-10.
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


def _outputs(model, data, *, evaluators=_EVALUATORS):
    """The evaluators at fixed points, and every sampler with a fixed seed.

    Args:
        model: The copula model.
        data: The (n, d) data the model was fitted to; its first rows are the
            joint evaluators' points, inside every marginal's support.
        evaluators: The evaluators to call. The copula ones take uniforms, and
            the joint ones take the data's first rows.

    Returns:
        dict: Each method's name mapped to its result as a NumPy array.
    """
    rng = np.random.default_rng(_SEED + 1)
    uniforms = jnp.asarray(rng.uniform(0.01, 0.99, (_NUM_POINTS, len(_IDS))))
    points = jnp.asarray(data[:_NUM_POINTS])
    results = {
        name: getattr(model, name)(uniforms if name in _COPULA_METHODS else points)
        for name in evaluators
    }
    results.update(
        {name: getattr(model, name)(_sampling_params()) for name in _SAMPLERS}
    )
    return {name: np.asarray(value) for name, value in results.items()}


def _assert_outputs_identical(actual, expected):
    """Assert every output bit for bit."""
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
        """Fit the class's model."""
        super().setUpClass()
        cls.data, cls.model = cls._fit()

    @staticmethod
    def _fit():
        """A three-variable empirical beta model, Metalog and SPTMetalog marginals.

        Returns:
            tuple: The (n, d) data and the model fitted to it.
        """
        data = _correlated_data(np.random.default_rng(_SEED), _NUM_ROWS)
        return data, fit_copula(data, list(_ENTRIES), list(_IDS))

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
    """A reloaded model gives identical outputs."""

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
    """What the file holds, and what it leaves out."""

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
    """A file still loads after _RankPadding changes."""

    @parameterized.named_parameters(*((name, name) for name in _EVALUATORS))
    def test_reload_under_a_new_padding_matches(self, method):
        """Loading under a larger MIN_ROWS repads, within tolerance."""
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
    """Loaded marginals are re-certified."""

    def test_infeasible_marginal_fails_its_certificate_on_load(self):
        """A marginal edited to a decreasing quantile fails as the fit fails."""

        def make_infeasible(payload):
            # A negative logit coefficient makes the quantile function decrease
            payload["marginals"][0]["model"]["a"] = [0.0, -1.0, 0.0, 0.0, 0.0]

        with self.assertRaises(checkify.JaxRuntimeError):
            MetalogCopula.loads(self._edited(make_infeasible))


class StreamIdErrorsTest(_FittedModelTestCase):
    """Bad stream IDs fail to load with the fit's ValueError."""

    @parameterized.named_parameters(
        ("repeated_id", {"variable_ids": [101, 205, 101]}),
        ("negative_id", {"variable_ids": [101, -1, 330]}),
        ("negative_row_stream_id", {"row_stream_id": -1}),
        ("row_stream_id_equal_to_an_id", {"row_stream_id": 205}),
        (
            "id_above_the_stream_range",
            {"variable_ids": [101, _ABOVE_STREAM_RANGE, 330]},
        ),
        (
            "row_stream_id_above_the_stream_range",
            {"row_stream_id": _ABOVE_STREAM_RANGE},
        ),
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


class StreamRangeTest(parameterized.TestCase):
    """A fit holds only stream IDs a file may hold, so its saved file loads (SC-004)."""

    @classmethod
    def setUpClass(cls):
        """Draw the shared data."""
        super().setUpClass()
        cls.data = _correlated_data(np.random.default_rng(_SEED), _NUM_ROWS)

    @parameterized.named_parameters(
        ("largest_variable_id", [101, 205, _LARGEST_STREAM_ID], 0),
        ("largest_row_stream_id", list(_IDS), _LARGEST_STREAM_ID),
    )
    def test_a_fit_at_the_end_of_the_stream_range_saves_and_loads(
        self, variable_ids, row_stream_id
    ):
        """The largest stream ID fits, saves and loads with its IDs unchanged."""
        model = fit_copula(
            self.data, list(_ENTRIES), variable_ids, row_stream_id=row_stream_id
        )
        with _temporary_path() as path:
            model.save(path)
            loaded = MetalogCopula.load(path)
        for name in ("variable_ids", "row_stream_id"):
            np.testing.assert_array_equal(
                getattr(loaded, name), getattr(model, name), err_msg=name
            )

    def test_the_default_row_stream_id_past_the_largest_id_is_refused(self):
        """With an ID of 2**31 - 1, the default row stream ID is out of range.

        The default is max(variable_ids) + 1, 2**31, which no file may hold, so
        the fit raises ValueError instead of giving a model whose file is
        refused on load.
        """
        with self.assertRaisesRegex(ValueError, f"at most {_LARGEST_STREAM_ID}"):
            fit_copula(self.data, list(_ENTRIES), [101, 205, _LARGEST_STREAM_ID])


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
    """Edited ranks fail to load with ValueError."""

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
    """A batched model can't be serialized."""

    def test_dumps_on_a_vmapped_fit_raises_value_error(self):
        """Saving a model from jax.vmap(fit_copula) raises ValueError."""
        rng = np.random.default_rng(_SEED + 2)
        datasets = np.stack([_correlated_data(rng, _NUM_ROWS) for _ in range(2)])
        batched = jax.vmap(lambda data: fit_copula(data, _UNBOUNDED, list(_IDS)))(
            jnp.asarray(datasets)
        )
        with self.assertRaises(ValueError):
            batched.dumps()


# Conditioned scenarios

_CONDITIONAL_FORMAT = "metalog_jax.copula.conditional"
_CONDITIONAL_KEYS = ("format", "format_version", "parent", "modes", "lower", "upper")
# The cached leaves of EmpiricalBetaConditionalMetalogCopula, recomputed on
# load and never written
_CACHED_LEAVES = (
    "log_weights",
    "log_normalizer",
    "log_interval_probability",
    "lower_logit",
    "upper_logit",
    "lattice_weights",
)
_CONDITIONAL_EVALUATORS = ("logpdf", "pdf", "cdf", "ppf")

_FREE = ConditionMode.FREE.value
_EQUAL = ConditionMode.EQUAL.value
_INTERVAL = ConditionMode.INTERVAL.value
_INF = math.inf

# Positive values, for the lognormal column: support (0, +inf), with a finite
# lower bound an EQUAL value can sit on
_LOWER_BOUNDED = MetalogParameters(
    boundedness=MetalogBoundedness.STRICTLY_LOWER_BOUND,
    method=MetalogFitMethod.Feasible,
    lower_bound=0.0,
    upper_bound=0.0,
    num_terms=_NUM_TERMS,
)
_CONDITIONAL_ENTRIES = (_UNBOUNDED, _LOWER_BOUNDED, _SPT)

# Each scenario's (modes, lower, upper). Ignored entries are infinite, so every
# one of them is written as null whether the file keeps ignored entries as
# given or nulls them (FREE entries are null).
_SCENARIOS = {
    # EQUAL at 0.3; the interval's lower end, -5, lies below the support (0,
    # +inf), and is kept as given
    "mixed": (
        (_EQUAL, _INTERVAL, _FREE),
        (0.3, -5.0, -_INF),
        (_INF, 2.0, _INF),
    ),
    "interval_from_minus_infinity": (
        (_FREE, _INTERVAL, _EQUAL),
        (-_INF, -_INF, 0.5),
        (_INF, 2.0, _INF),
    ),
    "all_free": ((_FREE,) * 3, (-_INF,) * 3, (_INF,) * 3),
}
# The mixed scenario's bounds as the file writes them
_MIXED_LOWER_JSON = [0.3, -5.0, None]
_MIXED_UPPER_JSON = [None, 2.0, None]
_MINUS_INFINITY_LOWER_JSON = [None, None, 0.5]

# A copula-scale logit far in the upper tail. INTERVAL (x, +inf] on the first
# two variables at this logit has a joint probability near exp(-795), far
# below the 1e-300 limit (exp(-691)); the reference confirms it in the test.
_TAIL_LOGIT = 400.0
# The reload test's tuning values: n = 200 pads to 1,024 rows under this
# minimum, and a wider window keeps the lattice chain at least as accurate.
_LARGE_WINDOW = 32

# Tolerances, for a reload after tuning Enums changed, which isn't bit-for-bit.
# The scenario's interval probability is near 0.58, above 1e-12, and the ppf
# queries are from 0.01 to 0.99, inside 0.001 to 0.999, so the conditional
# accuracy applies:
# - empirical beta conditional logpdf: absolute 1e-8 on the log density;
# - pdf: a relative 1e-8, what an absolute 1e-8 on the log means;
# - "Empirical beta conditional cdf": absolute 1e-10;
# - "Empirical beta conditional ppf": relative 1e-8.
_CONDITIONAL_TOLERANCES = {
    "logpdf": {"atol": 1e-8, "rtol": 0.0},
    "pdf": {"atol": 0.0, "rtol": 1e-8},
    "cdf": {"atol": 1e-10, "rtol": 0.0},
    "ppf": {"atol": 0.0, "rtol": 1e-8},
}


@functools.cache
def _conditional_fit():
    """The shared data, and the model fitted with a lower-bounded marginal.

    Returns:
        tuple: The (n, d) data and its empirical beta model.
    """
    data = _correlated_data(np.random.default_rng(_SEED), _NUM_ROWS)
    return data, fit_copula(data, list(_CONDITIONAL_ENTRIES), list(_IDS))


def _bounds_json(values):
    """Bounds as the file writes them: an infinite bound becomes None (null)."""
    return [None if math.isinf(value) else value for value in values]


def _reject_constant(token):
    """A json.loads parse_constant hook that rejects NaN and Infinity tokens.

    Args:
        token: The non-standard token the parser found.

    Raises:
        ValueError: Always, naming the token.
    """
    raise ValueError(f"non-standard JSON token {token!r}")


def _conditional_outputs(scenario):
    """Every conditional evaluator at fixed points, and rvs with a fixed seed.

    The points' second column lies inside the scenarios' interval (-5, 2] or
    (-inf, 2], and the support (0, +inf); their EQUAL columns are ignored.

    Args:
        scenario: The conditioned scenario.

    Returns:
        dict: Each method's name mapped to its result as a NumPy array.
    """
    rng = np.random.default_rng(_SEED + 3)
    points = jnp.asarray(
        np.column_stack(
            [
                rng.normal(0.0, 1.0, _NUM_POINTS),
                rng.uniform(0.2, 1.9, _NUM_POINTS),
                rng.normal(0.0, 1.0, _NUM_POINTS),
            ]
        )
    )
    probabilities = jnp.asarray(rng.uniform(0.01, 0.99, (_NUM_POINTS, len(_IDS))))
    results = {name: getattr(scenario, name)(points) for name in ("logpdf", "pdf")}
    results["cdf"] = scenario.cdf(points)
    results["ppf"] = scenario.ppf(probabilities)
    results["rvs"] = scenario.rvs(_sampling_params())
    return {name: np.asarray(value) for name, value in results.items()}


def _tail_values(model):
    """Each of the first two marginals' value at the logit ``_TAIL_LOGIT``.

    Args:
        model: The fitted model.

    Returns:
        list: Two finite values, far in the marginals' upper tails.
    """
    return [float(m._ppf_logit(jnp.asarray(_TAIL_LOGIT))) for m in model.marginals[:2]]


class _ConditionedScenarioTestCase(parameterized.TestCase):
    """Conditions the shared model on the mixed scenario, and saves its JSON."""

    # The (modes, lower, upper) the class's scenario is conditioned on
    conditions = _SCENARIOS["mixed"]

    @classmethod
    def setUpClass(cls):
        """Fit the model, and condition it on the class's conditions."""
        super().setUpClass()
        cls.data, cls.model = cls._fit()
        cls.scenario = cls.model.condition(*cls.conditions)

    @staticmethod
    def _fit():
        """The shared data and its empirical beta model.

        Returns:
            tuple: The (n, d) data and the model fitted to it.
        """
        return _conditional_fit()

    def setUp(self):
        """Save the scenario, so each test fails on its own without dumps."""
        super().setUp()
        self.text = self.scenario.dumps()

    def _edited(self, edit):
        """The saved JSON after ``edit`` changes its parsed object in place.

        Args:
            edit: A function that takes the parsed object and edits it.

        Returns:
            str: The edited JSON.
        """
        payload = json.loads(self.text)
        edit(payload)
        return json.dumps(payload, allow_nan=False)

    def _with_conditions(self, modes, lower, upper):
        """The saved JSON with its conditions replaced, infinities as null.

        Args:
            modes: The mode of each variable, as integers.
            lower: The lower bounds, as floats.
            upper: The upper bounds, as floats.

        Returns:
            str: The edited JSON.
        """

        def edit(payload):
            payload["modes"] = list(modes)
            payload["lower"] = _bounds_json(lower)
            payload["upper"] = _bounds_json(upper)

        return self._edited(edit)

    def _assert_load_raises_conditions_error(self, modes, lower, upper):
        """Assert loads raises the ValueError that condition() raises.

        Args:
            modes: The mode of each variable, as integers.
            lower: The lower bounds, as floats.
            upper: The upper bounds, as floats.
        """
        with self.assertRaises(ValueError) as condition_error:
            self.model.condition(modes, lower, upper)
        text = self._with_conditions(modes, lower, upper)
        with self.assertRaisesWithLiteralMatch(
            ValueError, str(condition_error.exception)
        ):
            copula_base.ConditionalMetalogCopula.loads(text)


class ConditionalRoundTripTest(_ConditionedScenarioTestCase):
    """A reloaded scenario gives identical outputs."""

    @parameterized.named_parameters(*((name, name) for name in _SCENARIOS))
    def test_dumps_then_loads_gives_identical_outputs(self, name):
        """Every evaluator and rvs is bit-for-bit after dumps and loads."""
        scenario = self.model.condition(*_SCENARIOS[name])
        loaded = copula_base.ConditionalMetalogCopula.loads(scenario.dumps())
        _assert_outputs_identical(
            _conditional_outputs(loaded), _conditional_outputs(scenario)
        )

    def test_save_then_load_gives_identical_outputs(self):
        """Every evaluator and rvs is bit-for-bit after save and load."""
        with _temporary_path() as path:
            self.scenario.save(path)
            loaded = copula_base.ConditionalMetalogCopula.load(path)
        _assert_outputs_identical(
            _conditional_outputs(loaded), _conditional_outputs(self.scenario)
        )

    def test_saved_file_holds_the_dumps_text(self):
        """The saved file holds the JSON that dumps returns."""
        with _temporary_path() as path:
            self.scenario.save(path)
            saved = json.loads(path.read_text())
        self.assertEqual(saved, json.loads(self.text))

    def test_reloaded_scenario_keeps_its_conditions_as_given(self):
        """The modes, and the bounds as given (not clipped), are identical."""
        loaded = copula_base.ConditionalMetalogCopula.loads(self.text)
        modes, lower, upper = _SCENARIOS["mixed"]
        np.testing.assert_array_equal(loaded.modes, modes)
        np.testing.assert_array_equal(loaded.lower, lower)
        np.testing.assert_array_equal(loaded.upper, upper)

    def test_reloaded_scenario_keeps_its_parent(self):
        """The parent's IDs, row stream ID and padded ranks are identical."""
        parent = copula_base.ConditionalMetalogCopula.loads(self.text).parent
        for name in ("ranks", "mask", "num_rows", "variable_ids", "row_stream_id"):
            np.testing.assert_array_equal(
                getattr(parent, name), getattr(self.model, name), err_msg=name
            )

    @parameterized.named_parameters(*((name, name) for name in _CACHED_LEAVES))
    def test_cached_leaf_is_recomputed_identically_on_load(self, leaf):
        """Each cached leaf, rebuilt on load, is bit-for-bit the original."""
        loaded = copula_base.ConditionalMetalogCopula.loads(self.text)
        np.testing.assert_array_equal(
            getattr(loaded, leaf), getattr(self.scenario, leaf)
        )


class ConditionalFileContentsTest(_ConditionedScenarioTestCase):
    """What a scenario's file holds, and leaves out (json-format.md)."""

    def setUp(self):
        """Parse the saved JSON."""
        super().setUp()
        self.payload = json.loads(self.text)

    def test_envelope_holds_exactly_the_scenario_keys(self):
        """The top level holds the format, version, parent and the conditions."""
        self.assertCountEqual(self.payload, _CONDITIONAL_KEYS)
        self.assertEqual(self.payload["format"], _CONDITIONAL_FORMAT)
        self.assertEqual(self.payload["format_version"], _FORMAT_VERSION)

    def test_parent_is_the_models_own_json(self):
        """The parent is the joint model object that the model's dumps writes."""
        self.assertEqual(self.payload["parent"], json.loads(self.model.dumps()))

    def test_modes_are_stored_by_integer_value(self):
        """Each mode is written as its ConditionMode integer value."""
        self.assertEqual(self.payload["modes"], [_EQUAL, _INTERVAL, _FREE])
        for mode in self.payload["modes"]:
            self.assertIs(type(mode), int)

    def test_infinite_bounds_are_written_as_null(self):
        """-inf in lower and +inf in upper are null; finite bounds are numbers."""
        self.assertEqual(self.payload["lower"], _MIXED_LOWER_JSON)
        self.assertEqual(self.payload["upper"], _MIXED_UPPER_JSON)

    def test_an_infinite_interval_end_is_written_as_null(self):
        """An INTERVAL from -inf is written with a null lower end."""
        scenario = self.model.condition(*_SCENARIOS["interval_from_minus_infinity"])
        payload = json.loads(scenario.dumps())
        self.assertEqual(payload["lower"], _MINUS_INFINITY_LOWER_JSON)

    def test_bounds_are_saved_as_given_not_clipped(self):
        """The interval's lower end, below the support (0, +inf), stays -5."""
        self.assertEqual(self.payload["lower"][1], _SCENARIOS["mixed"][1][1])

    @parameterized.named_parameters(*((name, name) for name in _SCENARIOS))
    def test_no_non_standard_token_is_written(self, name):
        """No NaN, Infinity or -Infinity token appears in the file."""
        scenario = self.model.condition(*_SCENARIOS[name])
        json.loads(scenario.dumps(), parse_constant=_reject_constant)

    @parameterized.named_parameters(*((name, name) for name in _CACHED_LEAVES))
    def test_cached_leaf_is_absent_from_the_file(self, leaf):
        """No cached leaf is written: load recomputes each one."""
        self.assertNotIn(leaf, self.text)


class ConditionalDispatchTest(_ConditionedScenarioTestCase):
    """ConditionalMetalogCopula.loads dispatches on parent.family."""

    def test_loads_returns_the_parent_familys_scenario_class(self):
        """An empirical beta parent loads as an empirical beta scenario."""
        loaded = copula_base.ConditionalMetalogCopula.loads(self.text)
        self.assertIsInstance(
            loaded, empirical_beta.EmpiricalBetaConditionalMetalogCopula
        )
        self.assertIsInstance(loaded.parent, EmpiricalBetaMetalogCopula)

    def test_the_family_class_loads_its_own_scenario(self):
        """Called on the family's scenario class, loads reads its own files."""
        scenario_class = empirical_beta.EmpiricalBetaConditionalMetalogCopula
        self.assertIsInstance(scenario_class.loads(self.text), scenario_class)

    def test_unknown_parent_family_raises_value_error(self):
        """A parent family that isn't a CopulaFamily value is rejected."""
        unknown = max(CopulaFamily).value + 1
        text = self._edited(lambda p: p["parent"].update(family=unknown))
        with self.assertRaises(ValueError):
            copula_base.ConditionalMetalogCopula.loads(text)

    def test_a_joint_model_file_raises_value_error(self):
        """A joint model's file isn't a scenario's."""
        with self.assertRaises(ValueError):
            copula_base.ConditionalMetalogCopula.loads(self.model.dumps())

    @parameterized.named_parameters(
        ("joint_model_format", {"format": _FORMAT}),
        ("unknown_format", {"format": "metalog_jax.other"}),
        ("future_version", {"format_version": _FORMAT_VERSION + 1}),
        ("unknown_key", {"cached": [0.0, 1.0]}),
    )
    def test_bad_envelope_raises_value_error(self, overrides):
        """An unknown format, a newer version or an unknown key is rejected."""
        text = self._edited(lambda p: p.update(overrides))
        with self.assertRaises(ValueError):
            copula_base.ConditionalMetalogCopula.loads(text)

    @parameterized.named_parameters(*((key, key) for key in _CONDITIONAL_KEYS))
    def test_missing_key_raises_value_error(self, key):
        """Each scenario key is required."""
        text = self._edited(lambda p: p.pop(key))
        with self.assertRaises(ValueError):
            copula_base.ConditionalMetalogCopula.loads(text)


# Conditions a file may be edited to hold, each one that condition() rejects:
# (modes, lower, upper). The second variable's support is (0, +inf).
_INVALID_CONDITIONS = (
    (
        "equal_on_the_lower_bound",
        (_FREE, _EQUAL, _FREE),
        (-_INF, 0.0, -_INF),
        (_INF, _INF, _INF),
    ),
    (
        "equal_outside_the_support",
        (_FREE, _EQUAL, _FREE),
        (-_INF, -1.0, -_INF),
        (_INF, _INF, _INF),
    ),
    (
        "empty_interval",
        (_INTERVAL, _FREE, _FREE),
        (1.0, -_INF, -_INF),
        (1.0, _INF, _INF),
    ),
    (
        "reversed_interval",
        (_INTERVAL, _FREE, _FREE),
        (2.0, -_INF, -_INF),
        (1.0, _INF, _INF),
    ),
    (
        "interval_outside_the_support",
        (_FREE, _INTERVAL, _FREE),
        (-_INF, -5.0, -_INF),
        (_INF, -1.0, _INF),
    ),
    (
        "mode_above_the_last_value",
        (max(ConditionMode).value + 1, _FREE, _FREE),
        (-_INF, -_INF, -_INF),
        (_INF, _INF, _INF),
    ),
    (
        "negative_mode",
        (-1, _FREE, _FREE),
        (-_INF, -_INF, -_INF),
        (_INF, _INF, _INF),
    ),
)


class ConditionErrorsOnLoadTest(_ConditionedScenarioTestCase):
    """Edited conditions fail to load with condition()'s error."""

    @parameterized.named_parameters(*_INVALID_CONDITIONS)
    def test_invalid_condition_raises_the_condition_error(self, modes, lower, upper):
        """A bad EQUAL value, interval or mode fails as condition() fails."""
        self._assert_load_raises_conditions_error(modes, lower, upper)

    def test_interval_probability_below_the_limit_raises_the_condition_error(
        self,
    ):
        """Intervals of joint probability below 1e-300 fail as condition() does."""
        modes = (_INTERVAL, _INTERVAL, _FREE)
        lower = (*_tail_values(self.model), -_INF)
        upper = (_INF, _INF, _INF)
        ranks = stats.rankdata(self.data, method="average", axis=0)
        conditioned = reference.EmpiricalBetaConditionalReference(
            ranks, self.model.marginals, modes, lower, upper
        )
        # The reference puts the probability far below the limit (near
        # exp(-795) against exp(-691)), so only the limit can reject it
        self.assertLess(
            conditioned.copula.log_interval_probability,
            _Floors.LOG_INTERVAL_PROBABILITY.value,
        )
        self._assert_load_raises_conditions_error(modes, lower, upper)


class ConditionalTuningChangeTest(_ConditionedScenarioTestCase):
    """A scenario reloads after the tuning Enums change."""

    @parameterized.named_parameters(*((name, name) for name in _CONDITIONAL_EVALUATORS))
    def test_reload_under_a_new_padding_and_window_matches(self, method):
        """Loading under a larger MIN_ROWS and WINDOW recomputes the leaves."""
        expected = _conditional_outputs(self.scenario)[method]
        with (
            _patched_value(_RankPadding.MIN_ROWS, _LARGE_MIN_ROWS),
            _patched_value(_RankLattice.WINDOW, _LARGE_WINDOW),
        ):
            loaded = copula_base.ConditionalMetalogCopula.loads(self.text)
            actual = _conditional_outputs(loaded)[method]
        self.assertEqual(loaded.parent.num_padded_rows, _LARGE_MIN_ROWS)
        self.assertEqual(loaded.log_weights.shape, (_LARGE_MIN_ROWS,))
        np.testing.assert_allclose(actual, expected, **_CONDITIONAL_TOLERANCES[method])


class BatchedScenarioTest(parameterized.TestCase):
    """A batched scenario can't be serialized."""

    def test_dumps_on_a_batch_of_conditions_raises_value_error(self):
        """Saving the scenario from (K, d) conditions raises ValueError."""
        _, model = _conditional_fit()
        batch = [_SCENARIOS[name] for name in ("mixed", "all_free")]
        modes, lower, upper = (jnp.asarray(rows) for rows in zip(*batch, strict=True))
        batched = model.condition(modes, lower, upper)
        with self.assertRaises(ValueError):
            batched.dumps()


# Student-t models and scenarios

_STUDENT_T_MODULE = "metalog_jax.copula.student_t"
_STUDENT_T_PARAMETER_KEYS = ("correlation", "df", "df_method", "projected")
_FIXED_DF = 4.0

# The fits the model cases cover: df chosen on the grid, df given, and a Kendall
# estimate that isn't positive definite, so Higham's projection repairs it
_PROFILE_LIKELIHOOD = "profile_likelihood"
_FIXED = "fixed_df"
_PROJECTED = "projected"
_FIT_KINDS = (_PROFILE_LIKELIHOOD, _FIXED, _PROJECTED)

# In the projected fit's data, the second column reverses the first column's
# lowest rows and the third its highest rows, two disjoint blocks of this many.
# The pairs discordant in (2, 3) are then those discordant in (1, 2) and in
# (1, 3), so tau_23 = tau_12 + tau_13 - 1 and the matrix sin(pi tau / 2) is
# singular (its smallest eigenvalue about -1e-16), below the 1e-10 floor.
_REVERSED_BLOCK = 60

# The closed-form evaluators. The joint CDFs are numerical and cost a compile
# of several seconds, so they are compared apart from these, once per case
# rather than once per evaluator (see ``_student_t_cdfs``).
_STUDENT_T_EVALUATORS = ("copula_logpdf", "copula_pdf", "logpdf", "pdf")
# Each CDF and the method that returns it with its error estimate
_STUDENT_T_CDFS = {
    "copula_cdf": "copula_cdf_with_error",
    "cdf": "cdf_with_error",
}

# Tolerances, for a reload after a tuning Enum changed, which isn't
# bit-for-bit:
# - Student-t copula_logpdf and logpdf: absolute 1e-8 on the log density;
# - densities: a relative 1e-8, what an absolute 1e-8 on the log means.
_STUDENT_T_TOLERANCES = {
    "copula_logpdf": {"atol": 1e-8, "rtol": 0.0},
    "logpdf": {"atol": 1e-8, "rtol": 0.0},
    "copula_pdf": {"atol": 0.0, "rtol": 1e-8},
    "pdf": {"atol": 0.0, "rtol": 1e-8},
}
# Student-t cdf and copula_cdf, 2 <= d <= 20: absolute 1e-4, for a reload after
# the integration's settings changed. The saved and the reloaded model then
# integrate the same parameters on different lattices, each to that accuracy.
# The error estimates are held to the same value: each is between 0 and the
# 1e-4 a query stops at. Measured here, the probabilities move by up to 6.6e-5
# and the estimates by up to 3.8e-5.
_STUDENT_T_CDF_TOLERANCE = {"atol": 1e-4, "rtol": 0.0}
# Student-t EQUAL conditional cdf, ppf and logpdf: cdf absolute 1e-10, ppf
# relative 1e-8, logpdf absolute 1e-8 on the log density, and pdf a relative
# 1e-8, what that means for the density.
_STUDENT_T_CONDITIONAL_TOLERANCES = {
    "logpdf": {"atol": 1e-8, "rtol": 0.0},
    "pdf": {"atol": 0.0, "rtol": 1e-8},
    "cdf": {"atol": 1e-10, "rtol": 0.0},
    "ppf": {"atol": 0.0, "rtol": 1e-8},
}

# Tuning values a later release might choose. None of them is read on load:
# the Higham iterations and the df grid are fit-time only, and the query tile
# changes how the evaluators' work is split, not the saved parameters. Eight
# points per tile split the 25 query points into four overlapping tiles.
_FEW_HIGHAM_ITERATIONS = 7
_COARSE_DF_GRID = (3.0, 30.0)
_SMALL_QUERY_BLOCK = 8
# The eigenvalue floor may only go down
_LOWER_EIGENVALUE_FLOOR = 1e-12
# Settings of the joint CDF's integration a later release might choose. None
# is read on load, and each changes the lattice a query is integrated on or
# when it stops: stages that end at 2,048, 3,072, 4,096, ... points, a query
# that stops after three stages within the error target instead of two, and
# tiles of four queries, which run three opening stages together where tiles
# of eight run two.
_LARGE_FIRST_STAGE = 2048
_TWO_CONFIRMING_STAGES = 2
_SMALL_LATTICE_TILE = 4

# The cached leaves of StudentTConditionalMetalogCopula, recomputed on load and
# never written. The conditional df isn't checked as absent by name, because
# the parent's parameters hold a "df" key.
_STUDENT_T_CACHED_LEAVES = ("location", "scale_cholesky", "df")
_STUDENT_T_UNWRITTEN_LEAVES = ("location", "scale_cholesky")

# EQUAL conditions only: the Student-t family rejects every INTERVAL. The
# second variable's support is (0, +inf).
_STUDENT_T_SCENARIOS = {
    "equal_first": (
        (_EQUAL, _FREE, _FREE),
        (0.3, -_INF, -_INF),
        (_INF, _INF, _INF),
    ),
    "equal_first_two": (
        (_EQUAL, _EQUAL, _FREE),
        (0.3, 1.2, -_INF),
        (_INF, _INF, _INF),
    ),
    "all_free": ((_FREE,) * 3, (-_INF,) * 3, (_INF,) * 3),
    "all_equal": ((_EQUAL,) * 3, (0.3, 1.2, -0.4), (_INF,) * 3),
}

# Conditions a file may be edited to hold that a Student-t condition() rejects:
# (modes, lower, upper)
_STUDENT_T_INVALID_CONDITIONS = (
    (
        "interval_inside_the_support",
        (_FREE, _INTERVAL, _FREE),
        (-_INF, 0.5, -_INF),
        (_INF, 2.0, _INF),
    ),
    (
        "whole_line_interval",
        (_INTERVAL, _FREE, _FREE),
        (-_INF, -_INF, -_INF),
        (_INF, _INF, _INF),
    ),
    (
        "interval_beside_an_equal",
        (_EQUAL, _INTERVAL, _FREE),
        (0.3, -5.0, -_INF),
        (_INF, 2.0, _INF),
    ),
    (
        "equal_on_the_lower_bound",
        (_FREE, _EQUAL, _FREE),
        (-_INF, 0.0, -_INF),
        (_INF, _INF, _INF),
    ),
)

# A correlation whose first two variables are nearly identical: its smallest
# eigenvalue is 1 - rho = 5e-11, below the 1e-10 floor and above the lower one.
_BETWEEN_FLOORS_RHO = 1.0 - 5e-11
_BETWEEN_FLOORS = [
    [1.0, _BETWEEN_FLOORS_RHO, 0.3],
    [_BETWEEN_FLOORS_RHO, 1.0, 0.3],
    [0.3, 0.3, 1.0],
]

# Correlations a file may be edited to hold, each rejected on load
_INVALID_CORRELATIONS = (
    # Eigenvalues near -0.8, 1.9 and 1.9
    (
        "indefinite",
        [[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]],
    ),
    # The first two variables identical: an eigenvalue of 0
    (
        "singular",
        [[1.0, 1.0, 0.3], [1.0, 1.0, 0.3], [0.3, 0.3, 1.0]],
    ),
    ("below_the_eigenvalue_floor", _BETWEEN_FLOORS),
    (
        "not_symmetric",
        [[1.0, 0.5, 0.2], [0.4, 1.0, 0.1], [0.2, 0.1, 1.0]],
    ),
    (
        "diagonal_not_one",
        [[2.0, 0.5, 0.2], [0.5, 1.0, 0.1], [0.2, 0.1, 1.0]],
    ),
    ("too_few_variables", [[1.0, 0.5], [0.5, 1.0]]),
    (
        "ragged",
        [[1.0, 0.5, 0.2], [0.5, 1.0], [0.2, 0.1, 1.0]],
    ),
)


def _student_t():
    """The Student-t module, imported when a test runs.

    Returns:
        module: ``metalog_jax.copula.student_t``.
    """
    return importlib.import_module(_STUDENT_T_MODULE)


def _singular_tau_data():
    """Three columns whose Kendall correlation estimate is singular.

    Each column holds the same normal quantiles; the second and third reverse
    disjoint blocks of the first's order (see ``_REVERSED_BLOCK``).

    Returns:
        numpy.ndarray: The (n, 3) data.
    """
    values = stats.norm.ppf((np.arange(_NUM_ROWS) + 0.5) / _NUM_ROWS)
    low = np.arange(_NUM_ROWS)
    low[:_REVERSED_BLOCK] = low[:_REVERSED_BLOCK][::-1]
    high = np.arange(_NUM_ROWS)
    high[-_REVERSED_BLOCK:] = high[-_REVERSED_BLOCK:][::-1]
    return np.column_stack([values, values[low], values[high]])


@functools.cache
def _student_t_fit(kind):
    """The data and Student-t model of one of ``_FIT_KINDS``.

    Args:
        kind: The fit: df by profile likelihood, df fixed, or a projected
            correlation (with df fixed).

    Returns:
        tuple: The (n, d) data and the model fitted to it.
    """
    df = None if kind == _PROFILE_LIKELIHOOD else _FIXED_DF
    if kind == _PROJECTED:
        data = _singular_tau_data()
    else:
        data = _correlated_data(np.random.default_rng(_SEED), _NUM_ROWS)
    model = fit_copula(
        data, list(_ENTRIES), list(_IDS), family=CopulaFamily.STUDENT_T, df=df
    )
    return data, model


@functools.cache
def _student_t_conditional_fit():
    """The shared data, and its Student-t model with a lower-bounded marginal.

    Returns:
        tuple: The (n, d) data and its Student-t model, df by profile
            likelihood.
    """
    data = _correlated_data(np.random.default_rng(_SEED), _NUM_ROWS)
    model = fit_copula(
        data,
        list(_CONDITIONAL_ENTRIES),
        list(_IDS),
        family=CopulaFamily.STUDENT_T,
    )
    return data, model


def _student_t_outputs(model, data):
    """The compared Student-t evaluators, and every sampler with a fixed seed."""
    return _outputs(model, data, evaluators=_STUDENT_T_EVALUATORS)


def _student_t_cdfs(model, data):
    """The Student-t joint CDFs and their error estimates at the fixed points.

    The points are those of ``_outputs``: uniforms for the copula CDF, and the
    data's first rows for the joint one.

    Args:
        model: The Student-t model.
        data: The (n, d) data the model was fitted to.

    Returns:
        dict: Each name of ``_STUDENT_T_CDFS`` mapped to a (2, T) NumPy array:
            the probabilities, then their error estimates.
    """
    rng = np.random.default_rng(_SEED + 1)
    uniforms = jnp.asarray(rng.uniform(0.01, 0.99, (_NUM_POINTS, len(_IDS))))
    points = {"copula_cdf": uniforms, "cdf": jnp.asarray(data[:_NUM_POINTS])}
    results = {}
    for name, with_error in _STUDENT_T_CDFS.items():
        probability = np.asarray(getattr(model, name)(points[name]))
        estimates = np.asarray(getattr(model, with_error)(points[name]))
        # The plain method returns the _with_error method's probability
        np.testing.assert_array_equal(probability, estimates[0], err_msg=name)
        results[name] = estimates
    return results


@contextlib.contextmanager
def _patched_cdf_tuning():
    """Patch the joint CDF's stages, stopping rule and query tile together.

    Yields:
        None: While the patches are in place.
    """
    with (
        _patched_value(_MvtCdf.FIRST_STAGE_POINTS, _LARGE_FIRST_STAGE),
        _patched_value(_MvtCdf.CONFIRMING_STAGES, _TWO_CONFIRMING_STAGES),
        _patched_value(_Blocks.LATTICE_QUERIES, _SMALL_LATTICE_TILE),
    ):
        yield


@contextlib.contextmanager
def _patched_fit_tuning():
    """Patch the Higham iterations, the df grid and the query tile together.

    Yields:
        None: While the patches are in place.
    """
    with (
        _patched_value(_Higham.ITERATIONS, _FEW_HIGHAM_ITERATIONS),
        _patched_value(_DfGrid.VALUES, _COARSE_DF_GRID),
        _patched_value(_Blocks.QUERY, _SMALL_QUERY_BLOCK),
    ):
        yield


def _assert_same_parameters(loaded, model):
    """Assert the loaded model's copula parameters are bit-for-bit the saved ones.

    Args:
        loaded: The reloaded model.
        model: The model that was saved.
    """
    for name in ("correlation", "cholesky", "df", "projected", "variable_ids"):
        np.testing.assert_array_equal(
            getattr(loaded, name), getattr(model, name), err_msg=name
        )


class _StudentTModelTestCase(_FittedModelTestCase):
    """Fits the profile-likelihood Student-t model once, and saves its JSON."""

    @staticmethod
    def _fit():
        """The profile-likelihood Student-t model.

        Returns:
            tuple: The (n, d) data and the model fitted to it.
        """
        return _student_t_fit(_PROFILE_LIKELIHOOD)


class StudentTRoundTripTest(parameterized.TestCase):
    """A reloaded Student-t model gives identical outputs."""

    def test_the_fits_cover_both_df_methods_and_a_projection(self):
        """The fits the round trips use are the kinds their names say."""
        expected = {
            _PROFILE_LIKELIHOOD: (DegreesOfFreedomMethod.PROFILE_LIKELIHOOD, False),
            _FIXED: (DegreesOfFreedomMethod.FIXED, False),
            _PROJECTED: (DegreesOfFreedomMethod.FIXED, True),
        }
        for kind, (df_method, projected) in expected.items():
            _, model = _student_t_fit(kind)
            self.assertEqual(model.df_method, df_method, msg=kind)
            self.assertEqual(bool(model.projected), projected, msg=kind)

    @parameterized.named_parameters(*((kind, kind) for kind in _FIT_KINDS))
    def test_dumps_then_loads_gives_identical_outputs(self, kind):
        """Every compared evaluator and sampler is bit-for-bit after a reload."""
        data, model = _student_t_fit(kind)
        loaded = MetalogCopula.loads(model.dumps())
        self.assertIsInstance(loaded, _student_t().StudentTMetalogCopula)
        _assert_outputs_identical(
            _student_t_outputs(loaded, data), _student_t_outputs(model, data)
        )

    @parameterized.named_parameters(*((kind, kind) for kind in _FIT_KINDS))
    def test_dumps_then_loads_gives_identical_cdfs(self, kind):
        """Each joint CDF and its error estimate is bit-for-bit after a reload."""
        data, model = _student_t_fit(kind)
        loaded = MetalogCopula.loads(model.dumps())
        _assert_outputs_identical(
            _student_t_cdfs(loaded, data), _student_t_cdfs(model, data)
        )

    def test_save_then_load_gives_identical_outputs(self):
        """Every evaluator, CDF and sampler is bit-for-bit after save and load."""
        data, model = _student_t_fit(_PROFILE_LIKELIHOOD)
        with _temporary_path() as path:
            model.save(path)
            loaded = MetalogCopula.load(path)
        self.assertIsInstance(loaded, _student_t().StudentTMetalogCopula)
        _assert_outputs_identical(
            _student_t_outputs(loaded, data), _student_t_outputs(model, data)
        )
        _assert_outputs_identical(
            _student_t_cdfs(loaded, data), _student_t_cdfs(model, data)
        )

    @parameterized.named_parameters(*((kind, kind) for kind in _FIT_KINDS))
    def test_reloaded_model_keeps_its_parameters(self, kind):
        """Correlation, Cholesky factor, df, projected and IDs are identical."""
        _, model = _student_t_fit(kind)
        loaded = MetalogCopula.loads(model.dumps())
        _assert_same_parameters(loaded, model)
        for name in ("dim", "family", "estimator", "df_method"):
            self.assertEqual(getattr(loaded, name), getattr(model, name), msg=name)
        self.assertEqual(
            [type(m) for m in loaded.marginals], [type(m) for m in model.marginals]
        )

    def test_the_family_class_loads_its_own_file(self):
        """Called on StudentTMetalogCopula, loads reads a Student-t file."""
        _, model = _student_t_fit(_PROFILE_LIKELIHOOD)
        model_class = _student_t().StudentTMetalogCopula
        self.assertIsInstance(model_class.loads(model.dumps()), model_class)

    def test_the_other_familys_class_rejects_the_file(self):
        """EmpiricalBetaMetalogCopula.loads can't return a Student-t model."""
        _, model = _student_t_fit(_PROFILE_LIKELIHOOD)
        with self.assertRaises(ValueError):
            EmpiricalBetaMetalogCopula.loads(model.dumps())


class StudentTFileContentsTest(_StudentTModelTestCase):
    """What a Student-t model's file holds, and leaves out (json-format.md)."""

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
        ("family", "family", CopulaFamily.STUDENT_T),
        ("estimator", "estimator", DependenceEstimator.KENDALL_TAU_B),
    )
    def test_enums_are_stored_by_integer_value(self, key, member):
        """The family and estimator are written as their Enum's integer value."""
        self.assertIs(type(self.payload[key]), int)
        self.assertEqual(self.payload[key], member.value)

    def test_parameters_hold_exactly_the_student_t_keys(self):
        """correlation, df, df_method and projected, and nothing else."""
        self.assertCountEqual(self.payload["parameters"], _STUDENT_T_PARAMETER_KEYS)

    def test_parameters_hold_the_models_values(self):
        """Each saved parameter is the model's, the enum by integer value."""
        parameters = self.payload["parameters"]
        np.testing.assert_array_equal(parameters["correlation"], self.model.correlation)
        self.assertEqual(parameters["df"], float(self.model.df))
        self.assertIs(type(parameters["df_method"]), int)
        self.assertEqual(
            parameters["df_method"], DegreesOfFreedomMethod.PROFILE_LIKELIHOOD.value
        )
        self.assertIs(parameters["projected"], False)

    def test_the_cholesky_factor_is_absent_from_the_file(self):
        """The cached Cholesky factor isn't written: load recomputes it."""
        self.assertNotIn("cholesky", self.text)

    def test_reloaded_cholesky_factor_is_recomputed_identically(self):
        """The Cholesky factor rebuilt on load is bit-for-bit the fitted one."""
        loaded = MetalogCopula.loads(self.text)
        np.testing.assert_array_equal(loaded.cholesky, self.model.cholesky)

    def test_no_data_value_is_stored(self):
        """No number in the file equals any of the continuous data's values."""
        stored = set(_numbers(self.payload))
        self.assertEmpty(stored & set(self.data.ravel().tolist()))


class StudentTParameterErrorsTest(_StudentTModelTestCase):
    """Bad Student-t parameter blocks fail to load with ValueError."""

    @parameterized.named_parameters(*((key, key) for key in _STUDENT_T_PARAMETER_KEYS))
    def test_missing_parameter_key_raises_value_error(self, key):
        """Each Student-t parameter is required."""
        text = self._edited(lambda p: p["parameters"].pop(key))
        with self.assertRaises(ValueError):
            MetalogCopula.loads(text)

    @parameterized.named_parameters(
        ("cholesky", "cholesky", np.eye(len(_IDS)).tolist()),
        ("row_stream_id", "row_stream_id", _ROW_STREAM_ID),
        ("ranks", "ranks", [[1.0] * len(_IDS)]),
    )
    def test_unknown_parameter_key_raises_value_error(self, key, value):
        """A key the Student-t block doesn't define is rejected."""
        text = self._edited(lambda p: p["parameters"].update({key: value}))
        with self.assertRaises(ValueError):
            MetalogCopula.loads(text)

    @parameterized.named_parameters(("zero", 0.0), ("negative", -1.0))
    def test_df_at_or_below_zero_raises_value_error(self, df):
        """The degrees of freedom must be positive."""
        text = self._edited(lambda p: p["parameters"].update(df=df))
        with self.assertRaises(ValueError):
            MetalogCopula.loads(text)

    @parameterized.named_parameters(
        ("above_the_last_value", max(DegreesOfFreedomMethod).value + 1),
        ("negative", -1),
    )
    def test_unknown_df_method_raises_value_error(self, value):
        """A df_method that isn't a DegreesOfFreedomMethod value is rejected."""
        text = self._edited(lambda p: p["parameters"].update(df_method=value))
        with self.assertRaises(ValueError):
            MetalogCopula.loads(text)

    def test_the_other_familys_estimator_raises_value_error(self):
        """A Student-t file must name the KENDALL_TAU_B estimator."""
        estimator = DependenceEstimator.EMPIRICAL_RANKS.value
        text = self._edited(lambda p: p.update(estimator=estimator))
        with self.assertRaises(ValueError):
            MetalogCopula.loads(text)

    @parameterized.named_parameters(*_INVALID_CORRELATIONS)
    def test_invalid_correlation_raises_value_error(self, correlation):
        """A correlation that isn't d x d, symmetric, unit-diagonal and PD fails."""
        text = self._edited(lambda p: p["parameters"].update(correlation=correlation))
        with self.assertRaises(ValueError):
            MetalogCopula.loads(text)


class StudentTStreamIdErrorsTest(_StudentTModelTestCase):
    """Bad variable IDs fail to load with the fit's ValueError."""

    @parameterized.named_parameters(
        ("repeated_id", [101, 205, 101]),
        ("negative_id", [101, -1, 330]),
        ("id_above_the_stream_range", [101, _ABOVE_STREAM_RANGE, 330]),
    )
    def test_bad_variable_ids_raise_the_fits_value_error(self, variable_ids):
        """The load error is the one fit_copula raises for the same IDs."""
        with self.assertRaises(ValueError) as fit_error:
            fit_copula(
                self.data,
                list(_ENTRIES),
                variable_ids,
                family=CopulaFamily.STUDENT_T,
                df=_FIXED_DF,
            )
        text = self._edited(lambda p: p.update(variable_ids=variable_ids))
        with self.assertRaisesWithLiteralMatch(ValueError, str(fit_error.exception)):
            MetalogCopula.loads(text)


class StudentTTuningChangeTest(_StudentTModelTestCase):
    """A Student-t file still loads after tuning changes."""

    @parameterized.named_parameters(*((name, name) for name in _STUDENT_T_EVALUATORS))
    def test_reload_under_new_fit_tuning_matches(self, method):
        """New Higham iterations, df grid and query tile: outputs still match."""
        expected = _student_t_outputs(self.model, self.data)[method]
        with _patched_fit_tuning():
            loaded = MetalogCopula.loads(self.text)
            actual = _student_t_outputs(loaded, self.data)[method]
        np.testing.assert_allclose(actual, expected, **_STUDENT_T_TOLERANCES[method])

    def test_reload_under_new_cdf_tuning_matches(self):
        """New stages, stopping rule and tile: the CDFs agree to their accuracy."""
        expected = _student_t_cdfs(self.model, self.data)
        with _patched_cdf_tuning():
            loaded = MetalogCopula.loads(self.text)
            actual = _student_t_cdfs(loaded, self.data)
        _assert_same_parameters(loaded, self.model)
        for name, value in expected.items():
            np.testing.assert_allclose(
                actual[name], value, err_msg=name, **_STUDENT_T_CDF_TOLERANCE
            )

    @parameterized.named_parameters(*((kind, kind) for kind in _FIT_KINDS))
    def test_reload_under_new_fit_tuning_keeps_the_parameters(self, kind):
        """Load refits nothing: df off the new grid and rho stay as saved."""
        _, model = _student_t_fit(kind)
        text = model.dumps()
        with _patched_fit_tuning():
            loaded = MetalogCopula.loads(text)
        _assert_same_parameters(loaded, model)
        self.assertEqual(loaded.df_method, model.df_method)

    @parameterized.named_parameters(*((kind, kind) for kind in _FIT_KINDS))
    def test_saved_model_loads_under_a_lower_eigenvalue_floor(self, kind):
        """Lowering the floor, the only way it may move, never breaks a file."""
        data, model = _student_t_fit(kind)
        expected = _student_t_outputs(model, data)
        text = model.dumps()
        with _patched_value(_Floors.EIGENVALUE, _LOWER_EIGENVALUE_FLOOR):
            loaded = MetalogCopula.loads(text)
            actual = _student_t_outputs(loaded, data)
        _assert_same_parameters(loaded, model)
        for method in _STUDENT_T_EVALUATORS:
            np.testing.assert_allclose(
                actual[method],
                expected[method],
                err_msg=method,
                **_STUDENT_T_TOLERANCES[method],
            )

    def test_load_checks_the_correlation_against_the_current_floor(self):
        """A matrix between the two floors is rejected, then loads once lowered."""
        text = self._edited(
            lambda p: p["parameters"].update(correlation=_BETWEEN_FLOORS)
        )
        with self.assertRaises(ValueError):
            MetalogCopula.loads(text)
        with _patched_value(_Floors.EIGENVALUE, _LOWER_EIGENVALUE_FLOOR):
            loaded = MetalogCopula.loads(text)
        np.testing.assert_array_equal(loaded.correlation, _BETWEEN_FLOORS)


class _StudentTScenarioTestCase(_ConditionedScenarioTestCase):
    """Conditions the shared Student-t model on two EQUAL variables."""

    conditions = _STUDENT_T_SCENARIOS["equal_first_two"]

    @staticmethod
    def _fit():
        """The shared data and its Student-t model.

        Returns:
            tuple: The (n, d) data and the model fitted to it.
        """
        return _student_t_conditional_fit()


class StudentTConditionalRoundTripTest(_StudentTScenarioTestCase):
    """A reloaded Student-t scenario gives identical outputs."""

    @parameterized.named_parameters(*((name, name) for name in _STUDENT_T_SCENARIOS))
    def test_dumps_then_loads_gives_identical_outputs(self, name):
        """Every evaluator and rvs is bit-for-bit after dumps and loads."""
        scenario = self.model.condition(*_STUDENT_T_SCENARIOS[name])
        loaded = copula_base.ConditionalMetalogCopula.loads(scenario.dumps())
        _assert_outputs_identical(
            _conditional_outputs(loaded), _conditional_outputs(scenario)
        )

    def test_save_then_load_gives_identical_outputs(self):
        """Every evaluator and rvs is bit-for-bit after save and load."""
        with _temporary_path() as path:
            self.scenario.save(path)
            loaded = copula_base.ConditionalMetalogCopula.load(path)
        _assert_outputs_identical(
            _conditional_outputs(loaded), _conditional_outputs(self.scenario)
        )

    def test_loads_returns_the_student_t_scenario_class(self):
        """A Student-t parent loads as a Student-t scenario."""
        module = _student_t()
        loaded = copula_base.ConditionalMetalogCopula.loads(self.text)
        self.assertIsInstance(loaded, module.StudentTConditionalMetalogCopula)
        self.assertIsInstance(loaded.parent, module.StudentTMetalogCopula)

    def test_reloaded_scenario_keeps_its_conditions_and_parent(self):
        """The modes, bounds and the parent's parameters are identical."""
        loaded = copula_base.ConditionalMetalogCopula.loads(self.text)
        for actual, expected in zip(
            (loaded.modes, loaded.lower, loaded.upper), self.conditions, strict=True
        ):
            np.testing.assert_array_equal(actual, expected)
        _assert_same_parameters(loaded.parent, self.model)

    @parameterized.named_parameters(
        *((name, name) for name in _STUDENT_T_CACHED_LEAVES)
    )
    def test_cached_leaf_is_recomputed_identically_on_load(self, leaf):
        """Each cached leaf, rebuilt on load, is bit-for-bit the original."""
        loaded = copula_base.ConditionalMetalogCopula.loads(self.text)
        np.testing.assert_array_equal(
            getattr(loaded, leaf), getattr(self.scenario, leaf)
        )


class StudentTConditionalFileContentsTest(_StudentTScenarioTestCase):
    """What a Student-t scenario's file holds, and leaves out (json-format.md)."""

    def setUp(self):
        """Parse the saved JSON."""
        super().setUp()
        self.payload = json.loads(self.text)

    def test_envelope_holds_exactly_the_scenario_keys(self):
        """The top level holds the format, version, parent and the conditions."""
        self.assertCountEqual(self.payload, _CONDITIONAL_KEYS)
        self.assertEqual(self.payload["format"], _CONDITIONAL_FORMAT)
        self.assertEqual(self.payload["format_version"], _FORMAT_VERSION)

    def test_parent_is_the_models_own_json(self):
        """The parent is the joint model object that the model's dumps writes."""
        self.assertEqual(self.payload["parent"], json.loads(self.model.dumps()))

    def test_conditions_are_written_with_null_for_infinite_bounds(self):
        """Modes by integer value; infinite bounds as null, finite as numbers."""
        modes, lower, upper = self.conditions
        self.assertEqual(self.payload["modes"], list(modes))
        self.assertEqual(self.payload["lower"], _bounds_json(lower))
        self.assertEqual(self.payload["upper"], _bounds_json(upper))

    @parameterized.named_parameters(
        *((name, name) for name in _STUDENT_T_UNWRITTEN_LEAVES)
    )
    def test_cached_leaf_is_absent_from_the_file(self, leaf):
        """No cached leaf is written: load recomputes each one."""
        self.assertNotIn(leaf, self.text)


class StudentTConditionErrorsOnLoadTest(_StudentTScenarioTestCase):
    """Edited conditions fail to load with condition()'s error."""

    @parameterized.named_parameters(*_STUDENT_T_INVALID_CONDITIONS)
    def test_invalid_condition_raises_the_condition_error(self, modes, lower, upper):
        """Any INTERVAL mode, or a bad EQUAL value, fails as condition() fails."""
        self._assert_load_raises_conditions_error(modes, lower, upper)


class StudentTConditionalTuningChangeTest(_StudentTScenarioTestCase):
    """A Student-t scenario reloads after tuning changes."""

    @parameterized.named_parameters(*((name, name) for name in _CONDITIONAL_EVALUATORS))
    def test_reload_under_new_fit_tuning_matches(self, method):
        """New Higham iterations, df grid and query tile: outputs still match."""
        expected = _conditional_outputs(self.scenario)[method]
        with _patched_fit_tuning():
            loaded = copula_base.ConditionalMetalogCopula.loads(self.text)
            actual = _conditional_outputs(loaded)[method]
        _assert_same_parameters(loaded.parent, self.model)
        np.testing.assert_allclose(
            actual, expected, **_STUDENT_T_CONDITIONAL_TOLERANCES[method]
        )

    def test_saved_scenario_loads_under_a_lower_eigenvalue_floor(self):
        """Lowering the floor, the only way it may move, never breaks a file."""
        expected = _conditional_outputs(self.scenario)
        with _patched_value(_Floors.EIGENVALUE, _LOWER_EIGENVALUE_FLOOR):
            loaded = copula_base.ConditionalMetalogCopula.loads(self.text)
            actual = _conditional_outputs(loaded)
        _assert_same_parameters(loaded.parent, self.model)
        for method in _CONDITIONAL_EVALUATORS:
            np.testing.assert_allclose(
                actual[method],
                expected[method],
                err_msg=method,
                **_STUDENT_T_CONDITIONAL_TOLERANCES[method],
            )


if __name__ == "__main__":
    absltest.main()
