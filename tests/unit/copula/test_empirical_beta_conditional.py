# Copyright: Travis Jefferies 2026
"""Tests for the empirical beta conditioned scenario.

``MetalogCopula.condition(modes, lower, upper)`` returns the family's
``ConditionalMetalogCopula`` (contracts/python-api.md § ConditionalMetalogCopula,
data-model.md § EmpiricalBetaConditionalMetalogCopula):

- ``modes``, ``lower`` and ``upper`` are (d,) arrays or lists; ``modes`` holds
  ``ConditionMode`` values, ``EQUAL`` reads its value from ``lower``, and
  ``INTERVAL`` is (lower, upper] with infinite ends allowed;
- the scenario stores ``parent``, ``modes``, ``lower`` and ``upper`` as given,
  and caches ``log_weights``, ``log_normalizer``, ``log_interval_probability``,
  ``lower_logit``, ``upper_logit`` and ``lattice_weights``;
- ``rvs`` returns (size, d); ``logpdf`` and ``pdf`` take (..., d) values and
  return (...); ``cdf`` takes (..., d) values and ``ppf`` (..., d)
  probabilities, and both return (..., d).

The scenarios are compared with the NumPy reference of
``tests/unit/copula/reference.py`` (research.md R7) for d in {2, 4}, with and
without ties, on mixes of ``EQUAL``, ``INTERVAL`` and ``FREE`` that put each of
the four boundedness types in each mode. The other classes check the samples,
the special cases of FR-021, the conditioned support, the output shapes, the
random streams (FR-018, FR-021, research.md R14), one compiled function for
two patterns (FR-022), working memory (FR-015) and ``jax.eval_shape``. Tail and
boundary cases, and batches of conditions, belong in classes of their own.

Row weights are compared after normalization, log_weights - log_normalizer:
the reference's raw weights include log(1/n), and the scenario's needn't.

"Identical" means bit-for-bit, asserted with ``numpy.testing.assert_array_equal``
(research.md R22).
"""

import functools
import itertools

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from jax.experimental import checkify
from scipy import special, stats

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogInputData,
    MetalogParameters,
    MetalogRandomVariableParameters,
)
from metalog_jax.copula import base, empirical_beta
from metalog_jax.copula.base import _stream_uniforms
from metalog_jax.copula.empirical_beta import EmpiricalBetaMetalogCopula
from metalog_jax.copula.enums import ConditionMode, _UniformClamp
from metalog_jax.copula.fit import fit_copula
from metalog_jax.metalog import fit
from metalog_jax.utils import DEFAULT_Y, JaxUniformDistributionParameters
from tests.unit.copula import reference

_FREE = ConditionMode.FREE.value
_EQUAL = ConditionMode.EQUAL.value
_INTERVAL = ConditionMode.INTERVAL.value

_DATA_SEED = 20261211
_MARGINAL_SEED = 20261212
_SAMPLE_SEED = 7

_IDS = (101, 205, 330, 412)
_ROW_STREAM_ID = 999

# n = 200 rows (n_pad = 256), with a strong dependence (correlation 0.8)
# between every pair of columns: enough rows for half ranks, and cheap for the
# reference's one scipy call per row.
_NUM_ROWS = 200
_DEPENDENCE = 0.8
# Tied data: values rounded to the nearest 1 / _TIE_GRID, so half ranks abound.
_TIE_GRID = 2.0

_FLOAT64 = jnp.float64

# contracts/python-api.md § Tolerances, for the empirical beta conditionals:
# - ppf: a relative 1e-8 against the brentq reference (FR-023);
# - cdf: an absolute 1e-10 against the reference, and for cdf(ppf(p)) = p
#   (spec US3 scenario 3);
# - logpdf: an absolute 1e-8 on the log density; pdf: the relative 1e-8 that
#   an absolute 1e-8 on its log means.
# The same values hold a scenario with every mode FREE, or with whole-line
# intervals, to the unconditional model and its marginals.
_PPF_RTOL = 1e-8
_CDF_ATOL = 1e-10
_LOG_DENSITY_ATOL = 1e-8
_DENSITY_RTOL = 1e-8
# Normalized log row weights and the log interval probability are log
# densities and log masses, held to the log-density tolerance. Each is a sum
# of a few log beta terms of magnitude up to a few hundred, so a few ulps of
# each is about 1e-11, far inside it.
_LOG_WEIGHT_ATOL = 1e-8
# The interval bounds' logits come from the marginal's own _cdf_logit in both
# the scenario and the reference; only compilation can move them, by an ulp or
# two.
_LOGIT_RTOL = 1e-12

# FR-023's range of p, with 0.9 for spec US3 scenario 3, and interior
# probabilities whose reference quantiles are query points inside the
# conditioned support.
_PROBABILITIES = np.array([0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999])
_INTERIOR_PROBABILITIES = np.array([0.05, 0.3, 0.6, 0.95])
# Copula-scale points mapped through each marginal's quantile: they fall below,
# inside and above the intervals, so the CDFs are checked at 0, between and 1.
_GRID = np.array([0.02, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 0.98])

# Conditions, one entry per column: (mode,) for FREE, (mode, p) for EQUAL at
# the marginal's quantile p, and (mode, p_low, p_high) for INTERVAL between the
# marginal's quantiles, where 0 means -inf and 1 means +inf. Columns use one
# marginal per boundedness type: lower-bounded at 0, unbounded, bounded on
# [0, 1], upper-bounded at 0. Across the cases every type is EQUAL, INTERVAL
# and FREE, so it is both a conditioned and a queried variable.
_CONDITIONS = {
    "d2_equal_interval": ((_EQUAL, 0.4), (_INTERVAL, 0.6, 1.0)),
    "d2_interval_free": ((_INTERVAL, 0.0, 0.3), (_FREE,)),
    "d2_free_equal": ((_FREE,), (_EQUAL, 0.7)),
    "d4_equal_interval_free_free": (
        (_EQUAL, 0.4),
        (_INTERVAL, 0.2, 0.75),
        (_FREE,),
        (_FREE,),
    ),
    "d4_free_free_interval_equal": (
        (_FREE,),
        (_FREE,),
        (_INTERVAL, 0.0, 0.35),
        (_EQUAL, 0.6),
    ),
    "d4_interval_equal_free_interval": (
        (_INTERVAL, 0.7, 1.0),
        (_EQUAL, 0.25),
        (_FREE,),
        (_INTERVAL, 0.15, 0.6),
    ),
}

# A whole-line interval at columns 0 and 2, with column 1 EQUAL, and the same
# condition with those columns FREE.
_WHOLE_LINE = ((_INTERVAL, 0.0, 1.0), (_EQUAL, 0.4), (_INTERVAL, 0.0, 1.0), (_FREE,))
_WHOLE_LINE_AS_FREE = ((_FREE,), (_EQUAL, 0.4), (_FREE,), (_FREE,))
_ALL_FREE = ((_FREE,),) * 4
_ALL_EQUAL = ((_EQUAL, 0.3), (_EQUAL, 0.45), (_EQUAL, 0.6), (_EQUAL, 0.8))
# A step either side of an EQUAL value, on the value scale.
_EQUAL_STEP = 1e-3

# Sampling: enough draws that FREE and INTERVAL columns plainly vary.
_SAMPLE_SIZE = 2_000

# Streams: three unbounded columns (EQUAL, INTERVAL, FREE), 500 draws. A moved
# ID, a substituted ID for the EQUAL variable, and a moved row stream ID.
_STREAM_IDS = (101, 205, 330)
_STREAM_CONDITION = ((_EQUAL, 0.4), (_INTERVAL, 0.3, 0.8), (_FREE,))
_STREAM_SIZE = 500
_OTHER_ID = 77
_OTHER_ROW_STREAM_ID = 1234
# The samples' copula-scale logits against those rebuilt from the streams with
# scipy's betainc and betaincinv: both invert a beta to about 1e-12, so the
# logits agree far inside 1e-6. A wrong row moves a rank by at least 1/2, and
# the logit by at least about 2 / n = 1e-2; a wrong stream moves every value.
_STREAM_LOGIT_ATOL = 1e-6

# Output shapes: the leading shapes of the query arrays.
_LEADING_SHAPES = (("point", ()), ("rows", (5,)), ("grid", (2, 3)))

# Working memory (FR-015, research.md R21), at d = 2 with modes
# (INTERVAL, FREE), on compiled code only: nothing at these sizes is allocated
# or run. A rank-lattice window holds WINDOW x sqrt(n_pad) points, so the CDF's
# and quantile's working memory may grow by sqrt(2**16 / 2**12) = 4 and no more.
_MEMORY_DIM = 2
_SMALL_PADDED_ROWS = 2**12
_LARGE_PADDED_ROWS = 2**16
_FEW_QUERIES = 2**10
_MANY_QUERIES = 2**14
_WINDOW_MEMORY_GROWTH = 4
_WINDOW_METHODS = ("cdf", "ppf")


def _marginal_parameters(boundedness, upper_bound=0.0):
    """Five-term Feasible metalog parameters with bounds at 0 (and upper_bound).

    Args:
        boundedness: The marginal's boundedness type.
        upper_bound: The upper bound, used by BOUNDED only.

    Returns:
        MetalogParameters: The parameters.
    """
    return MetalogParameters(
        boundedness=boundedness,
        method=MetalogFitMethod.Feasible,
        lower_bound=0.0,
        upper_bound=upper_bound,
        num_terms=5,
    )


@functools.cache
def _marginals():
    """Four fitted marginals, one per boundedness type, fitted once.

    Returns:
        tuple[Metalog, ...]: Lower-bounded at 0 (lognormal data), unbounded
        (normal), bounded on [0, 1] (beta(2, 3)) and upper-bounded at 0
        (negated lognormal), each fitted on 500 values.
    """
    rng = np.random.default_rng(_MARGINAL_SEED)
    size = 500
    entries = (
        (
            _marginal_parameters(MetalogBoundedness.STRICTLY_LOWER_BOUND),
            np.exp(rng.standard_normal(size)),
        ),
        (
            _marginal_parameters(MetalogBoundedness.UNBOUNDED),
            rng.standard_normal(size),
        ),
        (
            _marginal_parameters(MetalogBoundedness.BOUNDED, upper_bound=1.0),
            rng.beta(2.0, 3.0, size),
        ),
        (
            _marginal_parameters(MetalogBoundedness.STRICTLY_UPPER_BOUND),
            -np.exp(rng.standard_normal(size)),
        ),
    )
    return tuple(
        fit(MetalogInputData.from_values(jnp.asarray(values), DEFAULT_Y, False), p)
        for p, values in entries
    )


def _data(dim, ties=False):
    """Fixed equicorrelated normal data, (n, d).

    Args:
        dim: The number of columns d.
        ties: Whether to round the data so that it has ties.

    Returns:
        np.ndarray: The data, with correlation 0.8 between every pair.
    """
    rng = np.random.default_rng(_DATA_SEED)
    shared = rng.standard_normal((_NUM_ROWS, 1))
    own = rng.standard_normal((_NUM_ROWS, dim))
    data = np.sqrt(_DEPENDENCE) * shared + np.sqrt(1.0 - _DEPENDENCE) * own
    return np.round(data * _TIE_GRID) / _TIE_GRID if ties else data


def _ranks(dim, ties=False):
    """Average ranks of the fixed data, unpadded, (n, d).

    Args:
        dim: The number of columns d.
        ties: Whether the data has ties.

    Returns:
        np.ndarray: scipy's average ranks, column by column.
    """
    return stats.rankdata(_data(dim, ties), axis=0)


def _model(ranks, marginals=None, variable_ids=None, row_stream_id=_ROW_STREAM_ID):
    """The empirical beta model of the given ranks.

    Args:
        ranks: Unpadded average ranks, (n, d).
        marginals: The d marginals; the shared ones, in order, when None.
        variable_ids: The d stream IDs; the first d of ``_IDS`` when None.
        row_stream_id: The row stream ID.

    Returns:
        EmpiricalBetaMetalogCopula: The model.
    """
    dim = np.shape(ranks)[1]
    return EmpiricalBetaMetalogCopula.from_ranks(
        ranks=jnp.asarray(ranks, dtype=_FLOAT64),
        marginals=_marginals()[:dim] if marginals is None else marginals,
        variable_ids=jnp.asarray(_IDS[:dim] if variable_ids is None else variable_ids),
        row_stream_id=row_stream_id,
    )


def _bound(marginal, probability):
    """A marginal's quantile, with probability 0 as -inf and 1 as +inf.

    Args:
        marginal: The fitted marginal.
        probability: The probability, in [0, 1].

    Returns:
        float: The value.
    """
    if probability in (0.0, 1.0):
        return -np.inf if probability == 0.0 else np.inf
    return float(marginal.ppf(jnp.asarray(probability)))


def _condition(marginals, spec):
    """The modes, lower and upper arrays of a condition spec.

    Args:
        marginals: The model's marginals.
        spec: One entry per column, as in ``_CONDITIONS``.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: (modes, lower, upper), each
        (d,); entries a mode ignores are 0.
    """
    modes, lower, upper = [], [], []
    for marginal, (mode, *probabilities) in zip(marginals, spec, strict=True):
        bounds = [_bound(marginal, p) for p in probabilities] + [0.0, 0.0]
        modes.append(mode)
        lower.append(bounds[0])
        upper.append(bounds[1] if mode == _INTERVAL else 0.0)
    return (
        np.asarray(modes, dtype=np.int64),
        np.asarray(lower, dtype=np.float64),
        np.asarray(upper, dtype=np.float64),
    )


def _condition_model(model, spec):
    """Condition a model on a spec.

    Args:
        model: The empirical beta model.
        spec: One entry per column, as in ``_CONDITIONS``.

    Returns:
        EmpiricalBetaConditionalMetalogCopula: The scenario.
    """
    modes, lower, upper = _condition(model.marginals, spec)
    return model.condition(jnp.asarray(modes), jnp.asarray(lower), jnp.asarray(upper))


def _reference(model, spec):
    """The NumPy reference of a model conditioned on a spec.

    Args:
        model: The empirical beta model.
        spec: One entry per column, as in ``_CONDITIONS``.

    Returns:
        reference.EmpiricalBetaConditionalReference: The reference scenario.
    """
    modes, lower, upper = _condition(model.marginals, spec)
    ranks = np.asarray(model.ranks)[: int(model.num_rows)]
    return reference.EmpiricalBetaConditionalReference(
        ranks, model.marginals, modes, lower, upper
    )


def _probabilities(probabilities, dim):
    """The same probabilities in every column.

    Args:
        probabilities: The (m,) probabilities.
        dim: The number of columns d.

    Returns:
        np.ndarray: The (m, d) probabilities.
    """
    return np.column_stack([probabilities] * dim)


def _grid_values(model):
    """Each marginal's quantile at the copula-scale grid.

    Args:
        model: The model whose marginals map the grid.

    Returns:
        np.ndarray: The (len(_GRID), d) values.
    """
    return np.column_stack(
        [np.asarray(marginal.ppf(jnp.asarray(_GRID))) for marginal in model.marginals]
    )


def _jax_params(size):
    """jax.random sampling parameters with the fixed sample seed.

    Args:
        size: The number of draws.

    Returns:
        MetalogRandomVariableParameters: The parameters.
    """
    return MetalogRandomVariableParameters(
        prng_params=JaxUniformDistributionParameters(seed=_SAMPLE_SEED), size=size
    )


def _assert_trees_identical(first, second):
    """Assert that two pytrees have one structure and identical leaves.

    Args:
        first: A pytree.
        second: Another pytree.
    """
    first_leaves, first_tree = jax.tree.flatten(first)
    second_leaves, second_tree = jax.tree.flatten(second)
    assert first_tree == second_tree, (first_tree, second_tree)
    for first_leaf, second_leaf in zip(first_leaves, second_leaves, strict=True):
        np.testing.assert_array_equal(first_leaf, second_leaf)


@functools.cache
def _case(name, ties):
    """The model, scenario and reference of a named condition, built once.

    Args:
        name: A key of ``_CONDITIONS``.
        ties: Whether the data has ties.

    Returns:
        tuple: (model, scenario, reference scenario).
    """
    spec = _CONDITIONS[name]
    model = _model(_ranks(len(spec), ties))
    return model, _condition_model(model, spec), _reference(model, spec)


def _reference_cases():
    """Every named condition, with and without ties.

    Returns:
        list[tuple]: (name, condition name, ties) named parameters.
    """
    return [
        (f"{name}_{'tied' if ties else 'tie_free'}", name, ties)
        for name, ties in itertools.product(_CONDITIONS, (False, True))
    ]


class ReferenceTest(parameterized.TestCase):
    """Mixed conditions match the NumPy reference of research.md R7."""

    @parameterized.named_parameters(*_reference_cases())
    def test_stores_the_condition_as_given(self, name, ties):
        """parent, modes, lower and upper are the model and arrays given."""
        model, scenario, _ = _case(name, ties)
        modes, lower, upper = _condition(model.marginals, _CONDITIONS[name])
        self.assertIsInstance(
            scenario, empirical_beta.EmpiricalBetaConditionalMetalogCopula
        )
        self.assertIsInstance(scenario, base.ConditionalMetalogCopula)
        _assert_trees_identical(scenario.parent, model)
        np.testing.assert_array_equal(scenario.modes, modes)
        np.testing.assert_array_equal(scenario.lower, lower)
        np.testing.assert_array_equal(scenario.upper, upper)

    @parameterized.named_parameters(*_reference_cases())
    def test_normalized_row_weights_match(self, name, ties):
        """log_weights - log_normalizer matches on real rows; padded rows are -inf."""
        model, scenario, expected = _case(name, ties)
        num_rows = int(model.num_rows)
        weights = np.asarray(scenario.log_weights) - float(scenario.log_normalizer)
        np.testing.assert_allclose(
            weights[:num_rows],
            expected.copula.log_weights - expected.copula.log_normalizer,
            atol=_LOG_WEIGHT_ATOL,
        )
        np.testing.assert_array_equal(
            np.asarray(scenario.log_weights)[num_rows:], -np.inf
        )

    @parameterized.named_parameters(*_reference_cases())
    def test_interval_probability_and_logits_match(self, name, ties):
        """The log interval probability and the INTERVAL bound logits match."""
        _, scenario, expected = _case(name, ties)
        np.testing.assert_allclose(
            float(scenario.log_interval_probability),
            expected.copula.log_interval_probability,
            atol=_LOG_WEIGHT_ATOL,
        )
        interval = expected.modes == _INTERVAL
        for field in ("lower_logit", "upper_logit"):
            with self.subTest(field=field):
                np.testing.assert_allclose(
                    np.asarray(getattr(scenario, field))[interval],
                    getattr(expected.copula, field)[interval],
                    rtol=_LOGIT_RTOL,
                )

    @parameterized.named_parameters(*_reference_cases())
    def test_ppf_matches_brentq(self, name, ties):
        """Quantiles at p from 0.001 to 0.999 are within a relative 1e-8."""
        _, scenario, expected = _case(name, ties)
        p = _probabilities(_PROBABILITIES, expected.modes.size)
        np.testing.assert_allclose(
            np.asarray(scenario.ppf(jnp.asarray(p))), expected.ppf(p), rtol=_PPF_RTOL
        )

    @parameterized.named_parameters(*_reference_cases())
    def test_cdf_inverts_ppf(self, name, ties):
        """cdf(ppf(p)) = p within 1e-10 for every non-EQUAL variable."""
        _, scenario, expected = _case(name, ties)
        p = _probabilities(_PROBABILITIES, expected.modes.size)
        cdf = np.asarray(scenario.cdf(scenario.ppf(jnp.asarray(p))))
        free = expected.modes != _EQUAL
        np.testing.assert_allclose(cdf[:, free], p[:, free], atol=_CDF_ATOL)

    @parameterized.named_parameters(*_reference_cases())
    def test_cdf_matches(self, name, ties):
        """Conditional CDFs below, inside and above the intervals match."""
        model, scenario, expected = _case(name, ties)
        x = _grid_values(model)
        np.testing.assert_allclose(
            np.asarray(scenario.cdf(jnp.asarray(x))), expected.cdf(x), atol=_CDF_ATOL
        )

    @parameterized.named_parameters(*_reference_cases())
    def test_logpdf_matches(self, name, ties):
        """The conditional log density inside the support matches."""
        _, scenario, expected = _case(name, ties)
        x = expected.ppf(_probabilities(_INTERIOR_PROBABILITIES, expected.modes.size))
        np.testing.assert_allclose(
            np.asarray(scenario.logpdf(jnp.asarray(x))),
            expected.logpdf(x),
            atol=_LOG_DENSITY_ATOL,
        )

    @parameterized.named_parameters(*_reference_cases())
    def test_pdf_matches(self, name, ties):
        """The conditional density inside the support matches."""
        _, scenario, expected = _case(name, ties)
        x = expected.ppf(_probabilities(_INTERIOR_PROBABILITIES, expected.modes.size))
        np.testing.assert_allclose(
            np.asarray(scenario.pdf(jnp.asarray(x))),
            expected.pdf(x),
            rtol=_DENSITY_RTOL,
        )


class SamplingTest(absltest.TestCase):
    """Samples repeat EQUAL values, stay in intervals, and vary when free."""

    @classmethod
    def setUpClass(cls):
        """Draws from the tied d = 4 model under a mixed condition."""
        super().setUpClass()
        spec = _CONDITIONS["d4_interval_equal_free_interval"]
        model = _model(_ranks(4, ties=True))
        cls.modes, cls.lower, cls.upper = _condition(model.marginals, spec)
        scenario = _condition_model(model, spec)
        cls.samples = np.asarray(scenario.rvs(_jax_params(_SAMPLE_SIZE)))

    def test_shape_and_finite(self):
        """Samples are (size, d) and finite."""
        self.assertEqual(self.samples.shape, (_SAMPLE_SIZE, 4))
        self.assertTrue(np.all(np.isfinite(self.samples)))

    def test_equal_column_repeats_its_value(self):
        """Every row of the EQUAL column is the given value."""
        np.testing.assert_array_equal(self.samples[:, 1], self.lower[1])

    def test_interval_columns_lie_in_their_intervals(self):
        """Each INTERVAL column lies in (lower, upper] and varies."""
        for column in np.flatnonzero(self.modes == _INTERVAL):
            with self.subTest(column=column):
                values = self.samples[:, column]
                self.assertTrue(np.all(values > self.lower[column]))
                self.assertTrue(np.all(values <= self.upper[column]))
                self.assertGreater(np.unique(values).size, 1)

    def test_free_column_varies_inside_its_support(self):
        """The FREE column, bounded on [0, 1], varies inside its support.

        The support is checked closed: near a nonzero bound such as 1 a value
        can round onto the bound (research.md R20).
        """
        values = self.samples[:, 2]
        self.assertGreater(np.unique(values).size, 1)
        self.assertTrue(np.all((values >= 0.0) & (values <= 1.0)))


class SpecialCasesTest(absltest.TestCase):
    """Every mode FREE, whole-line intervals and every mode EQUAL (FR-021)."""

    @classmethod
    def setUpClass(cls):
        """Builds the tie-free and tied d = 4 models."""
        super().setUpClass()
        cls.tie_free = _model(_ranks(4))
        cls.tied = _model(_ranks(4, ties=True))

    def test_all_free_matches_the_unconditional_model(self):
        """The densities are the model's; cdf and ppf are the marginals'.

        The data is tie-free, so each copula margin is exactly uniform (R6),
        and each variable's conditional CDF and quantile are its marginal's.
        """
        model = self.tie_free
        scenario = _condition_model(model, _ALL_FREE)
        x = _grid_values(model)
        np.testing.assert_allclose(
            np.asarray(scenario.logpdf(jnp.asarray(x))),
            np.asarray(model.logpdf(jnp.asarray(x))),
            atol=_LOG_DENSITY_ATOL,
        )
        np.testing.assert_allclose(
            np.asarray(scenario.pdf(jnp.asarray(x))),
            np.asarray(model.pdf(jnp.asarray(x))),
            rtol=_DENSITY_RTOL,
        )
        p = _probabilities(_PROBABILITIES, 4)
        cdf = np.asarray(scenario.cdf(jnp.asarray(x)))
        ppf = np.asarray(scenario.ppf(jnp.asarray(p)))
        for column, marginal in enumerate(model.marginals):
            with self.subTest(column=column):
                np.testing.assert_allclose(
                    cdf[:, column],
                    np.asarray(marginal.cdf(jnp.asarray(x[:, column]))),
                    atol=_CDF_ATOL,
                )
                np.testing.assert_allclose(
                    ppf[:, column],
                    np.asarray(marginal.ppf(jnp.asarray(p[:, column]))),
                    rtol=_PPF_RTOL,
                )

    def test_whole_line_interval_matches_free(self):
        """An INTERVAL from -inf to +inf gives FREE's results on tied data."""
        model = self.tied
        whole_line = _condition_model(model, _WHOLE_LINE)
        free = _condition_model(model, _WHOLE_LINE_AS_FREE)
        x = _reference(model, _WHOLE_LINE_AS_FREE).ppf(
            _probabilities(_INTERIOR_PROBABILITIES, 4)
        )
        p = jnp.asarray(_probabilities(_PROBABILITIES, 4))
        np.testing.assert_allclose(
            np.asarray(whole_line.logpdf(jnp.asarray(x))),
            np.asarray(free.logpdf(jnp.asarray(x))),
            atol=_LOG_DENSITY_ATOL,
        )
        np.testing.assert_allclose(
            np.asarray(whole_line.cdf(jnp.asarray(x))),
            np.asarray(free.cdf(jnp.asarray(x))),
            atol=_CDF_ATOL,
        )
        np.testing.assert_allclose(
            np.asarray(whole_line.ppf(p)), np.asarray(free.ppf(p)), rtol=_PPF_RTOL
        )

    def test_whole_line_interval_is_stored_as_given(self):
        """The infinite bounds are kept, not clipped to the supports."""
        model = self.tied
        _, lower, upper = _condition(model.marginals, _WHOLE_LINE)
        scenario = _condition_model(model, _WHOLE_LINE)
        np.testing.assert_array_equal(scenario.lower, lower)
        np.testing.assert_array_equal(scenario.upper, upper)
        self.assertEqual(lower[0], -np.inf)
        self.assertEqual(upper[2], np.inf)

    def test_all_equal_is_degenerate(self):
        """Samples repeat, CDFs step, quantiles are the values, logpdf is 0.

        The log density is held to the log-density tolerance: it's the empty
        sum over free variables, log Z - log Z, which rounding may leave a few
        ulps from 0.
        """
        model = self.tie_free
        _, values, _ = _condition(model.marginals, _ALL_EQUAL)
        scenario = _condition_model(model, _ALL_EQUAL)
        samples = np.asarray(scenario.rvs(_jax_params(_STREAM_SIZE)))
        np.testing.assert_array_equal(samples, np.tile(values, (_STREAM_SIZE, 1)))
        x = np.vstack([values - _EQUAL_STEP, values, values + _EQUAL_STEP])
        np.testing.assert_array_equal(
            np.asarray(scenario.cdf(jnp.asarray(x))),
            np.repeat([[0.0], [1.0], [1.0]], 4, axis=1),
        )
        p = jnp.asarray(_probabilities(_PROBABILITIES, 4))
        np.testing.assert_array_equal(
            np.asarray(scenario.ppf(p)), np.tile(values, (_PROBABILITIES.size, 1))
        )
        np.testing.assert_allclose(
            np.asarray(scenario.logpdf(jnp.asarray(x))), 0.0, atol=_LOG_DENSITY_ATOL
        )


class SupportTest(absltest.TestCase):
    """logpdf is finite inside the conditioned support and -inf outside it.

    The condition is column 0 EQUAL, column 1 in (lower, upper], column 2
    FREE on [0, 1] and column 3 in (-inf, upper] (FR-014, FR-021).
    """

    _SPEC = ((_EQUAL, 0.4), (_INTERVAL, 0.2, 0.75), (_FREE,), (_INTERVAL, 0.0, 0.6))

    @classmethod
    def setUpClass(cls):
        """Conditions the tied d = 4 model and picks points inside its support."""
        super().setUpClass()
        model = _model(_ranks(4, ties=True))
        cls.modes, cls.lower, cls.upper = _condition(model.marginals, cls._SPEC)
        cls.scenario = _condition_model(model, cls._SPEC)
        cls.inside = _reference(model, cls._SPEC).ppf(
            _probabilities(_INTERIOR_PROBABILITIES, 4)
        )

    def _log_density(self, x):
        """The scenario's log density at the points.

        Args:
            x: The (m, 4) points.

        Returns:
            np.ndarray: The (m,) log densities.
        """
        return np.asarray(self.scenario.logpdf(jnp.asarray(x)))

    def test_inside_is_finite_and_positive(self):
        """Inside the conditioned support logpdf is finite and pdf positive."""
        self.assertTrue(np.all(np.isfinite(self._log_density(self.inside))))
        self.assertTrue(np.all(np.asarray(self.scenario.pdf(self.inside)) > 0.0))

    def test_upper_end_is_inside(self):
        """An interval includes its upper end: (lower, upper]."""
        x = self.inside.copy()
        x[:, 1] = self.upper[1]
        x[:, 3] = self.upper[3]
        self.assertTrue(np.all(np.isfinite(self._log_density(x))))

    def test_outside_is_minus_inf_and_zero(self):
        """At a lower end, past an upper end, or outside a marginal: -inf and 0."""
        outside = {
            "at_lower_end": (1, self.lower[1]),
            "above_upper_end": (1, self.upper[1] + 0.1),
            "above_open_upper_end": (3, self.upper[3] + 0.01),
            "free_below_support": (2, -0.5),
            "free_above_support": (2, 1.5),
        }
        for label, (column, value) in outside.items():
            with self.subTest(label):
                x = self.inside.copy()
                x[:, column] = value
                np.testing.assert_array_equal(self._log_density(x), -np.inf)
                np.testing.assert_array_equal(
                    np.asarray(self.scenario.pdf(jnp.asarray(x))), 0.0
                )

    def test_equal_entries_are_ignored(self):
        """An EQUAL column's entries don't change the log density."""
        x = self.inside.copy()
        x[:, 0] = -1.0
        np.testing.assert_array_equal(
            self._log_density(x), self._log_density(self.inside)
        )


class OutputShapeTest(parameterized.TestCase):
    """Output shapes follow data-model.md § Output shapes."""

    @classmethod
    def setUpClass(cls):
        """Conditions the tie-free d = 4 model, given lists, not arrays."""
        super().setUpClass()
        cls.model = _model(_ranks(4))
        modes, lower, upper = _condition(
            cls.model.marginals, _CONDITIONS["d4_equal_interval_free_free"]
        )
        cls.scenario = cls.model.condition(
            [ConditionMode(mode) for mode in modes], lower.tolist(), upper.tolist()
        )

    def test_condition_arrays_have_shape_d(self):
        """Lists are stored as (d,) arrays."""
        for field in ("modes", "lower", "upper"):
            with self.subTest(field=field):
                self.assertEqual(getattr(self.scenario, field).shape, (4,))

    def test_rvs_shape(self):
        """Samples have shape (size, d)."""
        samples = self.scenario.rvs(_jax_params(_STREAM_SIZE))
        self.assertEqual(samples.shape, (_STREAM_SIZE, 4))

    @parameterized.named_parameters(*_LEADING_SHAPES)
    def test_densities_drop_the_last_axis(self, leading):
        """The densities map (..., d) to (...)."""
        x = np.broadcast_to(_grid_values(self.model)[3], (*leading, 4))
        for method in ("logpdf", "pdf"):
            with self.subTest(method=method):
                result = getattr(self.scenario, method)(jnp.asarray(x))
                self.assertEqual(result.shape, leading)

    @parameterized.named_parameters(*_LEADING_SHAPES)
    def test_cdf_and_ppf_keep_the_last_axis(self, leading):
        """The CDF and quantile map (..., d) to (..., d)."""
        x = np.broadcast_to(_grid_values(self.model)[3], (*leading, 4))
        p = np.full((*leading, 4), 0.3)
        self.assertEqual(self.scenario.cdf(jnp.asarray(x)).shape, (*leading, 4))
        self.assertEqual(self.scenario.ppf(jnp.asarray(p)).shape, (*leading, 4))


def _provider(stream_ids, size=_STREAM_SIZE):
    """The library's jax.random uniforms for the given stream IDs.

    Args:
        stream_ids: The stream IDs, one per column.
        size: The number of draws.

    Returns:
        np.ndarray: The (size, len(stream_ids)) clamped uniforms.
    """
    params = JaxUniformDistributionParameters(seed=_SAMPLE_SEED)
    ids = jnp.asarray(stream_ids, dtype=jnp.int64)
    return np.asarray(_stream_uniforms(params, ids, size))


def _logit_from_pair(x, one_minus_x):
    """logit(x) from x and 1 - x, each computed on its own.

    Args:
        x: The values.
        one_minus_x: 1 - x, computed without cancellation.

    Returns:
        np.ndarray: log(x) - log(1 - x).
    """
    return np.log(x) - np.log(one_minus_x)


def _beta_quantile_logit(a, b, u):
    """The logit of the Beta(a, b) quantile at u, on the small side.

    Args:
        a: First beta parameters.
        b: Second beta parameters.
        u: Probabilities, broadcastable with a and b.

    Returns:
        np.ndarray: The quantile logits; above u = 1/2 the quantile is taken
        as 1 - I^-1_{1-u}(b, a), so the upper tail keeps its precision.
    """
    x = special.betaincinv(a, b, u)
    y = special.betaincinv(b, a, 1.0 - u)
    return np.where(
        u <= 0.5, _logit_from_pair(x, 1.0 - x), _logit_from_pair(1.0 - y, y)
    )


def _truncated_beta_quantile_logit(a, b, lower_logit, upper_logit, u):
    """The logit of the Beta(a, b) quantile at u truncated to (lower, upper].

    The truncated quantile is I^-1(I_lo + u (I_hi - I_lo)) (research.md R7).
    Where I_lo is above 1/2 it's taken through the upper tails, as
    1 - I^-1_{S_lo - u (S_lo - S_hi)}(b, a) with S = 1 - I, so the target
    doesn't round toward 1.

    Args:
        a: First beta parameters.
        b: Second beta parameters.
        lower_logit: The interval's lower end as a logit.
        upper_logit: The interval's upper end as a logit.
        u: Probabilities, broadcastable with a and b.

    Returns:
        np.ndarray: The quantile logits.
    """
    lower_tail_lo = special.betainc(a, b, special.expit(lower_logit))
    lower_tail_hi = special.betainc(a, b, special.expit(upper_logit))
    upper_tail_lo = special.betainc(b, a, special.expit(-lower_logit))
    upper_tail_hi = special.betainc(b, a, special.expit(-upper_logit))
    x = special.betaincinv(a, b, lower_tail_lo + u * (lower_tail_hi - lower_tail_lo))
    y = special.betaincinv(b, a, upper_tail_lo - u * (upper_tail_lo - upper_tail_hi))
    return np.where(
        lower_tail_lo <= 0.5,
        _logit_from_pair(x, 1.0 - x),
        _logit_from_pair(1.0 - y, y),
    )


def _expected_logits_from_streams(scenario, size=_STREAM_SIZE):
    """Each non-EQUAL variable's copula-scale sample logits, rebuilt from streams.

    The row of draw i is the first whose cumulative normalized weight exceeds
    u_row, the row stream's uniform; variable k's logit is then its chosen
    row's beta quantile at u_k, its own stream's uniform, truncated to its
    interval for INTERVAL (research.md R7, R14). The weights come from the
    NumPy reference, and the logits are clamped to +-logit(EPS) (FR-019).

    Args:
        scenario: The conditioned scenario.
        size: The number of draws.

    Returns:
        dict[int, np.ndarray]: The (size,) logits of each non-EQUAL column.
    """
    parent = scenario.parent
    num_rows = int(parent.num_rows)
    ranks = np.asarray(parent.ranks)[:num_rows]
    modes = np.asarray(scenario.modes)
    copula = reference.EmpiricalBetaConditionalReference(
        ranks,
        parent.marginals,
        modes,
        np.asarray(scenario.lower),
        np.asarray(scenario.upper),
    ).copula
    non_equal = np.flatnonzero(modes != _EQUAL)
    ids = np.asarray(parent.variable_ids)[non_equal]
    uniforms = _provider([*ids.tolist(), int(parent.row_stream_id)], size)
    cumulative = np.cumsum(np.exp(copula.log_weights - copula.log_normalizer))
    rows = np.minimum(
        np.searchsorted(cumulative, uniforms[:, -1], side="right"), num_rows - 1
    )
    eps = _UniformClamp.EPS.value
    clamp = np.log(1.0 - eps) - np.log(eps)
    logits = {}
    for position, column in enumerate(non_equal):
        a = ranks[rows, column]
        b = num_rows + 1.0 - a
        u = uniforms[:, position]
        if modes[column] == _INTERVAL:
            logit = _truncated_beta_quantile_logit(
                a, b, copula.lower_logit[column], copula.upper_logit[column], u
            )
        else:
            logit = _beta_quantile_logit(a, b, u)
        logits[int(column)] = np.clip(logit, -clamp, clamp)
    return logits


def _assert_samples_follow_streams(scenario, size=_STREAM_SIZE):
    """Assert a scenario's samples are those its streams determine.

    Each non-EQUAL sample is mapped back to the copula scale with its
    marginal's ``_cdf_logit``, which inverts ``_ppf_logit`` to a relative
    1e-12 (contracts/python-api.md § Tolerances).

    Args:
        scenario: The conditioned scenario, with unbounded marginals.
        size: The number of draws.
    """
    samples = np.asarray(scenario.rvs(_jax_params(size)))
    for column, expected in _expected_logits_from_streams(scenario, size).items():
        marginal = scenario.parent.marginals[column]
        actual = np.asarray(marginal._cdf_logit(jnp.asarray(samples[:, column])))
        np.testing.assert_allclose(actual, expected, atol=_STREAM_LOGIT_ATOL)


def _non_equal_ids(scenario):
    """The stream IDs of a scenario's non-EQUAL variables, in column order.

    Args:
        scenario: The conditioned scenario.

    Returns:
        list[int]: The IDs.
    """
    ids = np.asarray(scenario.parent.variable_ids)
    return [int(i) for i in ids[np.asarray(scenario.modes) != _EQUAL]]


def _stream_model(variable_ids=_STREAM_IDS, row_stream_id=_ROW_STREAM_ID):
    """A tie-free d = 3 model with unbounded marginals and the given IDs.

    Args:
        variable_ids: The three variable IDs.
        row_stream_id: The row stream ID.

    Returns:
        EmpiricalBetaMetalogCopula: The model.
    """
    return _model(
        _ranks(3),
        marginals=(_marginals()[1],) * 3,
        variable_ids=variable_ids,
        row_stream_id=row_stream_id,
    )


class StreamTest(absltest.TestCase):
    """Conditional sampling uses the ID and row streams (FR-018, FR-021, R14).

    The marginals are unbounded, so every sample maps back to a finite logit.
    """

    @classmethod
    def setUpClass(cls):
        """Conditions the stream model: EQUAL, INTERVAL, FREE."""
        super().setUpClass()
        cls.scenario = _condition_model(_stream_model(), _STREAM_CONDITION)
        cls.samples = np.asarray(cls.scenario.rvs(_jax_params(_STREAM_SIZE)))

    def _samples(self, variable_ids=_STREAM_IDS, row_stream_id=_ROW_STREAM_ID):
        """Samples of the same condition with other stream IDs.

        Args:
            variable_ids: The three variable IDs.
            row_stream_id: The row stream ID.

        Returns:
            np.ndarray: The (500, 3) samples.
        """
        model = _stream_model(variable_ids, row_stream_id)
        scenario = _condition_model(model, _STREAM_CONDITION)
        return np.asarray(scenario.rvs(_jax_params(_STREAM_SIZE)))

    def test_samples_follow_the_id_and_row_streams(self):
        """Each non-EQUAL value is its row's beta quantile at its ID's uniform."""
        _assert_samples_follow_streams(self.scenario)

    def test_equal_variable_draws_nothing(self):
        """A new ID for the EQUAL variable leaves every sample identical."""
        ids = (_OTHER_ID, *_STREAM_IDS[1:])
        np.testing.assert_array_equal(self._samples(variable_ids=ids), self.samples)

    def test_a_new_id_moves_only_its_own_column(self):
        """A new ID for the FREE variable changes its column and no other."""
        ids = (*_STREAM_IDS[:2], _OTHER_ID)
        moved = self._samples(variable_ids=ids)
        np.testing.assert_array_equal(moved[:, :2], self.samples[:, :2])
        self.assertFalse(np.array_equal(moved[:, 2], self.samples[:, 2]))

    def test_a_new_row_stream_moves_the_rows(self):
        """A new row stream ID changes the INTERVAL and FREE columns."""
        moved = self._samples(row_stream_id=_OTHER_ROW_STREAM_ID)
        np.testing.assert_array_equal(moved[:, 0], self.samples[:, 0])
        for column in (1, 2):
            with self.subTest(column=column):
                self.assertFalse(
                    np.array_equal(moved[:, column], self.samples[:, column])
                )


class ReorderingTest(parameterized.TestCase):
    """Reordering keeps a scenario's streams; its samples aren't compared (R14).

    A conditioned scenario's row weights are summed in column order, so its
    samples may change under a reordering (FR-018). Only the uniform streams
    are guaranteed: each scenario must draw from the same streams, by ID.
    """

    @parameterized.named_parameters(
        ("swap_last_two", (0, 2, 1)),
        ("rotate", (2, 0, 1)),
    )
    def test_reordered_refit_keeps_the_streams(self, permutation):
        """Same data, IDs, row stream ID and condition, columns reordered."""
        data = _data(3)
        entry = _marginal_parameters(MetalogBoundedness.UNBOUNDED)
        model = fit_copula(
            jnp.asarray(data), entry, list(_STREAM_IDS), row_stream_id=_ROW_STREAM_ID
        )
        order = list(permutation)
        reordered = fit_copula(
            jnp.asarray(data[:, order]),
            entry,
            [_STREAM_IDS[index] for index in order],
            row_stream_id=_ROW_STREAM_ID,
        )
        scenario = _condition_model(model, _STREAM_CONDITION)
        moved = _condition_model(
            reordered, tuple(_STREAM_CONDITION[index] for index in order)
        )
        np.testing.assert_array_equal(
            moved.parent.variable_ids, np.asarray(_STREAM_IDS)[order]
        )
        np.testing.assert_array_equal(
            moved.parent.row_stream_id, scenario.parent.row_stream_id
        )
        ids = _non_equal_ids(scenario)
        moved_ids = _non_equal_ids(moved)
        self.assertCountEqual(moved_ids, ids)
        streams = _provider([*ids, int(scenario.parent.row_stream_id)])
        moved_streams = _provider([*moved_ids, int(moved.parent.row_stream_id)])
        positions = [ids.index(stream_id) for stream_id in moved_ids]
        np.testing.assert_array_equal(moved_streams[:, :-1], streams[:, positions])
        np.testing.assert_array_equal(moved_streams[:, -1], streams[:, -1])
        for label, each in (("original", scenario), ("reordered", moved)):
            with self.subTest(label):
                _assert_samples_follow_streams(each)


class CompilationTest(absltest.TestCase):
    """Two conditioning patterns share one compiled function (FR-022)."""

    def test_two_patterns_share_one_compiled_function(self):
        """A jitted condition-and-evaluate compiles once for two patterns."""
        model = _model(_ranks(4))

        def evaluate(model, modes, lower, upper, x, p):
            scenario = model.condition(modes, lower, upper)
            return scenario.logpdf(x), scenario.cdf(x), scenario.ppf(p)

        jitted = jax.jit(checkify.checkify(evaluate))
        x = jnp.asarray(_grid_values(model))
        p = jnp.asarray(_probabilities(_PROBABILITIES, 4))
        for name in ("d4_equal_interval_free_free", "d4_free_free_interval_equal"):
            modes, lower, upper = _condition(model.marginals, _CONDITIONS[name])
            error, _ = jitted(
                model, jnp.asarray(modes), jnp.asarray(lower), jnp.asarray(upper), x, p
            )
            error.throw()
        self.assertEqual(jitted._cache_size(), 1)


class WorkingMemoryTest(parameterized.TestCase):
    """Working memory doesn't grow with the queries, nor with rows for logpdf.

    Each case builds a scenario on abstract shapes with ``jax.eval_shape`` and
    compiles the evaluation on ``jax.ShapeDtypeStruct`` queries, reading
    ``memory_analysis().temp_size_in_bytes``, as the joint model's memory tests
    do; nothing is allocated or run.
    """

    def _temp_bytes(self, method, num_padded_rows, num_queries):
        """The compiled conditional evaluation's temporary memory, in bytes.

        Args:
            method: ``logpdf``, ``cdf`` or ``ppf``.
            num_padded_rows: The model's row count, a power of two at or above
                the padding minimum, so it is also n_pad.
            num_queries: The number of query points.

        Returns:
            int: ``temp_size_in_bytes`` of the compiled evaluation.
        """
        marginals = _marginals()[:_MEMORY_DIM]
        variable_ids = jnp.asarray(_IDS[:_MEMORY_DIM])

        def build(ranks, modes, lower, upper):
            model = EmpiricalBetaMetalogCopula.from_ranks(
                ranks=ranks,
                marginals=marginals,
                variable_ids=variable_ids,
                row_stream_id=_ROW_STREAM_ID,
            )
            return model.condition(modes, lower, upper)

        def evaluate(scenario, points):
            return getattr(scenario, method)(points)

        ranks = jax.ShapeDtypeStruct((num_padded_rows, _MEMORY_DIM), _FLOAT64)
        modes = jnp.asarray([_INTERVAL, _FREE])
        lower = jnp.asarray([0.5, 0.0])
        upper = jnp.asarray([2.0, 0.0])
        _, scenario = jax.eval_shape(
            checkify.checkify(build), ranks, modes, lower, upper
        )
        points = jax.ShapeDtypeStruct((num_queries, _MEMORY_DIM), _FLOAT64)
        compiled = (
            jax.jit(checkify.checkify(evaluate)).lower(scenario, points).compile()
        )
        temp_bytes = getattr(compiled.memory_analysis(), "temp_size_in_bytes", None)
        if temp_bytes is None:
            self.skipTest(
                f"the {jax.default_backend()} backend doesn't report the compiled "
                "code's temporary memory"
            )
        return temp_bytes

    def test_logpdf_memory_is_the_same_at_more_rows_and_queries(self):
        """(n_pad, M) = (2**12, 2**10) and (2**16, 2**14) need the same memory."""
        self.assertEqual(
            self._temp_bytes("logpdf", _LARGE_PADDED_ROWS, _MANY_QUERIES),
            self._temp_bytes("logpdf", _SMALL_PADDED_ROWS, _FEW_QUERIES),
        )

    @parameterized.named_parameters(*((method, method) for method in _WINDOW_METHODS))
    def test_memory_is_the_same_at_more_queries(self, method):
        """At n_pad = 2**12, 2**10 and 2**14 queries need the same memory."""
        self.assertEqual(
            self._temp_bytes(method, _SMALL_PADDED_ROWS, _MANY_QUERIES),
            self._temp_bytes(method, _SMALL_PADDED_ROWS, _FEW_QUERIES),
        )

    @parameterized.named_parameters(*((method, method) for method in _WINDOW_METHODS))
    def test_memory_grows_at_most_with_the_window(self, method):
        """n_pad = 2**16 needs at most 4 times the memory of n_pad = 2**12."""
        self.assertLessEqual(
            self._temp_bytes(method, _LARGE_PADDED_ROWS, _FEW_QUERIES),
            _WINDOW_MEMORY_GROWTH
            * self._temp_bytes(method, _SMALL_PADDED_ROWS, _FEW_QUERIES),
        )


class TransformTest(absltest.TestCase):
    """condition() under jax.eval_shape (research.md R16)."""

    def test_eval_shape_on_condition(self):
        """jax.eval_shape gives the scenario's fields and cached leaves' shapes."""
        model = _model(_ranks(4))
        modes, lower, upper = _condition(
            model.marginals, _CONDITIONS["d4_equal_interval_free_free"]
        )

        def build(model, modes, lower, upper):
            return model.condition(modes, lower, upper)

        _, scenario = jax.eval_shape(
            checkify.checkify(build),
            model,
            jnp.asarray(modes),
            jnp.asarray(lower),
            jnp.asarray(upper),
        )
        num_padded_rows = model.num_padded_rows
        self.assertIsInstance(
            scenario, empirical_beta.EmpiricalBetaConditionalMetalogCopula
        )
        expected = {
            "modes": (4,),
            "lower": (4,),
            "upper": (4,),
            "log_weights": (num_padded_rows,),
            "log_normalizer": (),
            "log_interval_probability": (),
            "lower_logit": (4,),
            "upper_logit": (4,),
            "lattice_weights": (4, 2 * num_padded_rows + 1),
        }
        for field, shape in expected.items():
            with self.subTest(field=field):
                self.assertEqual(getattr(scenario, field).shape, shape)
        self.assertEqual(scenario.parent.ranks.shape, (num_padded_rows, 4))


if __name__ == "__main__":
    absltest.main()
