# Copyright: Travis Jefferies 2026
"""Tests for the empirical beta conditioned scenario.

``MetalogCopula.condition(modes, lower, upper)`` returns the family's
``ConditionalMetalogCopula``:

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
``tests/unit/copula/reference.py`` for d in {2, 4}, with and without ties, on
mixes of ``EQUAL``, ``INTERVAL`` and ``FREE`` that put each of the four
boundedness types in each mode. The other classes check the samples, the
special cases (a step CDF and the value as quantile for an EQUAL variable, and
an every-EQUAL scenario), the conditioned support, the output shapes, the
random streams, one compiled function for two patterns, working memory and
``jax.eval_shape``. The tail and boundary classes at the end check the support
at the bounds, partial overlap, rejected conditions, and accuracy and validity
under tail intervals. The batch classes last check (K, d) conditions against
the K conditions one at a time, and (d,) and (B, d) conditions on a batched
model of B fits against each fit conditioned alone, then the batched model's
errors, shapes, checkified jax.jit route and compilations, and a (K, d) batch
under a checkified jax.jit and with one bad row. The last class checks each
variable's conditional density, ``_conditional_marginal_logpdf_logits``,
against the reference's beta mixture and the central difference of ``cdf`` on
data with independence, positive and negative dependence, and its EQUAL
columns, support, tails, jax.jit and jax.vmap.

Row weights are compared after normalization, log_weights - log_normalizer:
the reference's raw weights include log(1/n), and the scenario's needn't.

"Identical" means bit-for-bit, asserted with
``numpy.testing.assert_array_equal``.
"""

import dataclasses
import functools
import itertools
import math
import re
from unittest import mock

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
from metalog_jax.base.core import _LogitScale
from metalog_jax.copula import base, empirical_beta
from metalog_jax.copula._lattice import lattice_log_norm
from metalog_jax.copula.base import _stream_uniforms
from metalog_jax.copula.empirical_beta import EmpiricalBetaMetalogCopula
from metalog_jax.copula.enums import ConditionMode, _Floors, _UniformClamp
from metalog_jax.copula.fit import fit_copula
from metalog_jax.metalog import fit
from metalog_jax.utils import DEFAULT_Y, JaxUniformDistributionParameters
from tests.unit.copula import reference
from tests.unit.copula.test_fit import _compilations
from tests.unit.copula.test_reference import _beta_reference_pdf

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

# Tolerances, for the empirical beta conditionals:
# - ppf: a relative 1e-8 against the brentq reference;
# - cdf: an absolute 1e-10 against the reference, and for cdf(ppf(p)) = p at a
#   mixed condition's 90th percentile;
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

# The range of p the ppf's accuracy covers, 0.001 to 0.999, with 0.9 for the
# 90th-percentile check, and interior probabilities whose reference quantiles
# are query points inside the conditioned support.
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

# Working memory, at d = 2 with modes (INTERVAL, FREE), on compiled code only:
# nothing at these sizes is allocated or run. A rank-lattice window holds
# WINDOW x sqrt(n_pad) points, so the CDF's and quantile's working memory may
# grow by sqrt(2**16 / 2**12) = 4 and no more.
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
    """Mixed conditions match the NumPy reference."""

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
        can round onto the bound.
        """
        values = self.samples[:, 2]
        self.assertGreater(np.unique(values).size, 1)
        self.assertTrue(np.all((values >= 0.0) & (values <= 1.0)))


class SpecialCasesTest(absltest.TestCase):
    """Every mode FREE, whole-line intervals and every mode EQUAL."""

    @classmethod
    def setUpClass(cls):
        """Builds the tie-free and tied d = 4 models."""
        super().setUpClass()
        cls.tie_free = _model(_ranks(4))
        cls.tied = _model(_ranks(4, ties=True))

    def test_all_free_matches_the_unconditional_model(self):
        """The densities are the model's; cdf and ppf are the marginals'.

        The data is tie-free, so each copula margin is exactly uniform, and
        each variable's conditional CDF and quantile are its marginal's.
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

    The condition is column 0 EQUAL, column 1 in (lower, upper], column 2 FREE
    on [0, 1] and column 3 in (-inf, upper].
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
    """Conditions are stored as (d,) arrays, samples are (size, d), densities (...)."""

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

    The truncated quantile is I^-1(I_lo + u (I_hi - I_lo)). Where I_lo is above
    1/2 it's taken through the upper tails, as 1 - I^-1_{S_lo - u
    (S_lo - S_hi)}(b, a) with S = 1 - I, so the target doesn't round toward 1.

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
    interval for INTERVAL. The weights come from the NumPy reference. The
    logits are clamped to the safe range that keeps samples finite: +-L for
    FREE, with L = logit(1 - EPS), and for INTERVAL that range widened to take
    in the interval, [min(-L, lower), max(L, upper)] capped at
    +-_LogitScale.BOUND, so a tail interval past L keeps its samples inside.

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
    bound = _LogitScale.BOUND.value
    logits = {}
    for position, column in enumerate(non_equal):
        a = ranks[rows, column]
        b = num_rows + 1.0 - a
        u = uniforms[:, position]
        low, high = -clamp, clamp
        if modes[column] == _INTERVAL:
            lower_logit = copula.lower_logit[column]
            upper_logit = copula.upper_logit[column]
            logit = _truncated_beta_quantile_logit(a, b, lower_logit, upper_logit, u)
            low = max(min(-clamp, lower_logit), -bound)
            high = min(max(clamp, upper_logit), bound)
        else:
            logit = _beta_quantile_logit(a, b, u)
        logits[int(column)] = np.clip(logit, low, high)
    return logits


def _assert_samples_follow_streams(scenario, size=_STREAM_SIZE):
    """Assert a scenario's samples are those its streams determine.

    Each non-EQUAL sample is mapped back to the copula scale with its
    marginal's ``_cdf_logit``, which inverts ``_ppf_logit`` to a relative
    1e-12.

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
    """Conditional sampling uses the ID and row streams.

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
    """Reordering keeps a scenario's streams; its samples aren't compared.

    A conditioned scenario's row weights are summed in column order, so its
    samples may change under a reordering. Only the uniform streams are
    guaranteed: each scenario must draw from the same streams, by ID.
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
    """Two conditioning patterns share one compiled function."""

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


def _eager_conditions(model, names):
    """The (d,) arrays of named conditions, and the (K, d) batch of them all.

    Args:
        model: The model whose marginals map the conditions.
        names: Keys of ``_CONDITIONS``, each for a d-column condition.

    Returns:
        tuple: One (modes, lower, upper) JAX triple per name, then the triple
        of their (K, d) stack.
    """
    singles = [
        tuple(jnp.asarray(array) for array in _condition(model.marginals, spec))
        for spec in (_CONDITIONS[name] for name in names)
    ]
    return singles, tuple(jnp.stack(arrays) for arrays in zip(*singles, strict=True))


def _use_every_evaluator(scenario, model):
    """Run every conditional evaluator and the sampler on a scenario.

    Args:
        scenario: The conditioned scenario.
        model: Its model, whose marginals map the query grid.

    Returns:
        list[jax.Array]: The results, computed.
    """
    x = jnp.asarray(_grid_values(model))
    p = jnp.asarray(_probabilities(_PROBABILITIES, model.dim))
    results = [scenario.logpdf(x), scenario.pdf(x), scenario.cdf(x), scenario.ppf(p)]
    return jax.block_until_ready([*results, scenario.rvs(_jax_params(_STREAM_SIZE))])


class EagerCompilationTest(absltest.TestCase):
    """A direct call with new values compiles nothing.

    Each test runs a direct call once, then again with a new pattern of modes
    and new values, and reads ``jax.log_compiles`` across the second call.
    """

    _NAMES = (
        "d4_equal_interval_free_free",
        "d4_interval_equal_free_interval",
        "d4_free_free_interval_equal",
    )

    @classmethod
    def setUpClass(cls):
        """Builds the tie-free d = 4 model and three of its conditions."""
        super().setUpClass()
        cls.model = _model(_ranks(4))
        cls.singles, cls.batch = _eager_conditions(cls.model, cls._NAMES)

    def test_second_condition_compiles_nothing(self):
        """A second condition, new modes and values, compiles nothing."""
        jax.block_until_ready(self.model.condition(*self.singles[0]))
        with _compilations() as compiled:
            jax.block_until_ready(self.model.condition(*self.singles[1]))
        self.assertEqual(compiled, [])

    def test_second_batch_of_conditions_compiles_nothing(self):
        """A second (K, d) batch, its rows reordered, compiles nothing."""
        jax.block_until_ready(self.model.condition(*self.batch))
        rolled = tuple(jnp.roll(array, 1, axis=0) for array in self.batch)
        with _compilations() as compiled:
            jax.block_until_ready(self.model.condition(*rolled))
        self.assertEqual(compiled, [])

    def test_evaluators_on_a_second_scenario_compile_nothing(self):
        """Every evaluator on a second scenario with new values compiles nothing."""
        _use_every_evaluator(self.model.condition(*self.singles[0]), self.model)
        second = self.model.condition(*self.singles[2])
        with _compilations() as compiled:
            _use_every_evaluator(second, self.model)
        self.assertEqual(compiled, [])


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
    """condition() under jax.eval_shape."""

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


# Tail and boundary cases use the tie-free d = 4 model, whose supports are (0,
# +inf) for column 0, the real line for column 1, (0, 1) for column 2 and
# (-inf, 0) for column 3. A condition is one (mode, lower, upper) triple per
# column; a bound is a value, or a _Logit mapped through the column's marginal.
_TAIL_DIM = 4


@dataclasses.dataclass(frozen=True)
class _Logit:
    """A bound given as a copula-scale logit.

    Attributes:
        logit: The logit t; the bound is the marginal's ``_ppf_logit(t)``.
    """

    logit: float


def _logit(probability):
    """logit(p), computed without cancellation near 1.

    Args:
        probability: The probability p, in (0, 1).

    Returns:
        float: log(p) - log(1 - p).
    """
    return math.log(probability) - math.log1p(-probability)


_FREE_COLUMN = (_FREE, 0.0, 0.0)


def _with_column(column, entry):
    """A tail-model condition with one column set and the rest FREE.

    Args:
        column: The column to set.
        entry: Its (mode, lower, upper) triple.

    Returns:
        tuple: The d (mode, lower, upper) triples.
    """
    columns = [_FREE_COLUMN] * _TAIL_DIM
    columns[column] = entry
    return tuple(columns)


# Tail intervals: an upper tail is (x, +inf] with x the marginal's quantile at
# 1 - P, a lower tail (-inf, x] with x its quantile at P, for an interval
# probability P. The data is tie-free, so each copula margin is exactly uniform
# and the interval probability is P itself; the reference confirms it. Column
# 2's upper tail is left out: its values approach the bound 1 and round onto
# it.
_UPPER = "upper"
_LOWER = "lower"
_TAILS = (
    (_UPPER, 0),
    (_UPPER, 1),
    (_UPPER, 3),
    (_LOWER, 0),
    (_LOWER, 1),
    (_LOWER, 2),
    (_LOWER, 3),
)
# The conditional accuracy holds from P = 1e-2 down to 1e-12; below that, down
# to the 1e-300 limit, only validity does.
_ACCURACY_EXPONENTS = (-2, -4, -8, -12)
_SMALLEST_ACCURATE_EXPONENT = -12
_VALIDITY_EXPONENTS = (-50, -150, -250)
# The reference's interval probability must be the target to a relative 1e-6:
# the bounds round-trip through the marginal's logit to about 1e-13.
_TARGET_LOG_PROBABILITY_ATOL = 1e-6
_LOG_SMALLEST_ACCURATE_PROBABILITY = math.log(1e-12)

# The probabilities p at which the tail checks evaluate ppf and cdf, inside
# 0.001 to 0.999, where the accuracy holds, and that range widened by 1e-6 at
# each end, where only validity is required.
_TAIL_PROBABILITIES = np.array([0.001, 0.01, 0.5, 0.9, 0.99, 0.999])
_EXTREME_PROBABILITIES = np.array(
    [1e-6, 0.001, 0.01, 0.5, 0.9, 0.99, 0.999, 1.0 - 1e-6]
)
_VALIDITY_SAMPLE_SIZE = 500

# Two upper-tail intervals given an EQUAL value: logits of 100 put the joint
# probability near 1e-231, inside the valid range, and logits of 200 near
# 1e-405, below the limit; the reference confirms both. A single tail at the
# largest logit a marginal represents has probability exp(-700), about 1e-304,
# below the limit too.
_JOINT_TAIL_LOGIT = 100.0
_JOINT_BELOW_LIMIT_LOGIT = 200.0
_JOINT_EQUAL_PROBABILITY = 0.4
# A deep-tail EQUAL value: logits up to 600 round-trip through the marginals.
_DEEP_EQUAL_LOGIT = 600.0


def _tail_columns(tail, column, exponent):
    """A tail interval of probability 10**exponent on one column.

    Args:
        tail: ``_UPPER`` or ``_LOWER``.
        column: The interval's column.
        exponent: The decimal exponent of the interval probability.

    Returns:
        tuple: The d (mode, lower, upper) triples.
    """
    logit = _logit(10.0**exponent)
    if tail == _UPPER:
        return _with_column(column, (_INTERVAL, _Logit(-logit), math.inf))
    return _with_column(column, (_INTERVAL, -math.inf, _Logit(logit)))


def _joint_tail_columns(logit):
    """Upper tails on columns 0 and 1 at a logit, given column 2 EQUAL.

    Args:
        logit: The intervals' lower ends, as logits.

    Returns:
        tuple: The d (mode, lower, upper) triples.
    """
    return (
        (_INTERVAL, _Logit(logit), math.inf),
        (_INTERVAL, _Logit(logit), math.inf),
        (_EQUAL, _Logit(_logit(_JOINT_EQUAL_PROBABILITY)), 0.0),
        _FREE_COLUMN,
    )


def _tail_case_name(tail, column, exponent):
    """A test case's name.

    Args:
        tail: ``_UPPER`` or ``_LOWER``.
        column: The interval's column.
        exponent: The decimal exponent of the interval probability.

    Returns:
        str: For example ``upper_tail_column_0_p_1e-12``.
    """
    return f"{tail}_tail_column_{column}_p_1e{exponent}"


def _tail_cases(exponents):
    """Each tail at each interval probability.

    Args:
        exponents: The decimal exponents of the interval probabilities.

    Returns:
        list[tuple]: (name, columns, target probability) named parameters.
    """
    return [
        (
            _tail_case_name(tail, column, exponent),
            _tail_columns(tail, column, exponent),
            10.0**exponent,
        )
        for (tail, column), exponent in itertools.product(_TAILS, exponents)
    ]


_ACCURACY_CASES = _tail_cases(_ACCURACY_EXPONENTS)
_SMALLEST_ACCURATE_CASES = _tail_cases((_SMALLEST_ACCURATE_EXPONENT,))
# The joint case has no single target: the reference puts it between the limit
# and 1e-12, and the test checks that.
_VALIDITY_CASES = [
    *_tail_cases(_VALIDITY_EXPONENTS),
    ("joint_upper_tails_given_equal", _joint_tail_columns(_JOINT_TAIL_LOGIT), None),
]

# Supports' bounds as interval ends: column 0's lower bound 0, column 2's
# bounds 0 and 1, and column 3's upper bound 0. The partly overlapping
# version reaches past each bound, and is clipped to the bound-ended one.
_BOUND_ENDED = (
    (_INTERVAL, 0.0, _Logit(_logit(0.6))),
    _FREE_COLUMN,
    (_INTERVAL, 0.0, 1.0),
    (_INTERVAL, _Logit(_logit(0.4)), 0.0),
)
_PARTLY_OVERLAPPING = (
    (_INTERVAL, -1.0, _Logit(_logit(0.6))),
    _FREE_COLUMN,
    (_INTERVAL, -0.5, 1.5),
    (_INTERVAL, _Logit(_logit(0.4)), 2.0),
)

# Deep-tail EQUAL values: column 0 near its bound 0, column 1 far up its tail.
_DEEP_EQUAL = (
    (_EQUAL, _Logit(-_DEEP_EQUAL_LOGIT), 0.0),
    (_EQUAL, _Logit(_DEEP_EQUAL_LOGIT), 0.0),
    _FREE_COLUMN,
    _FREE_COLUMN,
)

# Conditions condition() rejects, each a name and its triples.
_INVALID_CONDITIONS = {
    "equal_below_column_0": _with_column(0, (_EQUAL, -1.0, 0.0)),
    "equal_on_the_lower_bound_of_column_0": _with_column(0, (_EQUAL, 0.0, 0.0)),
    "equal_below_column_2": _with_column(2, (_EQUAL, -0.5, 0.0)),
    "equal_on_the_lower_bound_of_column_2": _with_column(2, (_EQUAL, 0.0, 0.0)),
    "equal_on_the_upper_bound_of_column_2": _with_column(2, (_EQUAL, 1.0, 0.0)),
    "equal_above_column_2": _with_column(2, (_EQUAL, 1.5, 0.0)),
    "equal_on_the_upper_bound_of_column_3": _with_column(3, (_EQUAL, 0.0, 0.0)),
    "equal_above_column_3": _with_column(3, (_EQUAL, 1.0, 0.0)),
    "empty_interval": _with_column(1, (_INTERVAL, 1.0, 1.0)),
    "reversed_interval": _with_column(1, (_INTERVAL, 2.0, 1.0)),
    "interval_below_the_support": _with_column(0, (_INTERVAL, -5.0, -1.0)),
    "interval_ending_on_the_lower_bound": _with_column(0, (_INTERVAL, -5.0, 0.0)),
    "interval_starting_on_the_upper_bound": _with_column(2, (_INTERVAL, 1.0, 2.0)),
    "interval_above_the_support": _with_column(3, (_INTERVAL, 1.0, 3.0)),
    "mode_above_the_last_value": _with_column(
        1, (max(ConditionMode).value + 1, 0.0, 0.0)
    ),
    "negative_mode": _with_column(1, (-1, 0.0, 0.0)),
    "upper_tail_below_the_limit": _with_column(
        1, (_INTERVAL, _Logit(_LogitScale.BOUND.value), math.inf)
    ),
    "lower_tail_below_the_limit": _with_column(
        0, (_INTERVAL, -math.inf, _Logit(-_LogitScale.BOUND.value))
    ),
    "joint_upper_tails_below_the_limit": _joint_tail_columns(_JOINT_BELOW_LIMIT_LOGIT),
}
_BELOW_THE_LIMIT = (
    "upper_tail_below_the_limit",
    "lower_tail_below_the_limit",
    "joint_upper_tails_below_the_limit",
)
# An EQUAL value on a bound, and one outside the support on the same side.
_EQUAL_ON_A_BOUND = (
    (
        "column_0_lower_bound",
        "equal_on_the_lower_bound_of_column_0",
        "equal_below_column_0",
    ),
    (
        "column_2_lower_bound",
        "equal_on_the_lower_bound_of_column_2",
        "equal_below_column_2",
    ),
    (
        "column_2_upper_bound",
        "equal_on_the_upper_bound_of_column_2",
        "equal_above_column_2",
    ),
    (
        "column_3_upper_bound",
        "equal_on_the_upper_bound_of_column_3",
        "equal_above_column_3",
    ),
)
# A number in an error message, as Python or NumPy prints it.
_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*(?:e[-+]?\d+)?|\binf\b|\bnan\b)")

# Shapes other than (d,) and (K, d) for d = 4, given to one argument at a time.
_BAD_SHAPES = (
    ("scalar", ()),
    ("one_short", (_TAIL_DIM - 1,)),
    ("one_long", (_TAIL_DIM + 1,)),
    ("batch_one_short", (2, _TAIL_DIM - 1)),
    ("three_axes", (1, 2, _TAIL_DIM)),
)
_CONDITION_FIELDS = ("modes", "lower", "upper")


@functools.cache
def _tail_model():
    """The tie-free d = 4 model, built once.

    Returns:
        EmpiricalBetaMetalogCopula: The model.
    """
    return _model(_ranks(_TAIL_DIM))


def _bound_value(marginal, bound):
    """A bound on the value scale.

    Args:
        marginal: The column's fitted marginal.
        bound: A value, or a ``_Logit``.

    Returns:
        float: The value; a ``_Logit`` maps through ``_ppf_logit``.
    """
    if isinstance(bound, _Logit):
        return float(marginal._ppf_logit(jnp.asarray(bound.logit)))
    return float(bound)


@functools.cache
def _raw_condition(columns):
    """The modes, lower and upper arrays of a tail-model condition.

    Args:
        columns: The d (mode, lower, upper) triples.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: (modes, lower, upper), each
        (d,).
    """
    marginals = _tail_model().marginals
    modes = np.asarray([mode for mode, _, _ in columns], dtype=np.int64)
    lower, upper = (
        np.asarray(
            [
                _bound_value(marginal, column[side])
                for marginal, column in zip(marginals, columns, strict=True)
            ],
            dtype=np.float64,
        )
        for side in (1, 2)
    )
    return modes, lower, upper


def _condition_call(model, modes, lower, upper):
    """Condition a model: the function the transform tests wrap.

    Args:
        model: The model.
        modes: The modes.
        lower: The lower bounds.
        upper: The upper bounds.

    Returns:
        ConditionalMetalogCopula: The scenario.
    """
    return model.condition(modes, lower, upper)


def _condition_tail_model(columns):
    """Condition the tail model directly.

    Args:
        columns: The d (mode, lower, upper) triples.

    Returns:
        EmpiricalBetaConditionalMetalogCopula: The scenario.
    """
    modes, lower, upper = _raw_condition(columns)
    return _tail_model().condition(
        jnp.asarray(modes), jnp.asarray(lower), jnp.asarray(upper)
    )


@functools.cache
def _tail_scenario(columns):
    """The tail model conditioned on a condition, built once.

    Args:
        columns: The d (mode, lower, upper) triples.

    Returns:
        EmpiricalBetaConditionalMetalogCopula: The scenario.
    """
    return _condition_tail_model(columns)


@functools.cache
def _tail_reference(columns):
    """The NumPy reference of the tail model on a condition, built once.

    Args:
        columns: The d (mode, lower, upper) triples.

    Returns:
        reference.EmpiricalBetaConditionalReference: The reference scenario.
    """
    model = _tail_model()
    ranks = np.asarray(model.ranks)[: int(model.num_rows)]
    return reference.EmpiricalBetaConditionalReference(
        ranks, model.marginals, *_raw_condition(columns)
    )


@functools.cache
def _tail_reference_quantiles(columns):
    """The reference's brentq quantiles at the tail probabilities, built once.

    Args:
        columns: The d (mode, lower, upper) triples.

    Returns:
        np.ndarray: The (6, d) quantiles.
    """
    p = _probabilities(_TAIL_PROBABILITIES, _TAIL_DIM)
    return _tail_reference(columns).ppf(p)


def _assert_reference_reaches(columns, probability):
    """Assert the reference's interval probability is the target.

    Args:
        columns: The d (mode, lower, upper) triples.
        probability: The target interval probability.
    """
    np.testing.assert_allclose(
        _tail_reference(columns).copula.log_interval_probability,
        math.log(probability),
        rtol=0.0,
        atol=_TARGET_LOG_PROBABILITY_ATOL,
    )


def _assert_inside_intervals(values, columns):
    """Assert each INTERVAL column of the values lies in (lower, upper].

    Args:
        values: The (m, d) values.
        columns: The d (mode, lower, upper) triples.
    """
    modes, lower, upper = _raw_condition(columns)
    for column in np.flatnonzero(modes == _INTERVAL):
        column_values = values[:, column]
        assert np.all(column_values > lower[column]), (column, column_values)
        assert np.all(column_values <= upper[column]), (column, column_values)


def _without_numbers(message):
    """An error message with each number replaced by ``#``.

    Args:
        message: The message.

    Returns:
        str: The message, numbers aside.
    """
    return _NUMBER.sub("#", message)


class BoundaryTest(parameterized.TestCase):
    """Conditions at and past the supports' bounds."""

    @classmethod
    def setUpClass(cls):
        """Builds the tie-free d = 4 model."""
        super().setUpClass()
        cls.model = _tail_model()

    def _condition_error(self, name):
        """The ValueError condition() raises on a named invalid condition.

        Args:
            name: A key of ``_INVALID_CONDITIONS``.

        Returns:
            ValueError: The error.
        """
        modes, lower, upper = _raw_condition(_INVALID_CONDITIONS[name])
        with self.assertRaises(ValueError) as raised:
            self.model.condition(
                jnp.asarray(modes), jnp.asarray(lower), jnp.asarray(upper)
            )
        return raised.exception

    @parameterized.named_parameters(*_EQUAL_ON_A_BOUND)
    def test_equal_on_a_bound_raises_the_outside_error(self, on_bound, outside):
        """A value on a bound fails as a value past it does, numbers aside.

        No message wording is promised, so the two messages are compared with
        their numbers (the values) left out.
        """
        self.assertEqual(
            _without_numbers(str(self._condition_error(on_bound))),
            _without_numbers(str(self._condition_error(outside))),
        )

    def test_bounds_are_valid_interval_ends(self):
        """Intervals ending on the supports' bounds are accepted as given."""
        scenario = _condition_tail_model(_BOUND_ENDED)
        modes, lower, upper = _raw_condition(_BOUND_ENDED)
        np.testing.assert_array_equal(scenario.modes, modes)
        np.testing.assert_array_equal(scenario.lower, lower)
        np.testing.assert_array_equal(scenario.upper, upper)
        np.testing.assert_allclose(
            float(scenario.log_interval_probability),
            _tail_reference(_BOUND_ENDED).copula.log_interval_probability,
            atol=_LOG_WEIGHT_ATOL,
        )

    def test_partial_overlap_is_stored_as_given(self):
        """Bounds past the support are kept, not clipped."""
        scenario = _condition_tail_model(_PARTLY_OVERLAPPING)
        _, lower, upper = _raw_condition(_PARTLY_OVERLAPPING)
        np.testing.assert_array_equal(scenario.lower, lower)
        np.testing.assert_array_equal(scenario.upper, upper)
        self.assertEqual(lower[0], -1.0)
        self.assertEqual(upper[2], 1.5)
        self.assertEqual(upper[3], 2.0)

    def test_partial_overlap_matches_the_clipped_interval(self):
        """The bound logits are identical, and every result matches."""
        overlapping = _condition_tail_model(_PARTLY_OVERLAPPING)
        clipped = _condition_tail_model(_BOUND_ENDED)
        for field in ("lower_logit", "upper_logit"):
            with self.subTest(field=field):
                np.testing.assert_array_equal(
                    getattr(overlapping, field), getattr(clipped, field)
                )
        np.testing.assert_allclose(
            float(overlapping.log_interval_probability),
            float(clipped.log_interval_probability),
            atol=_LOG_WEIGHT_ATOL,
        )
        inside = _tail_reference(_BOUND_ENDED).ppf(
            _probabilities(_INTERIOR_PROBABILITIES, _TAIL_DIM)
        )
        x = jnp.asarray(np.vstack([inside, _grid_values(self.model)]))
        p = jnp.asarray(_probabilities(_PROBABILITIES, _TAIL_DIM))
        np.testing.assert_allclose(
            np.asarray(overlapping.logpdf(jnp.asarray(inside))),
            np.asarray(clipped.logpdf(jnp.asarray(inside))),
            atol=_LOG_DENSITY_ATOL,
        )
        np.testing.assert_allclose(
            np.asarray(overlapping.cdf(x)), np.asarray(clipped.cdf(x)), atol=_CDF_ATOL
        )
        np.testing.assert_allclose(
            np.asarray(overlapping.ppf(p)), np.asarray(clipped.ppf(p)), rtol=_PPF_RTOL
        )

    def test_deep_tail_equal_is_accepted(self):
        """EQUAL values at logits of -600 and 600 give the reference's weights."""
        scenario = _condition_tail_model(_DEEP_EQUAL)
        expected = _tail_reference(_DEEP_EQUAL).copula
        num_rows = int(self.model.num_rows)
        weights = np.asarray(scenario.log_weights)[:num_rows] - float(
            scenario.log_normalizer
        )
        self.assertTrue(np.all(np.isfinite(weights)))
        np.testing.assert_allclose(
            weights,
            expected.log_weights - expected.log_normalizer,
            atol=_LOG_WEIGHT_ATOL,
        )
        self.assertEqual(float(scenario.log_interval_probability), 0.0)


class RejectionTest(parameterized.TestCase):
    """A rejected condition never returns a scenario.

    A direct call raises ValueError; under jax.jit the checkified call returns
    an error, and under jax.vmap a batch with one bad row raises a checkify
    error.
    """

    @classmethod
    def setUpClass(cls):
        """Builds the model and one checkified, jitted condition()."""
        super().setUpClass()
        cls.model = _tail_model()
        cls.checked = staticmethod(jax.jit(checkify.checkify(_condition_call)))

    @parameterized.named_parameters(*((name, name) for name in _INVALID_CONDITIONS))
    def test_direct_call_raises_value_error(self, name):
        """condition() raises ValueError."""
        modes, lower, upper = _raw_condition(_INVALID_CONDITIONS[name])
        with self.assertRaises(ValueError):
            self.model.condition(
                jnp.asarray(modes), jnp.asarray(lower), jnp.asarray(upper)
            )

    @parameterized.named_parameters(*((name, name) for name in _INVALID_CONDITIONS))
    def test_jit_gives_a_checkify_error(self, name):
        """Under a checkified jax.jit the call returns an error."""
        modes, lower, upper = _raw_condition(_INVALID_CONDITIONS[name])
        error, _ = self.checked(
            self.model, jnp.asarray(modes), jnp.asarray(lower), jnp.asarray(upper)
        )
        self.assertIsNotNone(error.get())
        with self.assertRaises(checkify.JaxRuntimeError):
            error.throw()

    @parameterized.named_parameters(*((name, name) for name in _INVALID_CONDITIONS))
    def test_vmap_raises_a_checkify_error(self, name):
        """Under jax.vmap, a batch of a valid and the bad condition fails."""
        rows = [_raw_condition(_with_column(0, _FREE_COLUMN))]
        rows.append(_raw_condition(_INVALID_CONDITIONS[name]))
        modes, lower, upper = (
            jnp.asarray(np.stack(arrays)) for arrays in zip(*rows, strict=True)
        )
        with self.assertRaises(checkify.JaxRuntimeError):
            jax.vmap(_condition_call, in_axes=(None, 0, 0, 0))(
                self.model, modes, lower, upper
            )

    def test_valid_condition_passes_every_check(self):
        """A valid mixed condition raises nothing, directly or transformed."""
        modes, lower, upper = (
            jnp.asarray(array) for array in _raw_condition(_BOUND_ENDED)
        )
        self.model.condition(modes, lower, upper)
        error, _ = self.checked(self.model, modes, lower, upper)
        self.assertIsNone(error.get())
        jax.vmap(_condition_call, in_axes=(None, 0, 0, 0))(
            self.model, modes[None], lower[None], upper[None]
        )

    @parameterized.named_parameters(*((name, name) for name in _BELOW_THE_LIMIT))
    def test_reference_puts_the_tails_below_the_limit(self, name):
        """The reference's interval probability is below 1e-300.

        So the limit, and nothing else, rejects these conditions.
        """
        columns = _INVALID_CONDITIONS[name]
        self.assertLess(
            _tail_reference(columns).copula.log_interval_probability,
            _Floors.LOG_INTERVAL_PROBABILITY.value,
        )


def _shape_condition(field, shape):
    """An all-FREE condition with one argument of a bad shape.

    Args:
        field: ``modes``, ``lower`` or ``upper``: the argument to reshape.
        shape: Its shape.

    Returns:
        dict[str, jax.Array]: The modes, lower and upper arguments.
    """
    arguments = {
        "modes": jnp.zeros(_TAIL_DIM, dtype=jnp.int64),
        "lower": jnp.zeros(_TAIL_DIM, dtype=_FLOAT64),
        "upper": jnp.zeros(_TAIL_DIM, dtype=_FLOAT64),
    }
    arguments[field] = jnp.zeros(shape, dtype=arguments[field].dtype)
    return arguments


def _shape_cases():
    """Each condition argument with each bad shape.

    Returns:
        list[tuple]: (name, field, shape) named parameters.
    """
    return [
        (f"{field}_{label}", field, shape)
        for field, (label, shape) in itertools.product(_CONDITION_FIELDS, _BAD_SHAPES)
    ]


class ShapeTest(parameterized.TestCase):
    """Condition arrays of another shape than (d,) or (K, d) raise ValueError."""

    @classmethod
    def setUpClass(cls):
        """Builds the tie-free d = 4 model."""
        super().setUpClass()
        cls.model = _tail_model()

    @parameterized.named_parameters(*_shape_cases())
    def test_direct_call_raises_value_error(self, field, shape):
        """A direct call raises ValueError."""
        with self.assertRaises(ValueError):
            self.model.condition(**_shape_condition(field, shape))

    @parameterized.named_parameters(*_shape_cases())
    def test_traced_call_raises_value_error(self, field, shape):
        """Tracing the call under a checkified jax.jit raises ValueError."""
        arguments = _shape_condition(field, shape)
        with self.assertRaises(ValueError):
            jax.jit(checkify.checkify(_condition_call))(self.model, **arguments)


class TailAccuracyTest(parameterized.TestCase):
    """Accuracy under tail intervals of probability 1e-2 to 1e-12.

    Each test first checks that the reference reaches the target probability.
    """

    @parameterized.named_parameters(*_ACCURACY_CASES)
    def test_reference_reaches_the_target_probability(self, columns, probability):
        """The reference's interval probability is the target."""
        _assert_reference_reaches(columns, probability)

    @parameterized.named_parameters(*_ACCURACY_CASES)
    def test_ppf_matches_brentq(self, columns, probability):
        """Quantiles at p from 0.001 to 0.999 are within a relative 1e-8."""
        _assert_reference_reaches(columns, probability)
        p = _probabilities(_TAIL_PROBABILITIES, _TAIL_DIM)
        np.testing.assert_allclose(
            np.asarray(_tail_scenario(columns).ppf(jnp.asarray(p))),
            _tail_reference_quantiles(columns),
            rtol=_PPF_RTOL,
        )

    @parameterized.named_parameters(*_ACCURACY_CASES)
    def test_cdf_matches(self, columns, probability):
        """CDFs at the reference's quantiles are within 1e-10."""
        _assert_reference_reaches(columns, probability)
        x = _tail_reference_quantiles(columns)
        np.testing.assert_allclose(
            np.asarray(_tail_scenario(columns).cdf(jnp.asarray(x))),
            _tail_reference(columns).cdf(x),
            atol=_CDF_ATOL,
        )


class TailQuantileRangeTest(parameterized.TestCase):
    """At p = 1e-6 and 1 - 1e-6 under 1e-12 intervals, ppf stays valid.

    There's no accuracy check: outside 0.001 to 0.999 it's best-effort.
    """

    @parameterized.named_parameters(*_SMALLEST_ACCURATE_CASES)
    def test_extreme_ppf_is_finite_inside_and_non_decreasing(
        self, columns, probability
    ):
        """Quantiles are finite, inside the interval and non-decreasing in p."""
        _assert_reference_reaches(columns, probability)
        p = _probabilities(_EXTREME_PROBABILITIES, _TAIL_DIM)
        quantiles = np.asarray(_tail_scenario(columns).ppf(jnp.asarray(p)))
        self.assertTrue(np.all(np.isfinite(quantiles)))
        _assert_inside_intervals(quantiles, columns)
        self.assertTrue(np.all(np.diff(quantiles, axis=0) >= 0.0))


class TailValidityTest(parameterized.TestCase):
    """Between 1e-12 and 1e-300, results stay valid.

    The samples come from the same seed for every case.
    """

    @parameterized.named_parameters(*_VALIDITY_CASES)
    def test_reference_probability_is_in_the_range(self, columns, probability):
        """The reference puts the interval probability below 1e-12 and above 1e-300.

        A single tail is at its target; the joint case has none.
        """
        if probability is not None:
            _assert_reference_reaches(columns, probability)
        log_probability = _tail_reference(columns).copula.log_interval_probability
        self.assertLess(log_probability, _LOG_SMALLEST_ACCURATE_PROBABILITY)
        self.assertGreater(log_probability, _Floors.LOG_INTERVAL_PROBABILITY.value)

    def _samples(self, columns):
        """Draws from the scenario.

        Args:
            columns: The d (mode, lower, upper) triples.

        Returns:
            np.ndarray: The (500, d) samples.
        """
        scenario = _tail_scenario(columns)
        return np.asarray(scenario.rvs(_jax_params(_VALIDITY_SAMPLE_SIZE)))

    @parameterized.named_parameters(*_VALIDITY_CASES)
    def test_samples_lie_inside_every_interval(self, columns, probability):
        """Samples are finite, and inside each interval."""
        del probability
        samples = self._samples(columns)
        self.assertTrue(np.all(np.isfinite(samples)))
        _assert_inside_intervals(samples, columns)

    @parameterized.named_parameters(*_VALIDITY_CASES)
    def test_densities_are_finite(self, columns, probability):
        """The log density and density at the samples are finite."""
        del probability
        scenario = _tail_scenario(columns)
        samples = jnp.asarray(self._samples(columns))
        self.assertTrue(np.all(np.isfinite(np.asarray(scenario.logpdf(samples)))))
        self.assertTrue(np.all(np.isfinite(np.asarray(scenario.pdf(samples)))))

    @parameterized.named_parameters(*_VALIDITY_CASES)
    def test_cdfs_are_probabilities_and_non_decreasing(self, columns, probability):
        """CDFs at each column's sorted samples are in [0, 1] and non-decreasing."""
        del probability
        x = np.sort(self._samples(columns), axis=0)
        cdf = np.asarray(_tail_scenario(columns).cdf(jnp.asarray(x)))
        self.assertTrue(np.all((cdf >= 0.0) & (cdf <= 1.0)))
        self.assertTrue(np.all(np.diff(cdf, axis=0) >= 0.0))


# Batches of conditions: K = 3 conditions on the d = 4 model, each with its own
# pattern of modes, so every column is EQUAL, INTERVAL or FREE in some row of
# the batch.
_BATCH_CONDITIONS = (
    "d4_equal_interval_free_free",
    "d4_free_free_interval_equal",
    "d4_interval_equal_free_interval",
)
_BATCH_DIM = 4
_BATCH_SIZE = len(_BATCH_CONDITIONS)
# Batched conditions are promised to match, not to be identical: each slice is
# held to the tolerances for the empirical beta conditionals, the values the
# reference tests above use (_LOG_DENSITY_ATOL for logpdf, _CDF_ATOL for cdf,
# _PPF_RTOL for ppf and rvs, _LOG_WEIGHT_ATOL and _LOGIT_RTOL for the cached
# leaves). Quantiles, samples included, are held to a relative 1e-8 of each
# column's largest magnitude, as the batch property test holds them: a value
# near 0 in an unbounded column has no meaningful relative error of its own.
_BATCH_TIES = (("tie_free", False), ("tied", True))


def _batch_arrays(model, names):
    """The stacked modes, lower and upper arrays of named conditions.

    Args:
        model: The model whose marginals map the conditions.
        names: Keys of ``_CONDITIONS``, one per batch row.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: (modes, lower, upper), each
        (K, d).
    """
    parts = [_condition(model.marginals, _CONDITIONS[name]) for name in names]
    return tuple(np.stack(field) for field in zip(*parts, strict=True))


@functools.cache
def _batch_case(ties):
    """The model, the batched scenario and the K single scenarios, built once.

    Args:
        ties: Whether the data has ties.

    Returns:
        tuple: (model, batched scenario, tuple of the K single scenarios).
    """
    model = _model(_ranks(_BATCH_DIM, ties))
    modes, lower, upper = _batch_arrays(model, _BATCH_CONDITIONS)
    batched = model.condition(
        jnp.asarray(modes), jnp.asarray(lower), jnp.asarray(upper)
    )
    singles = tuple(_condition_model(model, _CONDITIONS[n]) for n in _BATCH_CONDITIONS)
    return model, batched, singles


def _batch_slice(batched, k):
    """Slice k of a batched scenario.

    Args:
        batched: A scenario whose leaves carry a leading batch axis.
        k: The slice.

    Returns:
        The scenario of condition k alone.
    """
    return jax.tree.map(lambda leaf: leaf[k], batched)


def _assert_quantiles_match(actual, expected, err_msg="", *, rtol=_PPF_RTOL):
    """Quantiles within a relative tolerance of each column's largest magnitude.

    Args:
        actual: (..., d) quantiles.
        expected: (..., d) quantiles.
        err_msg: Context for a failure.
        rtol: The tolerance, relative to the column's largest magnitude; the
            conditional quantiles' 1e-8 by default.
    """
    expected = np.asarray(expected)
    scale = np.max(np.abs(expected.reshape(-1, expected.shape[-1])), axis=0)
    error = np.abs(np.asarray(actual) - expected)
    bound = rtol * scale + np.finfo(np.float64).tiny
    np.testing.assert_array_less(
        error, np.broadcast_to(bound, error.shape), err_msg=err_msg
    )


def _assert_leading_axis(test, batched, single, size):
    """Assert every leaf of a batch is a single scenario's leaf with a K axis.

    Args:
        test: The test case.
        batched: The batched scenario.
        single: A scenario of one condition.
        size: The batch size K.
    """
    batched_leaves, batched_tree = jax.tree.flatten(batched)
    single_leaves, single_tree = jax.tree.flatten(single)
    test.assertEqual(batched_tree, single_tree)
    for batched_leaf, single_leaf in zip(batched_leaves, single_leaves, strict=True):
        test.assertEqual(np.shape(batched_leaf), (size, *np.shape(single_leaf)))


def _batch_outputs(model):
    """The evaluations compared between a batch and its single conditions.

    The logpdf points differ per condition (each condition's own interior
    quantiles), so logpdf takes them as a second, batched argument; the others
    share their queries across the batch.

    Args:
        model: The model whose marginals map the CDF grid.

    Returns:
        dict[str, Callable]: Each output as a function of (scenario, points).
    """
    x = jnp.asarray(_grid_values(model))
    p = jnp.asarray(_probabilities(_PROBABILITIES, _BATCH_DIM))
    rv_params = _jax_params(_STREAM_SIZE)
    return {
        "logpdf": lambda scenario, points: scenario.logpdf(points),
        "cdf": lambda scenario, _: scenario.cdf(x),
        "ppf": lambda scenario, _: scenario.ppf(p),
        "rvs": lambda scenario, _: scenario.rvs(rv_params),
    }


def _interior_points(singles):
    """Each single scenario's quantiles at interior probabilities, stacked.

    Args:
        singles: The K single scenarios.

    Returns:
        jax.Array: (K, m, d) points inside each condition's support.
    """
    p = jnp.asarray(_probabilities(_INTERIOR_PROBABILITIES, _BATCH_DIM))
    return jnp.stack([single.ppf(p) for single in singles])


class BatchTest(parameterized.TestCase):
    """A (K, d) batch of conditions matches the K conditions one at a time.

    Every leaf of the batched scenario, the parent's included, carries the
    leading K axis, so the batch is used through ``jax.vmap`` directly, as a
    ``jax.vmap`` of the single-condition path gives it.
    """

    @parameterized.named_parameters(*_BATCH_TIES)
    def test_every_leaf_has_the_leading_batch_axis(self, ties):
        """Each leaf is the single scenario's leaf with a leading K axis."""
        _, batched, singles = _batch_case(ties)
        self.assertIsInstance(
            batched, empirical_beta.EmpiricalBetaConditionalMetalogCopula
        )
        _assert_leading_axis(self, batched, singles[0], _BATCH_SIZE)
        _assert_leading_axis(self, batched.parent, singles[0].parent, _BATCH_SIZE)

    @parameterized.named_parameters(*_BATCH_TIES)
    def test_slices_store_their_condition_and_the_model(self, ties):
        """Slice k stores condition k's arrays and the model, as given."""
        model, batched, _ = _batch_case(ties)
        modes, lower, upper = _batch_arrays(model, _BATCH_CONDITIONS)
        np.testing.assert_array_equal(batched.modes, modes)
        np.testing.assert_array_equal(batched.lower, lower)
        np.testing.assert_array_equal(batched.upper, upper)
        for k in range(_BATCH_SIZE):
            with self.subTest(k=k):
                _assert_trees_identical(_batch_slice(batched.parent, k), model)

    @parameterized.named_parameters(*_BATCH_TIES)
    def test_normalized_row_weights_match(self, ties):
        """Each slice's log_weights - log_normalizer matches its single's."""
        _, batched, singles = _batch_case(ties)
        weights = (
            np.asarray(batched.log_weights)
            - np.asarray(batched.log_normalizer)[:, None]
        )
        for k, single in enumerate(singles):
            with self.subTest(k=k):
                np.testing.assert_allclose(
                    weights[k],
                    np.asarray(single.log_weights) - float(single.log_normalizer),
                    atol=_LOG_WEIGHT_ATOL,
                )

    @parameterized.named_parameters(*_BATCH_TIES)
    def test_interval_probability_and_logits_match(self, ties):
        """Each slice's log interval probability and INTERVAL logits match."""
        _, batched, singles = _batch_case(ties)
        for k, single in enumerate(singles):
            interval = np.asarray(single.modes) == _INTERVAL
            with self.subTest(k=k, field="log_interval_probability"):
                np.testing.assert_allclose(
                    float(batched.log_interval_probability[k]),
                    float(single.log_interval_probability),
                    atol=_LOG_WEIGHT_ATOL,
                )
            for field in ("lower_logit", "upper_logit"):
                with self.subTest(k=k, field=field):
                    np.testing.assert_allclose(
                        np.asarray(getattr(batched, field))[k][interval],
                        np.asarray(getattr(single, field))[interval],
                        rtol=_LOGIT_RTOL,
                    )

    @parameterized.named_parameters(*_BATCH_TIES)
    def test_vmapped_outputs_match(self, ties):
        """logpdf, cdf, ppf and rvs of each slice match its single condition."""
        model, batched, singles = _batch_case(ties)
        points = _interior_points(singles)
        outputs = _batch_outputs(model)
        batched_outputs = {
            name: np.asarray(jax.vmap(output)(batched, points))
            for name, output in outputs.items()
        }
        for k, single in enumerate(singles):
            expected = {
                name: np.asarray(output(single, points[k]))
                for name, output in outputs.items()
            }
            with self.subTest(k=k, output="logpdf"):
                np.testing.assert_allclose(
                    batched_outputs["logpdf"][k],
                    expected["logpdf"],
                    rtol=0,
                    atol=_LOG_DENSITY_ATOL,
                )
            with self.subTest(k=k, output="cdf"):
                np.testing.assert_allclose(
                    batched_outputs["cdf"][k], expected["cdf"], rtol=0, atol=_CDF_ATOL
                )
            for name in ("ppf", "rvs"):
                with self.subTest(k=k, output=name):
                    _assert_quantiles_match(
                        batched_outputs[name][k], expected[name], err_msg=name
                    )


class BatchEdgeCaseTest(absltest.TestCase):
    """A batch of one, and a batch given as nested lists."""

    @classmethod
    def setUpClass(cls):
        """Builds the tie-free d = 4 model and its K single scenarios."""
        super().setUpClass()
        cls.model, _, cls.singles = _batch_case(False)

    def _assert_slices_match(self, batched, names, singles):
        """Assert a batch's shape, and that its slices match the singles.

        Args:
            batched: The batched scenario.
            names: The batch's condition names, one per row.
            singles: The single scenarios, one per row.
        """
        _assert_leading_axis(self, batched, singles[0], len(names))
        outputs = _batch_outputs(self.model)
        points = _interior_points(singles)
        for name in ("logpdf", "cdf", "ppf"):
            result = np.asarray(jax.vmap(outputs[name])(batched, points))
            for k, single in enumerate(singles):
                expected = np.asarray(outputs[name](single, points[k]))
                with self.subTest(k=k, output=name):
                    if name == "ppf":
                        _assert_quantiles_match(result[k], expected)
                    else:
                        np.testing.assert_allclose(
                            result[k],
                            expected,
                            rtol=0,
                            atol=_LOG_DENSITY_ATOL if name == "logpdf" else _CDF_ATOL,
                        )

    def test_batch_of_one(self):
        """(1, d) arrays give leaves with a leading axis of 1 that match."""
        names = _BATCH_CONDITIONS[:1]
        modes, lower, upper = _batch_arrays(self.model, names)
        self.assertEqual(modes.shape, (1, _BATCH_DIM))
        batched = self.model.condition(
            jnp.asarray(modes), jnp.asarray(lower), jnp.asarray(upper)
        )
        self._assert_slices_match(batched, names, self.singles[:1])

    def test_nested_lists(self):
        """(K, d) nested lists, modes as ConditionMode, batch like arrays."""
        modes, lower, upper = _batch_arrays(self.model, _BATCH_CONDITIONS)
        batched = self.model.condition(
            [[ConditionMode(int(mode)) for mode in row] for row in modes],
            lower.tolist(),
            upper.tolist(),
        )
        for field, given in zip(_CONDITION_FIELDS, (modes, lower, upper), strict=True):
            with self.subTest(field=field):
                np.testing.assert_array_equal(getattr(batched, field), given)
        self._assert_slices_match(batched, _BATCH_CONDITIONS, self.singles)


# Batched models: B = 3 datasets of 200 rows and d = 3 columns, fitted into one
# model whose leaves carry a leading B axis. Column 0 is normal and column 1
# lognormal, each fitted per dataset, so their coefficients differ from fit to
# fit; column 2 is normal and takes a supplied marginal, the same for every
# fit.
_FIT_BATCH_SEED = 20261213
_FIT_BATCH_SIZE = 3
_FIT_BATCH_DIM = 3
_LOGNORMAL_COLUMN = 1
# The two documented ways to a batched model: fit_copula on (B, n, d) data, and
# jax.vmap of the 2-D fit over the data.
_BATCH_FIT = "fit_copula_batch"
_VMAPPED_FIT = "vmapped_fit"
# Conditions on each variable's own scale, valid for every fit. Row b is fit
# b's condition in the (B, d) case, and row 0 is the (d,) condition every fit
# shares. Across the rows each column is EQUAL, INTERVAL and FREE. Entries a
# mode ignores are 0.
_FIT_BATCH_MODES = np.array(
    [[_EQUAL, _INTERVAL, _FREE], [_FREE, _EQUAL, _INTERVAL], [_INTERVAL, _FREE, _EQUAL]]
)
_FIT_BATCH_LOWER = np.array([[0.3, 0.5, 0.0], [0.0, 1.2, -np.inf], [-0.5, 0.0, -0.2]])
_FIT_BATCH_UPPER = np.array([[0.0, 2.0, 0.0], [0.0, 0.0, 0.4], [np.inf, 0.0, 0.0]])
_SHARED = "shared"
_PER_FIT = "per_fit"
_FIT_BATCH_CASES = tuple(
    (f"{route}_{shape}", route, shape)
    for route, shape in itertools.product(
        (_BATCH_FIT, _VMAPPED_FIT), (_SHARED, _PER_FIT)
    )
)
# A slice of a batched model is held to its dataset fitted alone within the
# tolerances of a batched fit, not within the conditionals' own rows: the
# marginal coefficients agree only to 1e-7 of the largest coefficient.
# - logpdf: the absolute 1e-8 of every log density, _LOG_DENSITY_ATOL;
# - ppf and rvs: a quantile is linear in its marginal's coefficients, so it
#   follows them: 1e-7 of the column's largest magnitude, times 10 for the sum
#   of the five basis terms;
# - cdf: a conditional CDF reads the marginal's CDF, the inverse of that
#   quantile function, so a probability moves as the quantiles do.
# With jax.vmap of the 2-D fit and of the single-condition path, every output
# differed from its fit conditioned alone by less than 1e-13.
_FIT_BATCH_QUANTILE_RTOL = 1e-6
_FIT_BATCH_CDF_ATOL = 1e-6


@functools.cache
def _fit_batch_data():
    """The (B, n, d) batch of equicorrelated datasets, on the variables' scales.

    Returns:
        np.ndarray: Normal columns with correlation 0.8 between every pair in
        each dataset, with column 1 exponentiated.
    """
    rng = np.random.default_rng(_FIT_BATCH_SEED)
    shared = rng.standard_normal((_FIT_BATCH_SIZE, _NUM_ROWS, 1))
    own = rng.standard_normal((_FIT_BATCH_SIZE, _NUM_ROWS, _FIT_BATCH_DIM))
    data = np.sqrt(_DEPENDENCE) * shared + np.sqrt(1.0 - _DEPENDENCE) * own
    data[..., _LOGNORMAL_COLUMN] = np.exp(data[..., _LOGNORMAL_COLUMN])
    return data


def _fit_batch_entries():
    """The marginal entries of the batch's columns.

    Returns:
        tuple: Parameters to fit an unbounded and a lower-bounded marginal per
        dataset, and the shared unbounded marginal, supplied to every fit.
    """
    return (
        _marginal_parameters(MetalogBoundedness.UNBOUNDED),
        _marginal_parameters(MetalogBoundedness.STRICTLY_LOWER_BOUND),
        _marginals()[1],
    )


def _fit_one(data):
    """Fit the empirical beta model of one (n, d) dataset of the batch.

    Args:
        data: The dataset.

    Returns:
        EmpiricalBetaMetalogCopula: The model.
    """
    return fit_copula(data, _fit_batch_entries(), _IDS[:_FIT_BATCH_DIM])


@functools.cache
def _fit_batch_model(route):
    """The batched model of the B datasets, built once for each route.

    Args:
        route: ``_BATCH_FIT`` for ``fit_copula`` on the (B, n, d) data, or
            ``_VMAPPED_FIT`` for ``jax.vmap`` of the 2-D fit over the data.

    Returns:
        EmpiricalBetaMetalogCopula: The model, every leaf with a leading B axis.
    """
    data = jnp.asarray(_fit_batch_data())
    if route == _BATCH_FIT:
        return fit_copula(data, _fit_batch_entries(), _IDS[:_FIT_BATCH_DIM])
    return jax.vmap(_fit_one)(data)


@functools.cache
def _fit_batch_singles():
    """Each dataset of the batch fitted alone, once.

    Returns:
        tuple[EmpiricalBetaMetalogCopula, ...]: The B models.
    """
    return tuple(_fit_one(jnp.asarray(data)) for data in _fit_batch_data())


def _fit_batch_condition(shape):
    """The condition arrays given to ``condition`` on the batched model.

    Args:
        shape: ``_SHARED`` for (d,) arrays, or ``_PER_FIT`` for (B, d) arrays.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: (modes, lower, upper).
    """
    arrays = (_FIT_BATCH_MODES, _FIT_BATCH_LOWER, _FIT_BATCH_UPPER)
    return tuple(field[0] for field in arrays) if shape == _SHARED else arrays


def _fit_batch_rows(shape):
    """The condition of each fit: the given arrays, one row per fit.

    Args:
        shape: ``_SHARED`` or ``_PER_FIT``.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: (modes, lower, upper), each
        (B, d); the shared condition is repeated for every fit.
    """
    return tuple(
        np.broadcast_to(field, (_FIT_BATCH_SIZE, _FIT_BATCH_DIM))
        for field in _fit_batch_condition(shape)
    )


@functools.cache
def _fit_batch_scenario(route, shape):
    """The batched model conditioned in one call, built once.

    Args:
        route: The batched model's route, as for ``_fit_batch_model``.
        shape: ``_SHARED`` or ``_PER_FIT``.

    Returns:
        EmpiricalBetaConditionalMetalogCopula: The batched scenario.
    """
    modes, lower, upper = _fit_batch_condition(shape)
    return _fit_batch_model(route).condition(
        jnp.asarray(modes), jnp.asarray(lower), jnp.asarray(upper)
    )


@functools.cache
def _fit_batch_single_scenarios(shape):
    """Each fit conditioned alone on its own (d,) condition, built once.

    Args:
        shape: ``_SHARED`` or ``_PER_FIT``.

    Returns:
        tuple[EmpiricalBetaConditionalMetalogCopula, ...]: The B scenarios.
    """
    rows = zip(*_fit_batch_rows(shape), strict=True)
    return tuple(
        single.condition(jnp.asarray(modes), jnp.asarray(lower), jnp.asarray(upper))
        for single, (modes, lower, upper) in zip(
            _fit_batch_singles(), rows, strict=True
        )
    )


@functools.cache
def _fit_batch_points(shape):
    """Each single scenario's quantiles at interior probabilities, stacked.

    Args:
        shape: ``_SHARED`` or ``_PER_FIT``.

    Returns:
        jax.Array: (B, m, d) points inside each fit's conditioned support.
    """
    p = jnp.asarray(_probabilities(_INTERIOR_PROBABILITIES, _FIT_BATCH_DIM))
    return jnp.stack([single.ppf(p) for single in _fit_batch_single_scenarios(shape)])


def _fit_batch_outputs():
    """The evaluations compared between a batched scenario and each fit's.

    The logpdf and cdf points differ per fit (each fit's own interior
    quantiles), so they come as a second, batched argument; ppf and rvs share
    their probabilities and their seed across the fits.

    Returns:
        dict[str, Callable]: Each output as a function of (scenario, points).
    """
    p = jnp.asarray(_probabilities(_PROBABILITIES, _FIT_BATCH_DIM))
    rv_params = _jax_params(_STREAM_SIZE)
    return {
        "logpdf": lambda scenario, points: scenario.logpdf(points),
        "cdf": lambda scenario, points: scenario.cdf(points),
        "ppf": lambda scenario, _: scenario.ppf(p),
        "rvs": lambda scenario, _: scenario.rvs(rv_params),
    }


class BatchedModelTest(parameterized.TestCase):
    """A batched model of B fits conditioned in one call, against each fit alone.

    ``condition`` takes (d,) arrays, one condition shared by every fit, or
    (B, d) arrays, row b for fit b. Either way every leaf of the scenario, the
    stored condition and the parent's included, carries the leading B axis, so
    the scenario is used through ``jax.vmap`` over itself, and slice b matches
    fit b conditioned alone on its (d,) condition.
    """

    @parameterized.named_parameters(*_FIT_BATCH_CASES)
    def test_every_leaf_has_the_leading_fit_axis(self, route, shape):
        """Each leaf is the single scenario's leaf with a leading B axis."""
        batched = _fit_batch_scenario(route, shape)
        self.assertIsInstance(
            batched, empirical_beta.EmpiricalBetaConditionalMetalogCopula
        )
        single = _fit_batch_single_scenarios(shape)[0]
        _assert_leading_axis(self, batched, single, _FIT_BATCH_SIZE)

    @parameterized.named_parameters(*_FIT_BATCH_CASES)
    def test_slices_store_their_condition_and_their_fit(self, route, shape):
        """Slice b stores fit b's condition, as given, and fit b of the model."""
        batched = _fit_batch_scenario(route, shape)
        rows = _fit_batch_rows(shape)
        for field, given in zip(_CONDITION_FIELDS, rows, strict=True):
            with self.subTest(field=field):
                np.testing.assert_array_equal(getattr(batched, field), given)
        model = _fit_batch_model(route)
        for b in range(_FIT_BATCH_SIZE):
            with self.subTest(b=b):
                _assert_trees_identical(
                    _batch_slice(batched.parent, b), _batch_slice(model, b)
                )

    @parameterized.named_parameters(*_FIT_BATCH_CASES)
    def test_vmapped_outputs_match_each_fit_conditioned_alone(self, route, shape):
        """logpdf, cdf, ppf and rvs of slice b match fit b conditioned alone."""
        batched = _fit_batch_scenario(route, shape)
        points = _fit_batch_points(shape)
        outputs = _fit_batch_outputs()
        batched_outputs = {
            name: np.asarray(jax.vmap(output)(batched, points))
            for name, output in outputs.items()
        }
        for b, single in enumerate(_fit_batch_single_scenarios(shape)):
            expected = {
                name: np.asarray(output(single, points[b]))
                for name, output in outputs.items()
            }
            with self.subTest(b=b, output="logpdf"):
                self.assertTrue(np.all(np.isfinite(expected["logpdf"])))
                np.testing.assert_allclose(
                    batched_outputs["logpdf"][b],
                    expected["logpdf"],
                    rtol=0,
                    atol=_LOG_DENSITY_ATOL,
                )
            with self.subTest(b=b, output="cdf"):
                np.testing.assert_allclose(
                    batched_outputs["cdf"][b],
                    expected["cdf"],
                    rtol=0,
                    atol=_FIT_BATCH_CDF_ATOL,
                )
            for name in ("ppf", "rvs"):
                with self.subTest(b=b, output=name):
                    _assert_quantiles_match(
                        batched_outputs[name][b],
                        expected[name],
                        err_msg=name,
                        rtol=_FIT_BATCH_QUANTILE_RTOL,
                    )

    @parameterized.named_parameters(*_FIT_BATCH_CASES)
    def test_vmapped_rvs_is_identical_to_each_slice_sampled_alone(self, route, shape):
        """jax.vmap of rvs samples each slice as that slice samples alone."""
        batched = _fit_batch_scenario(route, shape)
        rv_params = _jax_params(_STREAM_SIZE)
        samples = jax.vmap(lambda scenario: scenario.rvs(rv_params))(batched)
        self.assertEqual(samples.shape, (_FIT_BATCH_SIZE, _STREAM_SIZE, _FIT_BATCH_DIM))
        for b in range(_FIT_BATCH_SIZE):
            with self.subTest(b=b):
                # jax.vmap samples each member alone
                np.testing.assert_array_equal(
                    samples[b], _batch_slice(batched, b).rvs(rv_params)
                )

    @parameterized.named_parameters(*_FIT_BATCH_CASES)
    def test_dumps_of_the_batched_scenario_raises_value_error(self, route, shape):
        """A scenario of a batched model can't be serialized."""
        batched = _fit_batch_scenario(route, shape)
        with self.assertRaises(ValueError):
            batched.dumps()


# A row of the per-fit condition that only fit 1 gets wrong: its lognormal
# column EQUAL to a value below the column's lower bound, 0.
_FIT_BATCH_BAD_FIT = 1
_FIT_BATCH_BAD_VALUE = -1.0
# Shapes a batched model of B = 3 fits rejects: K = 2 rows, and a (B, K, d)
# batch of batches.
_FIT_BATCH_WRONG_SHAPES = (
    ("two_rows", (2, _FIT_BATCH_DIM)),
    ("batch_of_batches", (_FIT_BATCH_SIZE, 2, _FIT_BATCH_DIM)),
)
# The batch conditioned in a transform runs its fits one after another, not
# side by side, so the cached leaves may differ from the direct call's by
# rounding, and by no more.
_IN_TURN_RTOL = 1e-12


def _fit_batch_bad_rows():
    """The per-fit condition with fit 1's lognormal EQUAL value below 0.

    Returns:
        tuple[jax.Array, jax.Array, jax.Array]: The (B, d) modes, lower and
        upper.
    """
    lower = _FIT_BATCH_LOWER.copy()
    lower[_FIT_BATCH_BAD_FIT, _LOGNORMAL_COLUMN] = _FIT_BATCH_BAD_VALUE
    return tuple(
        jnp.asarray(array) for array in (_FIT_BATCH_MODES, lower, _FIT_BATCH_UPPER)
    )


def _assert_trees_close(first, second, rtol):
    """Assert that two pytrees have one structure and leaves within rtol.

    Args:
        first: A pytree.
        second: Another pytree.
        rtol: The relative tolerance of each leaf.
    """
    first_leaves, first_tree = jax.tree.flatten(first)
    second_leaves, second_tree = jax.tree.flatten(second)
    assert first_tree == second_tree, (first_tree, second_tree)
    for first_leaf, second_leaf in zip(first_leaves, second_leaves, strict=True):
        np.testing.assert_allclose(first_leaf, second_leaf, rtol=rtol, atol=0)


class BatchedModelChecksTest(parameterized.TestCase):
    """A batched model's condition: its shapes, its errors, jit and compiling.

    A bad row fails the whole batch with the error that fit gives alone and
    returns no scenario; a shape that is neither (d,) nor (B, d) is a
    ValueError naming both, even under jax.jit; the call works under a
    checkified jax.jit; and new condition values compile nothing.
    """

    @classmethod
    def setUpClass(cls):
        """Builds the batched model of the B datasets."""
        super().setUpClass()
        cls.model = _fit_batch_model(_BATCH_FIT)

    def test_one_bad_row_raises_the_error_of_that_fit_alone(self):
        """A bad row of one fit raises that fit's own ValueError, no scenario."""
        modes, lower, upper = _fit_batch_bad_rows()
        b = _FIT_BATCH_BAD_FIT
        fit = _batch_slice(self.model, b)
        with self.assertRaisesRegex(ValueError, "must lie above") as alone:
            fit.condition(modes[b], lower[b], upper[b])
        with self.assertRaises(ValueError) as in_batch:
            self.model.condition(modes, lower, upper)
        # checkify.JaxRuntimeError is a ValueError, so compare the exact types
        self.assertIs(type(in_batch.exception), type(alone.exception))
        self.assertEqual(str(in_batch.exception), str(alone.exception))

    def test_a_batch_error_no_fit_gives_alone_still_fails_the_batch(self):
        """If every fit passes alone, the batch's own error is raised."""

        def failing_only_in_a_batch(*_):
            # Stands for a check on its edge, which the batch's rounding can
            # fail while every fit alone passes
            return checkify.checkify(
                lambda: checkify.check(jnp.array(False), "fails only in a batch")
            )()

        modes, lower, upper = _fit_batch_condition(_PER_FIT)
        with (
            mock.patch.object(base, "_condition_fits", failing_only_in_a_batch),
            self.assertRaisesRegex(checkify.JaxRuntimeError, "fails only in a batch"),
        ):
            self.model.condition(
                jnp.asarray(modes), jnp.asarray(lower), jnp.asarray(upper)
            )

    @parameterized.named_parameters(*_FIT_BATCH_WRONG_SHAPES)
    def test_a_wrong_shape_raises_value_error_naming_both_shapes(self, shape):
        """Neither (d,) nor (B, d): a ValueError naming both, also under jit."""
        modes = jnp.full(shape, _FREE)
        bounds = jnp.zeros(shape)
        expected = re.escape(f"({_FIT_BATCH_DIM},), one condition for every fit")
        with self.assertRaisesRegex(ValueError, expected):
            self.model.condition(modes, bounds, bounds)
        with self.assertRaisesRegex(ValueError, re.escape(f"({_FIT_BATCH_SIZE}, ")):
            jax.jit(_condition_call)(self.model, modes, bounds, bounds)

    @parameterized.named_parameters(("shared", _SHARED), ("per_fit", _PER_FIT))
    def test_checkified_jit_matches_the_direct_call(self, shape):
        """Under checkify(jax.jit(...)) the scenario is the direct call's."""
        modes, lower, upper = (
            jnp.asarray(array) for array in _fit_batch_condition(shape)
        )
        checked = checkify.checkify(jax.jit(_condition_call))
        error, scenario = checked(self.model, modes, lower, upper)
        self.assertIsNone(error.get())
        _assert_trees_close(
            scenario, _fit_batch_scenario(_BATCH_FIT, shape), _IN_TURN_RTOL
        )

    def test_checkified_jit_reports_one_bad_row(self):
        """Under checkify(jax.jit(...)) one bad row is the batch's error."""
        checked = checkify.checkify(jax.jit(_condition_call))
        error, _ = checked(self.model, *_fit_batch_bad_rows())
        with self.assertRaisesRegex(checkify.JaxRuntimeError, "must lie above"):
            error.throw()

    def test_new_values_and_patterns_compile_nothing(self):
        """Once conditioned, new values, patterns and a shared row compile nothing."""
        shared = tuple(jnp.asarray(array) for array in _fit_batch_condition(_SHARED))
        per_fit = tuple(jnp.asarray(array) for array in _fit_batch_condition(_PER_FIT))
        # Rows rolled: every fit gets a new pattern of modes and new values
        rolled = tuple(jnp.roll(array, 1, axis=0) for array in per_fit)
        rolled_row = tuple(array[1] for array in rolled)
        self.model.condition(*shared)
        self.model.condition(*per_fit)
        with _compilations() as compiled:
            self.model.condition(*rolled)
            self.model.condition(*rolled_row)
        self.assertEqual(compiled, [])


# Row 1 of the (K, d) batch with column 0, lower-bounded at 0, EQUAL to a
# value below 0: a check every family shares rejects it.
_BAD_BATCH_ROW = 1
_BELOW_THE_LOWER_BOUND = -1.0


def _batch_with_one_bad_row():
    """The tie-free batch's (K, d) conditions, row 1 EQUAL below a bound.

    Returns:
        tuple[jax.Array, jax.Array, jax.Array]: The (K, d) modes, lower and
        upper.
    """
    model, _, _ = _batch_case(False)
    modes, lower, upper = _batch_arrays(model, _BATCH_CONDITIONS)
    modes[_BAD_BATCH_ROW, 0] = _EQUAL
    lower[_BAD_BATCH_ROW, 0] = _BELOW_THE_LOWER_BOUND
    return tuple(jnp.asarray(array) for array in (modes, lower, upper))


# Tail-model rows of a direct (K, d) batch: one the family's own check
# rejects (an interval probability below the 1e-300 limit), one a rule every
# family shares rejects, and one both pass.
_FLOOR_BAD_ROW = _INVALID_CONDITIONS["upper_tail_below_the_limit"]
_SHARED_BAD_ROW = _INVALID_CONDITIONS["equal_below_column_0"]
_GOOD_ROW = _BOUND_ENDED
_TWO_BAD_ROWS = (
    ("floor_first", (_FLOOR_BAD_ROW, _SHARED_BAD_ROW)),
    ("shared_rule_first", (_SHARED_BAD_ROW, _FLOOR_BAD_ROW)),
)


def _tail_batch(*rows):
    """The (K, d) arrays of tail-model conditions, one row each, in order.

    Args:
        *rows: Each row's d (mode, lower, upper) triples.

    Returns:
        tuple[jax.Array, jax.Array, jax.Array]: The (K, d) modes, lower and
        upper.
    """
    arrays = [_raw_condition(row) for row in rows]
    return tuple(jnp.asarray(np.stack(field)) for field in zip(*arrays, strict=True))


class BatchChecksTest(parameterized.TestCase):
    """A (K, d) batch of conditions under a checkified jax.jit, and a bad row.

    Under checkify(jax.jit(...)) the conditions are taken one after another, as
    a batched model's fits are, and give the direct call's scenario. One bad
    row fails the batch with the message that row gives alone, directly or as
    the batch's checkify error, and returns no scenario.
    """

    @classmethod
    def setUpClass(cls):
        """Builds the checkified, jitted condition()."""
        super().setUpClass()
        cls.checked = staticmethod(checkify.checkify(jax.jit(_condition_call)))

    def _alone_message(self, model, modes, lower, upper):
        """The message of the bad row conditioned alone.

        Args:
            model: The model.
            modes: The (K, d) modes.
            lower: The (K, d) lower bounds.
            upper: The (K, d) upper bounds.

        Returns:
            str: The ValueError's message.
        """
        row = _BAD_BATCH_ROW
        with self.assertRaisesRegex(ValueError, "must lie above") as alone:
            model.condition(modes[row], lower[row], upper[row])
        return str(alone.exception)

    @parameterized.named_parameters(*_BATCH_TIES)
    def test_checkified_jit_matches_the_direct_call(self, ties):
        """Under checkify(jax.jit(...)) the scenario is the direct call's."""
        model, batched, _ = _batch_case(ties)
        arrays = (batched.modes, batched.lower, batched.upper)
        error, scenario = self.checked(model, *arrays)
        self.assertIsNone(error.get())
        _assert_trees_close(scenario, batched, _IN_TURN_RTOL)

    def test_checkified_jit_reports_one_bad_row_with_its_message(self):
        """Under checkify(jax.jit(...)) one bad row is the batch's error."""
        model, _, _ = _batch_case(False)
        arrays = _batch_with_one_bad_row()
        error, _ = self.checked(model, *arrays)
        self.assertIsNotNone(error.get())
        self.assertIn(self._alone_message(model, *arrays), error.get())

    def test_direct_call_raises_the_message_of_the_row_alone(self):
        """A direct call on the batch raises ValueError with the row's message."""
        model, _, _ = _batch_case(False)
        arrays = _batch_with_one_bad_row()
        with self.assertRaises(ValueError) as in_batch:
            model.condition(*arrays)
        # checkify.JaxRuntimeError is a ValueError, so compare the exact type
        self.assertIs(type(in_batch.exception), ValueError)
        self.assertEqual(str(in_batch.exception), self._alone_message(model, *arrays))

    def assert_raises_as_alone(self, arrays, row):
        """Assert the batch raises the error the row raises alone.

        Args:
            arrays: The batch's (K, d) modes, lower and upper.
            row: The row whose error the batch must raise.
        """
        model = _tail_model()
        with self.assertRaises(ValueError) as alone:
            model.condition(*(array[row] for array in arrays))
        with self.assertRaises(ValueError) as in_batch:
            model.condition(*arrays)
        self.assertIs(type(in_batch.exception), type(alone.exception))
        self.assertEqual(str(in_batch.exception), str(alone.exception))

    def test_floor_row_raises_its_own_value_error(self):
        """A row below the interval-probability limit raises its own ValueError."""
        arrays = _tail_batch(_GOOD_ROW, _FLOOR_BAD_ROW, _GOOD_ROW)
        with self.assertRaises(ValueError) as alone:
            _tail_model().condition(*(array[1] for array in arrays))
        self.assertIs(type(alone.exception), ValueError)
        self.assert_raises_as_alone(arrays, 1)

    @parameterized.named_parameters(*_TWO_BAD_ROWS)
    def test_two_bad_rows_raise_the_first_rows_error(self, bad_rows):
        """Of two bad rows, the first in order raises its own error."""
        self.assert_raises_as_alone(_tail_batch(_GOOD_ROW, *bad_rows), 1)

    @parameterized.named_parameters(*_BATCH_TIES)
    def test_a_good_batch_is_each_row_alone_bit_for_bit(self, ties):
        """On a direct call, slice k is row k conditioned alone, bit for bit."""
        model, batched, _ = _batch_case(ties)
        arrays = (batched.modes, batched.lower, batched.upper)
        for k in range(_BATCH_SIZE):
            with self.subTest(k=k):
                _assert_trees_identical(
                    _batch_slice(batched, k),
                    model.condition(*(array[k] for array in arrays)),
                )


# Each variable's conditional density, _conditional_marginal_logpdf_logits:
# (T, d) copula-scale logits to the (T, d) log densities, with respect to u, of
# each variable given the scenario's conditions, an EQUAL column exactly 0.
#
# The data: 200 rows of normal data with independence, strong positive
# dependence (correlation 0.8) or negative dependence (-0.8 at d = 2, and
# -0.8 / 3 between every pair at d = 4, inside the -1/3 below which an
# equicorrelation isn't positive definite), with and without ties.
_MARGINAL_DENSITY_SEED = 20261219
_MARGINAL_DENSITY_DIMS = (2, 4)
_MARGINAL_DENSITY_DEPENDENCE = {
    "independent": 0.0,
    "positive": _DEPENDENCE,
    "negative": -_DEPENDENCE,
}
# Conditions with FREE and INTERVAL variables, at d = 4 an EQUAL one too and an
# interval with an infinite end, in the notation of _CONDITIONS.
_MARGINAL_DENSITY_CONDITIONS = {
    2: ((_INTERVAL, 0.3, 0.8), (_FREE,)),
    4: ((_EQUAL, 0.4), (_INTERVAL, 0.2, 0.75), (_FREE,), (_INTERVAL, 0.0, 0.6)),
}
# Copula-scale points at least 0.05 from every interval end, below, inside and
# above the intervals; column k takes them rolled by k, so no two columns are
# queried at the same points.
_MARGINAL_DENSITY_GRID = np.array([0.02, 0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 0.97])
# Logits for an EQUAL column, which the kernel must ignore, whatever they are.
_EQUAL_COLUMN_LOGITS = np.array(
    [-np.inf, -800.0, -3.0, 0.0, 2.5, 800.0, np.inf, np.nan]
)
# Query tiles of one point, a few and the whole grid.
_MARGINAL_DENSITY_TILES = (("one_point", 1), ("three_points", 3), ("grid", 8))

# Tolerances, for each variable's conditional density:
# - against the mixture reference and the central difference of cdf: a
#   relative 1e-6, at the scenario's own quantiles from 0.001 to 0.999, the
#   points a density curve is drawn at. A mixture over the differenced
#   lattice_weights and the reference are the same sum in a different order:
#   measured within 4e-15 of each other in NumPy, and within 3e-10 on every
#   case here, tail intervals down to 1e-12 included, in JAX with its betaln.
# - on the fixed grid, below and above each conditional's bulk, the relative
#   1e-6 or an absolute 1e-12: the lattice weights are differences of
#   cumulative sums, so each holds an absolute rounding of about 1e-16 of its
#   column's total, which a density of 1e-19 deep in a conditional's tail
#   can't resolve relatively. Measured: within 3e-10 relative wherever the
#   density is above 1e-6, and 1e-20 absolute below it.
# - the central difference takes a step of 1e-6 in probability (1e-6 over the
#   marginal's density, in the variable's units). Measured within 2e-7 of the
#   reference: the truncation error of the steep beta densities of the extreme
#   ranks near p = 0.001 and 0.999, which a step of 1e-5 leaves at 2e-5.
# - a batch of scenarios under jax.vmap against each scenario alone: the
#   absolute 1e-8 on a log density that the batch tests above use.
_MARGINAL_DENSITY_RTOL = 1e-6
_MARGINAL_DENSITY_ATOL = 1e-12
_MARGINAL_DENSITY_STEP = 1e-6


def _dependence_ranks(dependence, dim, ties):
    """Average ranks of equicorrelated normal data, unpadded, (200, d).

    Args:
        dependence: A key of ``_MARGINAL_DENSITY_DEPENDENCE``.
        dim: The number of columns d.
        ties: Whether to round the data so that it has ties.

    Returns:
        np.ndarray: scipy's average ranks, column by column.
    """
    level = _MARGINAL_DENSITY_DEPENDENCE[dependence]
    off_diagonal = level / (dim - 1) if level < 0.0 else level
    correlation = np.full((dim, dim), off_diagonal) + (1.0 - off_diagonal) * np.eye(dim)
    rng = np.random.default_rng(_MARGINAL_DENSITY_SEED)
    data = rng.standard_normal((_NUM_ROWS, dim)) @ np.linalg.cholesky(correlation).T
    if ties:
        data = np.round(data * _TIE_GRID) / _TIE_GRID
    return stats.rankdata(data, axis=0)


@functools.cache
def _dependence_scenario(dependence, dim, ties):
    """The scenario of the d-variable condition on one data set, built once.

    Args:
        dependence: A key of ``_MARGINAL_DENSITY_DEPENDENCE``.
        dim: The number of columns d, 2 or 4.
        ties: Whether the data has ties.

    Returns:
        EmpiricalBetaConditionalMetalogCopula: The scenario.
    """
    model = _model(_dependence_ranks(dependence, dim, ties))
    return _condition_model(model, _MARGINAL_DENSITY_CONDITIONS[dim])


def _dependence_cases():
    """Every dependence, d and ties.

    Returns:
        list[tuple]: (name, dependence, d, ties) named parameters.
    """
    return [
        (f"{dependence}_d{dim}_{'tied' if ties else 'tie_free'}", dependence, dim, ties)
        for dependence, dim, ties in itertools.product(
            _MARGINAL_DENSITY_DEPENDENCE, _MARGINAL_DENSITY_DIMS, (False, True)
        )
    ]


def _with_equal_cases():
    """The named mixed conditions that have an EQUAL variable.

    Returns:
        list[tuple]: (name, condition name, ties) named parameters.
    """
    return [
        case
        for case in _reference_cases()
        if any(mode == _EQUAL for mode, *_ in _CONDITIONS[case[1]])
    ]


def _marginal_logpdf(scenario, t):
    """The kernel's (T, d) conditional log densities, as NumPy.

    Args:
        scenario: The scenario.
        t: The (T, d) copula-scale logits.

    Returns:
        np.ndarray: The (T, d) log densities.
    """
    return np.asarray(scenario._conditional_marginal_logpdf_logits(jnp.asarray(t)))


def _grid_logits(dim):
    """The fixed grid's logits, rolled by k in column k.

    Args:
        dim: The number of columns d.

    Returns:
        np.ndarray: The (8, d) logits.
    """
    return np.column_stack(
        [special.logit(np.roll(_MARGINAL_DENSITY_GRID, k)) for k in range(dim)]
    )


def _quantile_logits(scenario):
    """The logits of the scenario's quantiles at p from 0.001 to 0.999.

    Args:
        scenario: The scenario.

    Returns:
        np.ndarray: The (7, d) logits; an EQUAL column holds its value's logit.
    """
    p = jnp.asarray(_probabilities(_PROBABILITIES, scenario.modes.shape[-1]))
    return np.asarray(scenario.parent._marginal_logits(scenario.ppf(p)))


def _cdf_slopes(scenario, t):
    """Each variable's copula-scale density from the scenario's cdf.

    The central difference of ``scenario.cdf`` at x = the marginal's quantile
    at t is the density on the variable's own scale, c(u) f_k(x); dividing by
    the marginal's density f_k(x) gives c. The step is 1e-6 in probability.

    Args:
        scenario: The scenario.
        t: The (T, d) copula-scale logits.

    Returns:
        np.ndarray: The (T, d) densities with respect to u; an EQUAL column's
        is meaningless.
    """
    columns = list(zip(scenario.parent.marginals, jnp.asarray(t).T, strict=True))
    x = np.column_stack([np.asarray(m._ppf_logit(logit)) for m, logit in columns])
    density = np.exp(
        np.column_stack([np.asarray(m._logpdf_logit(logit)) for m, logit in columns])
    )

    def cdf(values):
        return np.asarray(scenario.cdf(jnp.asarray(values)))

    steps = _MARGINAL_DENSITY_STEP / density
    return reference.central_difference(cdf, x, steps) / density


def _not_equal(scenario):
    """The mask of the scenario's non-EQUAL variables.

    Args:
        scenario: The scenario.

    Returns:
        np.ndarray: The (d,) boolean mask.
    """
    return np.asarray(scenario.modes) != _EQUAL


def _assert_matches_the_mixture(scenario, t, atol=0.0):
    """Assert the exponentiated kernel is the mixture reference off EQUAL.

    Args:
        scenario: The scenario.
        t: The (T, d) copula-scale logits.
        atol: The absolute tolerance beside the relative 1e-6.
    """
    free = _not_equal(scenario)
    np.testing.assert_allclose(
        np.exp(_marginal_logpdf(scenario, t))[:, free],
        _beta_reference_pdf(scenario, t)[:, free],
        rtol=_MARGINAL_DENSITY_RTOL,
        atol=atol,
    )


class ConditionalMarginalDensityTest(parameterized.TestCase):
    """Each variable's conditional density is the beta mixture and cdf's slope.

    Free and INTERVAL variables match the mixture reference and the central
    difference of ``scenario.cdf``; an INTERVAL variable's mixture uses the
    lattice weights as they are, restricted to (lower, upper], since those
    weights times the rows' interval masses already sum to 1.
    """

    @parameterized.named_parameters(*_MARGINAL_DENSITY_TILES)
    def test_shape_and_dtype(self, num_points):
        """(T, d) float64 logits give (T, d) float64 log densities."""
        scenario = _dependence_scenario("positive", 4, True)
        t = _grid_logits(4)[:num_points]
        log_density = scenario._conditional_marginal_logpdf_logits(jnp.asarray(t))
        self.assertEqual(log_density.shape, (num_points, 4))
        self.assertEqual(log_density.dtype, _FLOAT64)

    @parameterized.named_parameters(*_dependence_cases())
    def test_matches_the_mixture_at_the_quantiles(self, dependence, dim, ties):
        """At the scenario's quantiles the densities match within a relative 1e-6."""
        scenario = _dependence_scenario(dependence, dim, ties)
        _assert_matches_the_mixture(scenario, _quantile_logits(scenario))

    @parameterized.named_parameters(*_dependence_cases())
    def test_matches_the_mixture_on_a_grid(self, dependence, dim, ties):
        """Below, inside and above the intervals the densities match."""
        scenario = _dependence_scenario(dependence, dim, ties)
        _assert_matches_the_mixture(
            scenario, _grid_logits(dim), atol=_MARGINAL_DENSITY_ATOL
        )

    @parameterized.named_parameters(*_dependence_cases())
    def test_is_the_derivative_of_the_scenario_cdf(self, dependence, dim, ties):
        """At the scenario's quantiles the densities are cdf's central difference."""
        scenario = _dependence_scenario(dependence, dim, ties)
        t = _quantile_logits(scenario)
        free = _not_equal(scenario)
        np.testing.assert_allclose(
            np.exp(_marginal_logpdf(scenario, t))[:, free],
            _cdf_slopes(scenario, t)[:, free],
            rtol=_MARGINAL_DENSITY_RTOL,
        )

    @parameterized.named_parameters(*_reference_cases())
    def test_mixed_conditions_match_the_mixture(self, name, ties):
        """Each boundedness type, FREE or INTERVAL, matches at the quantiles."""
        _, scenario, _ = _case(name, ties)
        _assert_matches_the_mixture(scenario, _quantile_logits(scenario))

    @parameterized.named_parameters(*_ACCURACY_CASES)
    def test_tail_intervals_match_the_mixture(self, columns, probability):
        """Down to an interval probability of 1e-12 the densities match."""
        del probability
        scenario = _tail_scenario(columns)
        _assert_matches_the_mixture(scenario, _quantile_logits(scenario))

    @parameterized.named_parameters(*_VALIDITY_CASES)
    def test_below_1e_12_is_finite_and_non_negative(self, columns, probability):
        """Below 1e-12 the densities at samples and on the grid are valid."""
        del probability
        scenario = _tail_scenario(columns)
        samples = scenario.rvs(_jax_params(_VALIDITY_SAMPLE_SIZE))
        t = np.concatenate(
            [
                np.asarray(scenario.parent._marginal_logits(samples)),
                _grid_logits(_TAIL_DIM),
            ]
        )
        log_density = _marginal_logpdf(scenario, t)
        self.assertFalse(np.any(np.isnan(log_density)))
        density = np.exp(log_density)
        self.assertTrue(np.all(np.isfinite(density)))
        self.assertTrue(np.all(density >= 0.0))

    @parameterized.named_parameters(*_with_equal_cases())
    def test_equal_column_is_exactly_zero_whatever_the_logits(self, name, ties):
        """An EQUAL column is 0 at any logit, infinite and NaN included."""
        _, scenario, _ = _case(name, ties)
        equal = ~_not_equal(scenario)
        t = _grid_logits(equal.size)
        t[:, equal] = _EQUAL_COLUMN_LOGITS[:, None]
        log_density = _marginal_logpdf(scenario, t)
        np.testing.assert_array_equal(log_density[:, equal], 0.0)

    @parameterized.named_parameters(("d2", 2), ("d4", 4))
    def test_outside_the_interval_and_at_infinite_logits_is_minus_inf(self, dim):
        """Off (lower, upper], and at an infinite logit, the log density is -inf.

        Each INTERVAL column takes logits below its lower end, on it, on its
        upper end, above it, -inf and +inf; only the upper end is inside. Each
        FREE column takes -inf and +inf.
        """
        scenario = _dependence_scenario("positive", dim, True)
        modes = np.asarray(scenario.modes)
        lower = np.asarray(scenario.lower_logit)
        upper = np.asarray(scenario.upper_logit)
        infinite = np.full(dim, np.inf)
        interval = np.stack(
            [lower - 1.0, lower, upper, upper + 1.0, -infinite, infinite]
        )
        free = np.tile([[-np.inf], [np.inf]], (3, dim))
        t = np.where(modes == _INTERVAL, interval, free)
        log_density = _marginal_logpdf(scenario, t)
        inside = (np.arange(6) == 2)[:, None] & (modes == _INTERVAL)
        outside = ~inside & (modes != _EQUAL)
        np.testing.assert_array_equal(log_density[outside], -np.inf)
        self.assertTrue(np.all(np.isfinite(log_density[inside])))

    @parameterized.named_parameters(*_dependence_cases())
    def test_jit_is_identical_to_eager(self, dependence, dim, ties):
        """Under jax.jit the log densities are the eager ones, bit for bit."""
        scenario = _dependence_scenario(dependence, dim, ties)
        t = jnp.asarray(np.concatenate([_grid_logits(dim), _quantile_logits(scenario)]))

        def kernel(scenario, t):
            return scenario._conditional_marginal_logpdf_logits(t)

        np.testing.assert_array_equal(
            np.asarray(jax.jit(kernel)(scenario, t)), np.asarray(kernel(scenario, t))
        )

    @parameterized.named_parameters(*_BATCH_TIES)
    def test_vmap_over_a_batch_matches_each_scenario_alone(self, ties):
        """Under jax.vmap, slice k is scenario k's log densities at its own logits."""
        _, batched, singles = _batch_case(ties)
        t = np.stack([_quantile_logits(single) for single in singles])

        def kernel(scenario, t):
            return scenario._conditional_marginal_logpdf_logits(t)

        log_density = np.asarray(jax.vmap(kernel)(batched, jnp.asarray(t)))
        self.assertEqual(log_density.shape, t.shape)
        for k, single in enumerate(singles):
            with self.subTest(k=k):
                equal = ~_not_equal(single)
                np.testing.assert_array_equal(log_density[k][:, equal], 0.0)
                np.testing.assert_allclose(
                    log_density[k],
                    _marginal_logpdf(single, t[k]),
                    rtol=0,
                    atol=_LOG_DENSITY_ATOL,
                )


# The lattice tails' derivative in the logit, at a lower tail, the middle and an
# upper tail, for a row count whose half-integer chain's ends underflow in the
# middle. Before the tails' derivative rule the forward derivative was NaN,
# from the running log sums' -inf, and reverse mode raised.
_TAIL_NUM_ROWS = 200
_TAIL_LOGITS = (-3.0, 0.0, 2.5)
# SC-006's first-order tolerance, |a - f| <= 1e-5 max(|a|, |f|) + 1e-8, against
# five-point central differences of step 1e-4, whose truncation error is of
# order step**4 and rounding about 1e-16 / step
_TAIL_RTOL, _TAIL_ATOL = 1e-5, 1e-8
_TAIL_STEP = 1e-4


class LatticeTailDerivativeTest(parameterized.TestCase):
    """Tests the derivatives of the rank lattice's log tails in the logit."""

    @parameterized.parameters(*_TAIL_LOGITS)
    def test_derivative_matches_differences_in_both_modes(self, logit):
        """Both tails' derivatives match differences, at every real lattice point.

        Args:
            logit: The query's logit.
        """
        log_norm = lattice_log_norm(_TAIL_NUM_ROWS, _TAIL_NUM_ROWS)
        real = slice(0, 2 * _TAIL_NUM_ROWS - 1)

        def tails(t):
            return jnp.stack(
                empirical_beta._log_lattice_tails(t, _TAIL_NUM_ROWS, log_norm)
            )[:, real]

        step = _TAIL_STEP
        near = tails(logit + step) - tails(logit - step)
        far = tails(logit + 2 * step) - tails(logit - 2 * step)
        expected = (8 * near - far) / (12 * step)
        forward = jax.jvp(tails, (logit,), (1.0,))[1]
        reverse = jax.jacrev(tails)(logit)

        for automatic in (forward, reverse):
            np.testing.assert_allclose(
                automatic, expected, rtol=_TAIL_RTOL, atol=_TAIL_ATOL
            )

    def test_log_difference_of_equal_terms_has_finite_gradients(self):
        """At equal terms the log difference is -inf, and its gradient isn't NaN.

        Reverse mode sends the branch not taken a cotangent of 0, which the
        log's infinite derivative at 0 had turned into a NaN.
        """
        big = jnp.log(jnp.array([0.5, 0.25]))

        def kept(terms):
            difference = empirical_beta._log_diff_exp(terms, big)
            return jnp.sum(jnp.where(jnp.isfinite(difference), difference, 0.0))

        gradient = jax.grad(kept)(big)

        np.testing.assert_array_equal(gradient, np.zeros(2))


if __name__ == "__main__":
    absltest.main()
