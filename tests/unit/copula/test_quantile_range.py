# Copyright: Travis Jefferies 2026
"""Regression tests: a scenario's quantile outside the valid range (defect D7).

Before the rule of FR-016, a conditioned scenario's quantile at a probability
outside (0, 1) depended on the family. An empirical beta scenario returned an
ordinary-looking value at 1.1, near the median, the lower end below 0, NaN at
exactly 0, and at exactly 1 a value short of the range's upper end when another
variable was conditioned. A Student-t scenario already returned NaN outside
[0, 1] and the ends of the range at 0 and 1 (spec.md, Background, D7).

Now both families follow one rule. For a free variable the quantile is NaN at
a probability below 0, above 1 or NaN, and the end of the variable's range at
exactly 0 or exactly 1; an exact-value column returns its value at any
probability; and a single metalog's quantile still raises outside (0, 1).

The end of a variable's range is the value its quantile tends to at the edge
(spec.md, Assumptions): a ``FREE`` variable's marginal at the copula-scale
logit -+logit(1 - ``_UniformClamp.EPS``), the value a Student-t scenario
returns, and an ``INTERVAL`` variable's marginal at the logit of its
interval's end, capped at -+``_LogitScale.BOUND``, so the bound itself where
the end is finite.

Each family fits one three-variable model, a column each of lower-bounded,
unbounded and bounded type. The Student-t family has no interval conditions,
so only the empirical beta family is asked about them.
"""

import functools
import math

import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogInputData,
    MetalogParameters,
)
from metalog_jax.base.core import _LogitScale
from metalog_jax.copula.enums import ConditionMode, CopulaFamily, _UniformClamp
from metalog_jax.copula.fit import fit_copula
from metalog_jax.metalog import fit
from metalog_jax.utils import DEFAULT_Y
from tests.property import strategies

_FREE = ConditionMode.FREE.value
_EQUAL = ConditionMode.EQUAL.value
_INTERVAL = ConditionMode.INTERVAL.value

_SEED = 20261219
_NUM_ROWS = 300
_NUM_TERMS = 7
_DEPENDENCE = 0.6
_DF = 5.0
_BOUNDEDNESS = (
    MetalogBoundedness.STRICTLY_LOWER_BOUND,
    MetalogBoundedness.UNBOUNDED,
    MetalogBoundedness.BOUNDED,
)

# Probabilities outside the valid range, where a free variable's quantile is NaN
_OUTSIDE = (-0.1, 1.1, -np.inf, np.inf, np.nan)

# Conditions (modes, lower, upper) on the variables' scales. Every family
# conditions on exact values; only the empirical beta family on intervals, one
# with finite ends inside the supports and one with an infinite end each side.
_CONDITIONS = {
    "free": ((_FREE, _FREE, _FREE), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    "equal": ((_FREE, _EQUAL, _FREE), (0.0, 0.3, 0.0), (0.0, 0.0, 0.0)),
}
_INTERVAL_CONDITIONS = {
    "interval": ((_INTERVAL, _EQUAL, _INTERVAL), (1.0, 0.3, 0.2), (3.0, 0.0, 0.9)),
    "open_interval": (
        (_INTERVAL, _FREE, _INTERVAL),
        (-np.inf, 0.0, 0.3),
        (2.0, 0.0, np.inf),
    ),
}


@functools.cache
def _model(family):
    """The family's model of the Gaussian copula data, fitted once.

    Args:
        family: The CopulaFamily; a Student-t model has fixed df = 5.

    Returns:
        MetalogCopula: The fitted model.
    """
    dim = len(_BOUNDEDNESS)
    rng = np.random.default_rng(_SEED)
    correlation = strategies.dependence_correlation(dim, _DEPENDENCE)
    z = rng.multivariate_normal(np.zeros(dim), correlation, size=_NUM_ROWS)
    data = np.column_stack(
        [strategies.to_support(z[:, j], b) for j, b in enumerate(_BOUNDEDNESS)]
    )
    entries = [
        MetalogParameters(
            boundedness=boundedness,
            method=MetalogFitMethod.Feasible,
            lower_bound=strategies.SUPPORT_BOUNDS[boundedness][0],
            upper_bound=strategies.SUPPORT_BOUNDS[boundedness][1],
            num_terms=_NUM_TERMS,
        )
        for boundedness in _BOUNDEDNESS
    ]
    df = _DF if family == CopulaFamily.STUDENT_T else None
    return fit_copula(jnp.asarray(data), entries, [1, 2, 3], family=family, df=df)


def _scenario(family, condition):
    """The family's model conditioned on (modes, lower, upper)."""
    modes, lower, upper = (np.asarray(part) for part in condition)
    return _model(family).condition(
        jnp.asarray(modes), jnp.asarray(lower, float), jnp.asarray(upper, float)
    )


def _cases():
    """Named parameters for each family and each condition it accepts."""
    cases = [
        {"testcase_name": f"_{family.name}_{name}", "family": family, "name": name}
        for family in CopulaFamily
        for name in _CONDITIONS
    ]
    return cases + [
        {
            "testcase_name": f"_{CopulaFamily.EMPIRICAL_BETA.name}_{name}",
            "family": CopulaFamily.EMPIRICAL_BETA,
            "name": name,
        }
        for name in _INTERVAL_CONDITIONS
    ]


def _condition_named(name):
    """The condition of that name, from either table."""
    return {**_CONDITIONS, **_INTERVAL_CONDITIONS}[name]


def range_ends(scenario):
    """Each variable's lower and upper range ends, on its own scale.

    A ``FREE`` variable's ends are its marginal at -+logit(1 - EPS); an
    ``INTERVAL`` variable's are its marginal at its interval ends' logits,
    capped at -+BOUND. ``EQUAL`` columns get the ``FREE`` ends; no test reads
    them.

    Args:
        scenario: The conditioned scenario.

    Returns:
        tuple[np.ndarray, np.ndarray]: The (d,) lower and upper ends.
    """
    eps = _UniformClamp.EPS.value
    clamp = math.log1p(-eps) - math.log(eps)
    cap = _LogitScale.BOUND.value
    modes = np.asarray(scenario.modes)
    ends = []
    for bound, sign in ((scenario.lower, -1.0), (scenario.upper, 1.0)):
        values = []
        for j, marginal in enumerate(scenario.parent.marginals):
            if modes[j] == _INTERVAL:
                logit = marginal._cdf_logit(jnp.asarray(bound[j]))
                logit = jnp.clip(logit, -cap, cap)
            else:
                logit = jnp.asarray(sign * clamp)
            values.append(float(marginal._ppf_logit(logit)))
        ends.append(np.array(values))
    return ends[0], ends[1]


def _quantiles(scenario, p):
    """The scenario's quantiles at p in every column, one row per probability."""
    dim = len(scenario.parent.marginals)
    points = np.repeat(np.asarray(p, float)[:, None], dim, axis=1)
    return np.asarray(scenario.ppf(jnp.asarray(points)))


class ScenarioQuantileRangeTest(parameterized.TestCase):
    """A scenario's quantile follows FR-016's one rule in both families."""

    def test_empirical_beta_quantile_above_one_is_nan(self):
        """The defect's own case: p = 1.1 gave a value near the median."""
        scenario = _scenario(CopulaFamily.EMPIRICAL_BETA, _CONDITIONS["free"])
        np.testing.assert_array_equal(_quantiles(scenario, [1.1]), np.nan)

    @parameterized.named_parameters(_cases())
    def test_free_quantile_outside_the_range_is_nan(self, family, name):
        """Below 0, above 1, an infinity or NaN: each free column is NaN."""
        scenario = _scenario(family, _condition_named(name))
        free = np.asarray(scenario.modes) != _EQUAL
        quantiles = _quantiles(scenario, _OUTSIDE)
        np.testing.assert_array_equal(
            quantiles[:, free], np.full((len(_OUTSIDE), free.sum()), np.nan)
        )

    @parameterized.named_parameters(_cases())
    def test_free_quantile_at_zero_and_one_is_the_range_end(self, family, name):
        """At exactly 0 and 1 each free column is its range's lower, upper end."""
        scenario = _scenario(family, _condition_named(name))
        free = np.asarray(scenario.modes) != _EQUAL
        quantiles = _quantiles(scenario, [0.0, 1.0])
        lower, upper = range_ends(scenario)
        np.testing.assert_array_equal(quantiles[0, free], lower[free])
        np.testing.assert_array_equal(quantiles[1, free], upper[free])

    @parameterized.named_parameters(_cases())
    def test_exact_value_column_returns_its_value(self, family, name):
        """An EQUAL column is its value at every probability, in range or not."""
        scenario = _scenario(family, _condition_named(name))
        equal = np.asarray(scenario.modes) == _EQUAL
        probabilities = (*_OUTSIDE, 0.0, 0.5, 1.0)
        quantiles = _quantiles(scenario, probabilities)
        expected = np.broadcast_to(
            np.asarray(scenario.lower)[equal], (len(probabilities), equal.sum())
        )
        np.testing.assert_array_equal(quantiles[:, equal], expected)

    @parameterized.parameters(0.0, 1.0, -0.1, 1.1)
    def test_single_metalog_quantile_still_raises(self, probability):
        """A single metalog's quantile keeps raising outside (0, 1)."""
        values = np.random.default_rng(_SEED).standard_normal(_NUM_ROWS)
        metalog = fit(
            MetalogInputData.from_values(jnp.asarray(values), DEFAULT_Y, False),
            MetalogParameters(
                boundedness=MetalogBoundedness.UNBOUNDED,
                method=MetalogFitMethod.Feasible,
                lower_bound=0.0,
                upper_bound=0.0,
                num_terms=_NUM_TERMS,
            ),
        )
        with self.assertRaises(ValueError):
            metalog.ppf(jnp.asarray(probability))


if __name__ == "__main__":
    absltest.main()
