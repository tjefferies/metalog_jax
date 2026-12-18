# Copyright: Travis Jefferies 2026
"""Settings and helpers the copula property tests share.

The copula's properties live in one test file per behaviour:
test_copula_sklar_properties.py (Sklar's invariants, padding and Student-t
self-fit recovery), test_copula_marginal_properties.py (samples against their
marginals' laws and supports), test_copula_conditional_properties.py (conditioned
scenarios against the model), test_copula_stream_properties.py (sampling
streams) and test_copula_plot_properties.py (plotted figures against the
model). Each property draws its family from ``strategies.copula_families()``,
so it runs over the empirical beta and the Student-t copula alike.

Datasets come from ``strategies.copula_datasets()``: Gaussian copula data, tie-free,
with each column mapped onto the support of its own boundedness type, so shapes
(d, n), boundedness, term order and dependence come from short fixed lists. Each
column's fit method is drawn from ``strategies.FIT_METHODS``; an OLS or Lasso fit
that isn't certified feasible is replaced by Feasible, as ``fit_certified`` does
for single metalogs. Every fit, draw and evaluation within an example is reused.
Only the properties whose checks depend on each column's support draw those
settings: the KS tests of joint samples and the supports of conditional samples.
The rest fit one fixed mix, a column of each boundedness type fitted by Feasible
at one row count, so they compile once per family and term order.

Conditions come from ``strategies.copula_conditions()``, whose levels sit on the
copula scale and are mapped onto each variable's scale by its fitted marginal.
Each family's conditions use only the modes it accepts
(``strategies.FAMILY_CONDITION_MODES``): the Student-t family conditions on exact
values alone and rejects every interval, a whole-line one included.

The test files import these names as they are: Hypothesis seeds a derandomized
test method from its source, so a property whose source names stay the same keeps
its examples.

A failure shrinks to a minimal counterexample; pin it with ``@example`` and, if it's
a real bug, add a regression test in tests/unit/copula or tests/integration.
"""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import parameterized
from hypothesis import Phase, event, settings

from metalog_jax.base import (
    MetalogFitMethod,
    MetalogInputData,
    MetalogParameters,
    MetalogRandomVariableParameters,
)
from metalog_jax.copula.fit import fit_copula
from metalog_jax.utils import DEFAULT_Y, JaxUniformDistributionParameters
from tests.property import strategies

# A fifth of the profile's examples, as tests/property/test_properties.py gives
# properties that fit several models per example: each example here fits d
# marginals and a copula, and compiles once per new (n_pad, d) shape. No explain
# phase: it reruns a failing example once per argument it varies, each run d
# marginal fits, which took 5 of a failing test's 6 minutes, and it doesn't
# change the shrunk counterexample.
FEW = settings(
    max_examples=max(5, settings().max_examples // 5),
    phases=tuple(phase for phase in Phase if phase != Phase.explain),
)

# Seven terms, so the two term orders span different functions (they agree for
# up to 6 terms; see MetalogParameters.term_order). One count bounds compilation.
_NUM_TERMS = 7

# One fixed draw size, so the samplers compile once per (n_pad, d)
_NUM_DRAWS = 4096
_SAMPLE_SEED = 7
_POINTS_SEED = 11
_NUM_POINTS = 64

# Evaluation points sit on the copula scale in [0.05, 0.95], away from the
# marginals' tails, where every column's ppf is well conditioned
_INTERIOR_LOW = 0.05
_INTERIOR_HIGH = 0.95

# Each KS test's significance level. The samples follow their targets exactly, so
# a correct implementation fails one test with probability 1e-6. At the nightly
# profile's 100 examples of each KS property, 4 columns each and 2 properties,
# the family-wise false-failure rate stays below 1e-3. At 4,096 draws a KS test
# at this level still rejects a margin off by a sup-distance of about 0.04.
_KS_ALPHA = 1e-6

# JAX keeps every compiled function for the life of the process. A model's
# methods compile once per mix of its marginals' static fields (boundedness, fit
# method, term order), up to (4 * 3)**d * 2 mixes, so a property that draws each
# column's settings compiles new functions nearly every example. Measured when
# every property drew them, that grew the process by about 40 MB an example,
# past 4 GB over the file. Clearing the caches after every example held it near
# 700 MB but ran 2.5 times as slowly, since the shared functions recompile each
# time; every 2 examples kept the whole file under 2.5 GB. Only the classes whose
# properties draw the settings clear them.
_EXAMPLES_PER_CACHE_CLEAR = 2
_EXAMPLES_RUN = itertools.count(1)

# The fixed marginal mix: one column of each boundedness type, each fitted by
# Feasible, at one row count. A property whose check doesn't depend on the
# marginals' static fields still compiled every function anew for each new mix
# of them: with drawn mixes the batch-of-conditions property took about 350 s
# under the ci profile. On the fixed mix the functions compile once per family
# and term order and the properties keep their caches: that one took about 80 s.
# They still draw the data, dependence, IDs, term order and family.
_FIXED_BOUNDEDNESS = strategies.BOUNDEDNESS
_FIXED_METHODS = (MetalogFitMethod.Feasible,) * len(_FIXED_BOUNDEDNESS)
_FIXED_NUM_ROWS = min(strategies.COPULA_SAMPLE_SIZES)
_FIXED_MIX_DATASETS = strategies.copula_datasets(
    num_rows=_FIXED_NUM_ROWS, boundedness=_FIXED_BOUNDEDNESS
)


def _certified_entries(data, dataset, methods):
    """One marginal entry per column, with a method whose fit is certified.

    Each column's entry carries the dataset's boundedness, bounds and term order
    and the drawn method. An OLS or Lasso fit of the column that isn't certified
    feasible falls back to Feasible, so ``fit_copula`` never raises.

    Args:
        data: The (n, d) data the entries are for.
        dataset: The CopulaDataset giving each column's settings.
        methods: At least d fit methods, one per column.

    Returns:
        list[MetalogParameters]: The d entries.
    """
    entries = []
    for j, boundedness in enumerate(dataset.boundedness):
        params = MetalogParameters(
            boundedness=boundedness,
            method=methods[j],
            lower_bound=dataset.lower_bounds[j],
            upper_bound=dataset.upper_bounds[j],
            num_terms=_NUM_TERMS,
            term_order=dataset.term_order,
        )
        column = MetalogInputData.from_values(
            jnp.asarray(data[:, j]), DEFAULT_Y, precomputed_quantiles=False
        )
        fitted = strategies.fit_certified(column, params)
        if fitted.method != params.method:
            event(f"{params.method.name} fell back to Feasible")
        entries.append(params.replace(method=fitted.method))
    return entries


def _fit(data, dataset, entries, family):
    """Fit a copula of the family with the dataset's variable IDs.

    A Student-t fit chooses its degrees of freedom by profile likelihood.

    Args:
        data: The (n, d) data.
        dataset: The CopulaDataset giving the variable IDs.
        entries: The marginal entries, one per column, or a single entry.
        family: The CopulaFamily to fit.

    Returns:
        MetalogCopula: The fitted model.
    """
    return fit_copula(
        jnp.asarray(data), entries, list(dataset.variable_ids), family=family
    )


def _fit_dataset(dataset, methods, family):
    """Fit the dataset's own data with certified entries.

    Args:
        dataset: The CopulaDataset.
        methods: At least d fit methods, one per column.
        family: The CopulaFamily to fit.

    Returns:
        MetalogCopula: The fitted model.
    """
    entries = _certified_entries(dataset.data, dataset, methods)
    return _fit(dataset.data, dataset, entries, family)


def _rv_params(seed):
    """jax.random sampling parameters for _NUM_DRAWS draws.

    Args:
        seed: The sampling seed.

    Returns:
        MetalogRandomVariableParameters: The sampling parameters.
    """
    return MetalogRandomVariableParameters(
        prng_params=JaxUniformDistributionParameters(seed=seed), size=_NUM_DRAWS
    )


def _interior_uniforms(dim):
    """Fixed evaluation points on the copula scale.

    Args:
        dim: The number of variables d.

    Returns:
        np.ndarray: (_NUM_POINTS, dim) uniforms in [0.05, 0.95].
    """
    rng = np.random.default_rng(_POINTS_SEED)
    return rng.uniform(_INTERIOR_LOW, _INTERIOR_HIGH, size=(_NUM_POINTS, dim))


def _to_variable_scale(model, uniforms):
    """Map copula-scale points to each variable's scale by its marginal's ppf.

    Args:
        model: A fitted copula.
        uniforms: (m, d) points in (0, 1).

    Returns:
        np.ndarray: The (m, d) points on the variables' scales.
    """
    return np.column_stack(
        [
            np.asarray(marginal.ppf(jnp.asarray(uniforms[:, j])))
            for j, marginal in enumerate(model.marginals)
        ]
    )


def _level_value(marginal, level):
    """A copula-scale condition level on the marginal's scale.

    Args:
        marginal: The variable's fitted marginal.
        level: A level from strategies.CONDITION_VALUE_LEVELS or
            strategies.CONDITION_INTERVAL_LEVELS.

    Returns:
        float: -inf at level 0, +inf at level 1, the marginal's ppf otherwise.
    """
    if level <= 0.0:
        return -np.inf
    if level >= 1.0:
        return np.inf
    return float(marginal.ppf(jnp.asarray(level)))


def _condition_arrays(model, condition):
    """The (d,) modes, lower and upper arrays ``condition`` takes.

    Args:
        model: The fitted copula whose marginals map the levels.
        condition: A strategies.CopulaCondition.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: Mode values, lower and upper,
            each of shape (d,), lower and upper on each variable's scale.
    """
    modes = np.array([mode.value for mode in condition.modes])
    lower, upper = (
        np.array(
            [
                _level_value(marginal, level)
                for marginal, level in zip(model.marginals, levels, strict=True)
            ]
        )
        for levels in (condition.lower_levels, condition.upper_levels)
    )
    return modes, lower, upper


def _condition(model, modes, lower, upper):
    """Condition the model on NumPy arrays.

    Args:
        model: The fitted copula.
        modes: ConditionMode values, shape (d,) or (K, d).
        lower: EQUAL values and INTERVAL lower ends, the same shape.
        upper: INTERVAL upper ends, the same shape.

    Returns:
        ConditionalMetalogCopula: The scenario, batched for (K, d) input.
    """
    return model.condition(jnp.asarray(modes), jnp.asarray(lower), jnp.asarray(upper))


class _BoundedCompileCacheTestCase(parameterized.TestCase):
    """A test case that clears JAX's compile caches every few examples."""

    def teardown_example(self, example):
        """Clear JAX's caches after every _EXAMPLES_PER_CACHE_CLEAR-th example.

        Hypothesis calls this after each example it runs, shrinking included.

        Args:
            example: The example that ran; unused.
        """
        del example
        if next(_EXAMPLES_RUN) % _EXAMPLES_PER_CACHE_CLEAR == 0:
            jax.clear_caches()
