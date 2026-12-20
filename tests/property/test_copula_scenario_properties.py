# Copyright: Travis Jefferies 2026
"""Property-based tests of the metalog copulas: scenarios against the model.

Each property holds a conditioned scenario to an identity it must share with
the joint model it came from, checked against that model's cdf, log density
or a submodel, or against the scenario's own cdf:

- P-S1: the probability of interval conditions is the box volume of the joint
  cdf;
- P-S2: inside the box, the scenario's ``logpdf`` is the joint ``logpdf``
  minus the log probability; outside it, -inf;
- P-S3: each variable's conditional cdf is a ratio of box volumes;
- P-S4: P(a, b] + P(b, c] = P(a, c], alone and given an exact value on
  another variable;
- P-S5: over a partition of one variable into intervals, sum P F(x given the
  cell) is the marginal cdf (the tower property);
- P-S6: the integral over w of F(x given X_k at its level w) is the marginal
  cdf;
- P-S7: one exact value takes the conditioned variable's log density off the
  joint ``logpdf``, and two take the pair's joint log density off;
- P-S8: ``cdf(ppf(p)) = p`` on the free columns, and ``ppf`` does not decrease
  in p;
- P-S9: conditional draws follow the scenario's own per-variable cdf;
- P-S10: a scenario's quantile follows FR-016's one rule in both families. A
  free column is NaN at a probability below 0, above 1 or NaN, and the end of
  its range at exactly 0 or 1; an exact-value column is its value at any
  probability.

Only the empirical beta family conditions on intervals, so P-S1 to P-S5 run on
it; P-S6 to P-S10 run on both families. Quantiles and probabilities stay inside
(0, 1) in every property but P-S10, which draws only those outside.

Coverage (FR-047a): every property draws each family it applies to, both term
orders, the three dependence cases, dimensions 2 and 4, and marginals of all
four boundedness types, from ``strategies.copula_mix_datasets()`` or P-S10's own
short list of mixes, tie-free at one row count. Each marginal is fitted by
Feasible (copula_helpers.py describes the fits, conditions and shared settings).
"""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from hypothesis import assume, given
from hypothesis import strategies as st
from scipy import stats

from metalog_jax.copula.enums import ConditionMode, CopulaFamily
from tests.property import strategies
from tests.property.copula_helpers import (
    _FIXED_METHODS,
    _FIXED_NUM_ROWS,
    _KS_ALPHA,
    _SAMPLE_SEED,
    FEW,
    _condition,
    _condition_arrays,
    _fit_dataset,
    _interior_uniforms,
    _level_value,
    _rv_params,
    _to_variable_scale,
)
from tests.unit.copula.test_quantile_range import range_ends

# The contract's tolerances (research R12): box volumes, truncation and the
# tower over a partition against the joint cdf, 1e-10 (9e-15, 4e-16 and 8e-15
# measured); additivity, 1e-12 (2e-16 measured); log densities, 1e-8 (3e-14
# measured for the chain rule).
_VOLUME_ATOL = 1e-10
_ADDITIVITY_ATOL = 1e-12
_LOGPDF_ATOL = 1e-8

# The tower over an exact value's level, integrated by Gauss-Legendre: 1e-8 for
# the empirical beta family, whose integrand is a polynomial the rule
# integrates exactly, and 1e-4 for the Student-t family, the contract's
# tolerance on its cdfs (research R12)
_LEVEL_TOWER_ATOL = {CopulaFamily.EMPIRICAL_BETA: 1e-8, CopulaFamily.STUDENT_T: 1e-4}

# cdf(ppf(p)) = p on a free column, the conditional cdfs' 1e-10 accuracy
_ROUND_TRIP_ATOL = 1e-10

_DATASETS = strategies.copula_mix_datasets(num_rows=_FIXED_NUM_ROWS)

# The interval modes, for the empirical beta family's interval conditions
_INTERVAL_MODES = (ConditionMode.FREE, ConditionMode.INTERVAL)


def _fit(dataset, family):
    """Fit the dataset with a Feasible marginal per column.

    Args:
        dataset: A CopulaDataset.
        family: The CopulaFamily.

    Returns:
        MetalogCopula: The fitted model.
    """
    return _fit_dataset(dataset, _FIXED_METHODS, family)


def _probability(scenario):
    """The probability of an empirical beta scenario's interval conditions.

    Args:
        scenario: An empirical beta scenario.

    Returns:
        float: exp(log_interval_probability).
    """
    return float(jnp.exp(scenario.log_interval_probability))


def _box(modes, lower, upper):
    """A scenario's intervals as a box, every other variable on the whole line.

    Args:
        modes: The (d,) ConditionMode values.
        lower: The (d,) lower ends on the variables' scales.
        upper: The (d,) upper ends.

    Returns:
        tuple[np.ndarray, np.ndarray]: The box's (d,) lower and upper corners.
    """
    interval = modes == ConditionMode.INTERVAL.value
    return np.where(interval, lower, -np.inf), np.where(interval, upper, np.inf)


def _box_volumes(model, lower, upper):
    """The joint cdf's volume of each box (lower, upper].

    Args:
        model: A fitted copula.
        lower: (m, d) lower corners; -inf is allowed.
        upper: (m, d) upper corners; +inf is allowed.

    Returns:
        np.ndarray: The (m,) volumes, the alternating sum of the joint cdf over
            each box's vertices.
    """
    dim = lower.shape[1]
    choices = np.array(list(itertools.product((False, True), repeat=dim)))
    vertices = np.where(choices[None], upper[:, None], lower[:, None])
    signs = (-1.0) ** np.sum(~choices, axis=1)
    return np.asarray(model.cdf(jnp.asarray(vertices))) @ signs


def _interval_condition(model, condition):
    """A drawn interval condition's scenario and box.

    Args:
        model: The fitted empirical beta model.
        condition: A strategies.CopulaCondition of FREE and INTERVAL modes.

    Returns:
        tuple: The scenario, and the box's (d,) lower and upper corners.
    """
    modes, lower, upper = _condition_arrays(model, condition)
    scenario = _condition(model, modes, lower, upper)
    return scenario, *_box(modes, lower, upper)


def _points_in_box(model, condition):
    """Fixed points inside the box of a condition, and fixed points anywhere.

    The first half maps the interior uniforms into each interval's levels on
    the copula scale, so they lie inside the box; the second half is the
    interior points themselves, most of them outside it.

    Args:
        model: The fitted copula.
        condition: A strategies.CopulaCondition.

    Returns:
        np.ndarray: (2 m, d) points on the variables' scales.
    """
    u = _interior_uniforms(model.dim)
    low = np.asarray(condition.lower_levels)
    high = np.asarray(condition.upper_levels)
    interval = np.array([mode == ConditionMode.INTERVAL for mode in condition.modes])
    inside = np.where(interval, low + u * (high - low), u)
    return _to_variable_scale(model, np.concatenate([inside, u]))


@st.composite
def _interval_datasets(draw):
    """A tie-free dataset and a condition with at least one INTERVAL.

    The condition mixes FREE and INTERVAL modes, and one drawn variable is
    always an INTERVAL, so no example is rejected for having none.

    Args:
        draw: Hypothesis's draw function.

    Returns:
        tuple: A CopulaDataset and a strategies.CopulaCondition.
    """
    dataset = draw(_DATASETS)
    dim = len(dataset.boundedness)
    condition = draw(strategies.copula_conditions(dim, _INTERVAL_MODES))
    forced = draw(st.integers(0, dim - 1))
    low, high = draw(strategies.copula_condition_levels(ConditionMode.INTERVAL))
    modes = list(condition.modes)
    lower_levels = list(condition.lower_levels)
    upper_levels = list(condition.upper_levels)
    modes[forced] = ConditionMode.INTERVAL
    lower_levels[forced], upper_levels[forced] = low, high
    return dataset, strategies.CopulaCondition(
        modes=tuple(modes),
        lower_levels=tuple(lower_levels),
        upper_levels=tuple(upper_levels),
    )


def _gauss_legendre_unit(num_nodes):
    """Gauss-Legendre nodes and weights on [0, 1].

    Args:
        num_nodes: The number of nodes m; the rule is exact for polynomials of
            degree up to 2m - 1.

    Returns:
        tuple[np.ndarray, np.ndarray]: The (m,) nodes and weights.
    """
    nodes, weights = np.polynomial.legendre.leggauss(num_nodes)
    return (nodes + 1) / 2, weights / 2


def _marginal_cdfs(model, points):
    """Each column of the points through its marginal's cdf.

    Args:
        model: A fitted copula.
        points: (m, d) values on the variables' scales.

    Returns:
        np.ndarray: The (m, d) marginal cdfs.
    """
    return np.column_stack(
        [
            np.asarray(marginal.cdf(jnp.asarray(points[:, j])))
            for j, marginal in enumerate(model.marginals)
        ]
    )


def _exact_values(model, levels):
    """EQUAL values at copula-scale levels, one per variable.

    Args:
        model: The fitted copula.
        levels: (d,) levels from strategies.CONDITION_VALUE_LEVELS.

    Returns:
        np.ndarray: The (d,) values on the variables' scales.
    """
    return np.array(
        [
            _level_value(marginal, level)
            for marginal, level in zip(model.marginals, levels, strict=True)
        ]
    )


class IntervalScenarioTest(parameterized.TestCase):
    """P-S1 to P-S3: interval scenarios against the joint cdf's box volumes."""

    @FEW
    @given(drawn=_interval_datasets())
    def test_interval_probability_is_the_box_volume(self, drawn):
        """P-S1: P(X in the box) is the joint cdf's volume of the box."""
        dataset, condition = drawn
        model = _fit(dataset, CopulaFamily.EMPIRICAL_BETA)
        scenario, lower, upper = _interval_condition(model, condition)
        volume = _box_volumes(model, lower[None], upper[None])[0]
        self.assertAlmostEqual(_probability(scenario), volume, delta=_VOLUME_ATOL)

    @FEW
    @given(drawn=_interval_datasets())
    def test_logpdf_is_truncated_joint_logpdf(self, drawn):
        """P-S2: logpdf - log P inside the box, -inf outside it."""
        dataset, condition = drawn
        model = _fit(dataset, CopulaFamily.EMPIRICAL_BETA)
        scenario, lower, upper = _interval_condition(model, condition)
        points = _points_in_box(model, condition)
        inside = np.all((points > lower) & (points <= upper), axis=1)
        self.assertTrue(np.any(inside))
        actual = np.asarray(scenario.logpdf(jnp.asarray(points)))
        expected = np.asarray(model.logpdf(jnp.asarray(points))) - float(
            scenario.log_interval_probability
        )
        np.testing.assert_allclose(
            actual[inside], expected[inside], rtol=0, atol=_LOGPDF_ATOL
        )
        np.testing.assert_array_equal(actual[~inside], -np.inf)

    @FEW
    @given(drawn=_interval_datasets())
    def test_conditional_cdf_is_a_ratio_of_box_volumes(self, drawn):
        """P-S3: F_k(x | box) = volume(box, X_k <= x) / volume(box).

        Variable k's upper end moves to x, clipped into its interval, so a
        value at or below the interval gives an empty box and 0, and one above
        it gives the whole box and 1.
        """
        dataset, condition = drawn
        model = _fit(dataset, CopulaFamily.EMPIRICAL_BETA)
        scenario, lower, upper = _interval_condition(model, condition)
        points = _points_in_box(model, condition)
        num_points, dim = points.shape
        cut_lower = np.broadcast_to(lower, (num_points, dim, dim)).copy()
        cut_upper = np.broadcast_to(upper, (num_points, dim, dim)).copy()
        for k in range(dim):
            cut_upper[:, k, k] = np.clip(points[:, k], lower[k], upper[k])
        volumes = _box_volumes(
            model, cut_lower.reshape(-1, dim), cut_upper.reshape(-1, dim)
        ).reshape(num_points, dim)
        np.testing.assert_allclose(
            np.asarray(scenario.cdf(jnp.asarray(points))),
            volumes / _probability(scenario),
            rtol=0,
            atol=_VOLUME_ATOL,
        )


class TowerPropertyTest(parameterized.TestCase):
    """P-S4 to P-S6: probabilities add, and conditioning averages back."""

    @FEW
    @given(
        dataset=_DATASETS,
        data=st.data(),
    )
    def test_interval_probabilities_add(self, dataset, data):
        """P-S4: P(a, b] + P(b, c] = P(a, c], alone and given an exact value."""
        model = _fit(dataset, CopulaFamily.EMPIRICAL_BETA)
        dim = model.dim
        variable, other = data.draw(st.permutations(range(dim)), label="order")[:2]
        ends = sorted(
            data.draw(
                st.lists(
                    st.sampled_from(strategies.CONDITION_INTERVAL_LEVELS),
                    min_size=3,
                    max_size=3,
                    unique=True,
                ),
                label="ends",
            )
        )
        value_level = data.draw(
            st.sampled_from(strategies.CONDITION_VALUE_LEVELS), label="value_level"
        )
        marginal = model.marginals[variable]
        values = [_level_value(marginal, level) for level in ends]
        exact = _level_value(model.marginals[other], value_level)
        for given_exact in (False, True):
            modes = np.full(dim, ConditionMode.FREE.value)
            lower = np.zeros(dim)
            upper = np.zeros(dim)
            if given_exact:
                modes[other] = ConditionMode.EQUAL.value
                lower[other] = exact
            modes[variable] = ConditionMode.INTERVAL.value
            probabilities = []
            for low, high in ((0, 1), (1, 2), (0, 2)):
                lower[variable], upper[variable] = values[low], values[high]
                probabilities.append(
                    _probability(_condition(model, modes, lower, upper))
                )
            self.assertAlmostEqual(
                probabilities[0] + probabilities[1],
                probabilities[2],
                delta=_ADDITIVITY_ATOL,
                msg=f"given an exact value: {given_exact}",
            )

    @FEW
    @given(
        dataset=_DATASETS,
        variable=st.integers(0, max(strategies.COPULA_DIMS) - 1),
    )
    def test_partition_into_intervals_averages_to_the_marginal_cdf(
        self, dataset, variable
    ):
        """P-S5: sum over cells of P(cell) F(x | cell) = F(x), every variable.

        The cells split one variable's line at the levels of
        strategies.CONDITION_INTERVAL_LEVELS, from -inf to +inf.
        """
        model = _fit(dataset, CopulaFamily.EMPIRICAL_BETA)
        dim = model.dim
        variable %= dim
        points = _to_variable_scale(model, _interior_uniforms(dim))
        marginal = model.marginals[variable]
        cuts = [
            _level_value(marginal, level)
            for level in strategies.CONDITION_INTERVAL_LEVELS
        ]
        modes = np.full(dim, ConditionMode.FREE.value)
        modes[variable] = ConditionMode.INTERVAL.value
        total = np.zeros_like(points)
        for low, high in itertools.pairwise(cuts):
            lower = np.zeros(dim)
            upper = np.zeros(dim)
            lower[variable], upper[variable] = low, high
            scenario = _condition(model, modes, lower, upper)
            total += _probability(scenario) * np.asarray(
                scenario.cdf(jnp.asarray(points))
            )
        np.testing.assert_allclose(
            total, _marginal_cdfs(model, points), rtol=0, atol=_VOLUME_ATOL
        )

    @FEW
    @given(
        dataset=_DATASETS,
        family=strategies.copula_families(),
        variable=st.integers(0, max(strategies.COPULA_DIMS) - 1),
    )
    def test_exact_value_levels_average_to_the_marginal_cdf(
        self, dataset, family, variable
    ):
        """P-S6: int_0^1 F_j(x | X_k = F_k^-1(w)) dw = F_j(x), for j != k.

        A batch of conditions puts X_k at each node of a Gauss-Legendre rule
        of n // 2 + 1 nodes. Without ties the empirical beta integrand is a
        polynomial of degree n - 1 in w, which the rule integrates exactly;
        the Student-t integrand is smooth.
        """
        model = _fit(dataset, family)
        dim = model.dim
        variable %= dim
        nodes, weights = _gauss_legendre_unit(dataset.data.shape[0] // 2 + 1)
        marginal = model.marginals[variable]
        modes = np.full((nodes.size, dim), ConditionMode.FREE.value)
        modes[:, variable] = ConditionMode.EQUAL.value
        lower = np.zeros((nodes.size, dim))
        lower[:, variable] = np.asarray(marginal.ppf(jnp.asarray(nodes)))
        batched = _condition(model, modes, lower, np.zeros_like(lower))
        points = _to_variable_scale(model, _interior_uniforms(dim))
        cdfs = np.asarray(
            jax.vmap(lambda scenario: scenario.cdf(jnp.asarray(points)))(batched)
        )
        others = [j for j in range(dim) if j != variable]
        np.testing.assert_allclose(
            np.tensordot(weights, cdfs, axes=1)[:, others],
            _marginal_cdfs(model, points)[:, others],
            rtol=0,
            atol=_LEVEL_TOWER_ATOL[family],
        )


class ExactValueScenarioTest(parameterized.TestCase):
    """P-S7: exact values divide the joint density by their own."""

    @FEW
    @given(dataset=_DATASETS, family=strategies.copula_families(), data=st.data())
    def test_exact_values_take_their_log_density_off_the_joint(
        self, dataset, family, data
    ):
        """P-S7: log f(x | x_k) = log f(x) - log f_k(x_k), and likewise for a pair.

        The pair's joint log density is that of the model fitted to the pair's
        columns with their marginals (``strategies.fit_copula_submodel``); at
        dimension 2 the pair is the whole model. The EQUAL columns of the
        points hold the condition's values, which the scenario ignores and the
        joint log density reads.
        """
        model = _fit(dataset, family)
        dim = model.dim
        pair = sorted(data.draw(st.permutations(range(dim)), label="order")[:2])
        levels = data.draw(
            st.lists(
                st.sampled_from(strategies.CONDITION_VALUE_LEVELS),
                min_size=dim,
                max_size=dim,
            ),
            label="levels",
        )
        values = _exact_values(model, levels)
        points = _to_variable_scale(model, _interior_uniforms(dim))
        if dim == len(pair):
            pair_model = model
        else:
            pair_model = strategies.fit_copula_submodel(model, dataset.data, pair)
        if family == CopulaFamily.STUDENT_T:
            # Only an unrepaired correlation has the pair's submatrix
            assume(not bool(model.projected) and not bool(pair_model.projected))
        first = pair[0]
        # A metalog's logpdf takes a probability, the value's cdf
        marginal = model.marginals[first]
        pair_log_density = np.asarray(
            pair_model.logpdf(jnp.asarray(values[pair][None]))
        )[0]
        conditioned_log_densities = {
            (first,): float(marginal.logpdf(marginal.cdf(jnp.asarray(values[first])))),
            tuple(pair): float(pair_log_density),
        }
        for conditioned, log_density in conditioned_log_densities.items():
            columns = list(conditioned)
            modes = np.full(dim, ConditionMode.FREE.value)
            modes[columns] = ConditionMode.EQUAL.value
            lower = np.zeros(dim)
            lower[columns] = values[columns]
            scenario = _condition(model, modes, lower, np.zeros(dim))
            at_values = points.copy()
            at_values[:, columns] = values[columns]
            np.testing.assert_allclose(
                np.asarray(scenario.logpdf(jnp.asarray(at_values))),
                np.asarray(model.logpdf(jnp.asarray(at_values))) - log_density,
                rtol=0,
                atol=_LOGPDF_ATOL,
                err_msg=f"EQUAL on {columns}",
            )


class ScenarioQuantileTest(parameterized.TestCase):
    """P-S8 and P-S9: quantiles and draws against the scenario's own cdf."""

    @FEW
    @given(dataset=_DATASETS, family=strategies.copula_families(), data=st.data())
    def test_cdf_inverts_ppf_and_ppf_does_not_decrease(self, dataset, family, data):
        """P-S8: cdf(ppf(p)) = p on the free columns, ppf non-decreasing in p."""
        model = _fit(dataset, family)
        condition = data.draw(
            strategies.copula_conditions(
                model.dim, strategies.FAMILY_CONDITION_MODES[family]
            ),
            label="condition",
        )
        scenario = _condition(model, *_condition_arrays(model, condition))
        free = [
            j for j, mode in enumerate(condition.modes) if mode != ConditionMode.EQUAL
        ]
        p = np.sort(_interior_uniforms(model.dim), axis=0)
        quantiles = scenario.ppf(jnp.asarray(p))
        np.testing.assert_allclose(
            np.asarray(scenario.cdf(quantiles))[:, free],
            p[:, free],
            rtol=0,
            atol=_ROUND_TRIP_ATOL,
        )
        steps = np.diff(np.asarray(quantiles)[:, free], axis=0)
        np.testing.assert_array_less(-steps, np.finfo(np.float64).tiny)

    @FEW
    @given(dataset=_DATASETS, family=strategies.copula_families(), data=st.data())
    def test_conditional_draws_follow_the_scenario_cdf(self, dataset, family, data):
        """P-S9: each free column of rvs is uniform through the scenario's cdf.

        The per-variable cdf reads only its own variable, so the samples go
        through it whole: column k of the result is F_k(sample_k | the
        conditions), uniform when the draws follow the cdf.
        """
        model = _fit(dataset, family)
        condition = data.draw(
            strategies.copula_conditions(
                model.dim, strategies.FAMILY_CONDITION_MODES[family]
            ),
            label="condition",
        )
        scenario = _condition(model, *_condition_arrays(model, condition))
        samples = scenario.rvs(_rv_params(_SAMPLE_SEED))
        transformed = np.asarray(scenario.cdf(samples))
        for j, mode in enumerate(condition.modes):
            if mode == ConditionMode.EQUAL:
                continue
            pvalue = stats.kstest(transformed[:, j], "uniform").pvalue
            self.assertGreater(pvalue, _KS_ALPHA, msg=f"column {j}")


# P-S10's fixed marginal mixes: the four boundedness types at dimension 4, and
# two pairs that cover them again at dimension 2, so the functions compile
# once per mix, family and term order.
_RANGE_MIXES = (
    strategies.BOUNDEDNESS,
    strategies.BOUNDEDNESS[:2],
    strategies.BOUNDEDNESS[2:],
)
_RANGE_DATASETS = st.sampled_from(_RANGE_MIXES).flatmap(
    lambda mix: strategies.copula_datasets(num_rows=_FIXED_NUM_ROWS, boundedness=mix)
)

# Rows of probabilities per example; one count bounds compilation
_NUM_RANGE_ROWS = 16

# The probabilities FR-016 rules on: outside [0, 1], infinities and NaN
# included, and exactly 0 and 1
_RANGE_PROBABILITIES = st.one_of(
    st.floats(max_value=0.0, exclude_max=True),
    st.floats(min_value=1.0, exclude_min=True),
    st.just(float("nan")),
    st.sampled_from((0.0, 1.0)),
)


def _expected_quantiles(scenario, p):
    """FR-016's quantiles at the (m, d) probabilities p.

    XLA reads a subnormal number as 0 (it flushes subnormals to zero), so to
    the library a subnormal probability, negative or not, is exactly 0.

    Args:
        scenario: The conditioned scenario.
        p: (m, d) probabilities, each outside (0, 1).

    Returns:
        np.ndarray: (m, d): an EQUAL column's value; otherwise the range's
        lower end at 0, its upper end at 1, and NaN elsewhere.
    """
    p = np.where(np.abs(p) < np.finfo(np.float64).tiny, 0.0, p)
    lower, upper = range_ends(scenario)
    expected = np.where(p == 0.0, lower, np.where(p == 1.0, upper, np.nan))
    equal = np.asarray(scenario.modes) == ConditionMode.EQUAL.value
    return np.where(equal, np.asarray(scenario.lower), expected)


class ScenarioQuantileRangeTest(parameterized.TestCase):
    """P-S10: a scenario's quantile outside (0, 1) follows one rule."""

    @FEW
    @given(dataset=_RANGE_DATASETS, family=strategies.copula_families(), data=st.data())
    def test_quantile_outside_the_open_interval_follows_one_rule(
        self, dataset, family, data
    ):
        """NaN outside [0, 1], the range's ends at 0 and 1, EQUAL its value."""
        model = _fit_dataset(dataset, _FIXED_METHODS, family)
        dim = len(dataset.boundedness)
        condition = data.draw(
            strategies.copula_conditions(
                dim, strategies.FAMILY_CONDITION_MODES[family]
            ),
            label="condition",
        )
        scenario = _condition(model, *_condition_arrays(model, condition))
        p = np.array(
            data.draw(
                st.lists(
                    _RANGE_PROBABILITIES,
                    min_size=_NUM_RANGE_ROWS * dim,
                    max_size=_NUM_RANGE_ROWS * dim,
                ),
                label="p",
            )
        ).reshape(_NUM_RANGE_ROWS, dim)
        np.testing.assert_array_equal(
            np.asarray(scenario.ppf(jnp.asarray(p))),
            _expected_quantiles(scenario, p),
        )


if __name__ == "__main__":
    absltest.main()
