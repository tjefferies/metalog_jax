# Copyright: Travis Jefferies 2026
"""Regression tests: derivatives through a joint model and a scenario (D3).

The kernels of a joint model and of a scenario run ``lax.while_loop``s (the
empirical beta copula's row tiles and the special functions' series and
inversions), which reverse-mode differentiation can't run through: ``jax.grad``
of the joint log density, of the empirical beta joint cumulative probability
and of a scenario's per-variable cumulative probability raised JAX's loop
error, where FR-009 asks for a derivative that agrees with forward mode.

Each test runs a fixed model of each family, at dimensions 2 and 4, in both
term orders and the suite's three dependence cases, with marginals of all four
boundedness types, one of them a three-quantile entry. The oracles are central
differences of the functions themselves, with the step and tolerance of SC-006
(spec research R12), and the other mode, to a relative 1e-10.
"""

import functools
import itertools

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from jax.experimental import checkify

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogParameters,
    SPTMetalogParameters,
)
from metalog_jax.copula import empirical_beta
from metalog_jax.copula.enums import ConditionMode, CopulaFamily
from metalog_jax.copula.fit import fit_copula
from metalog_jax.feasibility import TermOrder

# Seven terms, the fewest for which the two term orders span different functions
_NUM_TERMS = 7
_NUM_ROWS = 200
_DATA_SEED = 5
# Each model's first column is a three-quantile entry: its 10th, 50th and 90th
# percentiles
_ALPHA = 0.1
# The boundedness of each column, by dimension: all four types at dimension 4
_MIXES = {
    2: (MetalogBoundedness.BOUNDED, MetalogBoundedness.UNBOUNDED),
    4: tuple(MetalogBoundedness),
}
# The bounds each type's data lie inside (see _to_support); 0 where unused
_BOUNDS = {
    MetalogBoundedness.UNBOUNDED: (0.0, 0.0),
    MetalogBoundedness.STRICTLY_LOWER_BOUND: (0.0, 0.0),
    MetalogBoundedness.STRICTLY_UPPER_BOUND: (0.0, 0.0),
    MetalogBoundedness.BOUNDED: (0.0, 1.0),
}
# Each point's marginal probabilities, one row per point, inside SC-006's
# [0.001, 0.999]; column j of a point is read up to the model's dimension. The
# second point's first value is its marginal's median, at logit 0, where the
# Student-t quantile's derivative rule has a case of its own.
_PROBABILITIES = np.array(
    [[0.2, 0.6, 0.35, 0.8], [0.5, 0.3, 0.7, 0.45], [0.85, 0.75, 0.15, 0.6]]
)
# The marginal probability of the Student-t scenario's exact value
_EXACT_PROBABILITY = 0.4

# SC-006 and research R12: central differences with step 1e-6 (in the values,
# and of the coefficients' size in the coefficients) match a first derivative a
# when |a - f| <= 1e-5 max(|a|, |f|) + 1e-8. The differences are five-point
# ones, whose error is of order step**4.
_STEP = 1e-6
_RELATIVE = 1e-5
_ABSOLUTE = 1e-8
# SC-006's second-order tolerance, against differences of the first derivatives
_SECOND_RELATIVE = 1e-4
_SECOND_ABSOLUTE = 1e-6
# SC-006: forward and reverse mode agree to a relative 1e-10 of the largest entry
_MODES_AGREE = 1e-10
# The start of JAX's error for reverse-mode differentiation through a loop
_REVERSE_THROUGH_A_LOOP = "Reverse-mode differentiation does not work"
# The step in the Student-t degrees of freedom, relative to them: the quantile
# solves for them to rounding, which differences at _STEP would amplify
_DF_STEP = 1e-4


def _correlation(dim, rho):
    """A Gaussian copula correlation: rho everywhere, or on pairs when negative.

    Equicorrelation at -0.6 isn't positive definite at dimension 4, so a
    negative rho goes on the pairs (0, 1) and (2, 3) only.
    """
    if rho >= 0:
        return (1 - rho) * np.eye(dim) + rho * np.ones((dim, dim))
    correlation = np.eye(dim)
    for j in range(0, dim - 1, 2):
        correlation[j, j + 1] = correlation[j + 1, j] = rho
    return correlation


def _to_support(z, boundedness):
    """Normal draws mapped strictly increasingly onto the type's support."""
    if boundedness is MetalogBoundedness.STRICTLY_LOWER_BOUND:
        return np.exp(z)
    if boundedness is MetalogBoundedness.STRICTLY_UPPER_BOUND:
        return -np.exp(-z)
    if boundedness is MetalogBoundedness.BOUNDED:
        return 1 / (1 + np.exp(-z))
    return z


def _entry(column, boundedness, term_order):
    """Column 0's three-quantile entry, or a Feasible fit's for the others."""
    lower, upper = _BOUNDS[boundedness]
    if column == 0:
        return SPTMetalogParameters(
            boundedness=boundedness, alpha=_ALPHA, lower_bound=lower, upper_bound=upper
        )
    return MetalogParameters(
        boundedness=boundedness,
        method=MetalogFitMethod.Feasible,
        lower_bound=lower,
        upper_bound=upper,
        num_terms=_NUM_TERMS,
        term_order=term_order,
    )


@functools.cache
def _model(family, dim, term_order, rho):
    """A model of the family fitted to Gaussian copula data with correlation rho."""
    rng = np.random.default_rng(_DATA_SEED)
    z = rng.multivariate_normal(np.zeros(dim), _correlation(dim, rho), size=_NUM_ROWS)
    mix = _MIXES[dim]
    data = np.column_stack([_to_support(z[:, j], b) for j, b in enumerate(mix)])
    entries = [_entry(j, b, term_order) for j, b in enumerate(mix)]
    return fit_copula(jnp.asarray(data), entries, list(range(dim)), family=family)


# (test name, family, dimension, term order, dependence): each family covers both
# dimensions, both term orders and the three dependence cases
_CASES = [
    (
        f"{family.name.lower()}_{dim}d_{order.name.lower()}_{label}",
        family,
        dim,
        order,
        rho,
    )
    for family in CopulaFamily
    for dim, order, label, rho in (
        (2, TermOrder.KEELIN_2016, "independent", 0.0),
        (4, TermOrder.METALOG_2, "positive", 0.8),
        (4, TermOrder.KEELIN_2016, "negative", -0.6),
    )
]


def _points(model):
    """Values at _PROBABILITIES, each column by its marginal's quantile."""
    return jnp.stack(
        [
            m.ppf(jnp.asarray(_PROBABILITIES[:, j]))
            for j, m in enumerate(model.marginals)
        ],
        axis=-1,
    )


def _condition(model):
    """The scenario's arrays: variable 1 conditioned, the others free.

    The empirical beta family takes an interval, between the 20th and 90th
    percentiles of variable 1; the Student-t family takes an exact value, its
    40th percentile, since it rejects intervals.
    """
    dim = model.dim
    marginal = model.marginals[1]
    modes = np.full(dim, ConditionMode.FREE.value)
    lower = np.zeros(dim)
    upper = np.zeros(dim)
    if model.family is CopulaFamily.EMPIRICAL_BETA:
        modes[1] = ConditionMode.INTERVAL.value
        lower[1] = float(marginal.ppf(jnp.asarray(0.2)))
        upper[1] = float(marginal.ppf(jnp.asarray(0.9)))
    else:
        modes[1] = ConditionMode.EQUAL.value
        lower[1] = float(marginal.ppf(jnp.asarray(_EXACT_PROBABILITY)))
    return jnp.asarray(modes), jnp.asarray(lower), jnp.asarray(upper)


def _with_coefficients(model, coefficients):
    """The model with each marginal's coefficients replaced, in column order."""
    marginals = tuple(
        m.replace(a=a) for m, a in zip(model.marginals, coefficients, strict=True)
    )
    return model.replace(marginals=marginals)


def _coefficients(model):
    """Each marginal's coefficients, as a tuple in column order."""
    return tuple(m.a for m in model.marginals)


def _value_derivatives(function, x, mode):
    """Each point's derivatives in its own values, the values' axis last.

    The points are independent, so moving column j of every point at once
    gives column j of each point's gradient.
    """
    dim = x.shape[-1]
    if mode == "forward":
        derivatives = jax.vmap(
            lambda e: jax.jvp(function, (x,), (jnp.broadcast_to(e, x.shape),))[1]
        )(jnp.eye(dim))
        return jnp.moveaxis(derivatives, 0, -1)
    # The gradient of the sum over points, one per output column
    derivatives = jax.jacrev(lambda v: jnp.sum(function(v), axis=0))(x)
    return jnp.moveaxis(derivatives, -2, 0)


def _central_difference(function, point, shift, step):
    """The five-point central difference of function at point along shift."""
    near = function(point + shift) - function(point - shift)
    far = function(point + 2 * shift) - function(point - 2 * shift)
    return (8 * near - far) / (12 * step)


def _value_differences(function, x):
    """Central differences of function in each column of every point."""
    columns = [
        _central_difference(function, x, jnp.zeros_like(x).at[:, j].set(_STEP), _STEP)
        for j in range(x.shape[-1])
    ]
    return np.stack(columns, axis=-1)


def _coefficient_differences(function, coefficients):
    """Central differences in each marginal's coefficients, one array per marginal.

    A marginal's step is _STEP of its coefficients' size, the largest in
    absolute value: the quantile function rounds on that scale, so a smaller
    step would difference rounding.
    """
    differences = []
    for k, a in enumerate(coefficients):
        step = _STEP * float(jnp.max(jnp.abs(a)))

        def in_marginal(moved, k=k):
            return function((*coefficients[:k], moved, *coefficients[k + 1 :]))

        columns = [
            _central_difference(in_marginal, a, jnp.zeros_like(a).at[i].set(step), step)
            for i in range(a.shape[0])
        ]
        differences.append(np.stack(columns, axis=-1))
    return differences


def _assert_matches_differences(automatic, differences, what):
    """Assert |a - f| <= 1e-5 max(|a|, |f|) + 1e-8 everywhere (SC-006)."""
    automatic, differences = np.asarray(automatic), np.asarray(differences)
    gap = np.abs(automatic - differences)
    bound = _RELATIVE * np.maximum(np.abs(automatic), np.abs(differences)) + _ABSOLUTE
    # Written so that a NaN on either side fails
    if not np.all(gap <= bound):
        raise AssertionError(
            f"{what}: automatic derivatives\n{automatic}\ndon't match central "
            f"differences\n{differences}"
        )


def _assert_modes_agree(forward, reverse, what):
    """Assert forward and reverse agree to _MODES_AGREE of the largest entry."""
    forward, reverse = np.asarray(forward), np.asarray(reverse)
    scale = max(np.max(np.abs(forward)), np.max(np.abs(reverse)))
    if not np.all(np.abs(forward - reverse) <= _MODES_AGREE * scale):
        raise AssertionError(f"{what}:\nforward\n{forward}\nreverse\n{reverse}")


class JointDerivativeTest(parameterized.TestCase):
    """Regression test: first derivatives of a joint model and of a scenario."""

    def _assert_derivatives(self, model, function, x, name):
        """Assert both modes match differences in the values and coefficients.

        Args:
            model: The joint model whose marginal coefficients are moved.
            function: function(model, values) of the points x.
            x: The (P, d) points.
            name: The function's name, for failure messages.
        """
        coefficients = _coefficients(model)

        def in_values(v):
            return function(model, v)

        def in_coefficients(c):
            return function(_with_coefficients(model, c), x)

        expected_in_values = _value_differences(in_values, x)
        expected_in_coefficients = _coefficient_differences(
            in_coefficients, coefficients
        )
        automatic = {}
        for mode, jacobian in (("forward", jax.jacfwd), ("reverse", jax.jacrev)):
            in_v = _value_derivatives(in_values, x, mode)
            in_c = jacobian(in_coefficients)(coefficients)
            _assert_matches_differences(
                in_v, expected_in_values, f"{name}, {mode} mode, in the values"
            )
            for k, (derivative, expected) in enumerate(
                zip(in_c, expected_in_coefficients, strict=True)
            ):
                _assert_matches_differences(
                    derivative,
                    expected,
                    f"{name}, {mode} mode, in marginal {k}'s coefficients",
                )
            automatic[mode] = (in_v, *in_c)
        for forward, reverse in zip(
            automatic["forward"], automatic["reverse"], strict=True
        ):
            _assert_modes_agree(forward, reverse, f"{name}, forward and reverse")

    @parameterized.named_parameters(*_CASES)
    def test_joint_log_density_derivatives_match_differences(
        self, family, dim, term_order, rho
    ):
        """The joint log density's derivatives match differences in both modes.

        Reverse mode raised JAX's loop error (FR-008, FR-009).
        """
        model = _model(family, dim, term_order, rho)
        self._assert_derivatives(
            model, lambda m, v: m.logpdf(v), _points(model), "logpdf"
        )

    @parameterized.named_parameters(
        *[case for case in _CASES if case[1] is CopulaFamily.EMPIRICAL_BETA]
    )
    def test_empirical_beta_cdf_derivatives_match_differences(
        self, family, dim, term_order, rho
    ):
        """The empirical beta joint cdf's derivatives match differences in both modes.

        Reverse mode raised JAX's loop error (FR-008, FR-009).
        """
        model = _model(family, dim, term_order, rho)
        self._assert_derivatives(model, lambda m, v: m.cdf(v), _points(model), "cdf")

    @parameterized.named_parameters(*_CASES)
    def test_scenario_cdf_derivatives_match_differences(
        self, family, dim, term_order, rho
    ):
        """A scenario's per-variable cdf's derivatives match differences in both modes.

        The scenario conditions variable 1 and leaves the others free; its
        derivative in the marginal coefficients conditions the model anew, so
        it includes how the condition moves with them. Only the free columns
        are compared: an exact-value column's cdf is a step at its value. In
        the values, reverse mode raised JAX's loop error; in the coefficients,
        both modes of the empirical beta scenario raised (FR-008, FR-009).
        """
        model = _model(family, dim, term_order, rho)
        condition = _condition(model)
        scenario = model.condition(*condition)
        free = np.asarray(condition[0] != ConditionMode.EQUAL.value)
        p = jnp.asarray(_PROBABILITIES[:, :dim])
        x = scenario.ppf(p)

        def free_cdf(m, v):
            return m.condition(*condition).cdf(v)[:, free]

        # In the values, a column that isn't free is held at its exact value
        def cdf(m, v):
            return free_cdf(m, jnp.where(free, v, x))

        self._assert_derivatives(model, cdf, x, "scenario cdf")


class StudentTJointCdfReverseModeTest(parameterized.TestCase):
    """Regression test: the Student-t joint cdf has no reverse-mode derivative.

    Its reverse pass would keep every stage of the integration: XLA plans 15
    GiB of temporaries for one point at dimension 2 and 44 GiB at dimension 4.
    Once the Student-t quantile and cdf had derivative rules, no loop was left
    to stop JAX from building it, and FR-009 asks for JAX's loop error.
    """

    @parameterized.named_parameters(
        *[case for case in _CASES if case[1] is CopulaFamily.STUDENT_T]
    )
    def test_reverse_mode_raises_the_loop_error(self, family, dim, term_order, rho):
        """Reverse mode of cdf, cdf_with_error and copula_cdf raises (FR-009).

        In the values and in the marginal coefficients; the derivative is only
        built, with jax.eval_shape, as FR-009 asks for the error then.
        """
        model = _model(family, dim, term_order, rho)
        x = _points(model)
        u = jnp.asarray(_PROBABILITIES[:, :dim])
        coefficients = _coefficients(model)
        functions = {
            "cdf": lambda m, v: m.cdf(v),
            "cdf_with_error": lambda m, v: m.cdf_with_error(v)[0],
        }
        for name, function in functions.items():
            derivatives = {
                "in the values": (
                    lambda v, f=function: jnp.sum(f(model, v)),
                    x,
                ),
                "in the coefficients": (
                    lambda c, f=function: jnp.sum(f(_with_coefficients(model, c), x)),
                    coefficients,
                ),
            }
            for of, (scalar, argument) in derivatives.items():
                with self.assertRaisesRegex(
                    ValueError, _REVERSE_THROUGH_A_LOOP, msg=f"{name}, {of}"
                ):
                    jax.eval_shape(jax.grad(scalar), argument)
        with self.assertRaisesRegex(ValueError, _REVERSE_THROUGH_A_LOOP):
            jax.eval_shape(jax.grad(lambda w: jnp.sum(model.copula_cdf(w))), u)


def _copula_parameters(model):
    """The copula's own parameters, as (name, value, step, model of it).

    The Student-t family's degrees of freedom, whose step is _DF_STEP of their
    size, and the correlation of its first two variables; the empirical beta
    family's rank of the first row in the first column, which its kernels
    read only through the lattice, so no difference resolves it.
    """
    if model.family is CopulaFamily.STUDENT_T:

        def with_correlation(rho):
            correlation = model.correlation.at[0, 1].set(rho).at[1, 0].set(rho)
            return model.replace(
                correlation=correlation, cholesky=jnp.linalg.cholesky(correlation)
            )

        return [
            ("df", model.df, _DF_STEP * model.df, lambda df: model.replace(df=df)),
            ("correlation", model.correlation[0, 1], _STEP, with_correlation),
        ]

    def with_rank(rank):
        ranks = model.ranks.at[0, 0].set(rank)
        norm = empirical_beta._log_beta_norm(ranks, model.mask, model.num_rows)
        return model.replace(ranks=ranks, log_beta_norm=norm)

    return [("rank", model.ranks[0, 0], None, with_rank)]


class CopulaParameterDerivativeTest(parameterized.TestCase):
    """Regression test: derivatives in the copula's own parameters (FR-010a).

    Forward mode gives them, and reverse mode raises JAX's loop error. Reverse
    mode gave a number for the Student-t log densities' derivative in the
    correlation. The empirical beta joint cdf reads the ranks only as lattice
    indices, so its derivative in a rank is 0 in both modes, as are the
    differences: JAX finds no tangent to transpose there.
    """

    @parameterized.named_parameters(
        *[case for case in _CASES if case[2] == min(_MIXES)]
    )
    def test_forward_mode_is_right_and_reverse_mode_raises(
        self, family, dim, term_order, rho
    ):
        """The joint and scenario log densities, and the scenario's free cdf."""
        model = _model(family, dim, term_order, rho)
        x = _points(model)
        condition = _condition(model)
        free = jnp.asarray(condition[0] != ConditionMode.EQUAL.value)

        functions = {
            "logpdf": lambda m: m.logpdf(x),
            "scenario logpdf": lambda m: m.condition(*condition).logpdf(x),
            "scenario cdf": lambda m: jnp.where(
                free, m.condition(*condition).cdf(x), 0.0
            ),
        }
        if family is CopulaFamily.EMPIRICAL_BETA:
            _, rank, _, with_rank = _copula_parameters(model)[0]
            in_rank = jax.jacrev(lambda r: with_rank(r).cdf(x))(rank)
            np.testing.assert_array_equal(in_rank, np.zeros(x.shape[0]))
        for parameter, value, step, with_parameter in _copula_parameters(model):
            for name, function in functions.items():
                what = f"{name} in the {parameter}"

                def in_parameter(p, function=function, with_parameter=with_parameter):
                    return function(with_parameter(p))

                if step is not None:
                    _, forward = jax.jvp(
                        in_parameter, (value,), (jnp.ones_like(value),)
                    )
                    difference = _central_difference(in_parameter, value, step, step)
                    _assert_matches_differences(forward, difference, what)
                with self.assertRaisesRegex(
                    ValueError, _REVERSE_THROUGH_A_LOOP, msg=what
                ):
                    jax.eval_shape(jax.jacrev(in_parameter), value)

    @parameterized.named_parameters(
        *[case for case in _CASES if case[2] == min(_MIXES)]
    )
    def test_condition_derivatives_are_right_in_both_modes(
        self, family, dim, term_order, rho
    ):
        """A scenario's derivatives in its condition values match differences.

        Each finite end of an interval and each exact value, with a step of
        _STEP over its marginal's density there (FR-010a).
        """
        model = _model(family, dim, term_order, rho)
        x = _points(model)
        condition = _condition(model)
        free = jnp.asarray(condition[0] != ConditionMode.EQUAL.value)
        functions = {
            "scenario logpdf": lambda s: s.logpdf(x),
            "scenario cdf": lambda s: jnp.where(free, s.cdf(x), 0.0),
        }
        mode = int(condition[0][1])
        ends = (1, 2) if mode == ConditionMode.INTERVAL.value else (1,)
        for index in ends:
            value = condition[index][1]
            step = _STEP / float(model.marginals[1].d(value))
            for name, function in functions.items():

                def in_end(v, function=function, index=index):
                    moved = list(condition)
                    moved[index] = moved[index].at[1].set(v)
                    return function(model.condition(*moved))

                difference = _central_difference(in_end, value, step, step)
                for mode_name, derivative in (
                    ("forward", jax.jvp(in_end, (value,), (jnp.ones_like(value),))[1]),
                    ("reverse", jax.jacrev(in_end)(value)),
                ):
                    _assert_matches_differences(
                        derivative,
                        difference,
                        f"{name} in condition array {index}, {mode_name} mode",
                    )


# A small empirical beta model for the derivatives of its scenarios: enough rows
# for ranks on both of the lattice's sides, and two-term marginals
_SMALL_ROWS = 12
_SMALL_POINT = jnp.array([[0.2, -0.3]])


@functools.cache
def _small_model(seed, family=CopulaFamily.EMPIRICAL_BETA):
    """A two-variable model of the family, fitted to _SMALL_ROWS rows."""
    rng = np.random.default_rng(seed)
    z = rng.multivariate_normal(np.zeros(2), _correlation(2, 0.5), size=_SMALL_ROWS)
    entry = MetalogParameters(
        boundedness=MetalogBoundedness.UNBOUNDED,
        method=MetalogFitMethod.OLS,
        lower_bound=0.0,
        upper_bound=0.0,
        num_terms=2,
    )
    return fit_copula(jnp.asarray(z), [entry] * 2, [0, 1], family=family)


def _scenario_in_coefficients(name, condition, x):
    """An evaluator of a scenario, as a function of (model, coefficients).

    The model is conditioned inside the function, so the conditions' logits
    move with the coefficients, a (2, 2) array with a row for each marginal.
    """

    def function(model, coefficients):
        moved = _with_coefficients(model, tuple(coefficients))
        return getattr(moved.condition(*condition), name)(x)

    return function


class BatchedScenarioDerivativeTest(parameterized.TestCase):
    """Regression tests: batched tangents through the lattice's shared ends.

    The ends of the lattice's half-integer chain have a batching rule of their
    own, whose derivative gave results with the batch axis twice when a row
    count was batched, so these derivatives of an empirical beta scenario
    raised a shape error.
    """

    _INTERVAL = (
        jnp.array([ConditionMode.INTERVAL, ConditionMode.FREE]),
        jnp.array([-0.6, -jnp.inf]),
        jnp.array([0.9, jnp.inf]),
    )

    @parameterized.named_parameters(
        ("forward", jax.jacfwd),
        ("reverse", jax.jacrev),
    )
    def test_cdf_derivatives_of_a_batch_of_models_match_each_alone(self, jacobian):
        """Under jax.vmap over models, each model's derivatives are its own."""
        models = [_small_model(seed) for seed in (0, 1)]
        coefficients = [jnp.stack(_coefficients(m)) for m in models]
        cdf = _scenario_in_coefficients("cdf", self._INTERVAL, _SMALL_POINT)
        derivative = checkify.checkify(jax.jit(jacobian(cdf, argnums=1)))
        batch = jax.tree.map(lambda *leaves: jnp.stack(leaves), *models)

        _, batched = jax.vmap(derivative)(batch, jnp.stack(coefficients))

        for own, model, a in zip(batched, models, coefficients, strict=True):
            np.testing.assert_allclose(
                own, derivative(model, a)[1], rtol=_RELATIVE, atol=_ABSOLUTE
            )


class IntervalSecondDerivativeTest(parameterized.TestCase):
    """Regression test: second derivatives of an interval scenario (FR-009a).

    The interval masses' log tails had their derivative rule inside a loop over
    the variables. Forward over reverse, JAX before 0.12.0 dropped a rule inside a
    loop and differentiated the running log sums, whose derivative is NaN, so
    the second derivatives that jax.hessian gives were NaN.
    """

    @parameterized.named_parameters(
        ("equal_two_sided", (ConditionMode.INTERVAL, ConditionMode.EQUAL), -0.6, 0.9),
        ("equal_below", (ConditionMode.INTERVAL, ConditionMode.EQUAL), -jnp.inf, 0.9),
        ("equal_above", (ConditionMode.INTERVAL, ConditionMode.EQUAL), -0.6, jnp.inf),
        ("free_two_sided", (ConditionMode.INTERVAL, ConditionMode.FREE), -0.6, 0.9),
    )
    def test_hessian_matches_forward_over_forward(self, modes, lower, upper):
        """Forward over reverse equals forward over forward, which differences check.

        Args:
            modes: The two variables' modes, the first ``INTERVAL``.
            lower: The interval's lower end.
            upper: The interval's upper end.
        """
        model = _small_model(0)
        coefficients = jnp.stack(_coefficients(model))
        exact = _SMALL_POINT[0, 1]
        condition = (
            jnp.array(modes),
            jnp.array([lower, exact]),
            jnp.array([upper, exact]),
        )
        for name in ("logpdf", "pdf"):
            function = functools.partial(
                _scenario_in_coefficients(name, condition, _SMALL_POINT), model
            )

            hessian = jax.hessian(function)(coefficients)

            forward = jax.jacfwd(jax.jacfwd(function))(coefficients)
            np.testing.assert_allclose(
                hessian, forward, rtol=_MODES_AGREE, atol=_ABSOLUTE, err_msg=name
            )
            slope = jax.jacfwd(function)
            for i, j in np.ndindex(coefficients.shape):
                shift = jnp.zeros_like(coefficients).at[i, j].set(_STEP)
                difference = _central_difference(slope, coefficients, shift, _STEP)
                np.testing.assert_allclose(
                    forward[..., i, j],
                    difference,
                    rtol=_SECOND_RELATIVE,
                    atol=_SECOND_ABSOLUTE,
                    err_msg=name,
                )


def _exact_first(values):
    """Conditions with the first variable exact at each value, the second free."""
    held = jnp.stack([values, jnp.zeros_like(values)], axis=-1)
    modes = jnp.array([ConditionMode.EQUAL, ConditionMode.FREE])
    return jnp.broadcast_to(modes, held.shape), held, held


_MODES = (jax.jacfwd, jax.jacrev)


class VmappedModelDerivativeTest(parameterized.TestCase):
    """Regression test: derivatives of an evaluator mapped over models.

    ``jax.vmap`` of a derivative worked, but the derivative of a ``jax.vmap``
    raised a shape error in the coefficients (FR-008c): in two functions with a
    derivative rule the rule's results had the batch axis and the function's
    didn't.
    """

    # Every combination but the Student-t joint cdf in reverse mode, which raises
    @parameterized.parameters(
        case
        for case in itertools.product(
            CopulaFamily, ("joint", "scenario"), ("logpdf", "cdf"), _MODES
        )
        if case != (CopulaFamily.STUDENT_T, "joint", "cdf", jax.jacrev)
    )
    def test_derivatives_match_each_model_alone(self, family, kind, name, jacobian):
        """Each model's derivatives in its coefficients are its own.

        Args:
            family: The copula family.
            kind: Whether the function is the joint model's or a scenario's.
            name: The function.
            jacobian: The mode of differentiation.
        """
        model = _small_model(0, family)
        scenario = model.condition(*_exact_first(jnp.array(0.2)))

        def evaluate(own, x):
            moved = _with_coefficients(model, tuple(own))
            if kind == "scenario":
                moved = scenario.replace(parent=moved)
            return getattr(moved, name)(x[None])[0]

        own = jnp.stack(_coefficients(model))
        coefficients = jnp.stack([own, 1.1 * own])
        points = jnp.array([[0.2, -0.3], [-0.5, 0.4]])

        batch = jacobian(jax.vmap(evaluate))(coefficients, points)

        for k, (a, x) in enumerate(zip(coefficients, points, strict=True)):
            np.testing.assert_allclose(
                batch[k, ..., k, :, :],
                jacobian(evaluate)(a, x),
                rtol=_RELATIVE,
                atol=_ABSOLUTE,
            )
            np.testing.assert_array_equal(batch[k, ..., 1 - k, :, :], 0.0)


class ConditionBatchDerivativeTest(parameterized.TestCase):
    """Regression test: derivatives through a traced batch of conditions.

    Inside a transform a batch of conditions is checked where each one runs, so
    a derivative through it is a derivative of a function checkify has
    transformed. JAX gave the check after the marginals' cdf a wrong error
    value there, and every such derivative raised a TypeError or a ValueError
    (FR-008).
    """

    _VALUES = jnp.array([0.2, -0.4])
    _POINTS = jnp.array([[0.0, 0.3], [0.0, -0.5]])

    @parameterized.product(
        family=tuple(CopulaFamily),
        name=("logpdf", "cdf"),
        jacobian=_MODES,
    )
    def test_derivatives_match_each_condition_alone(self, family, name, jacobian):
        """In the coefficients and in the exact values, each row is its own.

        Args:
            family: The copula family.
            name: The scenario's function.
            jacobian: The mode of differentiation.
        """
        model = _small_model(0, family)
        coefficients = jnp.stack(_coefficients(model))

        def condition(own, values):
            moved = _with_coefficients(model, tuple(own))
            return moved.condition(*_exact_first(values))

        def evaluate(scenario_and_point):
            scenario, point = scenario_and_point
            return getattr(scenario, name)(point[None])[0]

        def batch(own, values):
            return jax.lax.map(evaluate, (condition(own, values), self._POINTS))

        def each_alone(own, values):
            pairs = zip(values, self._POINTS, strict=True)
            return jnp.stack([evaluate((condition(own, v), x)) for v, x in pairs])

        def derivatives(function):
            compiled = jax.jit(jacobian(function, argnums=(0, 1)))
            return checkify.checkify(compiled)(coefficients, self._VALUES)[1]

        for own, alone in zip(derivatives(batch), derivatives(each_alone), strict=True):
            np.testing.assert_allclose(own, alone, rtol=_RELATIVE, atol=_ABSOLUTE)


# One point more than a tile of the log density, and than one of the joint cdf
_DENSITY_POINTS = 257
_CDF_POINTS = 65

_FREE_AFTER_EXACT = (
    jnp.array([ConditionMode.EQUAL, ConditionMode.FREE]),
    jnp.array([0.2, 0.0]),
    jnp.array([0.2, 0.0]),
)
_FREE_AFTER_INTERVAL = (
    jnp.array([ConditionMode.INTERVAL, ConditionMode.FREE]),
    jnp.array([-0.6, 0.0]),
    jnp.array([0.9, 0.0]),
)

# (label, family, the scenario's conditions or None for the joint model)
_LOOP_MODELS = [
    ("empirical_beta_joint", CopulaFamily.EMPIRICAL_BETA, None),
    ("student_t_joint", CopulaFamily.STUDENT_T, None),
    ("empirical_beta_exact", CopulaFamily.EMPIRICAL_BETA, _FREE_AFTER_EXACT),
    ("empirical_beta_interval", CopulaFamily.EMPIRICAL_BETA, _FREE_AFTER_INTERVAL),
    ("student_t_exact", CopulaFamily.STUDENT_T, _FREE_AFTER_EXACT),
]
_JOINT, _STUDENT_T_JOINT, _EXACT, _, _STUDENT_T_EXACT = _LOOP_MODELS
# (test name, family, conditions, function, a point more than its tile holds).
# The cdfs compile slowly, so each kernel's is here once, in one of the lists.
_TILE_CASES = [
    (f"{label}_{name}", family, condition, name, points)
    for name, points, models in (
        ("logpdf", _DENSITY_POINTS, _LOOP_MODELS),
        ("cdf", _CDF_POINTS, (_JOINT,)),
        ("cdf", _DENSITY_POINTS, (_EXACT,)),
    )
    for label, family, condition in models
]
# (test name, family, conditions, function). pdf is the exponential of logpdf,
# which reads logpdf's value again in its second derivative.
_CALLER_CASES = [
    (f"{label}_{name}", family, condition, name)
    for name, models in (("pdf", _LOOP_MODELS), ("cdf", (_JOINT, _STUDENT_T_EXACT)))
    for label, family, condition in models
]


class SecondDerivativeInALoopTest(parameterized.TestCase):
    """Regression test: second derivatives where a derivative rule is in a loop.

    More points than a tile run through a loop over the tiles, and a caller's
    lax.map is a loop too. Forward over reverse, JAX before 0.12.0 dropped the
    derivative rules called there and differentiated the functions themselves, so
    jax.hessian of a joint log density was 0 at 257 points and right at 256
    (FR-009a).
    """

    def _assert_second_derivatives_are_right(self, function, coefficients):
        """Check forward over reverse against forward over forward and differences.

        The mixed derivatives, in the first marginal's coefficients and then in
        the second's, are checked apart: there the first derivative holds the
        second marginal still, so what moves next is outside every rule.

        Args:
            function: A scalar function of a (2, 2) array of coefficients.
            coefficients: Where to differentiate it.
        """

        def compiled(derivative):
            # A model's checks inside a loop need checkify to functionalize them
            checked = checkify.checkify(jax.jit(derivative))
            return lambda *own: checked(*own)[1]

        slope = compiled(jax.jacfwd(function))
        forward = compiled(jax.jacfwd(jax.jacfwd(function)))(coefficients)

        def split(first, second):
            return function(jnp.stack([first, second]))

        hessian = compiled(jax.hessian(function))(coefficients)
        mixed = compiled(jax.jacfwd(jax.jacrev(split), argnums=1))(*coefficients)

        agrees = {"rtol": _MODES_AGREE, "atol": _ABSOLUTE}
        np.testing.assert_allclose(hessian, forward, **agrees)
        np.testing.assert_allclose(mixed, forward[0, :, 1, :], **agrees)
        for i, j in np.ndindex(coefficients.shape):
            shift = jnp.zeros_like(coefficients).at[i, j].set(_STEP)
            np.testing.assert_allclose(
                forward[..., i, j],
                _central_difference(slope, coefficients, shift, _STEP),
                rtol=_SECOND_RELATIVE,
                atol=_SECOND_ABSOLUTE,
            )

    def _evaluator(self, family, condition, name):
        """The function of (coefficients, points) a case names, at a small model."""
        model = _small_model(0, family)

        def evaluate(coefficients, x):
            moved = _with_coefficients(model, tuple(coefficients))
            if condition is not None:
                moved = moved.condition(*condition)
            return getattr(moved, name)(x)

        return evaluate, jnp.stack(_coefficients(model))

    @parameterized.named_parameters(*_TILE_CASES)
    def test_past_one_tile(self, family, condition, name, points):
        """The second derivatives of one point more than a tile are right."""
        evaluate, coefficients = self._evaluator(family, condition, name)
        x = jnp.asarray(np.random.default_rng(1).normal(size=(points, 2)) * 0.5)

        def total(own):
            return jnp.sum(evaluate(own, x)) / points

        self._assert_second_derivatives_are_right(total, coefficients)

    @parameterized.named_parameters(*_CALLER_CASES)
    def test_inside_a_callers_loop(self, family, condition, name):
        """The second derivatives inside a caller's lax.map are right."""
        evaluate, coefficients = self._evaluator(family, condition, name)
        x = jnp.array([[0.2, -0.3], [-0.5, 0.4]])

        def total(own):
            rows = jax.lax.map(lambda point: evaluate(own, point[None]), x)
            return jnp.sum(rows)

        self._assert_second_derivatives_are_right(total, coefficients)

    def test_student_t_joint_cdf_past_one_tile(self):
        """Its second derivative, which has forward mode only, matches differences."""
        family, condition = _STUDENT_T_JOINT[1:]
        evaluate, coefficients = self._evaluator(family, condition, "cdf")
        points = np.random.default_rng(1).normal(size=(_CDF_POINTS, 2)) * 0.5
        x = jnp.asarray(points)
        direction = jnp.array([[1.0, 0.3], [-0.5, 0.7]])

        def along(function):
            return lambda own: jax.jvp(function, (own,), (direction,))[1]

        slope = along(lambda own: jnp.sum(evaluate(own, x)) / _CDF_POINTS)
        checked = checkify.checkify(jax.jit(slope))

        _, second = checkify.checkify(jax.jit(along(slope)))(coefficients)

        difference = _central_difference(
            lambda own: checked(own)[1], coefficients, _DF_STEP * direction, _DF_STEP
        )
        np.testing.assert_allclose(second, difference, rtol=1e-2, atol=1e-4)


def _modes_of(model, name):
    """The modes FR-009 supports: forward only for the Student-t joint cdf."""
    if name == "cdf" and model.family is CopulaFamily.STUDENT_T:
        return ("forward",)
    return ("forward", "reverse")


def _point_derivatives(function, model, point, mode):
    """The derivatives of function(model, point[None])[0] at one point.

    Returns:
        tuple: (*out, d) in the values, then (*out, K) for each marginal.
    """
    jacobian = jax.jacfwd if mode == "forward" else jax.jacrev
    in_values = jacobian(lambda v: function(model, v[None])[0])(point)
    in_coefficients = jacobian(
        lambda c: function(_with_coefficients(model, c), point[None])[0]
    )(_coefficients(model))
    return (in_values, *in_coefficients)


class EdgeDerivativeTest(parameterized.TestCase):
    """Regression test: FR-008b's outcomes at a joint model's edge points.

    The empirical beta joint cdf's reverse mode gave 0, not NaN, in a value
    beside a NaN one, and in its marginal's coefficients; a scenario's cdf
    gave 0 in both modes at a NaN free value, and the Student-t scenario's
    reverse mode gave NaN in an exact value that was NaN. The Student-t joint
    cdf gave NaN at any value off its marginal's support, from a zero tangent
    of the correlation times an infinite integration limit.
    """

    @parameterized.named_parameters(
        *[case for case in _CASES if case[2] == min(_MIXES)]
    )
    def test_joint_cdf_outcomes(self, family, dim, term_order, rho):
        """0 at an edge value of a coordinate, NaN everywhere beside a NaN."""
        model = _model(family, dim, term_order, rho)
        base = _points(model)[0]

        def cdf(m, v):
            return m.cdf(v)

        # Column 0 is bounded on [0, 1]: below it, on its bounds, above it
        for value in (-0.5, 0.0, 1.0, 1.5, -jnp.inf, jnp.inf):
            point = base.at[0].set(value)
            for mode in _modes_of(model, "cdf"):
                in_values, first, _ = _point_derivatives(cdf, model, point, mode)
                np.testing.assert_array_equal(
                    np.concatenate([in_values[:1], first]),
                    0.0,
                    err_msg=f"{mode} mode at {value}",
                )
        point = base.at[0].set(-0.5).at[1].set(jnp.nan)
        for mode in _modes_of(model, "cdf"):
            derivatives = _point_derivatives(cdf, model, point, mode)
            flat = np.concatenate([np.ravel(d) for d in derivatives])
            self.assertTrue(np.all(np.isnan(flat)), msg=f"{mode} mode: {flat}")

    @parameterized.named_parameters(
        *[case for case in _CASES if case[2] == min(_MIXES)]
    )
    def test_scenario_outcomes(self, family, dim, term_order, rho):
        """NaN at a NaN free value; 0 in an exact value, NaN or not."""
        model = _model(family, dim, term_order, rho)
        condition = _condition(model)
        scenario = model.condition(*condition)
        base = _points(model)[0]

        def cdf(m, v):
            return m.condition(*condition).cdf(v)

        def logpdf(m, v):
            return m.condition(*condition).logpdf(v)

        # Variable 0 is free
        point = base.at[0].set(jnp.nan)
        for mode in ("forward", "reverse"):
            in_values, *in_coefficients = _point_derivatives(cdf, model, point, mode)
            flat = np.concatenate(
                [np.ravel(in_values[0, 0]), *(np.ravel(c[0]) for c in in_coefficients)]
            )
            self.assertTrue(np.all(np.isnan(flat)), msg=f"cdf, {mode} mode: {flat}")
        if scenario.modes[1] != ConditionMode.EQUAL.value:
            return
        point = base.at[1].set(jnp.nan)
        for name, function in (("cdf", cdf), ("logpdf", logpdf)):
            for mode in ("forward", "reverse"):
                in_values = _point_derivatives(function, model, point, mode)[0]
                np.testing.assert_array_equal(
                    np.asarray(in_values)[..., 1], 0.0, err_msg=f"{name}, {mode} mode"
                )


if __name__ == "__main__":
    absltest.main()
