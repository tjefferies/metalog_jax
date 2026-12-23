# Copyright: Travis Jefferies 2026
"""Property-based tests: derivatives of the functions FR-008 covers (P-D rows).

Each property differentiates a function in the values it is evaluated at and in
the coefficients of the model, and checks the result against an oracle that
doesn't use the derivative: the density (FR-007), or central differences of the
function itself, or of its first derivatives at second order (SC-006; spec
research R12). For the Student-t joint cdf, a numerical integration, it is the
exact formula of tests/property/student_t_cdf_reference.py instead. The
differences are five-point ones, and those in the values and the coefficients
are extrapolated from research R12's step and its half, accurate enough that the
comparison tests the derivative and not the difference; where their estimated
error says they can't decide a comparison, the example is rejected. A
first-order comparison is made in both modes, forward and reverse, and the two
modes must also agree with each other.

The tolerances, the comparisons, the central differences and a metalog's own
strategies are in tests/property/derivative_checks.py, and a joint model's and a
scenario's in tests/property/joint_derivative_checks.py.

Comparisons are made where SC-006 makes them: at feasible coefficient vectors,
fitted or moved away from a fit (FR-008a), and at values strictly inside the
support with a cumulative probability between 0.001 and 0.999.
"""

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from hypothesis import example, given
from hypothesis import strategies as st

from metalog_jax.base import (
    MetalogBoundedness,
    SPTMetalogParameters,
)
from metalog_jax.copula.enums import CopulaFamily
from metalog_jax.feasibility import TermOrder
from metalog_jax.metalog import fit_spt_metalog
from tests.property.copula_helpers import FEW
from tests.property.derivative_checks import (
    _BOUNDS,
    _COMPILED_FIRST_DERIVATIVES,
    _COMPILED_FIRST_DERIVATIVES_OF_A_BATCH,
    _CONSTANT_AT_EDGES,
    _DENSITY_IDENTITY,
    _DISTANCES,
    _FIRST_DERIVATIVES,
    _FIRST_ORDER,
    _FIRST_ORDER_STEP,
    _LARGE_LOCATION,
    _METALOG_FUNCTIONS,
    _NEAR_THE_BOUNDARY,
    _NEAR_THE_BOUNDARY_Y,
    _NEXT_TO_A_BOUND,
    _NEXT_TO_THE_UPPER_BOUND,
    _NEXT_TO_THE_UPPER_BOUND_Y,
    _NIGHTLY_Y,
    _ON_THE_UPPER_BOUND,
    _ON_THE_UPPER_BOUND_Y,
    _SECOND_ORDER_STEP,
    _SPREAD_ON_THE_LOGIT_SCALE,
    _another_of_its_kind,
    _assert_edge_outcomes,
    _assert_first_derivatives_match,
    _assert_matches,
    _assert_same_in_a_batch,
    _assert_second_derivatives_match,
    _bound_differences,
    _bound_steps,
    _derivative_rules_removed,
    _drop_compiled_programs,
    _edge_values,
    _first_differences,
    _first_order_oracle,
    _interior_values,
    _jacobian_or_refusal,
    _metalog_steps,
    _metalogs,
    _Mode,
    _moved_metalogs,
    _pointwise_derivatives,
    _probabilities,
    _resolved,
    _sample_derivatives,
    _value_derivative,
    _with_bound,
)
from tests.property.joint_derivative_checks import (
    _CDF,
    _DENSITIES,
    _EDGE_PICKS,
    _NEARLY_INDEPENDENT,
    _PER_SHAPE,
    _PER_STUDENT_T_SHAPE,
    _SMALL_JOINT_PROBABILITY,
    _assert_batch_of_models_holds,
    _assert_cdf_second_derivatives_hold,
    _assert_compiled_derivatives_hold,
    _assert_density_second_derivatives_hold,
    _assert_edge_points_hold,
    _assert_first_derivatives_hold,
    _assert_parameter_derivatives_hold,
    _assert_scenario_first_derivatives_hold,
    _assert_student_t_cdf_batch_of_models_holds,
    _assert_student_t_cdf_matches_the_formula,
    _assert_student_t_cdf_second_order_holds,
    _assert_values_hold_without_the_rules,
    _cases,
    _each,
    _JointDerivativeTestCase,
    _shape,
)

# A fixed three-quantile metalog, for the test of P-D8's own tool: its 10th, 50th
# and 90th percentiles
_TRIPLET = (1.0, 1.6, 2.8)
_TRIPLET_PARAMS = SPTMetalogParameters(
    boundedness=MetalogBoundedness.UNBOUNDED,
    alpha=0.1,
    lower_bound=0.0,
    upper_bound=0.0,
)


class MetalogDerivativePropertiesTest(parameterized.TestCase):
    """Derivatives of a metalog's cdf, sf, logsf and density at a value."""

    @classmethod
    def tearDownClass(cls):
        """Drop the class's compiled functions, 2 GB of them, before the next."""
        super().tearDownClass()
        _drop_compiled_programs()

    @given(m=_metalogs(), y=_probabilities())
    def test_derivative_of_cdf_in_the_value_is_the_density(self, m, y):
        """P-D1: d cdf/dx is the density, in both modes (FR-007; SC-006)."""
        x = _interior_values(m, y)
        density = m.d(x)
        for mode in _Mode:
            _assert_matches(
                _value_derivative(m.cdf, x, mode),
                density,
                _DENSITY_IDENTITY,
                f"d cdf/dx in {mode.value} mode against the density",
            )

    @FEW
    @given(m=_moved_metalogs(), y=_probabilities())
    @example(m=_NEXT_TO_A_BOUND, y=_NIGHTLY_Y)
    @example(m=_LARGE_LOCATION, y=_NIGHTLY_Y)
    @example(m=_ON_THE_UPPER_BOUND, y=_ON_THE_UPPER_BOUND_Y)
    def test_first_derivatives_match_differences(self, m, y):
        """P-D2: first derivatives match central differences; the modes agree.

        In the value and in the coefficients, at fits and at coefficients moved
        away from one (FR-007 to FR-009). The differences are extrapolated, and
        an example they can't resolve is rejected (_first_differences).
        """
        x = _interior_values(m, y)
        steps = _metalog_steps(m, x, _FIRST_ORDER_STEP)
        for name, function in _METALOG_FUNCTIONS.items():
            _assert_first_derivatives_match(name, function, m, x, steps)

    @FEW
    @given(m=_moved_metalogs(), y=_probabilities())
    @example(m=_NEAR_THE_BOUNDARY, y=_NEAR_THE_BOUNDARY_Y)
    def test_second_derivatives_match_differences(self, m, y):
        """P-D3: second derivatives, mixed included, match central differences.

        Forward over forward and forward over reverse (FR-009a), evaluated
        without jax.jit. The oracle differences the first derivatives compiled
        with jax.jit, so they are checked first (P-D2), as are the ones
        evaluated without it. An example next to the feasible boundary, where
        the oracle can't resolve a second derivative at research R12's step,
        is rejected (_assert_resolved_match).
        """
        x = _interior_values(m, y)
        first = _metalog_steps(m, x, _FIRST_ORDER_STEP)
        second = _metalog_steps(m, x, _SECOND_ORDER_STEP)
        for name, function in _METALOG_FUNCTIONS.items():
            compiled = {mode: _COMPILED_FIRST_DERIVATIVES[name, mode] for mode in _Mode}
            _assert_first_derivatives_match(name, function, m, x, first)
            _assert_first_derivatives_match(
                f"compiled {name}", function, m, x, first, derivatives=compiled
            )
            for inner in _Mode:
                _assert_second_derivatives_match(
                    name, function, m, x, second, inner=inner, compiled=compiled[inner]
                )

    @FEW
    @given(m=_moved_metalogs(), y=_probabilities())
    @example(m=_SPREAD_ON_THE_LOGIT_SCALE, y=_NIGHTLY_Y)
    def test_compiled_derivatives_are_right_alone_and_in_a_batch(self, m, y):
        """P-D12: derivatives hold under jax.jit, alone as in a batch (FR-008c).

        Compiled first derivatives match central differences. Each value's
        derivative alone is its row of the batch's, and in a batch of two
        models under jax.vmap, each with its own values, each model's
        derivative is the one it has alone: with the same bits for cdf, sf and
        logsf, and within SC-006's tolerance for the density (FR-045; see
        _IDENTICAL_IN_A_BATCH).
        """
        x = _interior_values(m, y)
        steps = _metalog_steps(m, x, _FIRST_ORDER_STEP)
        other = _another_of_its_kind(m)
        x_other = _interior_values(other, y)
        models = jax.tree.map(lambda *leaves: jnp.stack(leaves), m, other)
        values = jnp.stack([x, x_other])
        for name, function in _METALOG_FUNCTIONS.items():
            differences = _first_differences(function, m, x, steps)
            for mode in _Mode:
                compiled = _COMPILED_FIRST_DERIVATIVES[name, mode]
                batch = compiled(m, x)
                what = f"compiled {name}, {mode.value} mode"
                for of, derivative, difference in zip(
                    _FIRST_DERIVATIVES, batch, differences, strict=True
                ):
                    _assert_matches(
                        derivative, difference, _FIRST_ORDER, f"{what}, {of}"
                    )
                for i, value in enumerate(x):
                    alone = compiled(m, value)
                    _assert_same_in_a_batch(name, alone, batch, i, f"{what}, value {i}")
                of_models = _COMPILED_FIRST_DERIVATIVES_OF_A_BATCH[name, mode]
                both = of_models(models, values)
                for i, own in enumerate((batch, compiled(other, x_other))):
                    _assert_same_in_a_batch(name, own, both, i, f"{what}, model {i}")

    @FEW
    @given(m=_metalogs(), y=_probabilities())
    @example(m=_NEXT_TO_THE_UPPER_BOUND, y=_NEXT_TO_THE_UPPER_BOUND_Y)
    def test_bound_derivatives_are_right_or_raise(self, m, y):
        """P-D13: a derivative in a bound is right or raises (FR-010a).

        Each bound the boundedness type uses, each function, both modes: a
        derivative JAX returns matches central differences, so it is never 0
        where they aren't. The differences are extrapolated, and an example
        they can't resolve, such as one with a value a few spacings from a
        bound, is rejected (_resolved).
        """
        x = _interior_values(m, y)
        for field, uses in _BOUNDS:
            if not uses(m.boundedness):
                continue
            bound = jnp.asarray(getattr(m.metalog_params, field), dtype=jnp.float64)
            steps = _bound_steps(m, x, field, _FIRST_ORDER_STEP)
            for name, function in _METALOG_FUNCTIONS.items():

                def in_bound(b, function=function, field=field):
                    return function(_with_bound(m, field, b), x)

                difference = _resolved(
                    _first_order_oracle(_bound_differences, in_bound, bound, steps),
                    _FIRST_ORDER,
                    f"a first derivative in the {field}",
                )
                for mode in _Mode:
                    derivative = _jacobian_or_refusal(in_bound, bound, mode)
                    if derivative is not None:
                        what = f"{name} in its {field}, {mode.value} mode"
                        _assert_matches(derivative, difference, _FIRST_ORDER, what)

    @FEW
    @given(m=_metalogs(), y=_probabilities(), distance=_DISTANCES)
    def test_values_are_those_without_the_derivative_rule(self, m, y, distance):
        """P-D8: values are identical with the derivative rule removed (FR-010).

        Inside the support and at the edge values of FR-008b alike. The
        derivatives of samples in the coefficients, which the rule isn't meant
        to touch, are identical too, in both modes.
        """
        x = jnp.concatenate([_interior_values(m, y), _edge_values(m, distance)])
        expected = {name: f(m, x) for name, f in _METALOG_FUNCTIONS.items()}
        expected_of_samples = _sample_derivatives(m)
        with _derivative_rules_removed() as removed:
            without = {name: f(m, x) for name, f in _METALOG_FUNCTIONS.items()}
            without_of_samples = _sample_derivatives(m)
        self.assertNotEmpty(removed, "no derivative rule was found to remove")
        for name, values in expected.items():
            np.testing.assert_array_equal(values, without[name], err_msg=name)
        for mode, derivative in expected_of_samples.items():
            np.testing.assert_array_equal(
                derivative,
                without_of_samples[mode],
                err_msg=f"samples in the coefficients, {mode.value} mode",
            )

    def test_cdf_has_no_derivative_with_its_rule_removed(self):
        """Removing the rule, as P-D8 does, removes the derivative of cdf.

        The derivative in the value is the density with the rule and exactly 0
        without it, as it was before the rule, so P-D8 compares the library with
        and without its rule and not with itself.
        """
        m = fit_spt_metalog(
            jnp.asarray(_TRIPLET), _TRIPLET_PARAMS, precomputed_quantiles=True
        )
        x = m.ppf(jnp.asarray(0.5))
        with _derivative_rules_removed():
            without = jax.grad(m.cdf)(x)
        self.assertEqual(float(without), 0.0)
        self.assertGreater(float(jax.grad(m.cdf)(x)), 0.0)

    @given(m=_metalogs(), distance=_DISTANCES)
    def test_edge_points_have_their_outcomes(self, m, distance):
        """P-D9: at FR-008b's edge points cdf and sf have the outcomes it gives.

        Outside the support, on a bound and at an infinite value, for an
        unbounded metalog too, their derivatives in the value and in the
        coefficients are 0; at a NaN value they are NaN. The derivatives of
        logsf and of the density there aren't promised, but asking for them
        doesn't raise. Each in both modes, each value alone (FR-008b).
        """
        x = _edge_values(m, distance)
        nan = jnp.isnan(x)
        for name, function in _METALOG_FUNCTIONS.items():
            for mode in _Mode:
                derivatives = _pointwise_derivatives(function, m, x, mode)
                if name not in _CONSTANT_AT_EDGES:
                    continue
                for of, derivative in derivatives.items():
                    _assert_edge_outcomes(
                        derivative, nan, f"{name}, {mode.value} mode, {of}"
                    )


# The shapes of joint model checked here: a few of _JOINT_SHAPES, since a property
# takes up to minutes for one, most of it compiling, whatever its examples. A
# property of joint models and scenarios alike takes the first two, which between
# them have both families, two and four variables, both term orders, a joint model
# and a scenario. One of joint models or of scenarios only takes two with both
# families, dimensions and orders.
_BETA_JOINT = _shape(
    CopulaFamily.EMPIRICAL_BETA, 4, TermOrder.KEELIN_2016, scenario=False
)
_STUDENT_T_SCENARIO = _shape(
    CopulaFamily.STUDENT_T, 2, TermOrder.METALOG_2, scenario=True
)
_BETA_SCENARIO = _shape(
    CopulaFamily.EMPIRICAL_BETA, 2, TermOrder.METALOG_2, scenario=True
)
_STUDENT_T_SCENARIO_OF_FOUR = _shape(
    CopulaFamily.STUDENT_T, 4, TermOrder.KEELIN_2016, scenario=True
)
# Differences check the log density of an empirical beta model of two variables but
# not of four (_differences_miss_log_density), so P-D12 takes one of two for the
# densities
_BETA_JOINT_OF_TWO = _shape(
    CopulaFamily.EMPIRICAL_BETA, 2, TermOrder.KEELIN_2016, scenario=False
)
# The Student-t joint models of two and of four variables, with the term orders of
# the pinned examples
_STUDENT_T_TWO = _shape(
    CopulaFamily.STUDENT_T, 2, TermOrder.KEELIN_2016, scenario=False
)
_STUDENT_T_FOUR = _shape(CopulaFamily.STUDENT_T, 4, TermOrder.METALOG_2, scenario=False)
_STUDENT_T_TWO_METALOG_2 = _shape(
    CopulaFamily.STUDENT_T, 2, TermOrder.METALOG_2, scenario=False
)


def _one_mode_each(beta, student_t):
    """Forward mode of one shape and reverse mode of another, as named parameters.

    For a property checked in one mode at a time.
    """
    return parameterized.named_parameters(
        (f"_{beta}_forward", beta, _Mode.FORWARD),
        (f"_{student_t}_reverse", student_t, _Mode.REVERSE),
    )


class JointDerivativePropertiesTest(_JointDerivativeTestCase):
    """Derivatives of a joint model's and a scenario's functions (FR-008).

    tests/validation/test_joint_derivatives.py checks the same properties for
    every shape and mode, locally.
    """

    @_each((_BETA_JOINT, _STUDENT_T_TWO_METALOG_2))
    @_PER_SHAPE
    @given(data=st.data())
    def test_first_derivatives_match_differences(self, shape, data):
        """P-D4 for a joint model: see _assert_first_derivatives_hold."""
        _assert_first_derivatives_hold(data.draw(_cases(shape)))

    @_PER_STUDENT_T_SHAPE
    @given(case=_cases(_STUDENT_T_TWO))
    @example(case=_SMALL_JOINT_PROBABILITY)
    def test_student_t_cdf_derivatives_match_the_exact_formula_for_two(self, case):
        """P-D5 for two variables: see _assert_student_t_cdf_matches_the_formula."""
        _assert_student_t_cdf_matches_the_formula(case)

    @_PER_STUDENT_T_SHAPE
    @given(case=_cases(_STUDENT_T_FOUR))
    def test_student_t_cdf_derivatives_match_the_exact_formula_for_four(self, case):
        """P-D5 for four variables: see _assert_student_t_cdf_matches_the_formula."""
        _assert_student_t_cdf_matches_the_formula(case)

    @_each((_BETA_SCENARIO, _STUDENT_T_SCENARIO_OF_FOUR))
    @_PER_SHAPE
    @given(data=st.data())
    def test_scenario_first_derivatives_match_differences(self, shape, data):
        """P-D6 for a scenario: see _assert_scenario_first_derivatives_hold."""
        _assert_scenario_first_derivatives_hold(data.draw(_cases(shape)))

    @_one_mode_each(_BETA_JOINT, _STUDENT_T_SCENARIO)
    @_PER_SHAPE
    @given(data=st.data())
    def test_density_second_derivatives_match_differences(self, shape, inner, data):
        """P-D7 for a mode: see _assert_density_second_derivatives_hold."""
        _assert_density_second_derivatives_hold(data.draw(_cases(shape)), (inner,))

    @_each((_BETA_JOINT, _STUDENT_T_SCENARIO))
    @_PER_SHAPE
    @given(data=st.data(), distance=_DISTANCES, picks=_EDGE_PICKS)
    def test_values_are_those_without_the_derivative_rules(
        self, shape, data, distance, picks
    ):
        """P-D8 for a shape: see _assert_values_hold_without_the_rules."""
        case = data.draw(_cases(shape))
        _assert_values_hold_without_the_rules(case, distance, picks)

    @_one_mode_each(_BETA_JOINT, _STUDENT_T_SCENARIO)
    @_PER_SHAPE
    @given(data=st.data(), distance=_DISTANCES, picks=_EDGE_PICKS)
    def test_edge_points_have_their_outcomes(self, shape, mode, data, distance, picks):
        """P-D9 for a shape and mode: see _assert_edge_points_hold."""
        _assert_edge_points_hold(data.draw(_cases(shape)), mode, distance, picks)

    @_one_mode_each(_BETA_JOINT, _STUDENT_T_SCENARIO)
    @_PER_SHAPE
    @given(data=st.data())
    def test_cdf_second_derivatives_match_differences(self, shape, inner, data):
        """P-D10 for a shape and mode: see _assert_cdf_second_derivatives_hold."""
        _assert_cdf_second_derivatives_hold(data.draw(_cases(shape)), inner)

    @_PER_STUDENT_T_SHAPE
    @given(case=_cases(_STUDENT_T_TWO))
    @example(case=_SMALL_JOINT_PROBABILITY)
    @example(case=_NEARLY_INDEPENDENT)
    def test_student_t_cdf_second_derivatives_and_reverse_mode_for_two(self, case):
        """P-D11 for two variables: see _assert_student_t_cdf_second_order_holds."""
        _assert_student_t_cdf_second_order_holds(case)

    @_PER_STUDENT_T_SHAPE
    @given(case=_cases(_STUDENT_T_FOUR))
    def test_student_t_cdf_second_derivatives_and_reverse_mode_for_four(self, case):
        """P-D11 for four variables: see _assert_student_t_cdf_second_order_holds."""
        _assert_student_t_cdf_second_order_holds(case)

    @_one_mode_each(_BETA_JOINT_OF_TWO, _STUDENT_T_SCENARIO)
    @_PER_SHAPE
    @given(data=st.data())
    def test_compiled_density_derivatives_are_right_alone_and_in_a_batch(
        self, shape, mode, data
    ):
        """P-D12 for the densities: see _assert_compiled_derivatives_hold."""
        _assert_compiled_derivatives_hold(data.draw(_cases(shape)), mode, _DENSITIES)

    @_PER_SHAPE
    @given(case=_cases(_BETA_JOINT))
    def test_density_derivatives_of_a_batch_of_models_match_each_alone(self, case):
        """P-D12 for the densities: see _assert_batch_of_models_holds."""
        _assert_batch_of_models_holds(case, _Mode.FORWARD, _DENSITIES)

    @_one_mode_each(_BETA_JOINT, _STUDENT_T_SCENARIO)
    @_PER_SHAPE
    @given(data=st.data())
    def test_compiled_cdf_derivatives_are_right_alone_and_in_a_batch(
        self, shape, mode, data
    ):
        """P-D12 for the cdfs: see _assert_compiled_derivatives_hold."""
        _assert_compiled_derivatives_hold(data.draw(_cases(shape)), mode, _CDF)

    @_one_mode_each(_BETA_JOINT, _STUDENT_T_SCENARIO)
    @_PER_SHAPE
    @given(data=st.data())
    def test_cdf_derivatives_of_a_batch_of_models_match_each_alone(
        self, shape, mode, data
    ):
        """P-D12 for the cdfs: see _assert_batch_of_models_holds."""
        _assert_batch_of_models_holds(data.draw(_cases(shape)), mode, _CDF)

    @_PER_SHAPE
    @given(case=_cases(_STUDENT_T_FOUR))
    def test_compiled_student_t_cdf_derivatives_are_right_alone_and_in_a_batch(
        self, case
    ):
        """P-D12 for the Student-t joint cdf: see _assert_compiled_derivatives_hold."""
        _assert_compiled_derivatives_hold(case, _Mode.FORWARD, ("cdf_with_error",))

    def test_student_t_cdf_derivatives_of_a_batch_of_models_match_each_alone(self):
        """P-D12, one fixed case: see _assert_student_t_cdf_batch_of_models_holds."""
        _assert_student_t_cdf_batch_of_models_holds(_SMALL_JOINT_PROBABILITY, "cdf")

    @_one_mode_each(_BETA_JOINT, _STUDENT_T_SCENARIO)
    @_PER_SHAPE
    @given(data=st.data())
    def test_parameter_derivatives_are_right_or_raise(self, shape, mode, data):
        """P-D13 for a shape and mode: see _assert_parameter_derivatives_hold."""
        _assert_parameter_derivatives_hold(data.draw(_cases(shape)), mode)

    def test_parameter_derivatives_of_the_student_t_cdf_are_right(self):
        """P-D13 for the Student-t joint cdf, one fixed case.

        Outside Hypothesis, a derivative its differences can't resolve is an
        error, not a rejected example: see _assert_parameter_derivatives_hold.
        """
        _assert_parameter_derivatives_hold(
            _NEARLY_INDEPENDENT, _Mode.FORWARD, tuple(_CDF)
        )


if __name__ == "__main__":
    absltest.main()
