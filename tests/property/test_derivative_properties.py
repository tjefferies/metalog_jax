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
from jax.experimental import checkify

from metalog_jax.base import (
    MetalogBoundedness,
    SPTMetalogParameters,
)
from metalog_jax.metalog import fit_spt_metalog
from tests.property.copula_helpers import FEW
from tests.property.derivative_checks import (
    _BOUNDS,
    _COMPILED_FIRST_DERIVATIVES,
    _COMPILED_FIRST_DERIVATIVES_OF_A_BATCH,
    _CONSTANT_AT_EDGES,
    _COPULA_PACKAGE,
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
    _compiled,
    _derivative_rules_removed,
    _drop_compiled_programs,
    _edge_values,
    _first_differences,
    _first_order_oracle,
    _interior_values,
    _jacobian,
    _jacobian_or_refusal,
    _library_modules,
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
    _FIRST_HALF,
    _FOUR_VARIABLES,
    _JOINT,
    _JOINT_COMPILED_FUNCTIONS,
    _NEARLY_INDEPENDENT,
    _PER_SHAPE,
    _PER_STUDENT_T_SHAPE,
    _REVERSE_THROUGH_A_LOOP,
    _SCENARIOS,
    _SECOND_HALF,
    _SMALL_JOINT_PROBABILITY,
    _STUDENT_T_CDFS,
    _STUDENT_T_FIRST_ORDER,
    _STUDENT_T_FOUR,
    _STUDENT_T_PARAMETER,
    _STUDENT_T_TWO,
    _WITH_REVERSE_CDF,
    _all_functions,
    _another_joint_model,
    _assert_batch_of_models_holds,
    _assert_cdf_edge_outcomes,
    _assert_compiled_derivatives_hold,
    _assert_exact_columns_unread,
    _assert_joint_first_derivatives_match,
    _assert_joint_second_derivatives_match,
    _assert_log_density_slopes_match,
    _assert_other_free_values_unread,
    _assert_student_t_cdf_matches_the_formula,
    _assert_student_t_cdf_second_derivatives_match_the_formula,
    _batch_of_two_models,
    _bound_parameters,
    _cases,
    _cdf_modes,
    _coefficients,
    _compiled_functions_of,
    _condition_parameters,
    _copula_parameters,
    _derivatives_by_marginal,
    _each,
    _each_with_modes,
    _edge_points,
    _free_results,
    _in_joint_values,
    _in_marginal_coefficients,
    _is_beta_scenario,
    _is_student_t_joint,
    _joint_first_order_functions,
    _joint_sample_derivatives,
    _joint_value_derivative,
    _make_room_for_cdf,
    _pointwise_joint_derivatives,
    _scalar_derivative_or_refusal,
    _scalar_differences,
    _subject,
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


class JointDerivativePropertiesTest(parameterized.TestCase):
    """Derivatives of a joint model's and a scenario's functions (FR-008).

    Each property runs once per _JointShape it applies to, as a test of its
    own, and JAX's compiled functions are dropped after each test. JAX keeps
    them for the life of the process: properties that drew the shape with each
    example held several shapes' at once, and grew a process past 20 GB over
    the class. A test here peaks at about 3 GB, alone in its process.
    """

    def tearDown(self):
        """Drop the functions this test compiled: no other test has its shape."""
        super().tearDown()
        _drop_compiled_programs()

    @_each(_JOINT)
    @_PER_SHAPE
    @given(data=st.data())
    def test_first_derivatives_match_differences(self, shape, data):
        """P-D4: first derivatives match central differences; the modes agree.

        The log density and density of either family, and the empirical beta
        joint cdf, in the values and in every marginal's coefficients, in
        forward and in reverse mode, which agree to a relative 1e-10 (FR-008,
        FR-009). The differences are extrapolated, and an example they can't
        resolve is rejected. A log density they rarely resolve is
        checked against its density's derivatives instead.
        """
        case = data.draw(_cases(shape))
        functions = _joint_first_order_functions(case)
        for name, function in functions.items():
            _assert_joint_first_derivatives_match(name, function, case)
        if "logpdf" not in functions:
            _assert_log_density_slopes_match(case)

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

    @_each(_FIRST_HALF)
    @_PER_SHAPE
    @given(data=st.data())
    def test_density_second_derivatives_match_differences(self, shape, data):
        """P-D7: the densities' second derivatives match central differences.

        The log density and density of a joint model or of a scenario, twice
        in the values, in the coefficients and mixed, as forward over forward
        and as forward over reverse (FR-009a). An example whose oracle can't
        resolve a second derivative is rejected.
        """
        case = data.draw(_cases(shape))
        for name, function in _DENSITIES.items():
            for inner in _Mode:
                _assert_joint_second_derivatives_match(
                    name, function, case, inner=inner
                )

    @_each(_SCENARIOS)
    @_PER_SHAPE
    @given(data=st.data())
    def test_scenario_first_derivatives_match_differences(self, shape, data):
        """P-D6: a scenario's first derivatives match differences; the modes agree.

        Its log density, density and per-variable cdf, in the free variables'
        values and in every marginal's coefficients, with the scenario
        conditioned anew as they move, in forward and in reverse mode, which
        agree to a relative 1e-10 (FR-008, FR-009). With one free variable,
        the derivative of its cdf in its value is the scenario's density, to
        SC-006's first-order tolerance, in both modes (FR-032).
        """
        case = data.draw(_cases(shape))
        for name, function in {**_DENSITIES, **_CDF}.items():
            if name in _CDF:
                _make_room_for_cdf(case)
            _assert_joint_first_derivatives_match(name, function, case)
        free = np.flatnonzero(np.asarray(case.free))
        if free.size != 1:
            return
        k = int(free[0])
        density = _subject(case.model, case.condition).pdf(case.values)
        cdf = _in_joint_values(_CDF["cdf"], case)
        for mode in _Mode:
            slope = _joint_value_derivative(cdf, case.values, mode)[:, k, k]
            what = f"d cdf/dx of the free variable, {mode.value} mode, against pdf"
            _assert_matches(slope, density, _FIRST_ORDER, what)

    @_each(_SECOND_HALF)
    @_PER_SHAPE
    @given(data=st.data(), distance=_DISTANCES, picks=_EDGE_PICKS)
    def test_values_are_those_without_the_derivative_rules(
        self, shape, data, distance, picks
    ):
        """P-D8: values are identical with the derivative rules removed (FR-010).

        Every function of FR-008 for a joint model or a scenario, inside
        SC-006's region and at FR-008b's edge points alike, with every
        derivative rule of the library removed, the copula's among them. The
        derivatives of the joint samples in every marginal's coefficients, which
        the rules aren't meant to touch, are identical too, in both modes.
        """
        case = data.draw(_cases(shape))
        edges, _ = _edge_points(case, distance, picks)
        values = jnp.concatenate([case.values, edges])
        functions = _all_functions(case)
        subject = _subject(case.model, case.condition)
        expected = {name: f(subject, values) for name, f in functions.items()}
        expected_of_samples = _joint_sample_derivatives(case.model)
        with _derivative_rules_removed(_library_modules()) as removed:
            subject = _subject(case.model, case.condition)
            without = {name: f(subject, values) for name, f in functions.items()}
            without_of_samples = _joint_sample_derivatives(case.model)
        copula_rules = [name for name in removed if name.startswith(_COPULA_PACKAGE)]
        self.assertNotEmpty(copula_rules, "no derivative rule of the copula was found")
        for name, results in expected.items():
            np.testing.assert_array_equal(results, without[name], err_msg=name)
        for mode, derivatives in expected_of_samples.items():
            for k, derivative in enumerate(derivatives):
                np.testing.assert_array_equal(
                    derivative,
                    without_of_samples[mode][k],
                    err_msg=f"samples in marginal {k}'s coefficients, {mode.value}",
                )

    @_each_with_modes(_FIRST_HALF)
    @_PER_SHAPE
    @given(data=st.data(), distance=_DISTANCES, picks=_EDGE_PICKS)
    def test_edge_points_have_their_outcomes(self, shape, mode, data, distance, picks):
        """P-D9: at FR-008b's edge points the cdfs have the outcomes it gives.

        A joint cdf, coordinate by coordinate: at a value outside its
        marginal's support, on a bound or infinite, the derivatives in that
        value and in that marginal's coefficients are 0; where it is NaN,
        every derivative is NaN, beside a value outside its support too. A
        scenario's per-variable cdf, variable by variable, with an interval's
        ends and the values beyond them as edges too: that variable's cdf has
        derivative 0 in its value and in every marginal's coefficients, and
        NaN where its value is NaN. A scenario's results have derivative 0 in
        an exact value, NaN or not, and each free variable's cdf has 0 in
        another's value. Each in every mode FR-009 supports, one test for
        each, and each point alone;
        the densities' derivatives there aren't promised, but asking for them
        doesn't raise (FR-008b).
        """
        case = data.draw(_cases(shape))
        edges, kinds = _edge_points(case, distance, picks)
        what = f"cdf, {mode.value} mode"
        for function in _DENSITIES.values():
            _pointwise_joint_derivatives(function, case, edges, mode)
        if mode in _cdf_modes(case):
            _make_room_for_cdf(case)
            derivatives = _pointwise_joint_derivatives(_CDF["cdf"], case, edges, mode)
            _assert_cdf_edge_outcomes(derivatives, kinds, case, what)
        if case.condition is None:
            return
        exact = ~case.free
        unread = jnp.concatenate([case.values, jnp.where(exact, jnp.nan, case.values)])
        for name, function in _DENSITIES.items():
            in_values = _pointwise_joint_derivatives(function, case, unread, mode)[0]
            _assert_exact_columns_unread(in_values, case, f"{name}, {mode.value} mode")
        _make_room_for_cdf(case)
        in_values = _pointwise_joint_derivatives(_CDF["cdf"], case, unread, mode)[0]
        _assert_other_free_values_unread(in_values, case, what)
        in_values = in_values[:, np.asarray(case.free)]
        _assert_exact_columns_unread(in_values, case, what)

    @_each_with_modes(_WITH_REVERSE_CDF)
    @_PER_SHAPE
    @given(data=st.data())
    def test_cdf_second_derivatives_match_differences(self, shape, inner, data):
        """P-D10: the cdfs' second derivatives match central differences.

        The empirical beta joint cdf and either family's per-variable scenario
        cdf, twice in the values, in the coefficients and mixed, as forward
        over forward and as forward over reverse (FR-009a), each in a test of
        its own. An example whose oracle can't resolve a second derivative is
        rejected.

        The empirical beta scenario's run operation by operation, since they
        take too much memory to compile (_is_beta_scenario).
        """
        case = data.draw(_cases(shape))
        _assert_joint_second_derivatives_match(
            "cdf",
            _CDF["cdf"],
            case,
            inner=inner,
            compiled=not _is_beta_scenario(case),
        )

    @_PER_STUDENT_T_SHAPE
    @given(case=_cases(_STUDENT_T_TWO))
    @example(case=_SMALL_JOINT_PROBABILITY)
    @example(case=_NEARLY_INDEPENDENT)
    def test_student_t_cdf_second_derivatives_and_reverse_mode_for_two(self, case):
        """P-D11 for two variables: see the two assertions it makes."""
        _assert_student_t_cdf_second_derivatives_match_the_formula(case)
        self._assert_student_t_cdf_reverse_mode_raises(case)

    @_PER_STUDENT_T_SHAPE
    @given(case=_cases(_STUDENT_T_FOUR))
    def test_student_t_cdf_second_derivatives_and_reverse_mode_for_four(self, case):
        """P-D11 for four variables: see the two assertions it makes."""
        _assert_student_t_cdf_second_derivatives_match_the_formula(case)
        self._assert_student_t_cdf_reverse_mode_raises(case)

    def _assert_student_t_cdf_reverse_mode_raises(self, case):
        """P-D11: the Student-t joint cdf's reverse-mode derivative raises (FR-009).

        With and without its error estimate, in the values or in the
        coefficients, it raises JAX's ValueError for a loop and returns
        nothing. The derivative is only built, with jax.eval_shape, as FR-009
        asks the error then: run, its linearization of a 4-variable cdf took
        over 30 GB before the error.
        """
        for name, function in _STUDENT_T_CDFS.items():
            reverse = {
                "in the values": lambda f=function: _joint_value_derivative(
                    _in_joint_values(f, case), case.values, _Mode.REVERSE
                ),
                "in the coefficients": lambda f=function: _jacobian(
                    _in_marginal_coefficients(f, case),
                    _coefficients(case.model),
                    _Mode.REVERSE,
                ),
            }
            for of, derivative in reverse.items():
                with self.assertRaisesRegex(
                    ValueError, _REVERSE_THROUGH_A_LOOP, msg=f"{name}, {of}"
                ):
                    jax.eval_shape(derivative)

    @_each_with_modes(_FIRST_HALF)
    @_PER_SHAPE
    @given(data=st.data())
    def test_compiled_density_derivatives_are_right_alone_and_in_a_batch(
        self, shape, mode, data
    ):
        """P-D12 for the densities: see _assert_compiled_derivatives_hold."""
        _assert_compiled_derivatives_hold(data.draw(_cases(shape)), _DENSITIES, (mode,))

    @_each_with_modes(_FIRST_HALF)
    @_PER_SHAPE
    @given(data=st.data())
    def test_density_derivatives_of_a_batch_of_models_match_each_alone(
        self, shape, mode, data
    ):
        """P-D12 for the densities: see _assert_batch_of_models_holds."""
        _assert_batch_of_models_holds(data.draw(_cases(shape)), _DENSITIES, (mode,))

    @_each_with_modes(shape for shape in _SECOND_HALF if shape is not _STUDENT_T_TWO)
    @_PER_SHAPE
    @given(data=st.data())
    def test_compiled_cdf_derivatives_are_right_alone_and_in_a_batch(
        self, shape, mode, data
    ):
        """P-D12 for the cdfs: see _assert_compiled_derivatives_hold."""
        _assert_compiled_derivatives_hold(data.draw(_cases(shape)), _CDF, (mode,))

    @parameterized.named_parameters(
        *(
            (f"_{name}_{shape.dim}", name, shape)
            for name in _STUDENT_T_CDFS
            for shape in (_STUDENT_T_TWO, _STUDENT_T_FOUR)
        )
    )
    @_PER_SHAPE
    @given(data=st.data())
    def test_compiled_student_t_cdf_derivatives_are_right_alone_and_in_a_batch(
        self, name, shape, data
    ):
        """P-D12 for the Student-t joint cdf: see _assert_compiled_derivatives_hold."""
        case = data.draw(_cases(shape))
        _assert_compiled_derivatives_hold(case, (name,), _cdf_modes(case))

    @_each(shape for shape in _SECOND_HALF if shape is not _STUDENT_T_TWO)
    @_PER_SHAPE
    @given(data=st.data())
    def test_cdf_derivatives_of_a_batch_of_models_match_each_alone(self, shape, data):
        """P-D12 for the cdfs: see _assert_batch_of_models_holds."""
        _assert_batch_of_models_holds(data.draw(_cases(shape)), _CDF)

    @parameterized.named_parameters(
        ("_cdf_for_two", "cdf", _SMALL_JOINT_PROBABILITY),
        ("_cdf_with_error_for_four", "cdf_with_error", _FOUR_VARIABLES),
    )
    def test_student_t_cdf_derivatives_of_a_batch_of_models_match_each_alone(
        self, name, case
    ):
        """P-D12: the Student-t joint cdf's derivatives in a batch of models.

        Under jax.vmap over two models, each one's forward derivatives are the
        ones it has alone, within SC-006's first-order tolerance for this
        function (FR-008c): in each value, and in each marginal's coefficients
        moved together. Fixed cases, one for each function and dimension: a
        batch of models runs every stage of the integration, which takes 40
        seconds or more where one model takes 0.04.
        """
        along = _derivatives_by_marginal(_STUDENT_T_CDFS[name])
        both, values = _batch_of_two_models(case)
        error, batch = jax.vmap(checkify.checkify(jax.jit(along)))(both, values)
        error.throw()
        alone = _compiled(along)
        for i, model in enumerate((case.model, _another_joint_model(case.model))):
            _assert_matches(
                alone(model, case.values),
                batch[i],
                _STUDENT_T_FIRST_ORDER,
                f"{name}, model {i} alone and in a batch",
            )

    @_each_with_modes(_SECOND_HALF)
    @_PER_SHAPE
    @given(data=st.data())
    def test_parameter_derivatives_are_right_or_raise(self, shape, mode, data):
        """P-D13: a derivative in a bound, copula parameter or condition is right.

        Or it raises (FR-010a). Each bound a marginal uses, the copula's own
        parameters, and a scenario's condition values, for every function of
        FR-008, in every mode FR-009 supports, one test for each: a derivative
        JAX returns matches central differences, so it is never 0, nor NaN,
        where they aren't. Forward mode is one jax.jvp. The differences are
        extrapolated, and an example they can't resolve is rejected.
        """
        case = data.draw(_cases(shape))
        built = [
            (
                name,
                value,
                step,
                lambda p, with_model=with_model: _subject(
                    with_model(p), case.condition
                ),
            )
            for name, value, step, with_model in _copula_parameters(case.model)
        ]
        parameters = _bound_parameters(case) + built + _condition_parameters(case)
        for name, modes in _compiled_functions_of(case).items():
            if mode not in modes:
                continue
            # A cdf's programs, one for each parameter, take over 4 GB with
            # another function's
            is_cdf = name in _STUDENT_T_CDFS
            if is_cdf:
                _drop_compiled_programs()
            function = _JOINT_COMPILED_FUNCTIONS[name]
            is_t_cdf = is_cdf and _is_student_t_joint(case)
            tolerance = _STUDENT_T_PARAMETER if is_t_cdf else _FIRST_ORDER
            for parameter, value, step, subject in parameters:

                def in_parameter(p, function=function, subject=subject):
                    return _free_results(function(subject(p), case.values), case.free)

                what = f"{name} in the {parameter}"
                difference = _scalar_differences(
                    in_parameter, value, step, tolerance, what
                )
                derivative = _scalar_derivative_or_refusal(in_parameter, value, mode)
                if derivative is not None:
                    what = f"{what}, {mode.value} mode"
                    _assert_matches(derivative, difference, tolerance, what)


if __name__ == "__main__":
    absltest.main()
