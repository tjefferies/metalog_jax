"""The derivatives of joint models and scenarios, for every shape of model.

This is the local validation run of the derivative properties P-D4 to P-D13 for a
joint model and a scenario (FR-008 to FR-010a; FR-050). Each property runs for every
combination of family, dimension, term order, and joint model or scenario that it
applies to, in every mode, with the assertions of
tests/property/joint_derivative_checks.py. Continuous integration checks the same
properties for a few of these shapes, in
tests/property/test_derivative_properties.py: the rest take three hours, most of
it compiling. Run it with nothing else, since a test takes up to about 3 GB::

    uv run pytest tests/validation/test_joint_derivatives.py --release-validation -q
"""
# Copyright: Travis Jefferies 2026

import functools

import pytest
from absl.testing import absltest, parameterized
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tests.property.copula_helpers import FEW
from tests.property.derivative_checks import _DISTANCES, _Mode
from tests.property.joint_derivative_checks import (
    _CDF,
    _DENSITIES,
    _EDGE_PICKS,
    _FOUR_VARIABLES,
    _JOINT,
    _JOINT_SHAPES,
    _SCENARIOS,
    _STUDENT_T_CDFS,
    _STUDENT_T_JOINT,
    _WITH_REVERSE_CDF,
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
    _each_with_modes,
    _JointDerivativeTestCase,
)

pytestmark = pytest.mark.release_validation

# Examples per test, explicit because Hypothesis loads no profile in this folder:
# few, since a test's time goes into compiling its shape, not into its examples
CHECKED = settings(
    max_examples=3,
    derandomize=True,
    deadline=None,
    phases=FEW.phases,
    suppress_health_check=[HealthCheck.too_slow],
)

_COMPILED = _assert_compiled_derivatives_hold
_IN_A_BATCH_OF_MODELS = _assert_batch_of_models_holds
# The properties that take a case alone: each one's name, its assertion and the
# shapes it applies to. The Student-t joint cdf has forward mode only (FR-009).
_CHECKS = (
    ("first_derivatives", _assert_first_derivatives_hold, _JOINT),
    ("scenario_first_derivatives", _assert_scenario_first_derivatives_hold, _SCENARIOS),
    (
        "density_second_derivatives",
        _assert_density_second_derivatives_hold,
        _JOINT_SHAPES,
    ),
    (
        "student_t_cdf_derivatives",
        _assert_student_t_cdf_matches_the_formula,
        _STUDENT_T_JOINT,
    ),
    (
        "student_t_cdf_second_order",
        _assert_student_t_cdf_second_order_holds,
        _STUDENT_T_JOINT,
    ),
    *(
        (
            f"compiled_student_t_{name}",
            functools.partial(_COMPILED, mode=_Mode.FORWARD, names=(name,)),
            _STUDENT_T_JOINT,
        )
        for name in _STUDENT_T_CDFS
    ),
    *(
        (
            f"student_t_{name}_in_a_batch_of_models",
            functools.partial(_assert_student_t_cdf_batch_of_models_holds, name=name),
            _STUDENT_T_JOINT,
        )
        for name in _STUDENT_T_CDFS
    ),
)
# The properties that take a case and a mode
_CHECKS_IN_A_MODE = (
    ("cdf_second_derivatives", _assert_cdf_second_derivatives_hold, _WITH_REVERSE_CDF),
    (
        "compiled_densities",
        functools.partial(_COMPILED, names=_DENSITIES),
        _JOINT_SHAPES,
    ),
    ("compiled_cdf", functools.partial(_COMPILED, names=_CDF), _WITH_REVERSE_CDF),
    (
        "densities_in_a_batch_of_models",
        functools.partial(_IN_A_BATCH_OF_MODELS, names=_DENSITIES),
        _JOINT_SHAPES,
    ),
    (
        "cdf_in_a_batch_of_models",
        functools.partial(_IN_A_BATCH_OF_MODELS, names=_CDF),
        _WITH_REVERSE_CDF,
    ),
    ("parameter_derivatives", _assert_parameter_derivatives_hold, _JOINT_SHAPES),
)


class JointDerivativesOfEveryShapeTest(_JointDerivativeTestCase):
    """P-D4 to P-D13 for every shape of joint model and scenario, in every mode."""

    @parameterized.named_parameters(
        *((f"_{name}_{s}", check, s) for name, check, shapes in _CHECKS for s in shapes)
    )
    @CHECKED
    @given(data=st.data())
    def test_property(self, check, shape, data):
        """One of _CHECKS holds for a shape."""
        check(data.draw(_cases(shape)))

    @parameterized.named_parameters(
        *(
            (f"_{name}_{shape}_{mode.value}", check, shape, mode)
            for name, check, shapes in _CHECKS_IN_A_MODE
            for shape in shapes
            for mode in _Mode
        )
    )
    @CHECKED
    @given(data=st.data())
    def test_property_in_a_mode(self, check, shape, mode, data):
        """One of _CHECKS_IN_A_MODE holds for a shape, in a mode."""
        check(data.draw(_cases(shape)), mode)

    def test_student_t_cdf_of_four_variables_in_a_batch_of_models(self):
        """P-D12, a fixed case: see _assert_student_t_cdf_batch_of_models_holds."""
        _assert_student_t_cdf_batch_of_models_holds(_FOUR_VARIABLES, "cdf_with_error")

    @_each(_JOINT_SHAPES)
    @CHECKED
    @given(data=st.data(), distance=_DISTANCES, picks=_EDGE_PICKS)
    def test_values_without_the_derivative_rules(self, shape, data, distance, picks):
        """P-D8 for every shape: see _assert_values_hold_without_the_rules."""
        case = data.draw(_cases(shape))
        _assert_values_hold_without_the_rules(case, distance, picks)

    @_each_with_modes(_JOINT_SHAPES)
    @CHECKED
    @given(data=st.data(), distance=_DISTANCES, picks=_EDGE_PICKS)
    def test_edge_points(self, shape, mode, data, distance, picks):
        """P-D9 for every shape and mode: see _assert_edge_points_hold."""
        case = data.draw(_cases(shape))
        _assert_edge_points_hold(case, mode, distance, picks)


if __name__ == "__main__":
    absltest.main()
