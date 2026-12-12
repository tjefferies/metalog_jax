# Copyright: Travis Jefferies 2026
"""Tests for metalog_jax.copula.enums.

The public enums are serialized by integer value, so their members and values
are pinned here: changing one would break saved models. The private tuning
Enums may change value, so only their membership and uniqueness are checked,
except for the two values the design fixes exactly: the log-probability floor
and the uniform clamp.
"""

import enum
import math

import numpy as np
from absl.testing import absltest, parameterized

from metalog_jax.base.enums import CustomIntEnum
from metalog_jax.copula.enums import (
    ConditionMode,
    CopulaFamily,
    DegreesOfFreedomMethod,
    DependenceEstimator,
    _Blocks,
    _ConditionalPpf,
    _DfGrid,
    _Floors,
    _Higham,
    _InverseBeta,
    _InverseGamma,
    _InverseT,
    _MvtCdf,
    _RankLattice,
    _RankPadding,
    _UniformClamp,
)

_PUBLIC_ENUMS = (
    (
        "copula_family",
        CopulaFamily,
        {"EMPIRICAL_BETA": 0, "STUDENT_T": 1},
    ),
    (
        "dependence_estimator",
        DependenceEstimator,
        {"EMPIRICAL_RANKS": 0, "KENDALL_TAU_B": 1},
    ),
    (
        "degrees_of_freedom_method",
        DegreesOfFreedomMethod,
        {"FIXED": 0, "PROFILE_LIKELIHOOD": 1},
    ),
    (
        "condition_mode",
        ConditionMode,
        {"FREE": 0, "EQUAL": 1, "INTERVAL": 2},
    ),
)

_TUNING_ENUMS = (
    ("rank_padding", _RankPadding, ("MIN_ROWS",)),
    (
        "blocks",
        _Blocks,
        (
            "QUERY",
            "ROW",
            "CDF_QUERY",
            "TAU_PAIRS",
            "LATTICE_POINTS",
            "LATTICE_OPENING_POINTS",
            "LATTICE_QUERIES",
        ),
    ),
    ("rank_lattice", _RankLattice, ("WINDOW",)),
    ("inverse_beta", _InverseBeta, ("HALLEY_STEPS", "BISECTION_FALLBACK")),
    ("inverse_gamma", _InverseGamma, ("HALLEY_STEPS", "BISECTION_FALLBACK")),
    ("inverse_t", _InverseT, ("HALLEY_STEPS", "MIN_HILL_DF")),
    ("conditional_ppf", _ConditionalPpf, ("NEWTON_STEPS",)),
    ("df_grid", _DfGrid, ("VALUES",)),
    ("higham", _Higham, ("ITERATIONS",)),
    ("floors", _Floors, ("EIGENVALUE", "LOG_INTERVAL_PROBABILITY")),
    ("uniform_clamp", _UniformClamp, ("EPS",)),
    (
        "mvt_cdf",
        _MvtCdf,
        (
            "FIRST_STAGE_POINTS",
            "STAGE_GROWTH",
            "MAX_POINTS",
            "ERROR_TARGET",
            "CONFIRMING_STAGES",
            "SHIFTS",
            "SHIFT_SEED",
            "ERROR_MULTIPLIER",
        ),
    ),
)


class PublicEnumTest(parameterized.TestCase):
    """Tests the public enums' type, members and serialized integer values."""

    @parameterized.named_parameters(*_PUBLIC_ENUMS)
    def test_is_custom_int_enum(
        self, enum_class: type[CustomIntEnum], expected: dict[str, int]
    ) -> None:
        """Each public enum subclasses CustomIntEnum.

        Args:
            enum_class: The public enum under test.
            expected: Its expected member names and values (unused here).
        """
        del expected
        self.assertTrue(issubclass(enum_class, CustomIntEnum))

    @parameterized.named_parameters(*_PUBLIC_ENUMS)
    def test_members_and_values(
        self, enum_class: type[CustomIntEnum], expected: dict[str, int]
    ) -> None:
        """Each public enum has exactly the documented members and values.

        Args:
            enum_class: The public enum under test.
            expected: Its expected member names and integer values.
        """
        actual = {member.name: member.value for member in enum_class}

        self.assertEqual(actual, expected)
        for member in enum_class:
            with self.subTest(member=member.name):
                self.assertIs(type(member.value), int)


class TuningEnumTest(parameterized.TestCase):
    """Tests that each private tuning Enum exists, is unique and is complete."""

    @parameterized.named_parameters(*_TUNING_ENUMS)
    def test_is_unique_enum(
        self, enum_class: type[enum.Enum], member_names: tuple[str, ...]
    ) -> None:
        """Each tuning Enum is an Enum with no aliases, as @unique enforces.

        Args:
            enum_class: The tuning Enum under test.
            member_names: Its documented member names (unused here).
        """
        del member_names
        self.assertTrue(issubclass(enum_class, enum.Enum))
        self.assertLen(enum_class.__members__, len(list(enum_class)))

    @parameterized.named_parameters(*_TUNING_ENUMS)
    def test_has_documented_members(
        self, enum_class: type[enum.Enum], member_names: tuple[str, ...]
    ) -> None:
        """Each tuning Enum defines every member the design names.

        Args:
            enum_class: The tuning Enum under test.
            member_names: Its documented member names.
        """
        for name in member_names:
            with self.subTest(member=name):
                self.assertIn(name, enum_class.__members__)


class FixedValueTest(absltest.TestCase):
    """Tests the tuning values the design fixes exactly."""

    def test_log_interval_probability_is_log_of_1e_minus_300(self) -> None:
        """The interval log-probability floor is identical to log(1e-300)."""
        np.testing.assert_array_equal(
            _Floors.LOG_INTERVAL_PROBABILITY.value, math.log(1e-300)
        )

    def test_uniform_clamp_eps_is_two_to_minus_53(self) -> None:
        """The uniform clamp is identical to 2**-53."""
        np.testing.assert_array_equal(_UniformClamp.EPS.value, 2.0**-53)


if __name__ == "__main__":
    absltest.main()
