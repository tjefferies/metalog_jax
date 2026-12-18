# Copyright: Travis Jefferies 2026
"""Tests for metalog_jax.copula.enums.

The public enums are serialized by integer value, so their members and values
are pinned here: changing one would break saved models. The private tuning
Enums may change value, so only their membership and uniqueness are checked,
except for the two values the design fixes exactly: the log-probability floor
and the uniform clamp.

The plot enums are looked up by name on the module inside each test, so a
missing one fails its own tests and not the collection of this module. The
plot tuning Enums' values are pinned as well: three of the constants are 8,
and they stay in separate Enums so that none becomes an alias of another.
"""

import enum
import math

import numpy as np
from absl.testing import absltest, parameterized

from metalog_jax.base.enums import CustomIntEnum, MetalogPlotOptions
from metalog_jax.copula import enums as copula_enums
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
            "MIXTURE_TERMS",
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

_COPULA_PLOT_OPTIONS = "CopulaPlotOptions"

_PLOT_PUBLIC_ENUMS = (
    (
        "copula_plot_options",
        _COPULA_PLOT_OPTIONS,
        {"PDF": 1, "CDF": 2, "SF": 3, "SAMPLES": 4, "DEPENDENCE": 5},
    ),
    (
        "copula_plot_scale",
        "CopulaPlotScale",
        {"DATA": 0, "COPULA": 1},
    ),
)

_SINGLE_VARIABLE_PLOT_TYPES = (
    ("pdf", "PDF"),
    ("cdf", "CDF"),
    ("sf", "SF"),
)

_PLOT_TUNING_ENUMS = (
    (
        "plot_pair_grid",
        "_PlotPairGrid",
        {"MAX_PAIR_VARIABLES": 8, "WEBGL_POINTS": 20_000},
    ),
    (
        "plot_scenarios",
        "_PlotScenarios",
        {"MAX_SCENARIOS": 8, "SCENARIO_COLUMNS": 4},
    ),
    (
        "plot_resolution",
        "_PlotResolution",
        {"RESOLUTION": 32, "MIN_RESOLUTION": 8, "MAX_RESOLUTION": 128},
    ),
    (
        "plot_sampling",
        "_PlotSampling",
        {"SAMPLE_SIZE": 2_000, "SEED": 0},
    ),
    (
        "plot_curve",
        "_PlotCurve",
        {"WINDOW": (0.001, 0.999), "CURVE_POINTS": 201},
    ),
    (
        "plot_kernel",
        "_PlotKernel",
        {
            "ROW_TILE": 4_096,
            "BVT_NODES": 8,
            "BVT_TAIL_LEVELS": 48,
            "BVT_KINK_LEVELS": 32,
            "BVT_GRADING_RATIO": 2,
        },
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


class PlotPublicEnumTest(parameterized.TestCase):
    """Tests the public plot enums' type, members and integer values."""

    @parameterized.named_parameters(*_PLOT_PUBLIC_ENUMS)
    def test_is_custom_int_enum(self, enum_name: str, expected: dict[str, int]) -> None:
        """Each public plot enum subclasses CustomIntEnum.

        Args:
            enum_name: The name of the public plot enum under test.
            expected: Its expected member names and values (unused here).
        """
        del expected
        enum_class = getattr(copula_enums, enum_name)

        self.assertTrue(issubclass(enum_class, CustomIntEnum))

    @parameterized.named_parameters(*_PLOT_PUBLIC_ENUMS)
    def test_members_and_values(self, enum_name: str, expected: dict[str, int]) -> None:
        """Each public plot enum has exactly the documented members and values.

        Args:
            enum_name: The name of the public plot enum under test.
            expected: Its expected member names and integer values.
        """
        enum_class = getattr(copula_enums, enum_name)

        actual = {member.name: member.value for member in enum_class}

        self.assertEqual(actual, expected)
        for member in enum_class:
            with self.subTest(member=member.name):
                self.assertIs(type(member.value), int)

    @parameterized.named_parameters(*_SINGLE_VARIABLE_PLOT_TYPES)
    def test_single_variable_plot_type_matches_metalog_plot_options(
        self, member_name: str
    ) -> None:
        """A plot type shared with a single metalog has its name and value.

        A member of MetalogPlotOptions is converted to a copula plot type by
        its integer value, so the two enums must agree on these members.

        Args:
            member_name: The name of the plot type both enums define.
        """
        copula_member = getattr(copula_enums, _COPULA_PLOT_OPTIONS)[member_name]
        metalog_member = MetalogPlotOptions[member_name]

        self.assertEqual(copula_member.name, metalog_member.name)
        self.assertEqual(copula_member.value, metalog_member.value)


class PlotTuningEnumTest(parameterized.TestCase):
    """Tests each private plot tuning Enum's uniqueness, members and values."""

    @parameterized.named_parameters(*_PLOT_TUNING_ENUMS)
    def test_is_unique_enum(self, enum_name: str, expected: dict[str, object]) -> None:
        """Each plot tuning Enum is an Enum with no aliases, as @unique enforces.

        Args:
            enum_name: The name of the plot tuning Enum under test.
            expected: Its expected member names and values (unused here).
        """
        del expected
        enum_class = getattr(copula_enums, enum_name)

        self.assertTrue(issubclass(enum_class, enum.Enum))
        self.assertLen(enum_class.__members__, len(list(enum_class)))

    @parameterized.named_parameters(*_PLOT_TUNING_ENUMS)
    def test_members_and_values(
        self, enum_name: str, expected: dict[str, object]
    ) -> None:
        """Each plot tuning Enum has exactly the documented members and values.

        The names are read from ``__members__``, which lists an alias under
        its own name, so a member that became an alias is still compared.

        Args:
            enum_name: The name of the plot tuning Enum under test.
            expected: Its expected member names and values.
        """
        enum_class = getattr(copula_enums, enum_name)

        actual = {name: member.value for name, member in enum_class.__members__.items()}

        self.assertEqual(actual, expected)


if __name__ == "__main__":
    absltest.main()
