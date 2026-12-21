# Copyright: Travis Jefferies 2026
"""A saved joint model or scenario must pass the checks a fit makes (FR-012b).

A loaded joint model must satisfy every check that fitting guarantees, and a
loaded scenario every check that ``condition`` enforces. Each case breaks
one of those rules in a valid file of the family it applies to
(tests/unit/copula/saved_models.py) and loads it: the variable IDs, the
empirical beta model's row count, ranks and row stream ID, the Student-t
model's correlation, degrees of freedom, their method and the projected flag,
and a scenario's modes and bounds. Each raises the invalid-file error, a
``ValueError`` that isn't the infeasibility error (data-model.md: Joint
model.variable_ids; Empirical beta.num_rows, ranks, row_stream_id; Student-t
.correlation, df, df_method, projected; Scenario.modes, lower, upper).

These rules were already checked on load when the tests were written, so the
tests pass before the loaders' stricter validation and guard the rules as the
checks move ahead of the certificate. Two rules were added later: a row stream
ID, and then a variable ID, above 2**31 - 1, the largest ID a stream's draws
are documented for, which a load accepted until then (FR-013, a value out of
range). Each case is also loaded with a marginal the certificate rejects: the file is still the invalid-file error,
since the infeasibility error is raised only for a file that passes every
other check (FR-012a).
"""

from absl.testing import absltest, parameterized

from metalog_jax.copula import ConditionMode, CopulaFamily
from tests.unit.base import saved_metalogs
from tests.unit.copula import saved_models

# A mode that isn't a ConditionMode value
_UNKNOWN_MODE = 7
# A df_method that isn't a DegreesOfFreedomMethod value
_UNKNOWN_DF_METHOD = 99
# A rank between two multiples of 1/2
_OFF_LATTICE_RANK = 1.25
# The largest stream ID a stream's draws are documented for, and one above it
_LARGEST_STREAM_ID = 2**31 - 1
_ABOVE_STREAM_RANGE = 2**31
# Coefficients of a 5-term metalog whose quantile function decreases, which the
# feasibility certificate rejects
_INFEASIBLE_COEFFICIENTS = (0.0, -1.0, 0.0, 0.0, 0.0)
# An INTERVAL (lower, upper] that overlaps an unbounded marginal's support
_NONEMPTY_INTERVAL = (0.0, 1.0)
# An INTERVAL (lower, upper] with lower above upper, which holds nothing
_EMPTY_INTERVAL = (1.0, 0.0)
# An off-diagonal correlation above 1, which leaves a 2 x 2 correlation matrix
# with a negative eigenvalue
_NOT_POSITIVE_DEFINITE = 1.5


def _single_marginal(joint):
    """Keep only the first variable: its ID, marginal and dependence entries."""
    joint["variable_ids"] = joint["variable_ids"][:1]
    joint["marginals"] = joint["marginals"][:1]
    parameters = joint["parameters"]
    if "ranks" in parameters:
        parameters["ranks"] = [row[:1] for row in parameters["ranks"]]
    else:
        parameters["correlation"] = [parameters["correlation"][0][:1]]


def _repeated_variable_id(joint):
    """Give the second variable the first one's ID."""
    joint["variable_ids"][1] = joint["variable_ids"][0]


def _num_rows_off_by_one(joint):
    """Count one row more than the ranks hold."""
    joint["parameters"]["num_rows"] += 1


def _off_lattice_rank(joint):
    """Put a rank that isn't a multiple of 1/2 in the first row."""
    joint["parameters"]["ranks"][0][0] = _OFF_LATTICE_RANK


def _rank_above_num_rows(joint):
    """Put a rank one above the row count in the first row."""
    joint["parameters"]["ranks"][0][0] = joint["parameters"]["num_rows"] + 1


def _setting_variable_id(value):
    """An edit that sets the second variable's ID.

    Args:
        value: The ID to save.

    Returns:
        Callable[[dict], None]: The edit of the parsed joint model.
    """

    def edit(joint):
        joint["variable_ids"][1] = value

    return edit


def _row_stream_id_of_a_variable(joint):
    """Give the row stream the first variable's ID."""
    joint["parameters"]["row_stream_id"] = joint["variable_ids"][0]


def _asymmetric_correlation(joint):
    """Change one off-diagonal correlation and not its mirror."""
    correlation = joint["parameters"]["correlation"]
    correlation[0][1] = correlation[0][1] / 2 + 0.25


def _diagonal_other_than_one(joint):
    """Put 0.5 on the correlation's diagonal."""
    joint["parameters"]["correlation"][0][0] = 0.5


def _not_positive_definite(joint):
    """Make both off-diagonal correlations 1.5, which no correlation can be."""
    correlation = joint["parameters"]["correlation"]
    correlation[0][1] = correlation[1][0] = _NOT_POSITIVE_DEFINITE


def _make_marginal_infeasible(joint):
    """Give the metalog marginal coefficients the certificate rejects."""
    model = joint["marginals"][saved_models.METALOG_POSITION]["model"]
    model["a"] = list(_INFEASIBLE_COEFFICIENTS)


def _with_infeasible_marginal(edit):
    """An edit followed by _make_marginal_infeasible.

    Args:
        edit: The edit of a parsed joint model to make first.

    Returns:
        Callable[[dict], None]: Both edits, in that order.
    """

    def both(joint):
        edit(joint)
        _make_marginal_infeasible(joint)

    return both


def _setting_parameter(name, value):
    """An edit that sets one entry of the family's parameters block.

    Args:
        name: The entry's key.
        value: The value to save.

    Returns:
        Callable[[dict], None]: The edit of the parsed joint model.
    """

    def edit(joint):
        joint["parameters"][name] = value

    return edit


def _unknown_mode(scenario):
    """Give the free variable a mode that isn't a ConditionMode value."""
    scenario["modes"][1] = _UNKNOWN_MODE


def _equal_value_null(scenario):
    """Write the EQUAL variable's value as null, which reads as -inf."""
    scenario["lower"][0] = None


def _empty_interval(scenario):
    """Make the free variable an INTERVAL whose lower end is above its upper."""
    scenario["modes"][1] = ConditionMode.INTERVAL.value
    scenario["lower"][1] = _EMPTY_INTERVAL[0]
    scenario["upper"][1] = _EMPTY_INTERVAL[1]


# Each rule a joint model's fields must pass, by label: the families it applies
# to, and the edit that breaks it in a parsed joint model
_JOINT_RULES = {
    "repeated_variable_id": (saved_models.FAMILIES, _repeated_variable_id),
    "variable_id_above_the_stream_range": (
        saved_models.FAMILIES,
        _setting_variable_id(_ABOVE_STREAM_RANGE),
    ),
    "single_marginal": (saved_models.FAMILIES, _single_marginal),
    "num_rows_off_by_one": ((CopulaFamily.EMPIRICAL_BETA,), _num_rows_off_by_one),
    "rank_of_one_and_a_quarter": ((CopulaFamily.EMPIRICAL_BETA,), _off_lattice_rank),
    "rank_above_num_rows": ((CopulaFamily.EMPIRICAL_BETA,), _rank_above_num_rows),
    "row_stream_id_of_a_variable": (
        (CopulaFamily.EMPIRICAL_BETA,),
        _row_stream_id_of_a_variable,
    ),
    "row_stream_id_above_the_stream_range": (
        (CopulaFamily.EMPIRICAL_BETA,),
        _setting_parameter("row_stream_id", _ABOVE_STREAM_RANGE),
    ),
    "asymmetric_correlation": ((CopulaFamily.STUDENT_T,), _asymmetric_correlation),
    "diagonal_other_than_one": ((CopulaFamily.STUDENT_T,), _diagonal_other_than_one),
    "not_positive_definite": ((CopulaFamily.STUDENT_T,), _not_positive_definite),
    "df_of_zero": ((CopulaFamily.STUDENT_T,), _setting_parameter("df", 0)),
    "unknown_df_method": (
        (CopulaFamily.STUDENT_T,),
        _setting_parameter("df_method", _UNKNOWN_DF_METHOD),
    ),
    "projected_of_one": ((CopulaFamily.STUDENT_T,), _setting_parameter("projected", 1)),
}
# Each rule a scenario's own fields must pass, by label: the edit that breaks
# it in a parsed scenario. Every rule applies to both families.
_SCENARIO_RULES = {
    "unknown_mode": _unknown_mode,
    "equal_value_null": _equal_value_null,
    "empty_interval": _empty_interval,
}


def _joint_rule_cases():
    """Named parameters: each joint-model rule, its families and both kinds."""
    return [
        case | {"testcase_name": f"_{rule}{case['testcase_name']}", "edit": edit}
        for rule, (families, edit) in _JOINT_RULES.items()
        for case in saved_metalogs.named_cases(
            family=families, kind=tuple(saved_models.LOADERS)
        )
    ]


def _joint_edited_text(family, kind, edit):
    """A family's saved file with its joint model, or a scenario's parent, edited.

    Args:
        family: A CopulaFamily from saved_models.FAMILIES.
        kind: A key of saved_models.LOADERS.
        edit: Called with the parsed joint model; changes it in place.

    Returns:
        str: The changed file as JSON.
    """

    def edit_document(document):
        edit(document if kind == "joint" else document["parent"])

    return saved_metalogs.edited_text(
        saved_models.saved_text(family, kind), edit_document
    )


class JointModelFieldsTest(parameterized.TestCase):
    """A joint model or a scenario's parent that breaks a fit's check is refused."""

    @parameterized.named_parameters(_joint_rule_cases())
    def test_a_broken_rule_raises_the_invalid_file_error(self, family, kind, edit):
        """The loader raises the invalid-file error for the edited model."""
        text = _joint_edited_text(family, kind, edit)
        saved_metalogs.assert_invalid_file_error(
            self, saved_models.LOADERS[kind].loads, text
        )

    @parameterized.named_parameters(_joint_rule_cases())
    def test_a_broken_rule_is_refused_before_the_certificate(self, family, kind, edit):
        """With a marginal the certificate rejects too, the file is still invalid.

        The infeasibility error is raised only for a file that passes every
        other check (FR-012a), whichever check the edit breaks.
        """
        text = _joint_edited_text(family, kind, _with_infeasible_marginal(edit))
        saved_metalogs.assert_invalid_file_error(
            self, saved_models.LOADERS[kind].loads, text
        )


class StreamRangeTest(parameterized.TestCase):
    """The largest stream ID, the end of the range a file may hold, loads."""

    @parameterized.named_parameters(
        saved_metalogs.named_cases(
            family=saved_models.FAMILIES, kind=tuple(saved_models.LOADERS)
        )
    )
    def test_the_largest_variable_id_loads(self, family, kind):
        """A variable ID of 2**31 - 1 loads, and the model holds it."""
        text = _joint_edited_text(
            family, kind, _setting_variable_id(_LARGEST_STREAM_ID)
        )
        loaded = saved_models.LOADERS[kind].loads(text)
        joint = loaded if kind == "joint" else loaded.parent
        self.assertEqual(int(joint.variable_ids[1]), _LARGEST_STREAM_ID)

    @parameterized.named_parameters(
        saved_metalogs.named_cases(kind=tuple(saved_models.LOADERS))
    )
    def test_the_largest_stream_id_loads(self, kind):
        """A row stream ID of 2**31 - 1 loads, and the model holds it."""
        text = _joint_edited_text(
            CopulaFamily.EMPIRICAL_BETA,
            kind,
            _setting_parameter("row_stream_id", _LARGEST_STREAM_ID),
        )
        loaded = saved_models.LOADERS[kind].loads(text)
        joint = loaded if kind == "joint" else loaded.parent
        self.assertEqual(int(joint.row_stream_id), _LARGEST_STREAM_ID)


class ScenarioFieldsTest(parameterized.TestCase):
    """A scenario whose modes or bounds break a check of condition is refused."""

    @parameterized.named_parameters(
        saved_metalogs.named_cases(family=saved_models.FAMILIES)
    )
    def test_the_saved_scenario_has_an_equal_and_a_free_variable(self, family):
        """The unedited scenario conditions variable 0 and leaves variable 1 free."""
        scenario = saved_models.LOADERS["scenario"].loads(
            saved_models.saved_text(family, "scenario")
        )
        self.assertEqual(
            scenario.modes.tolist(),
            [ConditionMode.EQUAL.value, ConditionMode.FREE.value],
        )

    @parameterized.named_parameters(
        saved_metalogs.named_cases(family=saved_models.FAMILIES, edit=_SCENARIO_RULES)
    )
    def test_a_broken_rule_raises_the_invalid_file_error(self, family, edit):
        """The scenario loader raises the invalid-file error for the edited file."""
        text = saved_metalogs.edited_text(
            saved_models.saved_text(family, "scenario"), edit
        )
        saved_metalogs.assert_invalid_file_error(
            self, saved_models.LOADERS["scenario"].loads, text
        )

    @parameterized.named_parameters(
        saved_metalogs.named_cases(family=saved_models.FAMILIES, edit=_SCENARIO_RULES)
    )
    def test_a_broken_rule_is_refused_before_the_certificate(self, family, edit):
        """With a parent marginal the certificate rejects too, the file is invalid."""

        def edit_both(scenario):
            edit(scenario)
            _make_marginal_infeasible(scenario["parent"])

        text = saved_metalogs.edited_text(
            saved_models.saved_text(family, "scenario"), edit_both
        )
        saved_metalogs.assert_invalid_file_error(
            self, saved_models.LOADERS["scenario"].loads, text
        )

    def test_a_student_t_interval_is_refused_before_the_certificate(self):
        """A Student-t scenario can't hold an INTERVAL, whatever its marginals.

        The family's own rule on the modes reads nothing else, so it is
        checked with the others, before the marginals are certified.
        """

        def edit(scenario):
            scenario["modes"][1] = ConditionMode.INTERVAL.value
            scenario["lower"][1], scenario["upper"][1] = _NONEMPTY_INTERVAL
            _make_marginal_infeasible(scenario["parent"])

        text = saved_metalogs.edited_text(
            saved_models.saved_text(CopulaFamily.STUDENT_T, "scenario"), edit
        )
        saved_metalogs.assert_invalid_file_error(
            self, saved_models.LOADERS["scenario"].loads, text
        )


if __name__ == "__main__":
    absltest.main()
