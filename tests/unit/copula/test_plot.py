# Copyright: Travis Jefferies 2026
"""Tests for ``MetalogCopula.plot`` and ``ConditionalMetalogCopula.plot``.

``model.plot(plot_option, *, scale, variables, labels, rv_params, resolution,
data)`` and ``scenario.plot(plot_option, *, variables, labels,
scenario_labels, rv_params, scale, data, resolution)`` validate the whole
request before they compute or display anything, then build the figure, show
it and return it.

The validation class checks every rejected request and the requests that are
valid:

- each rejection breaks exactly one rule, because which error a call that
  breaks several rules gets isn't promised. It asserts the error's type, a
  short fragment of its message that names the problem (compared without
  regard to case), and that nothing was displayed;
- a view that isn't built yet raises ``NotImplementedError`` naming it. Each
  view has its own case, so the case can be replaced by the view's own tests
  when the view is built;
- the default labels and the default scenario names are read from the figure,
  so those two cases are skipped while their view isn't built.

"Nothing was displayed" is asserted by replacing
``plotly.graph_objects.Figure.show`` with a recorder for the call and checking
it wasn't called. The plot enums are looked up by name on the enums module
inside each test, so a missing one fails its own tests and not the collection
of this module.

The models are small (200 rows, 5-term unbounded marginals) and cached, so the
module compiles little.
"""

import contextlib
import functools
import json
from collections.abc import Callable, Iterator, Sequence
from typing import Any
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import plotly.graph_objects as go
from absl.testing import absltest, parameterized

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogParameters,
    MetalogRandomVariableParameters,
)
from metalog_jax.base.enums import MetalogPlotOptions
from metalog_jax.copula import enums as copula_enums
from metalog_jax.copula.base import ConditionalMetalogCopula, MetalogCopula
from metalog_jax.copula.enums import ConditionMode, CopulaFamily
from metalog_jax.copula.fit import fit_copula
from metalog_jax.utils import JaxUniformDistributionParameters, NotFittedError

_FREE = ConditionMode.FREE.value
_EQUAL = ConditionMode.EQUAL.value
_INTERVAL = ConditionMode.INTERVAL.value

_DATA_SEED = 20261218
_NUM_ROWS = 200
_DIM = 3
_IDS = (101, 205, 330)
# More variables than one pair grid shows (8).
_WIDE_DIM = 12
_WIDE_IDS = tuple(range(101, 101 + _WIDE_DIM))
# A batched model: 4 datasets of 1,000 rows and 3 columns fitted in one call.
_FIT_BATCH_SHAPE = (4, 1_000, _DIM)
# Every column is a standard normal with this correlation to every other.
_CORRELATION = 0.6

_MARGINAL = MetalogParameters(
    boundedness=MetalogBoundedness.UNBOUNDED,
    method=MetalogFitMethod.Feasible,
    lower_bound=0.0,
    upper_bound=0.0,
    num_terms=5,
)

_EMPIRICAL_BETA = "EMPIRICAL_BETA"
_STUDENT_T = "STUDENT_T"

# The objects a request is made on, by name: built on first use and cached.
_BETA_MODEL = "empirical_beta_model"
_T_MODEL = "student_t_model"
_WIDE_MODEL = "wide_model"
_SCENARIO = "scenario"
_SCENARIO_BATCH = "scenario_batch"
_ALL_EQUAL_SCENARIO = "all_equal_scenario"
_BATCHED_MODEL = "batched_model"
_BATCHED_MODEL_SCENARIO = "batched_model_scenario"

# One scenario of the 3-variable empirical beta model: column 0 EQUAL to 0.3,
# column 1 in the INTERVAL (-0.5, 1.0], column 2 FREE. Entries a mode ignores
# are 0. The values sit well inside the standard normal columns' ranges.
_EQUAL_COLUMN = 0
_SCENARIO_MODES = (_EQUAL, _INTERVAL, _FREE)
_SCENARIO_LOWER = (0.3, -0.5, 0.0)
_SCENARIO_UPPER = (0.0, 1.0, 0.0)
# The values column 0 is EQUAL to across a batch of scenarios: scenario k of a
# batch of K takes the k-th of K values equally spaced on this range.
_BATCH_EQUAL_RANGE = (-0.8, 0.8)
_BATCH_SIZE = 3
# One more scenario than a figure shows (8).
_TOO_MANY_SCENARIOS = 9

_VALID_DATA_ROWS = 5

_JOINT_PAIR_GRID_VIEWS = ("PDF", "CDF", "SF")
_SINGLE_VARIABLE_VIEWS = ("PDF", "CDF", "SF")

# Values that aren't plot types: only a member of the copula's or the single
# metalog's plot-type enum is one, even when a bare value equals a member's.
_NOT_PLOT_TYPES = (
    ("int_equal_to_a_member", 2),
    ("bool", True),
    ("str", "pdf"),
    ("none", None),
    ("int_equal_to_no_member", 7),
)

# The sampling settings ``rvs`` itself rejects, and the errors it raises for
# them: a size above ``max_draws`` (an ``AssertionError``) and a seed that
# isn't an integer (a ``TypeError``). A size that isn't positive can't be put
# in the settings at all, and any integer seed or HDR coordinate is accepted.
_REJECTED_SAMPLING_SETTINGS = (
    (
        "size_above_max_draws",
        MetalogRandomVariableParameters(
            prng_params=JaxUniformDistributionParameters(seed=1), size=11, max_draws=10
        ),
    ),
    (
        "seed_not_an_integer",
        MetalogRandomVariableParameters(
            prng_params=JaxUniformDistributionParameters(seed=1.5), size=10
        ),
    ),
)
_SAMPLING_ERRORS = (AssertionError, TypeError)


def _plot_option(name: str) -> Any:
    """Look up a member of ``CopulaPlotOptions`` by name.

    Args:
        name: The member's name, such as ``"SAMPLES"``.

    Returns:
        Any: The member.
    """
    return copula_enums.CopulaPlotOptions[name]


def _plot_scale(name: str) -> Any:
    """Look up a member of ``CopulaPlotScale`` by name.

    Args:
        name: The member's name, ``"DATA"`` or ``"COPULA"``.

    Returns:
        Any: The member.
    """
    return copula_enums.CopulaPlotScale[name]


def _normal_data(shape: tuple[int, ...]) -> np.ndarray:
    """Standard normal columns with one correlation between every pair.

    Args:
        shape: The shape of the data, (n, d) or (B, n, d).

    Returns:
        np.ndarray: The float64 data.
    """
    rng = np.random.default_rng(_DATA_SEED)
    shared = rng.standard_normal((*shape[:-1], 1))
    own = rng.standard_normal(shape)
    return np.sqrt(_CORRELATION) * shared + np.sqrt(1.0 - _CORRELATION) * own


@functools.cache
def _model(family: str) -> MetalogCopula:
    """The 3-variable model of a family, fitted to 200 rows.

    Args:
        family: The name of the ``CopulaFamily`` member.

    Returns:
        MetalogCopula: The fitted model, with variable IDs 101, 205 and 330.
    """
    data = jnp.asarray(_normal_data((_NUM_ROWS, _DIM)))
    return fit_copula(data, _MARGINAL, _IDS, family=CopulaFamily[family])


@functools.cache
def _wide_model() -> MetalogCopula:
    """A 12-variable empirical beta model: more variables than one pair grid shows.

    Returns:
        MetalogCopula: The fitted model, with variable IDs 101 to 112.
    """
    data = jnp.asarray(_normal_data((_NUM_ROWS, _WIDE_DIM)))
    return fit_copula(data, _MARGINAL, _WIDE_IDS)


@functools.cache
def _batched_model() -> MetalogCopula:
    """A batched model: four fits of 1,000 rows and 3 columns in one call.

    Returns:
        MetalogCopula: The model with a leading axis of 4 on every leaf.
    """
    return fit_copula(jnp.asarray(_normal_data(_FIT_BATCH_SHAPE)), _MARGINAL, _IDS)


def _condition_arrays(count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The (count, 3) conditions of a batch of scenarios.

    Every scenario has column 0 EQUAL, column 1 in one INTERVAL and column 2
    FREE, and scenario k has its own EQUAL value.

    Args:
        count: The number of scenarios.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: ``modes``, ``lower`` and
        ``upper``, each of shape (count, 3).
    """
    modes = np.tile(np.asarray(_SCENARIO_MODES), (count, 1))
    lower = np.tile(np.asarray(_SCENARIO_LOWER), (count, 1))
    upper = np.tile(np.asarray(_SCENARIO_UPPER), (count, 1))
    lower[:, _EQUAL_COLUMN] = np.linspace(*_BATCH_EQUAL_RANGE, count)
    return modes, lower, upper


@functools.cache
def _scenario_batch(count: int) -> ConditionalMetalogCopula:
    """A batch of scenarios of the 3-variable empirical beta model.

    Args:
        count: The number of scenarios.

    Returns:
        ConditionalMetalogCopula: The scenarios, from (count, 3) conditions.
    """
    return _model(_EMPIRICAL_BETA).condition(*_condition_arrays(count))


@functools.cache
def _subject(name: str) -> Any:
    """The model or scenario a request is made on.

    Args:
        name: One of the names above, such as ``_SCENARIO``.

    Returns:
        Any: The model or the scenario, built once.
    """
    beta = functools.partial(_model, _EMPIRICAL_BETA)
    one_condition = (_SCENARIO_MODES, _SCENARIO_LOWER, _SCENARIO_UPPER)
    builders: dict[str, Callable[[], Any]] = {
        _BETA_MODEL: beta,
        _T_MODEL: functools.partial(_model, _STUDENT_T),
        _WIDE_MODEL: _wide_model,
        _SCENARIO: lambda: beta().condition(*one_condition),
        _SCENARIO_BATCH: functools.partial(_scenario_batch, _BATCH_SIZE),
        _ALL_EQUAL_SCENARIO: lambda: beta().condition(
            (_EQUAL,) * _DIM, _SCENARIO_LOWER, _SCENARIO_UPPER
        ),
        _BATCHED_MODEL: _batched_model,
        _BATCHED_MODEL_SCENARIO: lambda: _batched_model().condition(*one_condition),
    }
    return builders[name]()


def _unfitted_model() -> MetalogCopula:
    """The 3-variable empirical beta model with a marginal that has no coefficients.

    Returns:
        MetalogCopula: The model, whose first marginal isn't fitted.
    """
    model = _model(_EMPIRICAL_BETA)
    unfitted = model.marginals[0].replace(a=jnp.zeros((0,)))
    return model.replace(marginals=(unfitted, *model.marginals[1:]))


def _valid_data() -> np.ndarray:
    """Data a samples figure of a 3-variable model accepts: 5 finite rows.

    Returns:
        np.ndarray: The (5, 3) float64 data.
    """
    return _normal_data((_VALID_DATA_ROWS, _DIM))


def _data_with(value: float) -> np.ndarray:
    """Valid data with one entry replaced.

    Args:
        value: The replacement, such as ``nan``.

    Returns:
        np.ndarray: The (5, 3) data holding ``value`` in its second row.
    """
    data = _valid_data()
    data[1, 2] = value
    return data


def _plot_with_a_traced_leaf(shift: jax.Array) -> jax.Array:
    """Plot a model one of whose leaves depends on the argument.

    Under ``jax.jit``, ``jax.vmap`` or ``jax.grad`` of this function the first
    marginal's coefficients are a tracer when ``plot`` is called.

    Args:
        shift: A float scalar added to the first marginal's coefficients.

    Returns:
        jax.Array: ``shift``, so that every transform has an output.
    """
    model = _model(_EMPIRICAL_BETA)
    moved = model.marginals[0].replace(a=model.marginals[0].a + shift)
    traced = model.replace(marginals=(moved, *model.marginals[1:]))
    traced.plot(_plot_option("SAMPLES"))
    return shift


def _figure_text(figure: go.Figure) -> str:
    """Everything a figure holds, as one JSON string.

    Args:
        figure: The figure.

    Returns:
        str: The figure's JSON text, with non-ASCII characters escaped.
    """
    return json.dumps(json.loads(figure.to_json()))


def _plot_outcome(subject: Any, plot_option: object) -> tuple[str, Any]:
    """What a valid request gives: the figure, or the error of a view not built.

    Args:
        subject: The model or the scenario.
        plot_option: The plot type.

    Returns:
        tuple[str, Any]: ``("figure", figure.to_dict())``, or ``("not built",
        message)`` when the view raises ``NotImplementedError``.
    """
    try:
        figure = subject.plot(plot_option)
    except NotImplementedError as error:
        return "not built", str(error)
    return "figure", figure.to_dict()


class PlotValidationTest(parameterized.TestCase):
    """Every rejected plot request, and what a valid request gives."""

    @contextlib.contextmanager
    def _assert_rejected(
        self, error: type[Exception], *fragments: str
    ) -> Iterator[None]:
        """Assert the block raises an error naming the problem and displays nothing.

        Args:
            error: The type of error the block must raise.
            *fragments: Text the message must contain, compared without regard
                to case.

        Yields:
            None: While the block runs, with ``Figure.show`` recorded.
        """
        with (
            mock.patch.object(go.Figure, "show", autospec=True) as show,
            self.assertRaises(error) as caught,
        ):
            yield
        message = str(caught.exception).lower()
        for fragment in fragments:
            self.assertIn(fragment.lower(), message)
        show.assert_not_called()

    def _assert_view_not_built(
        self, subject: Any, option: str, *fragments: str, **arguments: object
    ) -> None:
        """Assert a valid request raises ``NotImplementedError`` naming its view.

        Args:
            subject: The model or the scenario.
            option: The name of the ``CopulaPlotOptions`` member.
            *fragments: Text the message must contain; the view's name when
                none is given.
            **arguments: The request's keyword arguments.
        """
        with self._assert_rejected(NotImplementedError, *(fragments or (option,))):
            subject.plot(_plot_option(option), **arguments)

    # A model that can't be plotted at all.

    def test_unfitted_marginal_raises_not_fitted_error(self) -> None:
        """A model with a marginal that has no coefficients isn't fitted."""
        model = _unfitted_model()

        with self._assert_rejected(NotFittedError, "fit"):
            model.plot(_plot_option("SAMPLES"))

    @parameterized.named_parameters(
        ("jit", jax.jit, 0.0),
        ("vmap", jax.vmap, (0.0, 0.0)),
        ("grad", jax.grad, 0.0),
    )
    def test_call_inside_a_jax_transform_is_rejected(
        self, transform: Callable[..., Any], shift: float | Sequence[float]
    ) -> None:
        """A model with a traced leaf can't be plotted.

        Args:
            transform: The JAX transform the call is made inside.
            shift: The transformed function's argument.
        """
        transformed = transform(_plot_with_a_traced_leaf)

        with self._assert_rejected(ValueError, "jax"):
            transformed(jnp.asarray(shift))

    @parameterized.named_parameters(
        ("model", _BATCHED_MODEL),
        ("scenario_of_one", _BATCHED_MODEL_SCENARIO),
    )
    def test_batched_model_is_rejected(self, name: str) -> None:
        """A batched model, or a scenario of one, says to plot one model of it.

        Args:
            name: The name of the batched model or of its scenario.
        """
        subject = _subject(name)

        with self._assert_rejected(ValueError, "one model of the batch"):
            subject.plot(_plot_option("CDF"))

    # The plot type and the scale.

    @parameterized.named_parameters(
        (f"{subject}_{value_name}", subject, value)
        for subject in (_BETA_MODEL, _T_MODEL, _SCENARIO)
        for value_name, value in _NOT_PLOT_TYPES
    )
    def test_value_that_is_not_a_plot_type_is_rejected(
        self, name: str, plot_option: object
    ) -> None:
        """Only a member of either plot-type enum is a plot type.

        Args:
            name: The name of the model or scenario.
            plot_option: A value that isn't a member of either enum.
        """
        subject = _subject(name)

        with self._assert_rejected(ValueError, "plot_option"):
            subject.plot(plot_option)

    @parameterized.named_parameters(
        ("model_int_equal_to_a_member", _BETA_MODEL, 1),
        ("model_str", _BETA_MODEL, "copula"),
        ("scenario_int_equal_to_a_member", _SCENARIO, 0),
    )
    def test_value_that_is_not_a_scale_is_rejected(
        self, name: str, scale: object
    ) -> None:
        """Only a member of the scale enum is a scale.

        Args:
            name: The name of the model or scenario.
            scale: A value that isn't a member of the enum.
        """
        subject = _subject(name)

        with self._assert_rejected(ValueError, "scale"):
            subject.plot(_plot_option("CDF"), scale=scale)

    # Batches of scenarios.

    def test_more_scenarios_than_the_limit_are_rejected(self) -> None:
        """A batch of 9 scenarios is one more than a figure shows."""
        scenarios = _scenario_batch(_TOO_MANY_SCENARIOS)

        with self._assert_rejected(ValueError, "scenario", "8"):
            scenarios.plot(_plot_option("CDF"))

    def test_samples_of_a_batch_of_scenarios_are_rejected(self) -> None:
        """The samples view takes one scenario, not a batch."""
        scenarios = _subject(_SCENARIO_BATCH)

        with self._assert_rejected(ValueError, "scenario", "SAMPLES"):
            scenarios.plot(_plot_option("SAMPLES"))

    # The variables.

    @parameterized.named_parameters(
        ("empty", []),
        ("repeated", [0, 1, 0]),
        ("not_integers", [0.0, 1.0]),
        ("negative", [0, -1]),
        ("equal_to_the_number_of_variables", [0, _DIM]),
    )
    def test_bad_variables_are_rejected(self, variables: list[Any]) -> None:
        """A selection must be distinct integer positions from 0 to d - 1.

        Args:
            variables: The rejected selection.
        """
        model = _subject(_BETA_MODEL)

        with self._assert_rejected(ValueError, "variables"):
            model.plot(_plot_option("SAMPLES"), variables=variables)

    @parameterized.named_parameters(
        ("empty", []),
        ("repeated", [1, 1]),
        ("not_integers", [1.0]),
        ("negative", [-1]),
        ("equal_to_the_number_of_variables", [_DIM]),
    )
    def test_bad_variables_of_a_scenario_are_rejected(
        self, variables: list[Any]
    ) -> None:
        """A scenario's selection must be distinct positions from 0 to d - 1.

        Args:
            variables: The rejected selection.
        """
        scenario = _subject(_SCENARIO)

        with self._assert_rejected(ValueError, "variables"):
            scenario.plot(_plot_option("CDF"), variables=variables)

    @parameterized.named_parameters(
        (option.lower(), option) for option in ("SAMPLES", *_JOINT_PAIR_GRID_VIEWS)
    )
    def test_pair_grid_of_one_variable_is_rejected(self, option: str) -> None:
        """A pair grid needs at least two variables.

        Args:
            option: The name of a plot type drawn as a pair grid.
        """
        model = _subject(_BETA_MODEL)

        with self._assert_rejected(ValueError, "variables"):
            model.plot(_plot_option(option), variables=[1])

    @parameterized.named_parameters(
        ("by_default", None),
        ("by_selection", list(range(9))),
    )
    def test_pair_grid_of_nine_variables_is_rejected(
        self, variables: list[int] | None
    ) -> None:
        """Nine variables are one more than a pair grid shows.

        The message states the limit of 8, points to ``variables`` to choose
        fewer, and names ``DEPENDENCE`` as the view of every variable.

        Args:
            variables: The selection, or None for all 12 variables.
        """
        model = _subject(_WIDE_MODEL)

        with self._assert_rejected(ValueError, "8", "variables", "DEPENDENCE"):
            model.plot(_plot_option("SAMPLES"), variables=variables)

    def test_dependence_of_one_variable_is_rejected(self) -> None:
        """The dependence view needs at least two variables."""
        model = _subject(_BETA_MODEL)

        with self._assert_rejected(ValueError, "variables"):
            model.plot(_plot_option("DEPENDENCE"), variables=[1])

    # The labels.

    @parameterized.named_parameters(
        ("too_few", None, ["a", "b"]),
        ("too_many", None, ["a", "b", "c", "d"]),
        ("not_one_per_selected_variable", [2, 0], ["a", "b", "c"]),
    )
    def test_labels_of_the_wrong_length_are_rejected(
        self, variables: list[int] | None, labels: list[str]
    ) -> None:
        """There must be one label per plotted variable.

        Args:
            variables: The selection, or None for all 3 variables.
            labels: Labels that don't number the plotted variables.
        """
        model = _subject(_BETA_MODEL)

        with self._assert_rejected(ValueError, "labels"):
            model.plot(_plot_option("SAMPLES"), variables=variables, labels=labels)

    def test_labels_of_the_wrong_length_for_a_scenario_are_rejected(self) -> None:
        """A scenario needs one label per plotted variable too."""
        scenario = _subject(_SCENARIO)

        with self._assert_rejected(ValueError, "labels"):
            scenario.plot(_plot_option("CDF"), labels=["a", "b"])

    @parameterized.named_parameters(
        ("too_few", ["low", "high"]),
        ("too_many", ["low", "middle", "high", "extra"]),
    )
    def test_scenario_labels_of_the_wrong_length_are_rejected(
        self, scenario_labels: list[str]
    ) -> None:
        """There must be one scenario label per scenario of a batch.

        Args:
            scenario_labels: Labels that don't number the 3 scenarios.
        """
        scenarios = _subject(_SCENARIO_BATCH)

        with self._assert_rejected(ValueError, "scenario_labels"):
            scenarios.plot(_plot_option("CDF"), scenario_labels=scenario_labels)

    def test_scenario_labels_for_a_single_scenario_are_rejected(self) -> None:
        """Scenario labels name the scenarios of a batch, not a single one."""
        scenario = _subject(_SCENARIO)

        with self._assert_rejected(ValueError, "scenario_labels"):
            scenario.plot(_plot_option("CDF"), scenario_labels=["base"])

    # The resolution.

    @parameterized.named_parameters(
        ("below_the_smallest", 7),
        ("above_the_largest", 129),
        ("float", 32.0),
        ("bool", True),
    )
    def test_bad_resolution_is_rejected(self, resolution: object) -> None:
        """The resolution is an integer from 8 to 128.

        Args:
            resolution: The rejected resolution.
        """
        model = _subject(_BETA_MODEL)

        with self._assert_rejected(ValueError, "resolution"):
            model.plot(_plot_option("PDF"), resolution=resolution)

    @parameterized.named_parameters(
        ("with_samples", _BETA_MODEL, "SAMPLES"),
        ("with_dependence", _BETA_MODEL, "DEPENDENCE"),
        ("to_a_scenario", _SCENARIO, "CDF"),
    )
    def test_resolution_that_does_not_apply_is_rejected(
        self, name: str, option: str
    ) -> None:
        """A valid resolution is rejected where no grid is drawn.

        Args:
            name: The name of the model or scenario.
            option: The name of the plot type.
        """
        subject = _subject(name)

        with self._assert_rejected(ValueError, "resolution"):
            subject.plot(_plot_option(option), resolution=32)

    # The sampling settings.

    @parameterized.named_parameters(
        ("model_pdf", _BETA_MODEL, "PDF"),
        ("model_dependence", _BETA_MODEL, "DEPENDENCE"),
        ("scenario_pdf", _SCENARIO, "PDF"),
    )
    def test_sampling_settings_that_do_not_apply_are_rejected(
        self, name: str, option: str
    ) -> None:
        """Valid sampling settings are rejected by a view that draws no samples.

        Args:
            name: The name of the model or scenario.
            option: The name of the plot type.
        """
        subject = _subject(name)
        rv_params = MetalogRandomVariableParameters(
            prng_params=JaxUniformDistributionParameters(seed=1), size=10
        )

        with self._assert_rejected(ValueError, "rv_params"):
            subject.plot(_plot_option(option), rv_params=rv_params)

    @parameterized.named_parameters(("model", _BETA_MODEL), ("scenario", _SCENARIO))
    def test_sampling_settings_of_another_type_are_rejected(self, name: str) -> None:
        """The random source alone isn't the sampling settings.

        Args:
            name: The name of the model or scenario.
        """
        subject = _subject(name)
        prng_params = JaxUniformDistributionParameters(seed=1)

        with self._assert_rejected(ValueError, "rv_params"):
            subject.plot(_plot_option("SAMPLES"), rv_params=prng_params)

    @parameterized.named_parameters(
        (f"{subject}_{setting}", subject, rv_params)
        for subject in (_BETA_MODEL, _T_MODEL, _SCENARIO)
        for setting, rv_params in _REJECTED_SAMPLING_SETTINGS
    )
    def test_settings_the_sampling_operation_rejects_carry_its_message(
        self, name: str, rv_params: MetalogRandomVariableParameters
    ) -> None:
        """Settings ``rvs`` rejects are rejected with the message ``rvs`` gives.

        Args:
            name: The name of the model or scenario.
            rv_params: Sampling settings the subject's ``rvs`` rejects.
        """
        subject = _subject(name)
        with self.assertRaises(_SAMPLING_ERRORS) as sampling:
            subject.rvs(rv_params)

        with self._assert_rejected(ValueError, str(sampling.exception)):
            subject.plot(_plot_option("SAMPLES"), rv_params=rv_params)

    # The data.

    @parameterized.named_parameters(
        ("two_columns", _normal_data((_VALID_DATA_ROWS, 2))),
        ("nan", _data_with(np.nan)),
        ("infinity", _data_with(np.inf)),
        ("no_rows", np.zeros((0, _DIM))),
        ("one_axis", np.zeros(_DIM)),
    )
    def test_bad_data_is_rejected(self, data: np.ndarray) -> None:
        """Data are finite, with at least one row and one column per variable.

        Args:
            data: The rejected data.
        """
        model = _subject(_BETA_MODEL)

        with self._assert_rejected(ValueError, "data"):
            model.plot(_plot_option("SAMPLES"), data=data)

    @parameterized.named_parameters(
        ("with_cdf", _BETA_MODEL, "CDF"),
        ("with_dependence", _BETA_MODEL, "DEPENDENCE"),
        ("to_a_scenario", _SCENARIO, "SAMPLES"),
    )
    def test_data_that_does_not_apply_is_rejected(self, name: str, option: str) -> None:
        """Valid data are rejected by every view but a joint model's samples.

        Args:
            name: The name of the model or scenario.
            option: The name of the plot type.
        """
        subject = _subject(name)

        with self._assert_rejected(ValueError, "data"):
            subject.plot(_plot_option(option), data=_valid_data())

    # What a scenario doesn't take.

    def test_copula_scale_of_a_scenario_is_rejected(self) -> None:
        """A scenario is drawn on the variables' own scales only."""
        scenario = _subject(_SCENARIO)

        with self._assert_rejected(ValueError, "scale"):
            scenario.plot(_plot_option("CDF"), scale=_plot_scale("COPULA"))

    def test_dependence_of_a_scenario_is_rejected(self) -> None:
        """A scenario has no dependence view."""
        scenario = _subject(_SCENARIO)

        with self._assert_rejected(ValueError, "DEPENDENCE"):
            scenario.plot(_plot_option("DEPENDENCE"))

    def test_samples_with_every_plotted_variable_equal_are_rejected(self) -> None:
        """A scenario's samples need a plotted variable that isn't EQUAL."""
        scenario = _subject(_SCENARIO)

        with self._assert_rejected(ValueError, "EQUAL"):
            scenario.plot(_plot_option("SAMPLES"), variables=[_EQUAL_COLUMN])

    def test_samples_with_every_variable_equal_are_rejected(self) -> None:
        """A scenario in which every variable is EQUAL has no samples view."""
        scenario = _subject(_ALL_EQUAL_SCENARIO)

        with self._assert_rejected(ValueError, "EQUAL"):
            scenario.plot(_plot_option("SAMPLES"))

    # Valid requests: the defaults.

    def test_default_labels_give_the_position_and_the_variable_id(self) -> None:
        """A variable is named ``column 0 (ID 101)`` by default."""
        model = _subject(_BETA_MODEL)
        try:
            figure = model.plot(_plot_option("SAMPLES"))
        except NotImplementedError:
            self.skipTest("a joint model's samples view isn't built yet")

        text = _figure_text(figure)
        for position, variable_id in enumerate(_IDS):
            self.assertIn(f"column {position} (ID {variable_id})", text)

    def test_default_scenario_names_give_the_position(self) -> None:
        """The scenarios of a batch are named ``scenario 0`` onwards by default."""
        scenarios = _subject(_SCENARIO_BATCH)
        try:
            figure = scenarios.plot(_plot_option("CDF"))
        except NotImplementedError:
            self.skipTest("a scenario's cumulative view isn't built yet")

        text = _figure_text(figure)
        for position in range(_BATCH_SIZE):
            self.assertIn(f"scenario {position}", text)

    @parameterized.named_parameters(
        (f"{subject}_{option.lower()}", subject, option)
        for subject in (_BETA_MODEL, _T_MODEL, _SCENARIO)
        for option in _SINGLE_VARIABLE_VIEWS
    )
    def test_single_metalog_plot_type_selects_the_view_of_its_name(
        self, name: str, option: str
    ) -> None:
        """A ``MetalogPlotOptions`` member gives what the copula's member gives.

        Both give the same figure, or while the view isn't built, the same
        error naming it.

        Args:
            name: The name of the model or scenario.
            option: The name both enums give the plot type.
        """
        subject = _subject(name)

        shared = _plot_outcome(subject, MetalogPlotOptions[option])

        self.assertEqual(shared, _plot_outcome(subject, _plot_option(option)))

    # Valid requests: views that aren't built yet. Each view's own tests
    # replace its case here when the view is built.

    @parameterized.named_parameters(
        (f"{subject}_{scale.lower()}", subject, scale)
        for subject in (_BETA_MODEL, _T_MODEL)
        for scale in ("DATA", "COPULA")
    )
    def test_joint_samples_view_is_not_built_yet(self, name: str, scale: str) -> None:
        """A valid request for a joint model's samples names the view.

        Args:
            name: The name of the model.
            scale: The name of the scale.
        """
        self._assert_view_not_built(_subject(name), "SAMPLES", scale=_plot_scale(scale))

    @parameterized.named_parameters(
        (f"{subject}_{option.lower()}", subject, option)
        for subject in (_BETA_MODEL, _T_MODEL)
        for option in (*_JOINT_PAIR_GRID_VIEWS, "DEPENDENCE")
    )
    def test_joint_exact_view_is_not_built_yet(self, name: str, option: str) -> None:
        """A valid request for a joint model's exact view names the view.

        Args:
            name: The name of the model.
            option: The name of the plot type.
        """
        self._assert_view_not_built(_subject(name), option)

    def test_joint_dependence_view_of_twelve_variables_is_not_built_yet(self) -> None:
        """The dependence view has no limit on the number of variables."""
        self._assert_view_not_built(_subject(_WIDE_MODEL), "DEPENDENCE")

    @parameterized.named_parameters(
        (f"{subject}_{option.lower()}", subject, option)
        for subject in (_SCENARIO, _SCENARIO_BATCH, _ALL_EQUAL_SCENARIO)
        for option in _SINGLE_VARIABLE_VIEWS
    )
    def test_scenario_curve_view_is_not_built_yet(self, name: str, option: str) -> None:
        """A valid request for a scenario's curves names the view.

        Args:
            name: The name of the scenario or of the batch of scenarios.
            option: The name of the plot type.
        """
        self._assert_view_not_built(_subject(name), option)

    def test_scenario_samples_view_is_not_built_yet(self) -> None:
        """A valid request for one scenario's samples names the view."""
        self._assert_view_not_built(_subject(_SCENARIO), "SAMPLES")

    def test_data_overlay_is_not_built_yet(self) -> None:
        """Valid data given with a joint model's samples names the overlay."""
        self._assert_view_not_built(
            _subject(_BETA_MODEL), "SAMPLES", "data", data=_valid_data()
        )


if __name__ == "__main__":
    absltest.main()
