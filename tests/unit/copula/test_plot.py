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

The samples class checks the samples view of a joint model against the model
itself: the plotted points against ``model.rvs`` and ``model.copula_rvs`` for
the same sampling settings, and each diagonal panel's density curve against
the marginal's own quantile and density, or on the copula scale against the
copula's one-variable margin. It reads a figure by where its panels sit: row 0
is the top and column 0 the left, pair panel (r, c) is below the diagonal, and
a diagonal panel holds the histogram and one curve drawn as a line.

The models are small (200 rows, 5-term unbounded marginals) and cached, so the
module compiles little. The samples class adds models with 7-term
marginals, the fewest terms at which the two term orders differ, whose columns
take every boundedness type with either term order between them. Each figure
is drawn once, with the model's own samples for its settings, and shared by
the cases that read it.
"""

import contextlib
import functools
import itertools
import json
import logging
from collections.abc import Callable, Iterator, Sequence
from typing import Any, NamedTuple
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import plotly.graph_objects as go
from absl.testing import absltest, parameterized
from scipy import special

from metalog_jax.base import (
    MetalogBoundedness,
    MetalogFitMethod,
    MetalogParameters,
    MetalogRandomVariableParameters,
)
from metalog_jax.base.enums import MetalogPlotOptions
from metalog_jax.copula import enums as copula_enums
from metalog_jax.copula.base import ConditionalMetalogCopula, MetalogCopula
from metalog_jax.copula.enums import (
    ConditionMode,
    CopulaFamily,
    _PlotCurve,
    _PlotResolution,
    _PlotSampling,
)
from metalog_jax.copula.fit import fit_copula
from metalog_jax.feasibility import TermOrder
from metalog_jax.utils import (
    HDRPRNGParameters,
    JaxUniformDistributionParameters,
    NotFittedError,
)
from tests.unit.copula import reference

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


# The models of the samples class. Seven terms are the fewest at which the two
# term orders differ.
_SAMPLES_NUM_TERMS = 7
_FAMILIES = (_EMPIRICAL_BETA, _STUDENT_T)
_PAIR_DIM = 2
_SAMPLES_DIMS = (_PAIR_DIM, _DIM)
_UNBOUNDED = MetalogBoundedness.UNBOUNDED.name
_METALOG_2 = TermOrder.METALOG_2.name
_DATA_SCALE = "DATA"
_COPULA_SCALE = "COPULA"
# Another row count in the power-of-two band of 200 rows (129 to 256).
_SAME_BAND_NUM_ROWS = 230
_OTHER_IDS = (17, 42, 58)
# Rounding standard normal data to multiples of 1/4 leaves about 20 distinct
# values in a column of 200 rows, so every column has ties and its margin on
# the copula scale isn't uniform.
_TIE_GRID = 4.0
# The upper bound of a BOUNDED marginal. Every other bound a marginal uses is 0.
_BOUNDED_UPPER = 1.0

# Increasing maps from the real line into each boundedness type's support with
# those bounds: the identity, exp onto (0, inf), z -> -exp(-z) onto (-inf, 0),
# and the logistic function onto (0, 1).
_TO_SUPPORT: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    _UNBOUNDED: lambda z: z,
    MetalogBoundedness.STRICTLY_LOWER_BOUND.name: np.exp,
    MetalogBoundedness.STRICTLY_UPPER_BOUND.name: lambda z: -np.exp(-z),
    MetalogBoundedness.BOUNDED.name: special.expit,
}

# A selection that reorders the plotted variables of a 3-variable model, and
# the three variables shown of the 12-variable model.
_REORDERED = (2, 0)
_WIDE_SELECTION = (0, 3, 7)

# Sampling settings, by name. The first is what the view uses when given none.
_DEFAULT_SETTINGS = "default"
_HDR_SETTINGS = "hdr"
_OTHER_JAX_SETTINGS = "jax_other_seed_and_size"
_NEW_SEED_SETTINGS = "jax_new_seed"
_OTHER_SIZE = 300
_OTHER_SEED = 7
_NEW_SEED = 11
_HDR_FIRST_TRIAL = 3

# A point on a copula-scale curve sits at a grid line or at an end of the
# window, each a probability of at most 1 built from a few float64 operations,
# so two ways of computing it agree far inside an absolute 1e-12, and
# neighboring grid lines are 0.03 apart.
_PROBABILITY_ATOL = 1e-12

# The empirical beta margin's probability of a grid step is within an absolute
# 2e-10 of the difference of scipy's betainc means at the step's two grid
# lines: each of the two margin values is within 1e-10. The density drawn is
# that probability divided by the step's width, so it is within 2e-10 divided
# by the width: about 6.4e-9 at the default 32 steps across (0.001, 0.999).
_STEP_PROBABILITY_ATOL = 2e-10

_COMPILE_MESSAGE = "Compiling "

# An axis with no domain spans the whole figure.
_WHOLE_DOMAIN = (0.0, 1.0)
# Two axes are in one row or column when their domains start at the same
# place, compared to this many decimals (far finer than the gap between the
# panels of an 8 by 8 grid, and coarser than rounding in the layout).
_DOMAIN_DECIMALS = 9


# Every boundedness type with either term order.
_MARGINAL_SETTINGS = tuple(
    itertools.product(
        (member.name for member in MetalogBoundedness),
        (member.name for member in TermOrder),
    )
)


class _Fit(NamedTuple):
    """One fitted model of the samples class, by what it is fitted with.

    Attributes:
        family: The name of the ``CopulaFamily`` member.
        marginals: Each column's marginal settings, in column order: the names
            of its ``MetalogBoundedness`` and of its ``TermOrder``.
        ties: Whether the data is rounded so that every column has ties.
        num_rows: The number of rows of data.
        other_ids: Whether the variables take ``_OTHER_IDS`` and not ``_IDS``.
    """

    family: str
    marginals: tuple[tuple[str, str], ...]
    ties: bool = False
    num_rows: int = _NUM_ROWS
    other_ids: bool = False

    @property
    def dim(self) -> int:
        """The number of variables, 2 or 3."""
        return len(self.marginals)


def _plain_fit(family: str, dim: int) -> _Fit:
    """Describe the model of a family whose marginals are all unbounded.

    Args:
        family: The name of the ``CopulaFamily`` member.
        dim: The number of variables.

    Returns:
        _Fit: The description, with the default term order in every column.
    """
    return _Fit(family, ((_UNBOUNDED, _METALOG_2),) * dim)


def _marginal_sets(dim: int) -> tuple[tuple[tuple[str, str], ...], ...]:
    """Share the eight marginal settings out over models of one size.

    Args:
        dim: The number of variables of each model.

    Returns:
        tuple[tuple[tuple[str, str], ...], ...]: The columns' settings of
        each model: runs of ``dim`` settings of ``_MARGINAL_SETTINGS`` in
        order, the last run starting over from the first setting, so every
        setting is some column's. Four models of 2 variables, or three of 3.
    """
    total = len(_MARGINAL_SETTINGS)
    return tuple(
        tuple(_MARGINAL_SETTINGS[(first + column) % total] for column in range(dim))
        for first in range(0, total, dim)
    )


def _fit_name(fit: _Fit) -> str:
    """Name a model's test cases.

    Args:
        fit: The model's description.

    Returns:
        str: The family, the number of variables and the columns' settings,
        given once when they are all equal, for example
        ``student_t_2d_bounded_keelin_2016_and_bounded_metalog_2``.
    """
    all_equal = len(set(fit.marginals)) == 1
    marginals = fit.marginals[:1] if all_equal else fit.marginals
    settings = "_and_".join("_".join(marginal) for marginal in marginals)
    shortened = settings.replace("STRICTLY_", "").replace("_BOUND_", "_")
    name = f"{fit.family}_{fit.dim}d_{shortened}".lower()
    return f"{name}_ties" if fit.ties else name


# One model per family and number of variables with unbounded marginals, and
# models per family and number of variables whose columns take every
# boundedness type with either term order between them.
_PLAIN_FITS = tuple(
    _plain_fit(family, dim) for family in _FAMILIES for dim in _SAMPLES_DIMS
)
_ALL_FITS = tuple(
    _Fit(family, marginals)
    for family in _FAMILIES
    for dim in _SAMPLES_DIMS
    for marginals in _marginal_sets(dim)
)
_TIED_FIT = _plain_fit(_EMPIRICAL_BETA, _DIM)._replace(ties=True)

# The cases drawn with the default settings: every model on the variables' own
# scales, where the marginals enter, and the unbounded models on the copula
# scale, where no marginal does.
_DEFAULT_CASES = (
    *((f"{_fit_name(fit)}_own_scales", fit, _DATA_SCALE) for fit in _ALL_FITS),
    *((f"{_fit_name(fit)}_copula_scale", fit, _COPULA_SCALE) for fit in _PLAIN_FITS),
)
_SELECTION_CASES = tuple(case for case in _DEFAULT_CASES if case[1].dim == _DIM)


def _marginal_settings(boundedness: str, term_order: str) -> MetalogParameters:
    """The settings a column's marginal is fitted with.

    Args:
        boundedness: The name of the ``MetalogBoundedness`` member.
        term_order: The name of the ``TermOrder`` member.

    Returns:
        MetalogParameters: Seven terms, with lower bound 0 and, when BOUNDED,
        upper bound 1; STRICTLY_UPPER_BOUND's upper bound is 0.
    """
    bounded = boundedness == MetalogBoundedness.BOUNDED.name
    return MetalogParameters(
        boundedness=MetalogBoundedness[boundedness],
        method=MetalogFitMethod.Feasible,
        lower_bound=0.0,
        upper_bound=_BOUNDED_UPPER if bounded else 0.0,
        num_terms=_SAMPLES_NUM_TERMS,
        term_order=TermOrder[term_order],
    )


@functools.cache
def _samples_model(fit: _Fit) -> MetalogCopula:
    """The model of a description, fitted once.

    Args:
        fit: The model's description.

    Returns:
        MetalogCopula: The model, each column's 7-term marginal fitted to data
        that lies inside its support.
    """
    normal = _normal_data((fit.num_rows, fit.dim))
    if fit.ties:
        normal = np.round(normal * _TIE_GRID) / _TIE_GRID
    columns = [
        _TO_SUPPORT[boundedness](normal[:, column])
        for column, (boundedness, _) in enumerate(fit.marginals)
    ]
    entries = [_marginal_settings(*marginal) for marginal in fit.marginals]
    ids = (_OTHER_IDS if fit.other_ids else _IDS)[: fit.dim]
    return fit_copula(
        jnp.asarray(np.column_stack(columns)),
        entries,
        ids,
        family=CopulaFamily[fit.family],
    )


def _sampling_settings(name: str) -> MetalogRandomVariableParameters:
    """The sampling settings of a name, spelled out.

    Args:
        name: One of the settings' names above.

    Returns:
        MetalogRandomVariableParameters: The settings. ``_DEFAULT_SETTINGS``
        gives what the samples view uses when it is given none.
    """
    default_size = _PlotSampling.SAMPLE_SIZE.value
    default_source = JaxUniformDistributionParameters(seed=_PlotSampling.SEED.value)
    sources: dict[str, tuple[Any, int]] = {
        _DEFAULT_SETTINGS: (default_source, default_size),
        _HDR_SETTINGS: (HDRPRNGParameters(trial=_HDR_FIRST_TRIAL), _OTHER_SIZE),
        _OTHER_JAX_SETTINGS: (
            JaxUniformDistributionParameters(seed=_OTHER_SEED),
            _OTHER_SIZE,
        ),
        _NEW_SEED_SETTINGS: (
            JaxUniformDistributionParameters(seed=_NEW_SEED),
            default_size,
        ),
    }
    prng_params, size = sources[name]
    return MetalogRandomVariableParameters(prng_params=prng_params, size=size)


def _plot_samples(
    model: MetalogCopula,
    scale: str,
    settings: str = _DEFAULT_SETTINGS,
    variables: Sequence[int] | None = None,
) -> go.Figure:
    """Draw a model's samples view.

    Args:
        model: The model.
        scale: The name of the scale.
        settings: The name of the sampling settings; the default settings are
            requested by passing none.
        variables: The selection, or None for every variable.

    Returns:
        go.Figure: The figure ``plot`` returned.
    """
    rv_params = None if settings == _DEFAULT_SETTINGS else _sampling_settings(settings)
    selection = None if variables is None else list(variables)
    return model.plot(
        _plot_option("SAMPLES"),
        scale=_plot_scale(scale),
        variables=selection,
        rv_params=rv_params,
    )


def _model_samples(
    model: MetalogCopula, scale: str, settings: str = _DEFAULT_SETTINGS
) -> np.ndarray:
    """What the model's own sampling operation gives for a scale and settings.

    Args:
        model: The model.
        scale: The name of the scale: ``rvs`` samples the variables' own
            scales and ``copula_rvs`` the copula scale.
        settings: The name of the sampling settings.

    Returns:
        np.ndarray: The (size, d) samples of every variable of the model.
    """
    sampler = model.rvs if scale == _DATA_SCALE else model.copula_rvs
    return np.asarray(sampler(_sampling_settings(settings)))


class _Drawing(NamedTuple):
    """A model's samples view, and the model's own samples it must show.

    Attributes:
        figure: The figure of the first selection asked for.
        other: The figure of the second selection, or None when there is none.
        samples: The (size, d) samples of every variable, from the model's
            sampling operation with the figures' settings.
    """

    figure: go.Figure
    other: go.Figure | None
    samples: np.ndarray


def _draw(
    model: MetalogCopula,
    scale: str,
    settings: str,
    selections: Sequence[Sequence[int] | None],
) -> _Drawing:
    """Draw a model's samples view for one or two selections, and sample it.

    The figures and the samples are made together, so the sampler they share
    is compiled once: the test session clears JAX's compiled functions every
    few tests.

    Args:
        model: The model.
        scale: The name of the scale.
        settings: The name of the sampling settings.
        selections: One or two selections, each None for every variable.

    Returns:
        _Drawing: The figures and the model's own samples.
    """
    figures = [_plot_samples(model, scale, settings, chosen) for chosen in selections]
    other = figures[1] if len(figures) > 1 else None
    return _Drawing(figures[0], other, _model_samples(model, scale, settings))


@functools.cache
def _drawing(fit: _Fit, scale: str, settings: str = _DEFAULT_SETTINGS) -> _Drawing:
    """The samples view of a described model, drawn once per request.

    Args:
        fit: The model's description.
        scale: The name of the scale.
        settings: The name of the sampling settings.

    Returns:
        _Drawing: The figure of every variable, for a 3-variable model the
        figure of ``_REORDERED`` too, and the model's own samples.
    """
    selections = (None, _REORDERED) if fit.dim == _DIM else (None,)
    return _draw(_samples_model(fit), scale, settings, selections)


@functools.cache
def _wide_drawing() -> _Drawing:
    """The samples view of three variables of the 12-variable model, drawn once.

    Returns:
        _Drawing: The figure of ``_WIDE_SELECTION`` with the default settings,
        and the samples of all 12 variables.
    """
    return _draw(_wide_model(), _DATA_SCALE, _DEFAULT_SETTINGS, (_WIDE_SELECTION,))


def _figure_of(drawing: _Drawing, variables: Sequence[int] | None) -> go.Figure:
    """Pick a drawing's figure by its selection.

    Args:
        drawing: A drawing of a described model.
        variables: None for the figure of every variable, or ``_REORDERED``.

    Returns:
        go.Figure: The figure.
    """
    figure = drawing.figure if variables is None else drawing.other
    if figure is None:
        message = "only a 3-variable model is drawn with a reordered selection"
        raise ValueError(message)
    return figure


def _curve_probabilities() -> np.ndarray:
    """The probabilities a diagonal panel's curve is drawn at on a variable's scale.

    Returns:
        np.ndarray: ``_PlotCurve.CURVE_POINTS`` float64 probabilities equally
        spaced across ``_PlotCurve.WINDOW``, both ends included.
    """
    return np.linspace(*_PlotCurve.WINDOW.value, _PlotCurve.CURVE_POINTS.value)


def _grid_lines() -> np.ndarray:
    """The grid lines of a pair panel at the default resolution.

    Returns:
        np.ndarray: The (G + 1,) float64 probabilities that split the plotted
        window into G equal steps, both ends included.
    """
    low, high = _PlotCurve.WINDOW.value
    resolution = _PlotResolution.RESOLUTION.value
    return low + np.arange(resolution + 1) * (high - low) / resolution


def _reference_step_densities(fit: _Fit, variables: Sequence[int]) -> np.ndarray:
    """The empirical beta margin's average density over each grid step.

    The margin is the mean over the rows of ``scipy.special.betainc``, on the
    model's stored ranks without their padded rows.

    Args:
        fit: The description of an empirical beta model.
        variables: The plotted columns, in plotted order.

    Returns:
        np.ndarray: The (k, G) float64 averages: the margin's probability of
        each step between neighboring grid lines, divided by the step's width.
    """
    model: Any = _samples_model(fit)
    ranks = np.asarray(model.ranks)[: int(model.num_rows), list(variables)]
    lines = _grid_lines()
    margin = reference.empirical_beta_margin_cdf(ranks, lines)
    return (np.diff(margin, axis=0) / np.diff(lines)[:, None]).T


def _axis_id(trace: Any, letter: str) -> str:
    """Name the axis a trace is drawn on.

    Args:
        trace: A cartesian trace.
        letter: ``"x"`` for its horizontal axis, ``"y"`` for its vertical one.

    Returns:
        str: The axis' ID, for example ``"x"`` or ``"y3"``.
    """
    return getattr(trace, f"{letter}axis") or letter


def _layout_axis(figure: go.Figure, axis_id: str) -> Any:
    """Look an axis up in the layout by its ID.

    Args:
        figure: The figure.
        axis_id: The axis' ID, for example ``"x"`` or ``"y3"``.

    Returns:
        Any: The layout's axis object, for example ``figure.layout.yaxis3``.
    """
    return figure.layout[f"{axis_id[0]}axis{axis_id[1:]}"]


def _domain_start(figure: go.Figure, axis_id: str) -> float:
    """Say where an axis' domain starts.

    Args:
        figure: The figure.
        axis_id: The axis' ID.

    Returns:
        float: The start of its domain, 0 for an axis that spans the figure.
    """
    domain = _layout_axis(figure, axis_id).domain or _WHOLE_DOMAIN
    return round(domain[0], _DOMAIN_DECIMALS)


def _panels(figure: go.Figure) -> dict[tuple[int, int], list[Any]]:
    """Group a figure's traces by the panel they are drawn in.

    Args:
        figure: The figure.

    Returns:
        dict[tuple[int, int], list[Any]]: The traces of each panel that holds
        any, in the figure's trace order, keyed by (row, column) with row 0 at
        the top and column 0 at the left.
    """
    starts = [
        (
            _domain_start(figure, _axis_id(trace, "x")),
            _domain_start(figure, _axis_id(trace, "y")),
        )
        for trace in figure.data
    ]
    columns = sorted({x_start for x_start, _ in starts})
    rows = sorted({y_start for _, y_start in starts}, reverse=True)
    panels: dict[tuple[int, int], list[Any]] = {}
    for trace, (x_start, y_start) in zip(figure.data, starts, strict=True):
        panel = (rows.index(y_start), columns.index(x_start))
        panels.setdefault(panel, []).append(trace)
    return panels


@contextlib.contextmanager
def _compilations() -> Iterator[list[str]]:
    """Record what JAX compiles inside the block, from ``jax.log_compiles``.

    Yields:
        list[str]: The log message of each compilation, complete when the
        block ends.
    """
    messages: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda record: messages.append(record.getMessage())
    logger = logging.getLogger("jax")
    logger.addHandler(handler)
    try:
        with jax.log_compiles():
            yield messages
    finally:
        logger.removeHandler(handler)
        messages[:] = [m for m in messages if m.startswith(_COMPILE_MESSAGE)]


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


class JointSamplesViewTest(parameterized.TestCase):
    """The samples view of a joint model, against the model's own operations."""

    def _assert_plots(self, figure: go.Figure, samples: np.ndarray) -> None:
        """Assert a figure plots every sample of the given columns, bit for bit.

        Pair panel (r, c) must hold one series of points, with column c on its
        horizontal axis and column r on its vertical axis, and diagonal panel
        i a histogram of column i. No panel may be above the diagonal.

        Args:
            figure: A samples figure drawn without data.
            samples: The (size, k) plotted columns, in plotted order.
        """
        count = samples.shape[1]
        panels = _panels(figure)
        self.assertCountEqual(
            panels, [(row, column) for row in range(count) for column in range(row + 1)]
        )
        for (row, column), traces in panels.items():
            panel = f"panel ({row}, {column})"
            if row == column:
                histograms = [t for t in traces if isinstance(t, go.Histogram)]
                self.assertLen(histograms, 1, panel)
                np.testing.assert_array_equal(
                    histograms[0].x, samples[:, row], err_msg=panel
                )
                continue
            self.assertLen(traces, 1, panel)
            np.testing.assert_array_equal(traces[0].x, samples[:, column], panel)
            np.testing.assert_array_equal(traces[0].y, samples[:, row], panel)

    def _density_curves(self, figure: go.Figure, count: int) -> list[Any]:
        """Find the curve drawn over the histogram of each diagonal panel.

        Args:
            figure: A samples figure.
            count: The number of plotted variables.

        Returns:
            list[Any]: The one line trace of each diagonal panel, by position.
        """
        panels = _panels(figure)
        curves = []
        for position in range(count):
            traces = panels.get((position, position), [])
            lines = [t for t in traces if getattr(t, "mode", None) == "lines"]
            self.assertLen(lines, 1, f"diagonal panel {position}")
            curves.append(lines[0])
        return curves

    # The points.

    @parameterized.named_parameters(*_DEFAULT_CASES)
    def test_default_points_are_the_models_samples(self, fit: _Fit, scale: str) -> None:
        """With no settings, every sample of the default seed and size is plotted.

        Args:
            fit: The model's description.
            scale: The name of the scale.
        """
        drawing = _drawing(fit, scale)

        self.assertEqual(
            drawing.samples.shape, (_PlotSampling.SAMPLE_SIZE.value, fit.dim)
        )
        self._assert_plots(drawing.figure, drawing.samples)

    @parameterized.named_parameters(*_SELECTION_CASES)
    def test_reordered_selection_plots_those_columns_of_the_same_samples(
        self, fit: _Fit, scale: str
    ) -> None:
        """Variables 2 and 0 of 3 are those columns of the samples of all 3.

        Args:
            fit: The description of a 3-variable model.
            scale: The name of the scale.
        """
        drawing = _drawing(fit, scale)

        figure = _figure_of(drawing, _REORDERED)
        self._assert_plots(figure, drawing.samples[:, list(_REORDERED)])

    @parameterized.named_parameters(
        (f"{_fit_name(fit)}_{scale}_{settings}".lower(), fit, scale, settings)
        for fit in _PLAIN_FITS
        for scale in (_DATA_SCALE, _COPULA_SCALE)
        for settings in (_HDR_SETTINGS, _OTHER_JAX_SETTINGS)
    )
    def test_given_settings_plot_the_models_samples_for_them(
        self, fit: _Fit, scale: str, settings: str
    ) -> None:
        """Either random source, with its own seed and size, gives its samples.

        Args:
            fit: The model's description.
            scale: The name of the scale.
            settings: The name of the sampling settings.
        """
        drawing = _drawing(fit, scale, settings)

        self.assertEqual(drawing.samples.shape, (_OTHER_SIZE, fit.dim))
        self._assert_plots(drawing.figure, drawing.samples)

    @parameterized.named_parameters(
        (f"{_fit_name(fit)}_{settings}", fit, settings)
        for fit in _PLAIN_FITS
        for settings in (_DEFAULT_SETTINGS, _HDR_SETTINGS, _OTHER_JAX_SETTINGS)
    )
    def test_copula_scale_points_lie_in_the_unit_square(
        self, fit: _Fit, settings: str
    ) -> None:
        """Every coordinate plotted on the copula scale is in [0, 1].

        Args:
            fit: The model's description.
            settings: The name of the sampling settings.
        """
        figure = _drawing(fit, _COPULA_SCALE, settings).figure

        for (row, column), traces in _panels(figure).items():
            for trace in traces if row != column else []:
                points = np.concatenate([trace.x, trace.y])
                self.assertTrue(np.all((points >= 0.0) & (points <= 1.0)))

    def test_selection_of_twelve_variables_plots_the_chosen_three_in_order(
        self,
    ) -> None:
        """Variables 0, 3 and 7 of 12 are plotted, the first across the top row."""
        drawing = _wide_drawing()

        self.assertEqual(drawing.samples.shape[1], _WIDE_DIM)
        self._assert_plots(drawing.figure, drawing.samples[:, list(_WIDE_SELECTION)])

    def test_selection_of_twelve_variables_is_labelled_in_order(self) -> None:
        """Each diagonal panel's axis names its variable's position and ID."""
        figure = _wide_drawing().figure

        curves = self._density_curves(figure, len(_WIDE_SELECTION))
        titles = [_layout_axis(figure, _axis_id(c, "x")).title.text for c in curves]
        self.assertEqual(
            titles, [f"column {v} (ID {_WIDE_IDS[v]})" for v in _WIDE_SELECTION]
        )

    # The diagonal panels' density curves.

    @parameterized.named_parameters(
        *((f"{_fit_name(fit)}_every_variable", fit, None) for fit in _ALL_FITS),
        *(
            (f"{_fit_name(fit)}_reordered", fit, _REORDERED)
            for fit in _ALL_FITS
            if fit.dim == _DIM
        ),
    )
    def test_own_scale_curve_is_the_marginals_quantile_and_density(
        self, fit: _Fit, variables: tuple[int, ...] | None
    ) -> None:
        """Each curve is the marginal's ``ppf(p)`` against its ``pdf(p)``.

        ``p`` is 201 probabilities equally spaced from 0.001 to 0.999, and the
        curve is identical, bit for bit, to what the marginal itself returns.

        Args:
            fit: The model's description.
            variables: The selection, or None for every variable.
        """
        figure = _figure_of(_drawing(fit, _DATA_SCALE), variables)

        plotted = range(fit.dim) if variables is None else variables
        curves = self._density_curves(figure, len(plotted))
        probabilities = _curve_probabilities()
        for curve, variable in zip(curves, plotted, strict=True):
            marginal = _samples_model(fit).marginals[variable]
            label = f"variable {variable}"
            np.testing.assert_array_equal(curve.x, marginal.ppf(probabilities), label)
            np.testing.assert_array_equal(curve.y, marginal.pdf(probabilities), label)

    @parameterized.named_parameters(
        (f"{fit.dim}d", fit) for fit in _PLAIN_FITS if fit.family == _STUDENT_T
    )
    def test_student_t_copula_scale_curve_is_the_uniform_density(
        self, fit: _Fit
    ) -> None:
        """A Student-t copula's margin is uniform: density 1 across the window.

        Args:
            fit: The description of a Student-t model.
        """
        figure = _drawing(fit, _COPULA_SCALE).figure

        window = _PlotCurve.WINDOW.value
        for curve in self._density_curves(figure, fit.dim):
            x = np.asarray(curve.x, dtype=np.float64)
            np.testing.assert_array_equal(curve.y, np.ones(x.shape))
            np.testing.assert_array_equal(np.diff(x) >= 0.0, True)
            # 1e-12: see _PROBABILITY_ATOL. The curve runs from one end of the
            # window to the other.
            np.testing.assert_allclose(
                x[[0, -1]], window, rtol=0.0, atol=_PROBABILITY_ATOL
            )

    @parameterized.named_parameters(
        ("2d_without_ties", _plain_fit(_EMPIRICAL_BETA, _PAIR_DIM), None),
        ("3d_without_ties", _plain_fit(_EMPIRICAL_BETA, _DIM), None),
        ("3d_with_ties", _TIED_FIT, None),
        ("3d_with_ties_reordered", _TIED_FIT, _REORDERED),
    )
    def test_empirical_beta_copula_scale_curve_is_the_margins_step_averages(
        self, fit: _Fit, variables: tuple[int, ...] | None
    ) -> None:
        """Each curve shows the margin's average density over every grid step.

        The curve's points sit at the grid lines of the default resolution,
        from the window's first to its last. A point's density is the average
        over the step on one side of its grid line, and every step's average
        is shown at one of the step's two grid lines. With ties the averages
        differ from step to step and from variable to variable.

        Args:
            fit: The description of an empirical beta model.
            variables: The selection, or None for every variable.
        """
        figure = _figure_of(_drawing(fit, _COPULA_SCALE), variables)

        plotted = range(fit.dim) if variables is None else variables
        curves = self._density_curves(figure, len(plotted))
        lines = _grid_lines()
        steps = lines.size - 1
        spacing = (lines[-1] - lines[0]) / steps
        # 2e-10 on a step's probability is 2e-10 / spacing on its density:
        # see _STEP_PROBABILITY_ATOL.
        density_atol = _STEP_PROBABILITY_ATOL / spacing
        expected = _reference_step_densities(fit, plotted)
        for curve, variable, averages in zip(curves, plotted, expected, strict=True):
            label = f"variable {variable}"
            x = np.asarray(curve.x, dtype=np.float64)
            y = np.asarray(curve.y, dtype=np.float64)
            line = np.rint((x - lines[0]) / spacing).astype(int)
            # 1e-12: see _PROBABILITY_ATOL.
            np.testing.assert_allclose(
                x, lines[line], rtol=0.0, atol=_PROBABILITY_ATOL, err_msg=label
            )
            np.testing.assert_array_equal(np.diff(line) >= 0, True, label)
            self.assertEqual((line[0], line[-1]), (0, steps), label)
            before = np.abs(y - averages[np.clip(line - 1, 0, steps - 1)])
            after = np.abs(y - averages[np.clip(line, 0, steps - 1)])
            np.testing.assert_allclose(
                np.minimum(before, after), 0.0, rtol=0.0, atol=density_atol
            )
            shown = np.zeros(steps, dtype=bool)
            shown[line[(before <= density_atol) & (line >= 1)] - 1] = True
            shown[line[(after <= density_atol) & (line < steps)]] = True
            np.testing.assert_array_equal(shown, True, label)

    # Determinism and compilation.

    @parameterized.named_parameters(
        (f"{family}_{scale}".lower(), family, scale)
        for family in _FAMILIES
        for scale in (_DATA_SCALE, _COPULA_SCALE)
    )
    def test_second_call_gives_an_equal_figure(self, family: str, scale: str) -> None:
        """Two calls with the same arguments give two figures with one ``to_dict()``.

        Args:
            family: The name of the copula family.
            scale: The name of the scale.
        """
        fit = _plain_fit(family, _DIM)
        first = _drawing(fit, scale).figure

        second = _plot_samples(_samples_model(fit), scale)

        self.assertIsNot(second, first)
        np.testing.assert_equal(second.to_dict(), first.to_dict())

    @parameterized.named_parameters(
        (f"{family}_{scale}".lower(), family, scale)
        for family in _FAMILIES
        for scale in (_DATA_SCALE, _COPULA_SCALE)
    )
    def test_second_figure_with_the_same_choices_compiles_nothing(
        self, family: str, scale: str
    ) -> None:
        """A new seed, new variable IDs or 230 rows for 200 reuse what is compiled.

        The first figure is drawn inside the test, because the test session
        clears JAX's compiled functions every few tests.

        Args:
            family: The name of the copula family.
            scale: The name of the scale.
        """
        first = _plain_fit(family, _DIM)
        seconds = {
            "new seed": (first, _NEW_SEED_SETTINGS),
            "new variable IDs": (first._replace(other_ids=True), _DEFAULT_SETTINGS),
            "new row count in the band": (
                first._replace(num_rows=_SAME_BAND_NUM_ROWS),
                _DEFAULT_SETTINGS,
            ),
        }
        models = {change: _samples_model(fit) for change, (fit, _) in seconds.items()}
        _plot_samples(_samples_model(first), scale)

        compiled = {}
        for change, (_, settings) in seconds.items():
            with _compilations() as messages:
                _plot_samples(models[change], scale, settings)
            compiled[change] = messages

        self.assertEqual(compiled, {change: [] for change in seconds})


if __name__ == "__main__":
    absltest.main()
