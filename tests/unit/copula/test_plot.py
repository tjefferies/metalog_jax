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

The exact-views class checks what the density, cumulative, survival and
dependence views of a joint model draw, and where: one heat map of cells or
one contour trace per pair panel, on grid lines equally spaced in probability,
each cell's probability divided by its area on the scale drawn, and one curve
per diagonal panel, the marginal's own or the copula's one-variable margin.
The accuracy of the numbers is tested with the kernels that compute them, so
here they are compared with an independent reference only for the 3-variable
models, to show that each panel holds its own pair's numbers.

The models are small (200 rows, 5-term unbounded marginals) and cached, so the
module compiles little. The samples class adds models with 7-term
marginals, the fewest terms at which the two term orders differ, whose columns
take every boundedness type with either term order between them. Each figure
is drawn once, with the model's own samples for its settings, and shared by
the cases that read it. The exact-views class adds such models fitted to
independent, strongly positively dependent and negatively dependent data, and
draws each of their figures once too.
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


def _normal_data(
    shape: tuple[int, ...], correlation: float = _CORRELATION
) -> np.ndarray:
    """Standard normal columns that share one factor.

    Args:
        shape: The shape of the data, (n, d) or (B, n, d).
        correlation: The correlation of columns 0 and 1. When it is positive,
            every pair of columns has it. When it is negative, the columns at
            odd positions take the shared factor with a minus sign, so a pair
            of neighboring columns has it and columns 0 and 2 have its
            opposite. At 0 the columns are independent.

    Returns:
        np.ndarray: The float64 data.
    """
    rng = np.random.default_rng(_DATA_SEED)
    shared = rng.standard_normal((*shape[:-1], 1))
    own = rng.standard_normal(shape)
    weight = abs(correlation)
    odd = np.arange(shape[-1]) % 2 == 1
    signs = np.where(odd & (correlation < 0.0), -1.0, 1.0)
    return signs * np.sqrt(weight) * shared + np.sqrt(1.0 - weight) * own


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
    """One fitted model of the view classes, by what it is fitted with.

    Attributes:
        family: The name of the ``CopulaFamily`` member.
        marginals: Each column's marginal settings, in column order: the names
            of its ``MetalogBoundedness`` and of its ``TermOrder``.
        ties: Whether the data is rounded so that every column has ties.
        num_rows: The number of rows of data.
        other_ids: Whether the variables take ``_OTHER_IDS`` and not ``_IDS``.
        correlation: The dependence of the data, as ``_normal_data`` takes it.
    """

    family: str
    marginals: tuple[tuple[str, str], ...]
    ties: bool = False
    num_rows: int = _NUM_ROWS
    other_ids: bool = False
    correlation: float = _CORRELATION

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
    normal = _normal_data((fit.num_rows, fit.dim), fit.correlation)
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


def _grid_lines(resolution: int = _PlotResolution.RESOLUTION.value) -> np.ndarray:
    """The grid lines of a pair panel, as probabilities.

    Args:
        resolution: The number of cells G along each axis; the default
            resolution when not given.

    Returns:
        np.ndarray: The (G + 1,) float64 probabilities that split the plotted
        window into G equal steps, both ends included.
    """
    low, high = _PlotCurve.WINDOW.value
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


# The exact views: density, cumulative, survival and dependence.
_DENSITY = "PDF"
_CUMULATIVE = "CDF"
_SURVIVAL = "SF"
_DEPENDENCE = "DEPENDENCE"
# A resolution other than the default (32).
_FINE_RESOLUTION = 64
# The dependence of the data a model is fitted to, by name: the correlation
# ``_normal_data`` takes. The last is the samples class's.
_STRONG_CORRELATION = 0.9
_DEPENDENCES = (
    ("independent", 0.0),
    ("strong_positive", _STRONG_CORRELATION),
    ("negative", -0.6),
    ("positive", _CORRELATION),
)
# Each scale with the name its cases carry.
_OWN_SCALES = ((_DATA_SCALE, "own_scales"),)
_COPULA_SCALES = ((_COPULA_SCALE, "copula_scale"),)
_SCALE_NAMES = (*_OWN_SCALES, *_COPULA_SCALES)
# The numbers of variables of the models that code written for a single
# metalog is run on: the fewest and the most a pair grid shows.
_PARITY_DIMS = (2, 8)
# More variables than a pair grid shows, for the dependence view.
_MANY_DIM = 20
# All 3 variables in another order. A matrix of 2 variables is the same in
# either order, so a dependence figure shows its order only from 3 on.
_ROTATED = (2, 0, 1)

# Each boundedness type's support, with the bounds ``_marginal_settings`` gives.
_SUPPORTS = {
    _UNBOUNDED: (-np.inf, np.inf),
    MetalogBoundedness.STRICTLY_LOWER_BOUND.name: (0.0, np.inf),
    MetalogBoundedness.STRICTLY_UPPER_BOUND.name: (-np.inf, 0.0),
    MetalogBoundedness.BOUNDED.name: (0.0, _BOUNDED_UPPER),
}

# A grid line read from a figure against the same probability, or against the
# marginal's own quantile of it: relative and absolute 1e-12. Both sides are
# one float64 formula, which another compiled program may round differently in
# its last bits (about 1e-16 relative), while a line placed at another
# probability is off by 0.998 / 128 or more on the copula scale.
_GRID_LINE_TOLERANCE = 1e-12

# A pair panel's cumulative or survival value against an independent
# reference: absolute 1e-10 for the empirical beta family, whose pair margin is
# a mean of products of two beta CDFs; absolute 1e-9 for the Student-t family,
# whose pair margin is integrated numerically. The same number is how far a
# cumulative value may fall below its neighbor, or a survival value rise above
# it.
_PAIR_ATOLS = {_EMPIRICAL_BETA: 1e-10, _STUDENT_T: 1e-9}

# A density cell's probability (its value times its area) against the
# reference's cell: absolute 1e-8. A cell is a difference of four cumulative
# values, each within the family's tolerance above.
_CELL_ATOL = 1e-8

# A density cell's value times its area against the cumulative view's values
# differenced over the cell and floored at 0: absolute 1e-12. They are the
# same numbers by definition, a probability of at most 1 divided by an area
# and multiplied by it again, so they differ by a few rounding errors (about
# 1e-16), while a cell divided by another scale's area is off by the ratio of
# the two areas.
_CELL_ROUNDING_ATOL = 1e-12

# The empirical beta margin's cumulative value at a grid line against the mean
# of scipy's betainc over the rows: absolute 1e-10.
_MARGIN_ATOL = 1e-10

# A dependence cell against its reference: absolute 1e-12. Both sides are one
# closed-form expression of exact counts or of a stored correlation, so they
# differ by a few rounding errors of numbers no larger than 1.
_TAU_ATOL = 1e-12

# The uniform margin's density, cumulative and survival values at u.
_UNIFORM_MARGIN: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    _DENSITY: np.ones_like,
    _CUMULATIVE: lambda u: u,
    _SURVIVAL: lambda u: 1.0 - u,
}


def _exact_fits(family: str, dim: int) -> list[tuple[str, _Fit]]:
    """Describe the models of a family and size that the exact views are drawn for.

    Args:
        family: The name of the ``CopulaFamily`` member.
        dim: The number of variables of each model.

    Returns:
        list[tuple[str, _Fit]]: A name and a description per model. Each
        model takes one of ``_marginal_sets``' columns' settings and one of
        ``_DEPENDENCES``, in order: three models of 3 variables, whose data is
        independent, strongly positively dependent and negatively dependent,
        and four of 2 variables, the last with the samples class's data. The
        columns of a size's models take every boundedness type with either
        term order between them.
    """
    named = []
    settings = zip(_marginal_sets(dim), _DEPENDENCES, strict=False)
    for marginals, (dependence, correlation) in settings:
        fit = _Fit(family, marginals, correlation=correlation)
        named.append((f"{_fit_name(fit)}_{dependence}", fit))
    return named


def _view_cases(
    fits: Sequence[tuple[str, _Fit]],
    scales: Sequence[tuple[str, str]] = _SCALE_NAMES,
    views: Sequence[str] = _JOINT_PAIR_GRID_VIEWS,
) -> tuple[tuple[str, _Fit, str, str], ...]:
    """Name one test case per model, scale and view.

    Args:
        fits: The models' names and descriptions.
        scales: The scales, each with the name its cases carry.
        views: The names of the plot types.

    Returns:
        tuple[tuple[str, _Fit, str, str], ...]: Each case's name, model, scale
        and view.
    """
    return tuple(
        (f"{name}_{scale_name}_{view}".lower(), fit, scale, view)
        for name, fit in fits
        for scale, scale_name in scales
        for view in views
    )


_EXACT_FITS = tuple(
    named
    for family in _FAMILIES
    for dim in _SAMPLES_DIMS
    for named in _exact_fits(family, dim)
)
_EXACT_3D_FITS = tuple(named for named in _EXACT_FITS if named[1].dim == _DIM)
# The 3-variable model of each family whose pairs differ most: fitted to the
# negatively dependent data, in which columns 0 and 2 are positively dependent.
_MIXED_SIGN_FITS = tuple(
    (name, fit) for name, fit in _EXACT_3D_FITS if fit.correlation < 0.0
)
_PLAIN_3D_FITS = tuple(
    (family.lower(), _plain_fit(family, _DIM)) for family in _FAMILIES
)

# Every model on both scales, and the model with ties on the copula scale,
# where its margins aren't uniform.
_EXACT_CASES = (
    *_view_cases(_EXACT_FITS),
    *_view_cases([(_fit_name(_TIED_FIT), _TIED_FIT)], _COPULA_SCALES),
)
_OWN_SCALE_CASES = tuple(case for case in _EXACT_CASES if case[2] == _DATA_SCALE)
_COPULA_SCALE_CASES = tuple(case for case in _EXACT_CASES if case[2] == _COPULA_SCALE)
_DENSITY_CASES = tuple(case for case in _EXACT_CASES if case[3] == _DENSITY)
_PROBABILITY_CASES = tuple(case for case in _EXACT_CASES if case[3] != _DENSITY)
_STUDENT_T_COPULA_SCALE_CASES = tuple(
    case for case in _COPULA_SCALE_CASES if case[1].family == _STUDENT_T
)
# One case per model and scale, for what two views of a model share.
_MODEL_AND_SCALE_CASES = tuple(case[:3] for case in _DENSITY_CASES)
# The cases compared with an independent reference: the 3-variable models,
# whose three pairs differ, with each kind of dependence, on both scales.
_REFERENCE_CASES = _view_cases(_EXACT_3D_FITS)
_SELECTION_VIEW_CASES = _view_cases(_MIXED_SIGN_FITS)
# Each of the four plot types of each family, drawn twice: the pair grids on
# both scales and the dependence view, which has no scale, on one.
_REPEAT_CASES = (
    *_view_cases(_PLAIN_3D_FITS),
    *_view_cases(_PLAIN_3D_FITS, _OWN_SCALES, (_DEPENDENCE,)),
)

# The empirical beta models whose copula-scale margins are drawn, each with a
# resolution (None for the default) and a selection (None for every variable):
# without ties, where the margin is uniform, and with ties, where it differs
# from step to step and from variable to variable.
_MARGIN_CASES = (
    ("2d_without_ties", _plain_fit(_EMPIRICAL_BETA, _PAIR_DIM), None, None),
    ("3d_with_ties", _TIED_FIT, None, None),
    ("3d_with_ties_at_resolution_64", _TIED_FIT, _FINE_RESOLUTION, None),
    ("3d_with_ties_reordered", _TIED_FIT, None, _REORDERED),
)


def _plot_view(
    model: MetalogCopula,
    scale: str,
    view: str,
    resolution: int | None = None,
    variables: Sequence[int] | None = None,
) -> go.Figure:
    """Draw one of a model's views.

    Args:
        model: The model.
        scale: The name of the scale.
        view: The name of the plot type.
        resolution: The resolution, or None to give none.
        variables: The selection, or None for every variable.

    Returns:
        go.Figure: The figure ``plot`` returned.
    """
    return model.plot(
        _plot_option(view),
        scale=_plot_scale(scale),
        variables=None if variables is None else list(variables),
        resolution=resolution,
    )


@functools.cache
def _view_figure(
    fit: _Fit,
    scale: str,
    view: str,
    resolution: int | None = None,
    variables: tuple[int, ...] | None = None,
) -> go.Figure:
    """One view of a described model, drawn once per request.

    Args:
        fit: The model's description.
        scale: The name of the scale.
        view: The name of the plot type.
        resolution: The resolution, or None to give none.
        variables: The selection, or None for every variable.

    Returns:
        go.Figure: The figure ``plot`` returned.
    """
    return _plot_view(_samples_model(fit), scale, view, resolution, variables)


@functools.cache
def _normal_model(family: str, dim: int) -> MetalogCopula:
    """A model of any size with the cheapest marginals, fitted to 200 rows.

    Args:
        family: The name of the ``CopulaFamily`` member.
        dim: The number of variables.

    Returns:
        MetalogCopula: The fitted model, with variable IDs 101 onwards and
        5-term unbounded marginals.
    """
    data = jnp.asarray(_normal_data((_NUM_ROWS, dim)))
    ids = tuple(range(_IDS[0], _IDS[0] + dim))
    return fit_copula(data, _MARGINAL, ids, family=CopulaFamily[family])


def _plot_as_a_single_metalog(subject: Any) -> go.Figure:
    """Plot a cumulative figure as code written for a single metalog does.

    Args:
        subject: A fitted metalog, or a joint model.

    Returns:
        go.Figure: What the subject's ``plot`` returned.
    """
    return subject.plot(MetalogPlotOptions.CDF)


def _numbers(values: Any) -> np.ndarray:
    """Read numbers from a figure.

    Args:
        values: A trace's ``x``, ``y`` or ``z``.

    Returns:
        np.ndarray: The float64 numbers. A pair panel's ``z[a][b]`` belongs to
        ``y[a]`` and ``x[b]``.
    """
    return np.asarray(values, dtype=np.float64)


def _cell_probabilities(heat_map: Any) -> np.ndarray:
    """Each cell's probability, from a density panel.

    Args:
        heat_map: A density panel's trace: average densities between its cell
            edges ``x`` and ``y``.

    Returns:
        np.ndarray: Each cell's density times its area on the scale drawn, in
        the layout of ``z``.
    """
    heights = np.diff(_numbers(heat_map.y))
    widths = np.diff(_numbers(heat_map.x))
    return _numbers(heat_map.z) * np.outer(heights, widths)


def _plotted_values(trace: Any, view: str) -> np.ndarray:
    """The probabilities a pair panel shows.

    Args:
        trace: A pair panel's trace.
        view: The name of the plot type.

    Returns:
        np.ndarray: Each cell's probability for the density view, and the
        probabilities at the grid lines otherwise.
    """
    return _cell_probabilities(trace) if view == _DENSITY else _numbers(trace.z)


def _value_atol(family: str, view: str) -> float:
    """How far a pair panel's probability may be from its reference.

    Args:
        family: The name of the copula family.
        view: The name of the plot type.

    Returns:
        float: ``_CELL_ATOL`` for the density view's cells, and the family's
        ``_PAIR_ATOLS`` otherwise.
    """
    return _CELL_ATOL if view == _DENSITY else _PAIR_ATOLS[family]


@functools.cache
def _expected_lines(
    fit: _Fit, scale: str, resolution: int = _PlotResolution.RESOLUTION.value
) -> np.ndarray:
    """Each variable's grid lines on the scale a figure is drawn on.

    Args:
        fit: The model's description.
        scale: The name of the scale.
        resolution: The number of cells G along each axis.

    Returns:
        np.ndarray: The (d, G + 1) lines: the probabilities on the copula
        scale, and each marginal's own quantiles of them otherwise.
    """
    probabilities = _grid_lines(resolution)
    if scale == _COPULA_SCALE:
        return np.tile(probabilities, (fit.dim, 1))
    marginals = _samples_model(fit).marginals
    return np.stack([np.asarray(m.ppf(probabilities)) for m in marginals])


@functools.cache
def _marginal_curves(fit: _Fit) -> tuple[np.ndarray, np.ndarray]:
    """Each marginal's own quantiles and densities along a curve.

    Args:
        fit: The model's description.

    Returns:
        tuple[np.ndarray, np.ndarray]: The (d, P) values of each marginal's
        ``ppf`` and ``pdf`` at ``_curve_probabilities``, given to them as a
        NumPy array.
    """
    probabilities = _curve_probabilities()
    marginals = _samples_model(fit).marginals
    quantiles = [np.asarray(m.ppf(probabilities)) for m in marginals]
    densities = [np.asarray(m.pdf(probabilities)) for m in marginals]
    return np.stack(quantiles), np.stack(densities)


def _marginal_heights(fit: _Fit, view: str) -> np.ndarray:
    """What a single metalog's plot draws against its quantiles, per marginal.

    Args:
        fit: The model's description.
        view: The name of the plot type.

    Returns:
        np.ndarray: The (d, P) heights: each marginal's density, the
        probabilities p themselves, or 1 - p.
    """
    probabilities = _curve_probabilities()
    if view == _DENSITY:
        return _marginal_curves(fit)[1]
    heights = probabilities if view == _CUMULATIVE else 1 - probabilities
    return np.tile(heights, (fit.dim, 1))


class _PairMargins(NamedTuple):
    """Reference pair margins of a d-variable model at the default grid lines.

    Entry [i, j, a, b] is the pair of variables i and j at variable i's grid
    line a and variable j's grid line b.

    Attributes:
        cumulative: The (d, d, G + 1, G + 1) cumulative probabilities.
        survival: The probabilities that both variables exceed those lines.
    """

    cumulative: np.ndarray
    survival: np.ndarray


def _student_t_pair_margins(model: Any) -> _PairMargins:
    """Evaluate a Student-t model's pair margins by the closed form.

    A pair of a t copula's variables is the bivariate t copula of their stored
    correlation and the model's degrees of freedom. That copula is unchanged
    when both variables are reflected, so the probability that both exceed
    (u, v) is its CDF at (1 - u, 1 - v).

    Args:
        model: A fitted Student-t model.

    Returns:
        _PairMargins: The margins of every pair of two variables; a variable
        paired with itself is NaN.

    Raises:
        ValueError: If the fitted degrees of freedom aren't a whole number,
            which the closed form needs.
    """
    degrees = float(model.df)
    if not degrees.is_integer():
        message = f"the closed form needs whole degrees of freedom, not {degrees}"
        raise ValueError(message)
    correlation = np.asarray(model.correlation)
    lines = _grid_lines()
    grid = (lines.size, lines.size)
    points = np.stack(np.meshgrid(lines, lines, indexing="ij"), axis=-1).reshape(-1, 2)
    margins = _PairMargins(
        *(np.full((*correlation.shape, *grid), np.nan) for _ in _PairMargins._fields)
    )
    for pair in itertools.permutations(range(correlation.shape[0]), 2):
        rho = correlation[pair]
        lower = reference.bivariate_t_copula_cdf(points, rho, int(degrees))
        upper = reference.bivariate_t_copula_cdf(1.0 - points, rho, int(degrees))
        margins.cumulative[pair] = lower.reshape(grid)
        margins.survival[pair] = upper.reshape(grid)
    return margins


@functools.cache
def _reference_pair_margins(fit: _Fit) -> _PairMargins:
    """Evaluate a described model's pair margins independently, once.

    Args:
        fit: The model's description.

    Returns:
        _PairMargins: For the Student-t family, the Dunnett-Sobel closed form
        at each pair's stored correlation. For the empirical beta family, the
        mean over the rows of products of two of scipy's beta CDFs, from the
        model's stored ranks without their padded rows.
    """
    model: Any = _samples_model(fit)
    if fit.family == _STUDENT_T:
        return _student_t_pair_margins(model)
    ranks = np.asarray(model.ranks)[: int(model.num_rows)]
    return _PairMargins(*reference.empirical_beta_pair_grid(ranks, _grid_lines()))


def _reference_values(fit: _Fit, view: str) -> np.ndarray:
    """The reference's probabilities in the layout a view plots them.

    Args:
        fit: The model's description.
        view: The name of the plot type.

    Returns:
        np.ndarray: The (d, d, ., .) survival or cumulative probabilities at
        the grid lines, or for the density view each cell's probability: the
        cumulative probabilities differenced over the cell.
    """
    margins = _reference_pair_margins(fit)
    if view == _SURVIVAL:
        return margins.survival
    if view == _CUMULATIVE:
        return margins.cumulative
    return np.diff(np.diff(margins.cumulative, axis=2), axis=3)


def _reference_margins(
    fit: _Fit, variables: Sequence[int], lines: np.ndarray
) -> np.ndarray:
    """The empirical beta copula's one-variable margins at grid lines.

    Args:
        fit: The description of an empirical beta model.
        variables: The plotted columns, in plotted order.
        lines: The (G + 1,) grid lines.

    Returns:
        np.ndarray: The (k, G + 1) cumulative margins: the mean over the rows
        of ``scipy.special.betainc``, on the model's stored ranks without
        their padded rows.
    """
    model: Any = _samples_model(fit)
    ranks = np.asarray(model.ranks)[: int(model.num_rows), list(variables)]
    return reference.empirical_beta_margin_cdf(ranks, lines).T


def _reference_tau(model: Any) -> np.ndarray:
    """Kendall's tau of every pair of a model's variables, independently.

    Args:
        model: A fitted model of either family.

    Returns:
        np.ndarray: The (d, d) matrix with a diagonal of 1. For the Student-t
        family, (2 / pi) arcsin of each stored correlation. For the empirical
        beta family, scipy's tau-b of each two columns of the stored ranks,
        without their padded rows.
    """
    if model.family == CopulaFamily.STUDENT_T:
        tau = 2.0 / np.pi * np.arcsin(np.asarray(model.correlation))
        np.fill_diagonal(tau, 1.0)
        return tau
    ranks = np.asarray(model.ranks)[: int(model.num_rows)]
    tau = np.ones((ranks.shape[1], ranks.shape[1]))
    for first, second in itertools.combinations(range(ranks.shape[1]), 2):
        pair_tau = reference.kendall_tau_b(ranks[:, first], ranks[:, second])
        tau[first, second] = tau[second, first] = pair_tau
    return tau


def _default_labels(model: MetalogCopula, variables: Sequence[int]) -> list[str]:
    """The labels variables carry when none are given.

    Args:
        model: The model.
        variables: The plotted columns, in plotted order.

    Returns:
        list[str]: ``column {position} (ID {variable_id})`` for each.
    """
    ids = np.asarray(model.variable_ids)
    return [f"column {position} (ID {ids[position]})" for position in variables]


class _PanelTraces(NamedTuple):
    """The traces of a density, cumulative or survival figure, by panel.

    Attributes:
        pairs: The one trace of each pair panel, by (row, column).
        curves: The one curve of each diagonal panel, by position.
    """

    pairs: dict[tuple[int, int], Any]
    curves: list[Any]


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


class JointExactViewsTest(parameterized.TestCase):
    """The density, cumulative, survival and dependence views of a joint model."""

    def _read(self, figure: go.Figure, count: int) -> _PanelTraces:
        """Read a pair grid that must hold one trace in each of its panels.

        Args:
            figure: A density, cumulative or survival figure.
            count: The number of plotted variables.

        Returns:
            _PanelTraces: The pair panels' traces and the diagonal panels'
            curves, each of which must be drawn as a line. No panel may be
            above the diagonal.
        """
        panels = _panels(figure)
        self.assertCountEqual(
            panels, [(row, column) for row in range(count) for column in range(row + 1)]
        )
        for (row, column), traces in panels.items():
            self.assertLen(traces, 1, f"panel ({row}, {column})")
        curves = [panels[(position, position)][0] for position in range(count)]
        for position, curve in enumerate(curves):
            self.assertEqual(curve.mode, "lines", f"diagonal panel {position}")
        pairs = {
            (row, column): traces[0]
            for (row, column), traces in panels.items()
            if row != column
        }
        return _PanelTraces(pairs, curves)

    def _assert_on_grid_lines(
        self, figure: go.Figure, lines: np.ndarray, view: str
    ) -> None:
        """Assert every pair panel is one trace of its view's kind on the grid lines.

        The density view's trace must be a heat map of G by G cells whose
        edges are the lines, and the other views' a contour trace of the
        (G + 1) by (G + 1) values at the lines, with the column's variable on
        the horizontal axis and the row's on the vertical axis.

        Args:
            figure: A density, cumulative or survival figure.
            lines: The (k, G + 1) grid lines of the plotted variables.
            view: The name of the plot type.
        """
        count, num_lines = lines.shape
        trace_type = go.Heatmap if view == _DENSITY else go.Contour
        size = num_lines - 1 if view == _DENSITY else num_lines
        for (row, column), trace in self._read(figure, count).pairs.items():
            panel = f"panel ({row}, {column})"
            self.assertIs(type(trace), trace_type, panel)
            self.assertEqual(_numbers(trace.z).shape, (size, size), panel)
            for drawn, expected in ((trace.x, lines[column]), (trace.y, lines[row])):
                # 1e-12, relative and absolute: see _GRID_LINE_TOLERANCE.
                np.testing.assert_allclose(
                    drawn,
                    expected,
                    rtol=_GRID_LINE_TOLERANCE,
                    atol=_GRID_LINE_TOLERANCE,
                    err_msg=panel,
                )

    def _assert_spans_the_window(self, values: Any, label: str) -> None:
        """Assert copula-scale coordinates run from 0.001 to 0.999 and never back.

        Args:
            values: A trace's coordinates along one axis.
            label: What the coordinates are, for a failure's message.
        """
        coordinates = _numbers(values)
        np.testing.assert_array_equal(np.diff(coordinates) >= 0.0, True, label)
        # 1e-12: see _PROBABILITY_ATOL.
        np.testing.assert_allclose(
            coordinates[[0, -1]],
            _PlotCurve.WINDOW.value,
            rtol=0.0,
            atol=_PROBABILITY_ATOL,
            err_msg=label,
        )

    def _grid_line_of_each_point(
        self, curve: Any, lines: np.ndarray, label: str
    ) -> np.ndarray:
        """Find the grid line each point of a copula-scale curve sits at.

        Every point must sit at a grid line, and the curve must run from the
        first line to the last without going back.

        Args:
            curve: A diagonal panel's curve.
            lines: The (G + 1,) grid lines.
            label: What the curve is, for a failure's message.

        Returns:
            np.ndarray: The index of each point's grid line.
        """
        x = _numbers(curve.x)
        spacing = (lines[-1] - lines[0]) / (lines.size - 1)
        line = np.rint((x - lines[0]) / spacing).astype(int)
        self.assertTrue(np.all((line >= 0) & (line < lines.size)), label)
        # 1e-12: see _PROBABILITY_ATOL.
        np.testing.assert_allclose(
            x, lines[line], rtol=0.0, atol=_PROBABILITY_ATOL, err_msg=label
        )
        np.testing.assert_array_equal(np.diff(line) >= 0, True, label)
        self.assertEqual((line[0], line[-1]), (0, lines.size - 1), label)
        return line

    def _dependence_matrix(self, figure: go.Figure, count: int) -> np.ndarray:
        """Read a dependence figure, which must be one valid matrix.

        The figure must hold one heat map of ``count`` rows and columns at the
        positions 0 to ``count`` - 1, whose values are exactly symmetric, have
        a diagonal of exactly 1 and lie in [-1, 1].

        Args:
            figure: A dependence figure.
            count: The number of plotted variables.

        Returns:
            np.ndarray: The (count, count) values: entry [row][column].
        """
        self.assertLen(figure.data, 1)
        heat_map = figure.data[0]
        self.assertIs(type(heat_map), go.Heatmap)
        tau = _numbers(heat_map.z)
        self.assertEqual(tau.shape, (count, count))
        np.testing.assert_array_equal(tau, tau.T)
        np.testing.assert_array_equal(np.diag(tau), np.ones(count))
        self.assertTrue(np.all(np.abs(tau) <= 1.0))
        np.testing.assert_array_equal(heat_map.x, np.arange(count))
        np.testing.assert_array_equal(heat_map.y, np.arange(count))
        return tau

    # The grid: resolution and grid lines.

    @parameterized.named_parameters(*_EXACT_CASES)
    def test_pair_panel_is_one_trace_on_the_default_grid_lines(
        self, fit: _Fit, scale: str, view: str
    ) -> None:
        """With no resolution given, a panel has 32 cells between 33 lines an axis.

        The lines sit at the probabilities 0.001 + g 0.998 / 32 on the copula
        scale, and at each marginal's quantiles of them on the variables' own
        scales.

        Args:
            fit: The model's description.
            scale: The name of the scale.
            view: The name of the plot type.
        """
        figure = _view_figure(fit, scale, view)

        lines = _expected_lines(fit, scale)
        self.assertEqual(lines.shape, (fit.dim, _PlotResolution.RESOLUTION.value + 1))
        self._assert_on_grid_lines(figure, lines, view)

    @parameterized.named_parameters(
        *_view_cases(
            [(family.lower(), _plain_fit(family, _PAIR_DIM)) for family in _FAMILIES]
        )
    )
    def test_resolution_64_gives_64_cells_along_each_axis(
        self, fit: _Fit, scale: str, view: str
    ) -> None:
        """A resolution of 64 puts 65 grid lines along each axis, 64 cells apart.

        Args:
            fit: The model's description.
            scale: The name of the scale.
            view: The name of the plot type.
        """
        figure = _view_figure(fit, scale, view, _FINE_RESOLUTION)

        lines = _expected_lines(fit, scale, _FINE_RESOLUTION)
        self.assertEqual(lines.shape, (fit.dim, _FINE_RESOLUTION + 1))
        self._assert_on_grid_lines(figure, lines, view)

    @parameterized.named_parameters(*_COPULA_SCALE_CASES)
    def test_copula_scale_panel_covers_the_window(
        self, fit: _Fit, scale: str, view: str
    ) -> None:
        """Each axis of each panel runs from 0.001 to 0.999 on the copula scale.

        Args:
            fit: The model's description.
            scale: The name of the scale.
            view: The name of the plot type.
        """
        traces = self._read(_view_figure(fit, scale, view), fit.dim)

        for place, trace in traces.pairs.items():
            self._assert_spans_the_window(trace.x, f"panel {place}, horizontal")
            self._assert_spans_the_window(trace.y, f"panel {place}, vertical")
        for position, curve in enumerate(traces.curves):
            self._assert_spans_the_window(curve.x, f"diagonal panel {position}")

    @parameterized.named_parameters(*_OWN_SCALE_CASES)
    def test_nothing_is_drawn_outside_a_variables_support(
        self, fit: _Fit, scale: str, view: str
    ) -> None:
        """Nothing is drawn below 0 for a variable bounded below by 0, and so on.

        Args:
            fit: The model's description.
            scale: The name of the scale.
            view: The name of the plot type.
        """
        traces = self._read(_view_figure(fit, scale, view), fit.dim)

        supports = [_SUPPORTS[boundedness] for boundedness, _ in fit.marginals]
        drawn = [
            *(
                (curve.x, i, f"diagonal panel {i}")
                for i, curve in enumerate(traces.curves)
            ),
            *((t.x, place[1], f"panel {place}") for place, t in traces.pairs.items()),
            *((t.y, place[0], f"panel {place}") for place, t in traces.pairs.items()),
        ]
        for values, variable, panel in drawn:
            low, high = supports[variable]
            coordinates = _numbers(values)
            self.assertTrue(np.all((coordinates >= low) & (coordinates <= high)), panel)

    # The pair panels' numbers.

    @parameterized.named_parameters(*_MODEL_AND_SCALE_CASES)
    def test_density_cell_is_its_probability_divided_by_its_area(
        self, fit: _Fit, scale: str
    ) -> None:
        """A cell's value times its area is the cumulative view's rise over it.

        The area is on the scale drawn: the product of the spacings of the
        panel's own grid lines. A rise computed below 0 is drawn as 0.

        Args:
            fit: The model's description.
            scale: The name of the scale.
        """
        density = self._read(_view_figure(fit, scale, _DENSITY), fit.dim)
        cumulative = self._read(_view_figure(fit, scale, _CUMULATIVE), fit.dim)

        for place, contours in cumulative.pairs.items():
            rise = np.diff(np.diff(_numbers(contours.z), axis=0), axis=1)
            # 1e-12: see _CELL_ROUNDING_ATOL.
            np.testing.assert_allclose(
                _cell_probabilities(density.pairs[place]),
                np.maximum(rise, 0.0),
                rtol=0.0,
                atol=_CELL_ROUNDING_ATOL,
                err_msg=f"panel {place}",
            )

    @parameterized.named_parameters(*_REFERENCE_CASES)
    def test_pair_panel_shows_its_own_pairs_probabilities(
        self, fit: _Fit, scale: str, view: str
    ) -> None:
        """Panel (r, c) matches the reference for variables r and c, row first.

        The reference is evaluated on the copula scale: a grid line on a
        variable's own scale is its marginal's quantile of the line's
        probability, so the probabilities there are the same.

        Args:
            fit: The description of a 3-variable model.
            scale: The name of the scale.
            view: The name of the plot type.
        """
        traces = self._read(_view_figure(fit, scale, view), fit.dim)

        expected = _reference_values(fit, view)
        for place, trace in traces.pairs.items():
            # 1e-8 for a cell, 1e-10 or 1e-9 at a grid line: see _CELL_ATOL
            # and _PAIR_ATOLS.
            np.testing.assert_allclose(
                _plotted_values(trace, view),
                expected[place],
                rtol=0.0,
                atol=_value_atol(fit.family, view),
                err_msg=f"panel {place}",
            )

    @parameterized.named_parameters(*_SELECTION_VIEW_CASES)
    def test_reordered_selection_draws_the_chosen_variables_in_order(
        self, fit: _Fit, scale: str, view: str
    ) -> None:
        """Variables 2 and 0 of 3 give that pair's panel with its axes exchanged.

        Args:
            fit: The description of a 3-variable model.
            scale: The name of the scale.
            view: The name of the plot type.
        """
        whole = self._read(_view_figure(fit, scale, view), fit.dim)
        figure = _view_figure(fit, scale, view, None, _REORDERED)

        chosen = self._read(figure, len(_REORDERED))
        horizontal, vertical = _REORDERED
        pair, pair_of_all = chosen.pairs[(1, 0)], whole.pairs[(horizontal, vertical)]
        tolerance = _GRID_LINE_TOLERANCE
        # 1e-12, relative and absolute: see _GRID_LINE_TOLERANCE.
        np.testing.assert_allclose(
            pair.x, pair_of_all.y, rtol=tolerance, atol=tolerance
        )
        np.testing.assert_allclose(
            pair.y, pair_of_all.x, rtol=tolerance, atol=tolerance
        )
        # Both figures are within the tolerance of one reference, so they are
        # within twice the tolerance of each other: see _CELL_ATOL and
        # _PAIR_ATOLS.
        np.testing.assert_allclose(
            _plotted_values(pair, view),
            _plotted_values(pair_of_all, view).T,
            rtol=0.0,
            atol=2.0 * _value_atol(fit.family, view),
        )
        labels = _default_labels(_samples_model(fit), _REORDERED)
        for curve, variable, label in zip(
            chosen.curves, _REORDERED, labels, strict=True
        ):
            np.testing.assert_allclose(
                curve.x, whole.curves[variable].x, rtol=tolerance, atol=tolerance
            )
            axis = _layout_axis(figure, _axis_id(curve, "x"))
            self.assertEqual(axis.title.text, label)

    # Validity.

    @parameterized.named_parameters(*_DENSITY_CASES)
    def test_density_values_are_finite_and_not_negative(
        self, fit: _Fit, scale: str, view: str
    ) -> None:
        """No cell and no point of a density curve is negative, infinite or missing.

        Args:
            fit: The model's description.
            scale: The name of the scale.
            view: The name of the plot type.
        """
        traces = self._read(_view_figure(fit, scale, view), fit.dim)

        drawn = {
            **{f"panel {place}": t.z for place, t in traces.pairs.items()},
            **{f"diagonal panel {i}": c.y for i, c in enumerate(traces.curves)},
        }
        for panel, values in drawn.items():
            density = _numbers(values)
            self.assertTrue(np.all(np.isfinite(density)), panel)
            self.assertTrue(np.all(density >= 0.0), panel)

    @parameterized.named_parameters(*_PROBABILITY_CASES)
    def test_cumulative_values_rise_and_survival_values_fall_inside_0_to_1(
        self, fit: _Fit, scale: str, view: str
    ) -> None:
        """Along each axis of each panel, up to the family's accuracy.

        Args:
            fit: The model's description.
            scale: The name of the scale.
            view: The name of the plot type.
        """
        traces = self._read(_view_figure(fit, scale, view), fit.dim)

        direction = -1.0 if view == _SURVIVAL else 1.0
        drawn = {
            **{f"panel {place}": t.z for place, t in traces.pairs.items()},
            **{f"diagonal panel {i}": c.y for i, c in enumerate(traces.curves)},
        }
        for panel, values in drawn.items():
            probabilities = _numbers(values)
            self.assertTrue(
                np.all((probabilities >= 0.0) & (probabilities <= 1.0)), panel
            )
            for axis in range(probabilities.ndim):
                steps = direction * np.diff(probabilities, axis=axis)
                # 1e-10 or 1e-9 between neighbors: see _PAIR_ATOLS.
                self.assertTrue(np.all(steps >= -_PAIR_ATOLS[fit.family]), panel)

    # The diagonal panels' curves.

    @parameterized.named_parameters(*_OWN_SCALE_CASES)
    def test_own_scale_diagonal_is_the_marginals_own_curve(
        self, fit: _Fit, scale: str, view: str
    ) -> None:
        """Each curve is the marginal's ``ppf(p)`` against what its own plot draws.

        That is its ``pdf(p)``, p or 1 - p, at 201 probabilities p equally
        spaced from 0.001 to 0.999, and the curve is identical, bit for bit,
        to what the marginal itself returns.

        Args:
            fit: The model's description.
            scale: The name of the scale.
            view: The name of the plot type.
        """
        traces = self._read(_view_figure(fit, scale, view), fit.dim)

        quantiles, _ = _marginal_curves(fit)
        heights = _marginal_heights(fit, view)
        for variable, curve in enumerate(traces.curves):
            label = f"variable {variable}"
            np.testing.assert_array_equal(curve.x, quantiles[variable], label)
            np.testing.assert_array_equal(curve.y, heights[variable], label)

    @parameterized.named_parameters(*_STUDENT_T_COPULA_SCALE_CASES)
    def test_student_t_copula_scale_diagonal_is_the_uniform_margin(
        self, fit: _Fit, scale: str, view: str
    ) -> None:
        """A Student-t copula's margin is uniform: density 1, cumulative u, 1 - u.

        Args:
            fit: The description of a Student-t model.
            scale: The name of the scale.
            view: The name of the plot type.
        """
        traces = self._read(_view_figure(fit, scale, view), fit.dim)

        for variable, curve in enumerate(traces.curves):
            # 1e-12: see _PROBABILITY_ATOL.
            np.testing.assert_allclose(
                curve.y,
                _UNIFORM_MARGIN[view](_numbers(curve.x)),
                rtol=0.0,
                atol=_PROBABILITY_ATOL,
                err_msg=f"variable {variable}",
            )

    @parameterized.named_parameters(
        (f"{name}_{view}".lower(), *case, view)
        for name, *case in _MARGIN_CASES
        for view in (_CUMULATIVE, _SURVIVAL)
    )
    def test_empirical_beta_copula_scale_diagonal_is_the_margin_at_the_grid_lines(
        self,
        fit: _Fit,
        resolution: int | None,
        variables: tuple[int, ...] | None,
        view: str,
    ) -> None:
        """Each curve shows the margin, or one minus it, at every grid line.

        The grid lines are those of the figure's resolution. With ties the
        margin isn't uniform and differs from variable to variable.

        Args:
            fit: The description of an empirical beta model.
            resolution: The resolution, or None for the default.
            variables: The selection, or None for every variable.
            view: The name of the plot type.
        """
        figure = _view_figure(fit, _COPULA_SCALE, view, resolution, variables)

        plotted = range(fit.dim) if variables is None else variables
        lines = _grid_lines(resolution or _PlotResolution.RESOLUTION.value)
        margins = _reference_margins(fit, plotted, lines)
        expected = margins if view == _CUMULATIVE else 1.0 - margins
        curves = self._read(figure, len(plotted)).curves
        for curve, variable, values in zip(curves, plotted, expected, strict=True):
            label = f"variable {variable}"
            line = self._grid_line_of_each_point(curve, lines, label)
            np.testing.assert_array_equal(np.unique(line), np.arange(lines.size), label)
            # 1e-10: see _MARGIN_ATOL.
            np.testing.assert_allclose(
                curve.y, values[line], rtol=0.0, atol=_MARGIN_ATOL, err_msg=label
            )

    @parameterized.named_parameters(*_MARGIN_CASES)
    def test_empirical_beta_copula_scale_density_is_the_margins_step_averages(
        self, fit: _Fit, resolution: int | None, variables: tuple[int, ...] | None
    ) -> None:
        """Each density curve shows the margin's average density over every step.

        A point's density is the average over the step on one side of its
        grid line, and every step's average is shown at one of the step's two
        grid lines, as in the samples view, at the figure's resolution.

        Args:
            fit: The description of an empirical beta model.
            resolution: The resolution, or None for the default.
            variables: The selection, or None for every variable.
        """
        figure = _view_figure(fit, _COPULA_SCALE, _DENSITY, resolution, variables)

        plotted = range(fit.dim) if variables is None else variables
        lines = _grid_lines(resolution or _PlotResolution.RESOLUTION.value)
        steps = lines.size - 1
        spacing = (lines[-1] - lines[0]) / steps
        # 2e-10 on a step's probability is 2e-10 / spacing on its density:
        # see _STEP_PROBABILITY_ATOL.
        density_atol = _STEP_PROBABILITY_ATOL / spacing
        expected = np.diff(_reference_margins(fit, plotted, lines), axis=1) / spacing
        curves = self._read(figure, len(plotted)).curves
        for curve, variable, averages in zip(curves, plotted, expected, strict=True):
            label = f"variable {variable}"
            line = self._grid_line_of_each_point(curve, lines, label)
            density = _numbers(curve.y)
            before = np.abs(density - averages[np.clip(line - 1, 0, steps - 1)])
            after = np.abs(density - averages[np.clip(line, 0, steps - 1)])
            np.testing.assert_allclose(
                np.minimum(before, after), 0.0, rtol=0.0, atol=density_atol
            )
            shown = np.zeros(steps, dtype=bool)
            shown[line[(before <= density_atol) & (line >= 1)] - 1] = True
            shown[line[(after <= density_atol) & (line < steps)]] = True
            np.testing.assert_array_equal(shown, True, label)

    # The dependence view.

    @parameterized.named_parameters(*_EXACT_FITS)
    def test_dependence_shows_each_pairs_kendall_tau(self, fit: _Fit) -> None:
        """Cell [r][c] is Kendall's tau of variables r and c, under their labels.

        Args:
            fit: The model's description.
        """
        model = _samples_model(fit)

        figure = _view_figure(fit, _DATA_SCALE, _DEPENDENCE)

        tau = self._dependence_matrix(figure, fit.dim)
        # 1e-12: see _TAU_ATOL.
        np.testing.assert_allclose(tau, _reference_tau(model), rtol=0.0, atol=_TAU_ATOL)
        labels = _default_labels(model, range(fit.dim))
        self.assertSequenceEqual(list(figure.layout.xaxis.ticktext), labels)
        self.assertSequenceEqual(list(figure.layout.yaxis.ticktext), labels)

    @parameterized.named_parameters(*_MIXED_SIGN_FITS)
    def test_dependence_of_a_reordered_selection_keeps_the_selections_order(
        self, fit: _Fit
    ) -> None:
        """Variables 2, 0 and 1 give their rows and columns in that order.

        Columns 0 and 2 of the data are positively dependent and column 1 is
        negatively dependent on both, so the order shows in the cells' signs.

        Args:
            fit: The description of a 3-variable model.
        """
        model = _samples_model(fit)

        figure = _view_figure(fit, _DATA_SCALE, _DEPENDENCE, None, _ROTATED)

        tau = self._dependence_matrix(figure, len(_ROTATED))
        chosen = np.ix_(_ROTATED, _ROTATED)
        # 1e-12: see _TAU_ATOL.
        np.testing.assert_allclose(
            tau, _reference_tau(model)[chosen], rtol=0.0, atol=_TAU_ATOL
        )
        labels = _default_labels(model, _ROTATED)
        self.assertSequenceEqual(list(figure.layout.xaxis.ticktext), labels)
        self.assertSequenceEqual(list(figure.layout.yaxis.ticktext), labels)

    @parameterized.named_parameters((family.lower(), family) for family in _FAMILIES)
    def test_dependence_of_twenty_variables_is_one_matrix(self, family: str) -> None:
        """With no other argument, 20 variables give one 20 by 20 matrix.

        Args:
            family: The name of the copula family.
        """
        model = _normal_model(family, _MANY_DIM)

        figure = model.plot(_plot_option(_DEPENDENCE))

        tau = self._dependence_matrix(figure, _MANY_DIM)
        # 1e-12: see _TAU_ATOL.
        np.testing.assert_allclose(tau, _reference_tau(model), rtol=0.0, atol=_TAU_ATOL)
        labels = _default_labels(model, range(_MANY_DIM))
        self.assertSequenceEqual(list(figure.layout.xaxis.ticktext), labels)
        self.assertSequenceEqual(list(figure.layout.yaxis.ticktext), labels)

    @parameterized.named_parameters((family.lower(), family) for family in _FAMILIES)
    def test_dependence_of_twenty_variables_is_identical_on_either_scale(
        self, family: str
    ) -> None:
        """Kendall's tau has no scale, so naming either one changes nothing.

        Args:
            family: The name of the copula family.
        """
        model = _normal_model(family, _MANY_DIM)
        unscaled = model.plot(_plot_option(_DEPENDENCE))

        for scale in (_DATA_SCALE, _COPULA_SCALE):
            figure = model.plot(_plot_option(_DEPENDENCE), scale=_plot_scale(scale))

            np.testing.assert_equal(figure.to_dict(), unscaled.to_dict(), scale)

    # Code written for a single metalog.

    def test_code_that_plots_a_single_metalog_gives_a_figure_for_a_marginal(
        self,
    ) -> None:
        """The call under test is the one a single metalog already answers."""
        marginal = _model(_EMPIRICAL_BETA).marginals[0]

        figure = _plot_as_a_single_metalog(marginal)

        self.assertIs(type(figure), go.Figure)

    @parameterized.named_parameters(
        (f"{family}_{dim}_variables".lower(), family, dim)
        for family in _FAMILIES
        for dim in _PARITY_DIMS
    )
    def test_code_that_plots_a_single_metalog_plots_a_model_unchanged(
        self, family: str, dim: int
    ) -> None:
        """The same function gives a model's cumulative pair grid, up to 8 variables.

        Args:
            family: The name of the copula family.
            dim: The number of variables of the model.
        """
        model = _normal_model(family, dim)

        figure = _plot_as_a_single_metalog(model)

        self.assertIs(type(figure), go.Figure)
        pairs = self._read(figure, dim).pairs
        self.assertLen(pairs, dim * (dim - 1) // 2)
        for place, trace in pairs.items():
            self.assertIs(type(trace), go.Contour, f"panel {place}")

    # Determinism and compilation.

    @parameterized.named_parameters(*_REPEAT_CASES)
    def test_second_call_gives_an_equal_figure(
        self, fit: _Fit, scale: str, view: str
    ) -> None:
        """Two calls with the same arguments give two figures with one ``to_dict()``.

        Args:
            fit: The model's description.
            scale: The name of the scale.
            view: The name of the plot type.
        """
        first = _view_figure(fit, scale, view)

        second = _plot_view(_samples_model(fit), scale, view)

        self.assertIsNot(second, first)
        np.testing.assert_equal(second.to_dict(), first.to_dict())

    @parameterized.named_parameters(*_REPEAT_CASES)
    def test_second_figure_with_the_same_choices_compiles_nothing(
        self, fit: _Fit, scale: str, view: str
    ) -> None:
        """The same model, new data, new variable IDs or 230 rows for 200 reuse it.

        The first figure is drawn inside the test, because the test session
        clears JAX's compiled functions every few tests.

        Args:
            fit: The description of the model of the first figure.
            scale: The name of the scale.
            view: The name of the plot type.
        """
        seconds = {
            "the same model": fit,
            "new values": fit._replace(correlation=_STRONG_CORRELATION),
            "new variable IDs": fit._replace(other_ids=True),
            "new row count in the band": fit._replace(num_rows=_SAME_BAND_NUM_ROWS),
        }
        models = {change: _samples_model(second) for change, second in seconds.items()}
        _plot_view(_samples_model(fit), scale, view)

        compiled = {}
        for change, model in models.items():
            with _compilations() as messages:
                _plot_view(model, scale, view)
            compiled[change] = messages

        self.assertEqual(compiled, {change: [] for change in seconds})


if __name__ == "__main__":
    absltest.main()
